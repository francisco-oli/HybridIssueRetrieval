"""Score keyword, vector, hybrid, rerank and rewrite search on an eval set; prints a table, writes eval/runs/{set}-{name}.json.

Run from the project folder, with the database up (and GEMINI_API_KEY in .env while guesses are missing):
    set -a && . ./.env && set +a
    .venv/bin/python -m scripts.eval_retrieval --set dev2 --name my-change --against v2.1         # quick check, no reranker
    .venv/bin/python -m scripts.eval_retrieval --set styles-dev2 --name my-change --against v2.1  # judges every experiment
    .venv/bin/python -m scripts.eval_retrieval --set styles-test2 --name NAME --against v2.1      # final reports only
The first sets (dev, test, styles-dev, styles-test) belong to a smaller corpus: put PGDATABASE=issues_3shards in front.
"""
import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import psycopg
from google.genai import errors

from engine import llm, rewrite
from engine import rerank as reranker
from engine.embed import MODEL_NAME, embed_query
from engine.errors import error_lines
from engine.evaluation import (ISSUES_V1, ISSUES_V2, evaluate, evaluate_styles, mask_error_line, paired_delta,
                               style_delta)

SETS = {"dev": Path("eval/dev.jsonl"), "test": Path("eval/queries.jsonl"),
        "styles-dev": Path("eval/styles-dev.jsonl"), "styles-test": Path("eval/styles-test.jsonl"),
        "dev2": Path("eval/dev2.jsonl"), "styles-dev2": Path("eval/styles-dev2.jsonl"),
        "styles-test2": Path("eval/styles-test2.jsonl")}
# How many issues each set's corpus holds: on another corpus, its answer lists are wrong.
CORPUS = {name: ISSUES_V2 if name.endswith("2") else ISSUES_V1 for name in SETS}
RUNS = Path("eval/runs")
# The LLM's guess for each line-less query text, committed: reruns cost nothing, and anyone can re-score without a key.
GUESSES = Path("eval/rewrites") / f"{llm.MODEL}-{rewrite.PROMPT_ID}.jsonl"
PACE_S = 60 / 15 + 0.5  # the free tier allows 15 requests a minute (and 500 a day); half a second of margin
MODES = ("keyword", "vector", "hybrid", "rerank", "rewrite")
WITHIN = (("rerank", "hybrid"), ("rewrite", "rerank"))  # (new, old): each mode against the one it builds on
K = 10


def interval(ci) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


def check_corpus(conn, set_name: str):
    """Exits if the database isn't the corpus the set was built on: its scores would be wrong without any sign of it."""
    issues, expected = conn.execute("SELECT count(*) FROM issues").fetchone()[0], CORPUS[set_name]
    if issues != expected:
        database = "issues_3shards" if expected == ISSUES_V1 else "issues"
        sys.exit(f"the {set_name} set belongs to a corpus of {expected} issues, but this database holds {issues}; "
                 f"run it with PGDATABASE={database}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the dev or test set.")
    parser.add_argument("--set", default="dev", choices=SETS, help="dev for experiments; test only for final reports")
    parser.add_argument("--name", required=True, help="run name; the file is eval/runs/{set}-{name}.json")
    parser.add_argument("--against", help="an earlier run on the same set to compare with, per query")
    parser.add_argument("--kw-norm", type=int, help="ts_rank_cd normalization flags (default: the SQL default)")
    args = parser.parse_args()
    styles = args.set.startswith("styles")
    modes = MODES[:3] if args.set == "dev2" else MODES  # a quick check: no reranker and no LLM
    queries = [json.loads(line) for line in SETS[args.set].read_text().splitlines()]
    # Load the baseline first, so a typo in --against fails before a minute of searching.
    base = json.loads((RUNS / f"{args.set}-{args.against}.json").read_text())["results"] if args.against else None
    with psycopg.connect() as conn:
        missing = conn.execute("SELECT count(*) FROM issues i LEFT JOIN issue_embeddings e USING (issue_id) "
                               "WHERE e.issue_id IS NULL").fetchone()[0]
        if missing:  # mid re-embed, a run would silently score a half-built index
            sys.exit(f"{missing} issues have no embedding; run scripts.embed_issues first")
        check_corpus(conn, args.set)
        embed_query("warm up")  # load the models now, so the first query's latency doesn't include them
        reranker.rerank("warm up", ["warm up"])
        reranker.saved = {}  # many styles search by the same text; equal input gives equal output, so scores can't change
        # Before timing, so that rewrite's search latency excludes the LLM call.
        guesses = load_guesses(queries) if "rewrite" in modes else None
        results = (evaluate_styles(conn, queries, K, args.kw_norm, modes) if styles
                   else {mode: evaluate(conn, queries, mode, K, args.kw_norm) for mode in modes})
    RUNS.mkdir(exist_ok=True)
    (RUNS / f"{args.set}-{args.name}.json").write_text(json.dumps(
        {"name": args.name, "set": args.set, "created": date.today().isoformat(), "model": MODEL_NAME,
         "llm": llm.MODEL, "prompt": rewrite.PROMPT_ID, "rewrite": guesses,
         "k": K, "kw_norm": args.kw_norm, "n_queries": len(queries), "results": results}, indent=1) + "\n")

    print(f"{args.set} set, {len(queries)} queries\n")
    if guesses:
        print(f"rewrite: {guesses['asked']} queries without an exception line went to {llm.MODEL}; "
              f"{guesses['got_line']} got a line back, {guesses['exact_group']} of them mask to the group's line exactly; "
              f"LLM ms p50/p95 {guesses['llm_ms']}\n")
    if styles:
        return print_styles(results, queries, base, f"{args.set}-{args.against}")
    print(f"| mode | recall@{K} [95% CI] | mrr@{K} [95% CI] | p50 ms | p95 ms |\n|---|---|---|---|---|")
    for mode, m in results.items():
        print(f"| {mode} | {m[f'recall@{K}']:.3f} {interval(m[f'recall@{K}_ci'])} "
              f"| {m[f'mrr@{K}']:.3f} {interval(m[f'mrr@{K}_ci'])} "
              f"| {ms(m['latency_ms']['p50'])} | {ms(m['latency_ms']['p95'])} |")
    if base:
        print(f"\nagainst {args.set}-{args.against}\n")
        # an older run may lack a newer mode
        print_mode_deltas({mode: (base[mode], results[mode]) for mode in results if mode in base})
    for new, old in WITHIN:
        if {new, old} <= results.keys():
            print(f"\n{new} minus {old}, within this run\n")
            print_mode_deltas({new: (results[old], results[new])})


def load_guesses(queries: list[dict]) -> dict:
    """Puts a guess for every query without an exception line into rewrite.saved, from GUESSES; asks for missing ones.

    Each reply is appended as it arrives, so a crashed run resumes where it stopped. Returns the run's diagnostics.
    """
    rows = [json.loads(line) for line in GUESSES.read_text().splitlines()] if GUESSES.exists() else []
    by_text = {r["text"]: r for r in rows}
    asked = [q for q in queries if not error_lines(q["query"])]
    GUESSES.parent.mkdir(exist_ok=True)
    with GUESSES.open("a") as f:
        for text in dict.fromkeys(q["query"] for q in asked if q["query"] not in by_text):
            line, ms = ask_waiting(text)
            by_text[text] = {"text": text, "line": line, "ms": ms}
            f.write(json.dumps(by_text[text]) + "\n")
            f.flush()
            time.sleep(PACE_S)
    rewrite.saved.update({text: r["line"] for text, r in by_text.items()})
    lines = [by_text[q["query"]]["line"] for q in asked]
    ms = [by_text[q["query"]]["ms"] for q in asked]
    return {"file": str(GUESSES), "asked": len(asked), "got_line": sum(line is not None for line in lines),
            # a dev.jsonl query is its own masked group line; a styles query names its group
            "exact_group": sum(line is not None and mask_error_line(line) == q.get("group", q["query"])
                               for q, line in zip(asked, lines)),
            "llm_ms": [round(v) for v in np.percentile(ms, [50, 95])] if ms else None}


def ask_waiting(text: str, tries: int = 5) -> tuple[str | None, int]:
    """rewrite.ask() with the free tier's rate limit waited out (429: 60 s, up to `tries`); the answering call's ms."""
    for attempt in range(tries):
        start = time.perf_counter()
        try:
            return rewrite.ask(text), round((time.perf_counter() - start) * 1000)
        except errors.APIError as e:
            if e.code != 429 or attempt == tries - 1:
                raise
            time.sleep(60)


def print_mode_deltas(pairs: dict):
    print(f"| mode | Δrecall@{K} [95% CI] | Δmrr@{K} [95% CI] |\n|---|---|---|")
    for mode, (old, new) in pairs.items():
        dr, dm = (paired_delta(old["per_query"], new["per_query"], metric) for metric in ("recall", "rr"))
        print(f"| {mode} | {dr[0]:+.3f} {interval(dr[1])} | {dm[0]:+.3f} {interval(dm[1])} |")


def print_styles(results: dict, queries: list[dict], base: dict | None, base_name: str):
    print(f"| style | mode | groups | queries | recall@{K} [95% CI] | mrr@{K} [95% CI] | p50 ms | p95 ms |\n"
          "|---|---|---|---|---|---|---|---|")
    for style, by_mode in results.items():
        for mode, m in by_mode.items():
            g = m["groups"]
            print(f"| {style} | {mode} | {g['n']} | {m['n']} | {g[f'recall@{K}']:.3f} {interval(g[f'recall@{K}_ci'])} "
                  f"| {g[f'mrr@{K}']:.3f} {interval(g[f'mrr@{K}_ci'])} "
                  f"| {ms(m['latency_ms']['p50'])} | {ms(m['latency_ms']['p95'])} |")
    print("\nagainst the line style: per source issue, averaged per group, CIs over groups\n")
    print_style_deltas({s: {m: r["vs_line"] for m, r in by_mode.items() if "vs_line" in r} for s, by_mode in results.items()})
    if base:
        print(f"\nagainst {base_name}: per source issue, averaged per group, CIs over groups\n")
        print_style_deltas({s: {m: style_delta(results[s][m]["per_query"], base[s][m]["per_query"], queries)
                                for m in results[s] if m in base.get(s, {})} for s in results})
    for new, old in WITHIN:
        within = {s: {new: style_delta(by_mode[new]["per_query"], by_mode[old]["per_query"], queries)}
                  for s, by_mode in results.items() if {new, old} <= by_mode.keys()}
        if within:
            print(f"\n{new} minus {old}, within this run: per source issue, averaged per group, CIs over groups\n")
            print_style_deltas(within)


def print_style_deltas(deltas: dict):
    print(f"| style | mode | Δrecall@{K} [95% CI] | Δmrr@{K} [95% CI] |\n|---|---|---|---|")
    for style, by_mode in deltas.items():
        for mode, d in by_mode.items():
            (dr, cr), (dm, cm) = d["recall"], d["rr"]
            print(f"| {style} | {mode} | {dr:+.3f} {interval(cr)} | {dm:+.3f} {interval(cm)} |")


if __name__ == "__main__":
    main()
