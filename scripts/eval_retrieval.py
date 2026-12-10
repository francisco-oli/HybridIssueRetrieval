"""Score keyword, vector, hybrid and rerank search on an eval set; prints a table, writes eval/runs/{set}-{name}.json.

Run from the project folder, with the database up:
    set -a && . ./.env && set +a
    .venv/bin/python -m scripts.eval_retrieval --name my-change --against v1          # dev set: every experiment
    .venv/bin/python -m scripts.eval_retrieval --set test --name v1.1 --against v1    # test set: final report only
    .venv/bin/python -m scripts.eval_retrieval --set styles-dev --name my-change --against v1.1-sets2  # line, traceback, description
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import psycopg

from engine.embed import MODEL_NAME, embed_query
from engine.evaluation import evaluate, evaluate_styles, paired_delta, style_delta
from engine.rerank import rerank

SETS = {"dev": Path("eval/dev.jsonl"), "test": Path("eval/queries.jsonl"),
        "styles-dev": Path("eval/styles-dev.jsonl"), "styles-test": Path("eval/styles-test.jsonl")}
RUNS = Path("eval/runs")
MODES = ("keyword", "vector", "hybrid", "rerank")
K = 10


def interval(ci) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the dev or test set.")
    parser.add_argument("--set", default="dev", choices=SETS, help="dev for experiments; test only for final reports")
    parser.add_argument("--name", required=True, help="run name; the file is eval/runs/{set}-{name}.json")
    parser.add_argument("--against", help="an earlier run on the same set to compare with, per query")
    parser.add_argument("--kw-norm", type=int, help="ts_rank_cd normalization flags (default: the SQL default)")
    args = parser.parse_args()
    styles = args.set.startswith("styles")
    queries = [json.loads(line) for line in SETS[args.set].read_text().splitlines()]
    # Load the baseline first, so a typo in --against fails before a minute of searching.
    base = json.loads((RUNS / f"{args.set}-{args.against}.json").read_text())["results"] if args.against else None
    with psycopg.connect() as conn:
        missing = conn.execute("SELECT count(*) FROM issues i LEFT JOIN issue_embeddings e USING (issue_id) "
                               "WHERE e.issue_id IS NULL").fetchone()[0]
        if missing:  # mid re-embed, a run would silently score a half-built index
            sys.exit(f"{missing} issues have no embedding; run scripts.embed_issues first")
        embed_query("warm up")  # load the models now, so the first query's latency doesn't include them
        rerank("warm up", ["warm up"])
        results = (evaluate_styles(conn, queries, K, args.kw_norm, MODES) if styles
                   else {mode: evaluate(conn, queries, mode, K, args.kw_norm) for mode in MODES})
    RUNS.mkdir(exist_ok=True)
    (RUNS / f"{args.set}-{args.name}.json").write_text(json.dumps(
        {"name": args.name, "set": args.set, "created": date.today().isoformat(), "model": MODEL_NAME,
         "k": K, "kw_norm": args.kw_norm, "n_queries": len(queries), "results": results}, indent=1) + "\n")

    print(f"{args.set} set, {len(queries)} queries\n")
    if styles:
        return print_styles(results, queries, base, f"{args.set}-{args.against}")
    print(f"| mode | recall@{K} [95% CI] | mrr@{K} [95% CI] | p50 ms | p95 ms |\n|---|---|---|---|---|")
    for mode, m in results.items():
        print(f"| {mode} | {m[f'recall@{K}']:.3f} {interval(m[f'recall@{K}_ci'])} "
              f"| {m[f'mrr@{K}']:.3f} {interval(m[f'mrr@{K}_ci'])} "
              f"| {m['latency_ms']['p50']:.0f} | {m['latency_ms']['p95']:.0f} |")
    if base:
        print(f"\nagainst {args.set}-{args.against}\n")
        # an older run may lack a newer mode
        print_mode_deltas({mode: (base[mode], results[mode]) for mode in results if mode in base})
    if {"hybrid", "rerank"} <= results.keys():
        print("\nrerank minus hybrid, within this run\n")
        print_mode_deltas({"rerank": (results["hybrid"], results["rerank"])})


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
                  f"| {m['latency_ms']['p50']:.0f} | {m['latency_ms']['p95']:.0f} |")
    print("\nagainst the line style: per source issue, averaged per group, CIs over groups\n")
    print_style_deltas({s: {m: r["vs_line"] for m, r in by_mode.items() if "vs_line" in r} for s, by_mode in results.items()})
    if base:
        print(f"\nagainst {base_name}: per source issue, averaged per group, CIs over groups\n")
        print_style_deltas({s: {m: style_delta(results[s][m]["per_query"], base[s][m]["per_query"], queries)
                                for m in results[s] if m in base.get(s, {})} for s in results})
    within = {s: {"rerank": style_delta(by_mode["rerank"]["per_query"], by_mode["hybrid"]["per_query"], queries)}
              for s, by_mode in results.items() if {"hybrid", "rerank"} <= by_mode.keys()}
    if within:
        print("\nrerank minus hybrid, within this run: per source issue, averaged per group, CIs over groups\n")
        print_style_deltas(within)


def print_style_deltas(deltas: dict):
    print(f"| style | mode | Δrecall@{K} [95% CI] | Δmrr@{K} [95% CI] |\n|---|---|---|---|")
    for style, by_mode in deltas.items():
        for mode, d in by_mode.items():
            (dr, cr), (dm, cm) = d["recall"], d["rr"]
            print(f"| {style} | {mode} | {dr:+.3f} {interval(cr)} | {dm:+.3f} {interval(cm)} |")


if __name__ == "__main__":
    main()
