"""Score keyword, vector and hybrid search on an eval set; prints a table, writes eval/runs/{set}-{name}.json.

Run from the project folder, with the database up:
    set -a && . ./.env && set +a
    .venv/bin/python -m scripts.eval_retrieval --name my-change --against v1          # dev set: every experiment
    .venv/bin/python -m scripts.eval_retrieval --set test --name v1.1 --against v1    # test set: final report only
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import psycopg

from engine.embed import MODEL_NAME, embed_query
from engine.evaluation import evaluate, paired_delta

SETS = {"dev": Path("eval/dev.jsonl"), "test": Path("eval/queries.jsonl")}
RUNS = Path("eval/runs")
MODES = ("keyword", "vector", "hybrid")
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
    queries = [json.loads(line) for line in SETS[args.set].read_text().splitlines()]
    # Load the baseline first, so a typo in --against fails before a minute of searching.
    base = json.loads((RUNS / f"{args.set}-{args.against}.json").read_text())["results"] if args.against else None
    with psycopg.connect() as conn:
        missing = conn.execute("SELECT count(*) FROM issues i LEFT JOIN issue_embeddings e USING (issue_id) "
                               "WHERE e.issue_id IS NULL").fetchone()[0]
        if missing:  # mid re-embed, a run would silently score a half-built index
            sys.exit(f"{missing} issues have no embedding; run scripts.embed_issues first")
        embed_query("warm up")  # load the model now, so the first query's latency doesn't include it
        results = {mode: evaluate(conn, queries, mode, K, args.kw_norm) for mode in MODES}
    RUNS.mkdir(exist_ok=True)
    (RUNS / f"{args.set}-{args.name}.json").write_text(json.dumps(
        {"name": args.name, "set": args.set, "created": date.today().isoformat(), "model": MODEL_NAME,
         "k": K, "kw_norm": args.kw_norm, "n_queries": len(queries), "results": results}, indent=1) + "\n")

    print(f"{args.set} set, {len(queries)} queries\n")
    print(f"| mode | recall@{K} [95% CI] | mrr@{K} [95% CI] | p50 ms | p95 ms |\n|---|---|---|---|---|")
    for mode, m in results.items():
        print(f"| {mode} | {m[f'recall@{K}']:.3f} {interval(m[f'recall@{K}_ci'])} "
              f"| {m[f'mrr@{K}']:.3f} {interval(m[f'mrr@{K}_ci'])} "
              f"| {m['latency_ms']['p50']:.0f} | {m['latency_ms']['p95']:.0f} |")
    if base:
        print(f"\nagainst {args.set}-{args.against}\n")
        print(f"| mode | Δrecall@{K} [95% CI] | Δmrr@{K} [95% CI] |\n|---|---|---|")
        for mode in MODES:
            dr, dm = (paired_delta(base[mode]["per_query"], results[mode]["per_query"], metric)
                      for metric in ("recall", "rr"))
            print(f"| {mode} | {dr[0]:+.3f} {interval(dr[1])} | {dm[0]:+.3f} {interval(dm[1])} |")


if __name__ == "__main__":
    main()
