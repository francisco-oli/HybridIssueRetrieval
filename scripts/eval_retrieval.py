"""Score keyword, vector and hybrid search on the frozen eval set; prints a table, writes eval/results.json.

Run from the project folder, with the database up:
    set -a && . ./.env && set +a
    .venv/bin/python -m scripts.eval_retrieval
"""
import json
from datetime import date
from pathlib import Path

import psycopg

from engine.embed import MODEL_NAME
from engine.evaluation import evaluate

QUERIES = Path("eval/queries.jsonl")
OUT = Path("eval/results.json")
K = 10


def main():
    queries = [json.loads(line) for line in QUERIES.read_text().splitlines()]
    with psycopg.connect() as conn:
        results = {mode: evaluate(conn, queries, mode, K) for mode in ("keyword", "vector", "hybrid")}
    print(f"| mode | recall@{K} | mrr@{K} |\n|---|---|---|")
    for mode, m in results.items():
        print(f"| {mode} | {m[f'recall@{K}']:.3f} | {m[f'mrr@{K}']:.3f} |")
    OUT.write_text(json.dumps({"model": MODEL_NAME, "created": date.today().isoformat(),
                               "n_queries": len(queries), "k": K, "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
