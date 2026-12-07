"""Build the eval sets from Python error lines in closed issues.

Run from the project folder, with the database up, then commit the file:
    set -a && . ./.env && set +a
    .venv/bin/python -m scripts.build_eval_set --dev   # eval/dev.jsonl: the groups the test set did not sample
    .venv/bin/python -m scripts.build_eval_set         # eval/queries.jsonl: refuses, the test set is frozen
"""
import argparse
import json
import sys
from pathlib import Path

import psycopg

from engine.evaluation import build_queries, dev_queries

OUT = Path("eval/queries.jsonl")
DEV_OUT = Path("eval/dev.jsonl")
# One line of the body that looks like "SomeError: <at least 10 more characters>"; (?n) makes ^ and $ match per line.
ERROR_LINE = r"(?n)^\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception): \S.{8,})$"


def main():
    parser = argparse.ArgumentParser(description="Build an eval set from error lines in closed issues.")
    parser.add_argument("--dev", action="store_true", help="build eval/dev.jsonl from the groups the test set did not sample")
    args = parser.parse_args()
    if not args.dev and OUT.exists():
        sys.exit(f"{OUT} is the frozen test set; it is never regenerated. Use --dev for the dev set.")
    with psycopg.connect() as conn:
        rows = conn.execute(
            "SELECT issue_id, line FROM (SELECT issue_id, substring(body from %s) AS line "
            "FROM issues WHERE state = 'closed') t WHERE line IS NOT NULL", (ERROR_LINE,)).fetchall()
    if args.dev:
        frozen = [json.loads(line) for line in OUT.read_text().splitlines()]
        queries = dev_queries(rows, frozen)
        DEV_OUT.write_text("".join(json.dumps(q) + "\n" for q in queries))
        print(f"{len(queries)} dev queries; frozen test set has {len(frozen)}")
        return
    queries = build_queries(rows)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(json.dumps(q) + "\n" for q in queries))
    print(f"{len(rows)} candidate issues -> {len(queries)} queries")


if __name__ == "__main__":
    main()
