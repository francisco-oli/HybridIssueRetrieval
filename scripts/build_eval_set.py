"""Build the frozen eval set eval/queries.jsonl from Python error lines in closed issues.

Run once from the project folder, with the database up, then commit the file:
    set -a && . ./.env && set +a
    .venv/bin/python -m scripts.build_eval_set
"""
import json
from pathlib import Path

import psycopg

from engine.evaluation import build_queries

OUT = Path("eval/queries.jsonl")
# One line of the body that looks like "SomeError: <at least 10 more characters>"; (?n) makes ^ and $ match per line.
ERROR_LINE = r"(?n)^\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception): \S.{8,})$"


def main():
    with psycopg.connect() as conn:
        rows = conn.execute(
            "SELECT issue_id, line FROM (SELECT issue_id, substring(body from %s) AS line "
            "FROM issues WHERE state = 'closed') t WHERE line IS NOT NULL", (ERROR_LINE,)).fetchall()
    queries = build_queries(rows)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(json.dumps(q) + "\n" for q in queries))
    print(f"{len(rows)} candidate issues -> {len(queries)} queries")


if __name__ == "__main__":
    main()
