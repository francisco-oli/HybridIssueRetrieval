"""Build the eval sets from Python error lines in closed issues.

Run from the project folder, with the database up, then commit the file:
    set -a && . ./.env && set +a
    .venv/bin/python -m scripts.build_eval_set --dev   # eval/dev.jsonl: the groups the test set did not sample
    .venv/bin/python -m scripts.build_eval_set         # eval/queries.jsonl: refuses, the test set is frozen
    .venv/bin/python -m scripts.build_eval_set --styles   # eval/styles-{dev,test}.jsonl: refuses once styles-test exists
    .venv/bin/python -m scripts.build_eval_set --v2       # eval/{dev2,styles-dev2,styles-test2}.jsonl: refuses once styles-test2 exists
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import psycopg

from engine.evaluation import (ISSUES_V2, MAX_SOURCES, STYLES, build_queries, check_split, dev_queries, split_queries,
                               style_queries)

OUT = Path("eval/queries.jsonl")
DEV_OUT = Path("eval/dev.jsonl")
STYLES_DEV, STYLES_TEST = Path("eval/styles-dev.jsonl"), Path("eval/styles-test.jsonl")
DEV2, STYLES_DEV2, STYLES_TEST2 = Path("eval/dev2.jsonl"), Path("eval/styles-dev2.jsonl"), Path("eval/styles-test2.jsonl")
# One line of the body that looks like "SomeError: <at least 10 more characters>"; (?n) makes ^ and $ match per line.
ERROR_LINE = r"(?n)^\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception): \S.{8,})$"


def main():
    parser = argparse.ArgumentParser(description="Build an eval set from error lines in closed issues.")
    parser.add_argument("--dev", action="store_true", help="build eval/dev.jsonl from the groups the test set did not sample")
    parser.add_argument("--styles", action="store_true",
                        help="build eval/styles-{dev,test}.jsonl: line, traceback and description queries")
    parser.add_argument("--v2", action="store_true",
                        help=f"build the dev2, styles-dev2 and styles-test2 sets from the {ISSUES_V2:,}-issue corpus")
    args = parser.parse_args()
    if args.v2:
        return build_v2()
    if args.styles:
        return build_styles()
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



def build_styles():
    if STYLES_TEST.exists():
        sys.exit(f"{STYLES_TEST} is the frozen styles test set; it is never regenerated.")
    with psycopg.connect() as conn:
        rows = style_rows(conn)
    dev, test = style_queries(rows, read(DEV_OUT), read(OUT))  # raises before anything is written
    write_styles((STYLES_DEV, dev), (STYLES_TEST, test))


def build_v2():
    if STYLES_TEST2.exists():
        sys.exit(f"{STYLES_TEST2} is a frozen test set; it is never regenerated.")
    with psycopg.connect() as conn:
        issues = conn.execute("SELECT count(*) FROM issues").fetchone()[0]
        if issues != ISSUES_V2:
            sys.exit(f"these sets belong to the corpus of {ISSUES_V2} issues, but the database holds {issues}")
        rows = style_rows(conn)
    old_dev, old_test = ({q["query"] for q in read(path)} for path in (DEV_OUT, OUT))
    dev, test = split_queries(rows, old_dev, old_test)
    styles_dev, styles_test = style_queries(rows, dev, test, MAX_SOURCES)
    check_split(dev, test, styles_dev + styles_test, old_dev, old_test)  # raises before anything is written
    DEV2.write_text("".join(json.dumps(q) + "\n" for q in dev))
    print(f"{DEV2}: {len(dev)} queries")
    write_styles((STYLES_DEV2, styles_dev), (STYLES_TEST2, styles_test))


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def style_rows(conn) -> list[tuple[int, str, str, str]]:
    """(issue_id, state, body, first error line) of every issue, open or closed: a source only needs an error line."""
    return conn.execute(
        "SELECT issue_id, state, body, line FROM (SELECT issue_id, state, body, substring(body from %s) AS line "
        "FROM issues) t WHERE line IS NOT NULL", (ERROR_LINE,)).fetchall()


def write_styles(*files: tuple[Path, list[dict]]):
    for path, queries in files:
        path.write_text("".join(json.dumps(q) + "\n" for q in queries))
        per_style = Counter(q["style"] for q in queries)
        print(f"{path}: {len({q['group'] for q in queries})} groups, "
              + ", ".join(f"{per_style[s]} {s}" for s in STYLES))


if __name__ == "__main__":
    main()
