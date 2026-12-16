"""Ask how to fix an ML error: the agent searches the resolved issues and answers with linked citations.

A QUERY of - reads the error from stdin (for pasted tracebacks). When no answer can be made (no API key, Gemini down,
an agent that never stops), it prints the plain search results instead.

Run from the project folder, with the database up:
    set -a && . ./.env && set +a
    .venv/bin/python -m scripts.ask "RuntimeError: CUDA out of memory"
    .venv/bin/python -m scripts.ask - < trace.txt
"""
import argparse
import sys
import time

import psycopg

from engine.agent import answer
from engine.search import search
from scripts.search import print_hits


def main():
    parser = argparse.ArgumentParser(description="Answer an ML error from resolved GitHub issues, with citations.")
    parser.add_argument("query", help="the error text, or - to read it from stdin")
    args = parser.parse_args()
    query = sys.stdin.read() if args.query == "-" else args.query
    start = time.perf_counter()
    with psycopg.connect() as conn:
        try:
            result = answer(conn, query)
        except Exception as e:  # the search alone still helps, so no failure of the answer may end the run empty
            print(f"answer unavailable ({type(e).__name__}: {e}); showing search results", file=sys.stderr)
            conn.rollback()     # a failed query inside answer() would leave the transaction unusable
            print_hits(search(conn, query, 10, "rewrite"))
            return

    print(result.text)
    if result.sources:
        print("\nSources:")
        for label, url in result.sources:
            print(f"  [{label}] {url}")
    print("\nSearch results:")
    print_hits(result.hits)
    if result.dropped:
        print(f"{result.dropped} unknown citations removed", file=sys.stderr)
    if not result.sources:
        print("warning: the answer cites no thread", file=sys.stderr)
    print(f"\nanswered in {time.perf_counter() - start:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
