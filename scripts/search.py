"""Search the ML issues from the terminal. A QUERY of - reads the query from stdin (for pasted tracebacks).

Run from the project folder, with the database up:
    set -a && . ./.env && set +a
    .venv/bin/python -m scripts.search "RuntimeError: CUDA out of memory"
    .venv/bin/python -m scripts.search - < trace.txt
"""
import argparse
import sys
import time

import psycopg

from engine.search import Hit, search


def print_hits(hits: list[Hit]) -> None:
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. [{hit.state}] {hit.repo}#{hit.number} {hit.title}  {hit.url}")


def main():
    parser = argparse.ArgumentParser(description="Search the ML issues for an error.")
    parser.add_argument("query", help="the error text, or - to read it from stdin")
    parser.add_argument("--k", type=int, default=10, help="how many results (default 10)")
    parser.add_argument("--mode", default="rewrite", choices=["keyword", "vector", "hybrid", "rerank", "rewrite"])
    args = parser.parse_args()
    query = sys.stdin.read() if args.query == "-" else args.query
    print("Thinking...\n")
    with psycopg.connect() as conn:
        start = time.perf_counter()
        hits = search(conn, query, args.k, args.mode)
        seconds = time.perf_counter() - start
        print("Your Hits: \n")
    print_hits(hits)
    print(f"\n{len(hits)} Hits in {seconds:.2f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
