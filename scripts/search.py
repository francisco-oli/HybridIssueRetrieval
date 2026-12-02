"""Search the ML issues from the terminal. A QUERY of - reads the query from stdin (for pasted tracebacks).

Run from the project folder, with the database up:
    set -a && . ./.env && set +a
    .venv/bin/python -m scripts.search "RuntimeError: CUDA out of memory"
    .venv/bin/python -m scripts.search - < trace.txt
"""
import argparse
import sys

import psycopg

from engine.search import search


def main():
    parser = argparse.ArgumentParser(description="Search the ML issues for an error.")
    parser.add_argument("query", help="the error text, or - to read it from stdin")
    parser.add_argument("--k", type=int, default=10, help="how many results (default 10)")
    parser.add_argument("--mode", default="hybrid", choices=["keyword", "vector", "hybrid"])
    args = parser.parse_args()
    query = sys.stdin.read() if args.query == "-" else args.query
    with psycopg.connect() as conn:
        for rank, hit in enumerate(search(conn, query, args.k, args.mode), start=1):
            print(f"{rank}. [{hit.state}] {hit.repo}#{hit.number} {hit.title}  {hit.url}")


if __name__ == "__main__":
    main()
