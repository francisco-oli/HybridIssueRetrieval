"""Embed every issue that has no vector yet. Safe to re-run: only new issues get embedded.

Run from the project folder, with the database up:
    set -a && . ./.env && set +a
    .venv/bin/python -m scripts.embed_issues
"""
import time

import psycopg

from engine.embed import embed_missing


def main():
    start = time.monotonic()
    with psycopg.connect() as conn:
        n = embed_missing(conn)
    print(f"Embedded {n} issues in {time.monotonic() - start:.0f}s")


if __name__ == "__main__":
    main()
