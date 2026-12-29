"""Load Hugging Face Parquet shards into the raw_issues staging table.

Keeps only the repos listed in focus_repos (db/002).
Only adds: issues already in raw_issues stay as they are, so shards can be loaded
one at a time and loading a shard twice is safe. Each run is ONE transaction: if
anything fails, the table is left exactly as it was before the run.

Run from the project folder, with the database up:
    set -a && . ./.env && set +a
    .venv/bin/python scripts/load_raw_issues.py --limit 1000 Data/train-00000-of-00127.parquet   # quick test
    .venv/bin/python scripts/load_raw_issues.py Data/*.parquet                                    # every file in Data/
"""
import argparse
import json
import time
from itertools import islice

import psycopg
import pyarrow.parquet as pq

# Parquet column order. COPY matches values to columns by THIS list, not by the table's order.
COLUMNS = ["repo", "issue_id", "issue_number", "pull_request", "events", "text_size", "content", "usernames"]


def read_rows(paths):
    """Yield one dict per conversation, 1,000 rows at a time, so memory stays flat."""
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1000, columns=COLUMNS):
            yield from batch.to_pylist()


def to_copy_row(row):
    """Turn one Parquet row (a dict keyed by COLUMNS) into a tuple of values in COLUMNS order.
    Return None to skip the row.
    """
    # Postgres rejects NUL (\x00) in text and jsonb; skipping drops 39 of 731,883 rows.
    if "\x00" in row["content"]:
        return None

    pull_request = json.dumps(row["pull_request"])
    events = json.dumps(row["events"])

    if pull_request == "null":
        pull_request = None
        
    values = (row["repo"], row["issue_id"], row["issue_number"], pull_request, events, row["text_size"], row["content"], row["usernames"])

    return values
    #raise NotImplementedError


def load(conn, rows):
    """Add the focus repos' rows that aren't in raw_issues yet; returns (added, already stored, skipped for NUL)."""
    columns = ", ".join(COLUMNS)
    sent = skipped = 0
    with conn.transaction(), conn.cursor() as cur:
        focus = {repo for repo, in cur.execute("SELECT repo FROM focus_repos")}
        # COPY has no ON CONFLICT, so the rows go through a temporary table first.
        cur.execute("CREATE TEMP TABLE new_raw_issues (LIKE raw_issues INCLUDING DEFAULTS)")
        with cur.copy(f"COPY new_raw_issues ({columns}) FROM STDIN") as copy:
            for row in rows:
                if row["repo"].lower() not in focus:  # the same match db/transform_issues.sql makes
                    continue
                values = to_copy_row(row)
                if values is None:
                    skipped += 1
                    continue
                copy.write_row(values)
                sent += 1
        cur.execute(f"INSERT INTO raw_issues ({columns}) SELECT {columns} FROM new_raw_issues "
                    "ON CONFLICT (issue_id) DO NOTHING")
        added = cur.rowcount
        cur.execute("DROP TABLE new_raw_issues")
    return added, sent - added, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", help="Parquet shards to load")
    parser.add_argument("--limit", type=int, help="read only this many rows of the files, all repos counted (for quick tests)")
    args = parser.parse_args()

    start = time.monotonic()
    with psycopg.connect() as conn:
        added, existing, skipped = load(conn, islice(read_rows(args.files), args.limit))
    # Printed only after the commit succeeded.
    print(f"Done: {added:,} rows added, {existing:,} already there, {skipped:,} skipped, "
          f"{time.monotonic() - start:.0f}s")


if __name__ == "__main__":
    main()
