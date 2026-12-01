"""Load Hugging Face Parquet shards into the raw_issues staging table.

Full refresh: empties raw_issues and reloads it from the files given, in ONE
transaction. If anything fails, the rollback also undoes the TRUNCATE, so the
table is left exactly as it was before the run.

Run from the project folder, with the database up:
    set -a && . ./.env && set +a
    .venv/bin/python scripts/load_raw_issues.py --limit 1000 Data/train-00000-of-00127.parquet   # quick test
    .venv/bin/python scripts/load_raw_issues.py Data/*.parquet                                    # everything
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", help="Parquet shards to load")
    parser.add_argument("--limit", type=int, help="stop after this many rows (for quick tests)")
    args = parser.parse_args()

    loaded = skipped = 0
    start = time.monotonic()
    # Leaving this block commits; an exception anywhere inside rolls everything back.
    with psycopg.connect() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE raw_issues")
        with cur.copy(f"COPY raw_issues ({', '.join(COLUMNS)}) FROM STDIN") as copy:
            for row in islice(read_rows(args.files), args.limit):
                values = to_copy_row(row)
                if values is None:
                    skipped += 1
                    continue
                copy.write_row(values)
                loaded += 1
                if loaded % 50_000 == 0:
                    print(f"  {loaded:,} rows sent ({time.monotonic() - start:.0f}s)", flush=True)
    # Printed only after the commit succeeded.
    print(f"Done: {loaded:,} rows loaded, {skipped:,} skipped, {time.monotonic() - start:.0f}s")


if __name__ == "__main__":
    main()
