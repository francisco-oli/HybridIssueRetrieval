import json

import pytest

from scripts.load_raw_issues import load


def parquet_row(issue_id, content="hello", repo="pytorch/pytorch"):
    return {"repo": repo, "issue_id": issue_id, "issue_number": issue_id, "pull_request": None,
            "events": [{"action": "opened", "text": content}], "text_size": len(content), "content": content,
            "usernames": json.dumps(["alice"])}


def stored(conn):
    return conn.execute("SELECT issue_id, content FROM raw_issues ORDER BY issue_id").fetchall()


def test_a_second_load_keeps_the_rows_of_the_first(conn):
    assert load(conn, [parquet_row(1), parquet_row(2)]) == (2, 0, 0)
    assert load(conn, [parquet_row(3)]) == (1, 0, 0)
    assert stored(conn) == [(1, "hello"), (2, "hello"), (3, "hello")]


def test_rows_already_stored_are_left_as_they_were(conn):
    load(conn, [parquet_row(1, "first")])
    assert load(conn, [parquet_row(1, "second"), parquet_row(2)]) == (1, 1, 0)
    assert stored(conn) == [(1, "first"), (2, "hello")]


def test_only_focus_repos_are_kept_in_any_capitalisation(conn):
    rows = [parquet_row(1, repo="kubernetes/kubernetes"), parquet_row(2, repo="PyTorch/PyTorch"), parquet_row(3)]
    assert load(conn, rows) == (2, 0, 0)
    assert stored(conn) == [(2, "hello"), (3, "hello")]


def test_rows_with_nul_are_skipped(conn):
    assert load(conn, [parquet_row(1, "a\x00b"), parquet_row(2)]) == (1, 0, 1)
    assert stored(conn) == [(2, "hello")]


def test_a_failed_load_changes_nothing(conn):
    load(conn, [parquet_row(1)])

    def broken_file():
        yield parquet_row(2)
        raise OSError("truncated file")

    with pytest.raises(OSError):
        load(conn, broken_file())
    assert stored(conn) == [(1, "hello")]
