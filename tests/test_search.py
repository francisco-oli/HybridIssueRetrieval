import os, subprocess, sys
from engine.embed import embed_missing
from engine.search import search
from tests.helpers import add_issue

def seed(conn):
    add_issue(conn, 1, "RuntimeError: CUDA out of memory when training", repo="pytorch/pytorch")
    add_issue(conn, 2, "read_csv UnicodeDecodeError", repo="pandas-dev/pandas")
    embed_missing(conn)

def test_search_returns_ranked_hits_with_urls(conn):
    seed(conn)
    hits = search(conn, "CUDA out of memory. Tried to allocate 2.00 GiB", k=2)
    assert hits[0].issue_id == 1
    assert hits[0].url == "https://github.com/pytorch/pytorch/issues/1"

def test_search_handles_long_multiline_trace(conn):
    seed(conn)
    trace = "Traceback (most recent call last):\n" + '  File "x.py", line 1, in <module>\n' * 400 + "RuntimeError: CUDA out of memory"
    assert len(trace) > 10_000 and search(conn, trace)[0].issue_id == 1

def test_search_symbol_only_query(conn):
    seed(conn)
    hits = search(conn, "!!! 0x7f ???")
    assert len(hits) == 2 and all(h.kw_rank is None for h in hits)

def test_cli_reads_stdin(conn):
    seed(conn)
    out = subprocess.run([sys.executable, "-m", "scripts.search", "-", "--k", "1"], input="CUDA out of memory",
                         capture_output=True, text=True, env={**os.environ, "PGDATABASE": "issues_test"}, check=True)
    assert "pytorch/pytorch#1" in out.stdout
    assert "hits in" in out.stderr

def test_search_passes_kw_norm(conn):
    seed(conn)
    assert [h.issue_id for h in search(conn, "CUDA out of memory", k=1, mode="keyword", kw_norm=2)] == [1]
