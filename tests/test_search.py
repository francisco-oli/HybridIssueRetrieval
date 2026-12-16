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
    # The default mode (rewrite) would send this line-less query to Gemini; without a key it falls back, offline.
    env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
    out = subprocess.run([sys.executable, "-m", "scripts.search", "-", "--k", "1"], input="CUDA out of memory",
                         capture_output=True, text=True, env={**env, "PGDATABASE": "issues_test"}, check=True)
    assert "pytorch/pytorch#1" in out.stdout
    assert "Hits in" in out.stderr

def test_search_passes_kw_norm(conn):
    seed(conn)
    assert [h.issue_id for h in search(conn, "CUDA out of memory", k=1, mode="keyword", kw_norm=2)] == [1]

import pytest
import engine.search
from engine.embed import issue_text

TRACE = 'Traceback (most recent call last):\n  File "train.py", line 3, in <module>\n    model.cuda()\nRuntimeError: CUDA out of memory\n'

def test_rerank_mode_reads_exception_lines_and_reorders(conn, monkeypatch):
    seed(conn)
    calls = []
    def fake(query, passages):
        calls.append((query, passages))
        return [(1, 5.0), (0, 1.0)]
    monkeypatch.setattr(engine.search, "rerank", fake)
    hybrid = search(conn, TRACE, k=10)
    hits = search(conn, TRACE, k=1, mode="rerank")
    assert calls == [("RuntimeError: CUDA out of memory", [issue_text(h.title, "") for h in hybrid])]
    assert [h.issue_id for h in hits] == [hybrid[1].issue_id]
    assert hits[0].score == 5.0 and hits[0].vec_rank == hybrid[1].vec_rank

def test_rerank_mode_without_exception_lines_is_hybrid(conn, monkeypatch):
    seed(conn)
    monkeypatch.setattr(engine.search, "rerank", lambda q, p: pytest.fail("reranked input with no exception line"))
    q = "training dies after the first epoch on two GPUs"
    assert search(conn, q, mode="rerank") == search(conn, q, mode="hybrid")

def test_rerank_mode_real_model(conn):
    seed(conn)
    assert [h.issue_id for h in search(conn, TRACE, k=1, mode="rerank")] == [1]

def test_rerank_mode_empty_corpus(conn):
    assert search(conn, TRACE, mode="rerank") == []
