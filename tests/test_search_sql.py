import time

import psycopg, pytest
from tests.helpers import add_issue, unit, vec_literal

# kw_norm 0: these tests pin v1 ranking and fusion; test_kw_norm_counters_long_documents covers normalization.
SQL = "SELECT issue_id, score, kw_rank, vec_rank FROM search_issues(%s, %s::vector, %s, %s, 0)"
V3 = [0.0] * 384; V3[0] = V3[2] = 2 ** -0.5

@pytest.fixture
def three(conn):
    add_issue(conn, 1, "tokenizer crash", embedding=unit(1))
    add_issue(conn, 2, "memory leak", embedding=unit(0))
    add_issue(conn, 3, "tokenizer memory error", embedding=V3)
    return conn

def ids(conn, q, mode, k=10, qv=None):
    return [r[0] for r in conn.execute(SQL, (q, vec_literal(qv or unit(0)), k, mode))]

def test_keyword_mode(three):
    assert ids(three, "tokenizer memory", "keyword") == [3, 1, 2]

def test_vector_mode(three):
    assert ids(three, "tokenizer memory", "vector") == [2, 3, 1]

def test_hybrid_rrf_scores(three):
    rows = three.execute(SQL, ("tokenizer memory", vec_literal(unit(0)), 10, "hybrid")).fetchall()
    assert [r[0] for r in rows] == [3, 2, 1]
    assert rows[0][1:] == pytest.approx((1 / 61 + 1 / 62, 1, 2))

def test_keyword_or_semantics(three):
    assert set(ids(three, "tokenizer xyzzy plugh", "keyword")) == {1, 3}

def test_no_lexemes(three):
    assert ids(three, "!!! ???", "keyword") == []
    assert ids(three, "!!! ???", "hybrid") == [2, 3, 1]

def test_unembedded_issue_found_by_keyword(three):
    add_issue(three, 4, "tokenizer")
    row = [r for r in three.execute(SQL, ("tokenizer", vec_literal(unit(0)), 10, "hybrid")) if r[0] == 4]
    assert row and row[0][3] is None

def test_k_limits_results(three):
    assert len(ids(three, "tokenizer memory", "hybrid", k=1)) == 1

def test_invalid_mode_raises(three):
    with pytest.raises(psycopg.errors.RaiseException):
        ids(three, "x", "fuzzy")

def test_long_pasted_trace_stays_fast(conn):
    # Cost grows with trace length x matching issues, so a 2-issue corpus can't show it (final review, finding 1).
    frame = '  File "/usr/lib/python3.10/site-packages/torch/nn/modules/module.py", line 1130, in _call_impl\n    return forward_call(*input, **kwargs)\n'
    for i in range(1, 301):
        add_issue(conn, i, f"training crash {i}", body=frame * 40)
    trace = "Traceback (most recent call last):\n" + frame * 80 + "RuntimeError: CUDA out of memory"
    start = time.monotonic()
    assert ids(conn, trace, "keyword") and len(trace) > 10_000
    assert time.monotonic() - start < 2

SQL5 = "SELECT issue_id FROM search_issues(%s, %s::vector, 10, 'keyword', %s)"

def test_kw_norm_counters_long_documents(conn):
    add_issue(conn, 1, "Training fails", body="tokenizer crash memory error. " * 5 + "lorem ipsum dolor sit amet " * 60)
    add_issue(conn, 2, "tokenizer crash", body="memory error on load")
    ranked = lambda n: [r[0] for r in conn.execute(SQL5, ("tokenizer crash memory", vec_literal(unit(0)), n))]
    assert ranked(0) == [1, 2]
    assert ranked(2) == [2, 1]

def test_one_search_issues_function(db):
    assert db.execute("SELECT count(*) FROM pg_proc WHERE proname = 'search_issues'").fetchone()[0] == 1
