import psycopg, pytest
from tests.helpers import add_issue, unit, vec_literal

SQL = "SELECT issue_id, score, kw_rank, vec_rank FROM search_issues(%s, %s::vector, %s, %s)"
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
