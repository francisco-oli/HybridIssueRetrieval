import numpy as np
from engine.embed import MODEL_NAME, embed_missing, embed_passages, embed_query, issue_text
from tests.helpers import add_issue

def test_embed_query_is_unit_384():
    v = embed_query("CUDA out of memory")
    assert v.shape == (384,) and abs(np.linalg.norm(v) - 1) < 1e-5

def test_embed_passages_shape_and_norm():
    m = embed_passages(["a", "b"])
    assert m.shape == (2, 384) and np.allclose(np.linalg.norm(m, axis=1), 1, atol=1e-5)

def test_query_prefix_is_applied():
    assert float(embed_query("tokenizer crash") @ embed_passages(["tokenizer crash"])[0]) < 0.9999

def test_related_text_is_closer():
    q = embed_query("RuntimeError: CUDA out of memory")
    near, far = embed_passages(["GPU runs out of memory during training", "pandas read_csv fails on encoding"])
    assert q @ near > q @ far

def test_issue_text():
    assert issue_text("T", "B") == "T\n\nB"

def test_embed_missing_is_incremental(conn):
    add_issue(conn, 1, "CUDA out of memory")
    add_issue(conn, 2, "Template only", body="")
    assert embed_missing(conn) == 2
    assert embed_missing(conn) == 0
    assert conn.execute("SELECT count(*) FROM issue_embeddings WHERE model = %s", (MODEL_NAME,)).fetchone()[0] == 2

def test_issue_text_puts_error_lines_first():
    body = "intro\nValueError: bad thing happened here\nmore"
    assert issue_text("T", body) == f"T\n\nValueError: bad thing happened here\n\n{body}"
