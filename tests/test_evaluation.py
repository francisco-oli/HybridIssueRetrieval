import pytest
from engine.embed import embed_missing
from engine.evaluation import build_queries, dev_queries, evaluate, mask_error_line, mrr_at_k, recall_at_k
from tests.helpers import add_issue

@pytest.mark.parametrize("line, expected", [
    ("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 15.78 GiB total capacity)",
     "RuntimeError: CUDA out of memory. Tried to allocate GiB (GPU ; GiB total capacity)"),
    ("FileNotFoundError: [Errno 2] No such file or directory: '/home/u/data.csv'",
     "FileNotFoundError: [Errno ] No such file or directory: ''"),
    ("ValueError: object at 0x7f3a2b1c is not callable", "ValueError: object at is not callable"),
    ("ImportError: cannot import name 'foo' from partially initialized module",
     "ImportError: cannot import name '' from partially initialized module"),
])
def test_mask_error_line(line, expected):
    assert mask_error_line(line) == expected

def test_groups_identical_masked_lines():
    rows = [(1, "KeyError: 'a' while indexing the dataframe"), (2, "KeyError: 'b' while indexing the dataframe"),
            (3, "TypeError: unsupported operand type(s) for +")]
    assert sorted(q["relevant"] for q in build_queries(rows, n=10)) == [[1, 2], [3]]

def test_drops_short_and_generic_groups():
    rows = [(1, "KeyError: 'x'")] + [(i, "ValueError: something generic happened here") for i in range(10, 31)]
    assert build_queries(rows, n=10) == []

def test_sampling_is_deterministic_and_capped():
    rows = [(i, f"ValueError: distinct failure {chr(97 + i)} in module") for i in range(10)]
    a, b = build_queries(rows, n=3, seed=42), build_queries(rows, n=3, seed=42)
    assert a == b and [q["qid"] for q in a] == [1, 2, 3]

def test_recall_and_mrr():
    assert recall_at_k([5, 1, 9], [1, 2]) == 0.5
    assert mrr_at_k([5, 1, 9], [1, 2]) == 0.5
    assert mrr_at_k([5, 9], [1]) == 0.0
    assert recall_at_k([5, 1], [1], k=1) == 0.0

def test_evaluate_keyword_mode(conn):
    add_issue(conn, 1, "tokenizer crash on load")
    add_issue(conn, 2, "memory leak in dataloader")
    embed_missing(conn)
    queries = [{"qid": 1, "query": "tokenizer crash", "relevant": [1]},
               {"qid": 2, "query": "zzzqqq", "relevant": [2]}]
    assert evaluate(conn, queries, mode="keyword") == {"recall@10": 0.5, "mrr@10": 0.5, "n": 2}

ROWS = [(1, "KeyError: 'a' while indexing the dataframe"), (2, "KeyError: 'b' while indexing the dataframe"),
        (3, "TypeError: unsupported operand type(s) for +"), (4, "ValueError: shapes do not match in the matmul")]
FROZEN = {"qid": 1, "query": "TypeError: unsupported operand type(s) for +", "relevant": [3]}

def test_dev_queries_are_the_unsampled_groups():
    assert dev_queries(ROWS, [FROZEN]) == [
        {"qid": 1, "query": "KeyError: '' while indexing the dataframe", "relevant": [1, 2]},
        {"qid": 2, "query": "ValueError: shapes do not match in the matmul", "relevant": [4]}]

@pytest.mark.parametrize("stale", [{**FROZEN, "relevant": [3, 99]},
                                   {**FROZEN, "query": "OSError: a group that no longer exists"}])
def test_dev_queries_reject_a_stale_frozen_set(stale):
    with pytest.raises(ValueError):
        dev_queries(ROWS, [stale])
