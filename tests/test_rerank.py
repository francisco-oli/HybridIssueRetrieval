from types import SimpleNamespace

import pytest

from engine import rerank as reranker
from engine.rerank import MODEL_NAME, rerank

def test_model_name():
    assert MODEL_NAME == "Xenova/ms-marco-MiniLM-L-6-v2"

def test_matching_passage_first():
    order = rerank("RuntimeError: CUDA out of memory",
                   ["pandas read_csv raises UnicodeDecodeError", "RuntimeError: CUDA out of memory when training"])
    assert [i for i, _ in order] == [1, 0] and order[0][1] > order[1][1]

def test_every_index_once_with_float_scores():
    order = rerank("ValueError: shapes do not match", ["a", "b", "c"])
    assert sorted(i for i, _ in order) == [0, 1, 2] and all(type(s) is float for _, s in order)

def test_ties_keep_given_order():
    assert [i for i, _ in rerank("KeyError: 'label'", ["same text"] * 3)] == [0, 1, 2]

def test_no_passages():
    assert rerank("KeyError: 'label'", []) == []

def test_long_passage_is_cut_not_rejected():
    assert len(rerank("KeyError: 'label'", ["KeyError: 'label' " * 5000])) == 1

@pytest.fixture
def model_calls(monkeypatch):
    calls = []
    def score(query, passages):
        calls.append((query, list(passages)))
        return [float(len(p)) for p in passages]
    monkeypatch.setattr(reranker, "_model", lambda: SimpleNamespace(rerank=score))
    monkeypatch.setattr(reranker, "reused", 0)
    monkeypatch.setattr(reranker, "saved", {})
    return calls

def test_reuse_needs_both_inputs_equal(model_calls):
    first = rerank("q", ["a", "bb"])
    assert rerank("q", ["a", "bb"]) == first and len(model_calls) == 1 and reranker.reused == 1
    rerank("q", ["bb", "a"]); rerank("other", ["a", "bb"])
    assert len(model_calls) == 3 and reranker.reused == 1

def test_nothing_is_reused_by_default(model_calls, monkeypatch):
    monkeypatch.setattr(reranker, "saved", None)
    rerank("q", ["a"]); rerank("q", ["a"])
    assert len(model_calls) == 2
