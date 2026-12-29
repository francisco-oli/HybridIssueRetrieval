import json

import pytest
from engine.embed import embed_missing
from engine.evaluation import (build_queries, check_split, description_query, dev_queries, evaluate, evaluate_styles,
                               group_scores, mask_error_line, mrr_at_k, recall_at_k, split_queries, style_queries,
                               traceback_query)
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
    r = evaluate(conn, queries, mode="keyword")
    assert (r["recall@10"], r["mrr@10"], r["n"]) == (0.5, 0.5, 2)
    assert r["per_query"] == [{"qid": 1, "recall": 1.0, "rr": 1.0}, {"qid": 2, "recall": 0.0, "rr": 0.0}]
    assert r["recall@10_ci"] == [0.0, 1.0] and set(r["latency_ms"]) == {"p50", "p95"}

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

import os, subprocess, sys
from pathlib import Path
from engine.evaluation import bootstrap_ci, paired_delta

def test_bootstrap_ci():
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0)
    lo, hi = bootstrap_ci([0.0, 1.0] * 50)
    assert lo < 0.5 < hi and hi - lo < 0.25
    assert bootstrap_ci([0.0, 1.0] * 50) == (lo, hi)

def test_paired_delta_matches_by_qid():
    base = [{"qid": 1, "rr": 0.5}, {"qid": 2, "rr": 0.0}]
    new = [{"qid": 2, "rr": 1.0}, {"qid": 1, "rr": 0.5}]
    assert paired_delta(base, new, "rr") == (0.5, (0.0, 1.0))

def test_paired_delta_rejects_different_query_sets():
    with pytest.raises(ValueError):
        paired_delta([{"qid": 1, "rr": 0.0}], [{"qid": 2, "rr": 0.0}], "rr")

def test_eval_refuses_missing_embeddings(conn):
    add_issue(conn, 1, "tokenizer crash")
    out = subprocess.run([sys.executable, "-m", "scripts.eval_retrieval", "--name", "guard"], capture_output=True,
                         text=True, env={**os.environ, "PGDATABASE": "issues_test"})
    assert out.returncode != 0 and "have no embedding" in out.stderr
    assert not Path("eval/runs/dev-guard.json").exists()

TB = ('Traceback (most recent call last):\n  File "train.py", line 3, in <module>\n    main()\n'
      "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n")
PROSE = "When I resume training from a checkpoint on two GPUs the job dies after the first epoch. " * 3
TB_GROUP = mask_error_line(TB.splitlines()[-1])  # the group a query from TB belongs to

def test_traceback_query():
    assert traceback_query(f"I ran it.\n{TB}\nAny idea?", TB_GROUP) == TB.strip()

def test_traceback_query_cut_at_first_link():
    chained = TB + "\nDuring handling of the above exception, another exception occurred:\n\n" + TB.replace("Runtime", "Value")
    assert traceback_query(chained, TB_GROUP) == TB.strip()

def test_traceback_query_crlf():
    assert traceback_query(TB.replace("\n", "\r\n"), TB_GROUP).endswith("2.00 GiB")

def test_truncated_traceback():
    body = PROSE + '\nTraceback (most recent call last):\n  File "secret_frame.py", line 9'
    assert traceback_query(body, TB_GROUP) is None
    assert "secret_frame" not in description_query(body)

def test_description_query_removes_code_tracebacks_and_error_lines():
    body = f"{PROSE}\n```\nimport torch\n```\n{TB}\nValueError: shapes do not match at all\nThanks!"
    d = description_query(body)
    assert d.startswith("When I resume") and d.endswith("Thanks!")
    assert "import torch" not in d and "Traceback" not in d and "Error:" not in d
    assert "RuntimeError: CUDA" in description_query(PROSE + "Sometimes RuntimeError: CUDA out of memory shows up.")

def test_description_unclosed_fence():
    assert "import torch" not in description_query(PROSE + "\n```python\nimport torch\nmodel.cuda()")

def test_description_query_short_is_none():
    assert description_query("It crashes:\n" + TB) is None

LINE = "KeyError: 'a' while indexing the dataframe"
GROUP = "KeyError: '' while indexing the dataframe"

def rows_for(*members):  # (issue_id, state, body); every body holds LINE
    return [(i, s, b + "\n" + LINE, LINE) for i, s, b in members]

def test_style_queries_answers_exclude_source():
    rows = rows_for((1, "closed", PROSE), (2, "closed", ""), (3, "open", 'Traceback (most recent call last):\n  File "a.py", line 1, in <module>'))
    dev, test = style_queries(rows, [{"qid": 1, "query": GROUP, "relevant": [1, 2]}], [])
    assert test == []
    assert [(q["source"], q["style"], q["relevant"]) for q in dev] == [
        (1, "line", [2]), (1, "description", [2]), (2, "line", [1]), (3, "line", [1, 2]), (3, "traceback", [1, 2])]
    assert [q["qid"] for q in dev] == [1, 2, 3, 4, 5] and {q["group"] for q in dev} == {GROUP}

def test_style_queries_skip_lone_closed_source():
    rows = rows_for((1, "closed", PROSE))
    assert style_queries(rows, [], [{"qid": 1, "query": GROUP, "relevant": [1]}]) == ([], [])

def test_style_queries_line_is_stripped():
    rows = [(1, "open", LINE + "\r\n", LINE + "\r"), (2, "closed", LINE, LINE)]
    dev, _ = style_queries(rows, [{"qid": 1, "query": GROUP, "relevant": [2]}], [])
    assert dev[0]["query"] == LINE

def test_style_queries_reject_a_changed_corpus():
    rows = rows_for((1, "closed", ""), (2, "closed", ""))
    with pytest.raises(ValueError):
        style_queries(rows, [{"qid": 7, "query": GROUP, "relevant": [1]}], [])

def test_evaluate_excludes_source(conn):
    add_issue(conn, 1, "tokenizer crash")
    add_issue(conn, 2, "tokenizer warning")
    add_issue(conn, 3, "memory leak in dataloader")
    embed_missing(conn)
    q = {"qid": 1, "query": "tokenizer crash", "relevant": [2]}
    assert evaluate(conn, [q], mode="keyword", k=1)["per_query"][0]["rr"] == 0.0  # issue 1 takes the only slot
    assert evaluate(conn, [{**q, "source": 1}], mode="keyword", k=1)["per_query"][0]["rr"] == 1.0

QS = [{"qid": 1, "group": "g1", "style": "line", "source": 10}, {"qid": 2, "group": "g1", "style": "description", "source": 10},
      {"qid": 3, "group": "g1", "style": "line", "source": 11}, {"qid": 4, "group": "g2", "style": "line", "source": 12},
      {"qid": 5, "group": "g2", "style": "description", "source": 12}]

def test_group_scores_average_within_groups():
    line = [{"qid": 1, "rr": 1.0}, {"qid": 3, "rr": 0.0}, {"qid": 4, "rr": 1.0}]
    assert group_scores(line, QS, "rr") == [0.5, 1.0]

def test_group_scores_against_line_pairs_by_source():
    line = [{"qid": 1, "rr": 1.0}, {"qid": 3, "rr": 0.0}, {"qid": 4, "rr": 1.0}]
    desc = [{"qid": 2, "rr": 0.5}, {"qid": 5, "rr": 0.0}]
    assert group_scores(desc, QS, "rr", against=line) == [-0.5, -1.0]

def test_evaluate_styles_shape(conn):
    add_issue(conn, 1, "tokenizer crash on load")
    add_issue(conn, 2, "tokenizer crash")
    embed_missing(conn)
    qs = [{"qid": 1, "group": "g", "style": "line", "source": 1, "query": "tokenizer crash", "relevant": [2]},
          {"qid": 2, "group": "g", "style": "description", "source": 1, "query": "tokenizer", "relevant": [2]}]
    r = evaluate_styles(conn, qs, modes=("keyword",))
    assert list(r) == ["line", "description"] and r["line"]["keyword"]["groups"]["n"] == 1
    assert "vs_line" not in r["line"]["keyword"] and set(r["description"]["keyword"]["vs_line"]) == {"recall", "rr"}

NOTEBOOK = ("---------------------------------------------------------------------------\n"
            "RuntimeError                              Traceback (most recent call last)\n"
            "<ipython-input-3-1a2b> in <module>\n----> 3 main()\n\n"
            "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n")

def test_traceback_query_notebook_header():
    q = traceback_query(PROSE + "\n" + NOTEBOOK, TB_GROUP)
    assert q.startswith("RuntimeError                              Traceback") and q.endswith("2.00 GiB")

def test_description_removes_notebook_traceback():
    assert "ipython-input" not in description_query(PROSE + "\n" + NOTEBOOK)

def test_traceback_query_takes_the_block_of_its_group():
    other = TB.replace(TB.splitlines()[-1], "ValueError: shapes do not match at all")
    assert traceback_query(other + "\n" + TB, TB_GROUP) == TB.strip()
    assert traceback_query(other, TB_GROUP) is None

NESTED = ('Traceback (most recent call last):\n  File "pywrap_tensorflow.py", line 58, in <module>\n'
          'ImportError: Traceback (most recent call last):\n  File "pywrap_internal.py", line 28, in swig_import\n'
          "ImportError: DLL load failed: The specified module could not be found.\n")

def test_nested_traceback_runs_to_the_inner_error():
    group = mask_error_line("ImportError: Traceback (most recent call last):")  # TF's first error line
    assert traceback_query(NESTED, group).endswith("could not be found.")
    assert "pywrap_internal" not in description_query(PROSE + "\n" + NESTED)

from engine.evaluation import style_delta

def test_style_delta_pairs_by_query_and_averages_per_group():
    base = [{"qid": 1, "recall": 0.0, "rr": 0.0}, {"qid": 3, "recall": 1.0, "rr": 1.0}, {"qid": 4, "recall": 0.0, "rr": 0.0}]
    new = [{"qid": 1, "recall": 1.0, "rr": 0.5}, {"qid": 3, "recall": 1.0, "rr": 1.0}, {"qid": 4, "recall": 1.0, "rr": 1.0}]
    d = style_delta(new, base, QS)
    assert d["recall"][0] == 0.75 and d["rr"][0] == 0.625  # g1: (1 + 0)/2 and (0.5 + 0)/2; g2: 1 and 1
    assert set(d) == {"recall", "rr"} and len(d["recall"][1]) == 2

def test_style_delta_rejects_different_queries():
    with pytest.raises(ValueError):
        style_delta([{"qid": 1, "recall": 1.0, "rr": 1.0}], [{"qid": 3, "recall": 1.0, "rr": 1.0}], QS)

import engine.search
from engine.search import search

def test_evaluate_rerank_drops_source_after_reranking(conn, monkeypatch):
    add_issue(conn, 1, "RuntimeError: CUDA out of memory when training")
    add_issue(conn, 2, "GPU crash", body="RuntimeError: CUDA out of memory")
    add_issue(conn, 3, "read_csv UnicodeDecodeError")
    embed_missing(conn)
    # The source holds its own query line, so a reranker puts it first; the real model doesn't on this fixture.
    rank = {"RuntimeError: CUDA out of memory when training": 2.0, "GPU crash": 1.0}
    monkeypatch.setattr(engine.search, "rerank", lambda query, passages: sorted(
        ((i, rank.get(p.split("\n")[0], 0.0)) for i, p in enumerate(passages)), key=lambda t: -t[1]))
    q = {"qid": 1, "query": "RuntimeError: CUDA out of memory", "relevant": [2], "source": 1}
    assert search(conn, q["query"], k=1, mode="rerank")[0].issue_id == 1  # precondition: the source is on top
    assert evaluate(conn, [q], mode="rerank", k=1)["per_query"][0]["rr"] == 1.0

def closed(*pairs):  # (issue_id, line) -> a closed issue whose body is that line
    return [(i, "closed", line, line) for i, line in pairs]

def words(n, start=0):  # n distinct lines that masking leaves alone
    return [f"ValueError: distinct failure {chr(97 + i // 26)}{chr(97 + i % 26)} in module" for i in range(start, start + n)]

def test_split_keeps_old_groups_and_halves_the_new_ones():
    w = words(12)
    pairs = [(i, line) for i, line in enumerate(w)] + [(100 + i, line) for i, line in enumerate(w[:6])]  # w[:6]: 2 issues each
    dev, test = split_queries(closed(*pairs), old_dev={w[0], w[6]}, old_test={w[1], w[7]})
    d, t = {q["query"] for q in dev}, {q["query"] for q in test}
    assert {w[0], w[6]} <= d and {w[1], w[7]} <= t and not d & t and d | t == set(w)
    for lot in (w[2:6], w[8:]):  # groups that can give style questions, then the others
        assert len(d & set(lot)) == len(t & set(lot)) == 2
    assert [q["qid"] for q in dev] == list(range(1, len(dev) + 1))
    assert split_queries(closed(*reversed(pairs)), {w[0], w[6]}, {w[1], w[7]}) == (dev, test)  # row order doesn't matter

def test_split_recomputes_answers_and_drops_oversized_old_groups():
    a, b = words(2)
    rows = closed((1, a), (2, a), *[(i, b) for i in range(10, 31)]) + [(3, "open", a, a)]
    dev, test = split_queries(rows, old_dev={a, b}, old_test=set())
    assert dev == [{"qid": 1, "query": a, "relevant": [1, 2]}] and test == []

def test_style_queries_cap_sources_not_answers():
    rows = rows_for(*[(i, "closed", "") for i in range(1, 7)])
    entry = [{"qid": 1, "query": GROUP, "relevant": [1, 2, 3, 4, 5, 6]}]
    dev, _ = style_queries(rows, entry, [], max_sources=3)
    assert len({q["source"] for q in dev}) == 3 and all(len(q["relevant"]) == 5 for q in dev)
    assert style_queries(rows, entry, [], max_sources=3)[0] == dev
    assert len({q["source"] for q in style_queries(rows, entry, [])[0]}) == 6

def test_check_split():
    q = lambda line: {"qid": 1, "query": line, "relevant": [1]}
    check_split([q("a")], [q("b")], [{"source": 2, "relevant": [1]}], {"a"}, {"b"})
    for bad in [([q("a")], [q("a")], [], set(), set()),                        # on both sides
                ([q("b")], [], [], set(), {"b"}), ([], [q("a")], [], {"a"}, set()),  # an old group moved
                ([], [], [{"source": 1, "relevant": [1]}], set(), set())]:      # a source among its answers
        with pytest.raises(ValueError):
            check_split(*bad)

import scripts.build_eval_set as builder

def test_build_v2_refuses_to_overwrite(tmp_path, monkeypatch):
    frozen = tmp_path / "styles-test2.jsonl"
    frozen.write_text("frozen")
    monkeypatch.setenv("PGDATABASE", "issues_test")  # so that a broken guard can't reach the real corpus or files
    monkeypatch.setattr(builder, "STYLES_TEST2", frozen)
    for name in ("DEV2", "STYLES_DEV2"):
        monkeypatch.setattr(builder, name, tmp_path / name)
    with pytest.raises(SystemExit, match="frozen test set"):
        builder.build_v2()
    assert frozen.read_text() == "frozen"

def test_build_v2_refuses_another_corpus(conn, tmp_path, monkeypatch):
    monkeypatch.setenv("PGDATABASE", "issues_test")
    for name in ("DEV2", "STYLES_DEV2", "STYLES_TEST2"):
        monkeypatch.setattr(builder, name, tmp_path / name)
    with pytest.raises(SystemExit, match="11709"):
        builder.build_v2()
    assert not list(tmp_path.iterdir())

from engine import rerank as reranker
import scripts.eval_retrieval as runner

def test_a_run_on_the_wrong_corpus_stops_before_scoring(conn, tmp_path, monkeypatch):
    add_issue(conn, 1, "tokenizer crash")
    embed_missing(conn)
    (tmp_path / "dev2.jsonl").write_text(json.dumps({"qid": 1, "query": "tokenizer crash", "relevant": [1]}) + "\n")
    monkeypatch.setenv("PGDATABASE", "issues_test")
    monkeypatch.setitem(runner.SETS, "dev2", tmp_path / "dev2.jsonl")
    monkeypatch.setitem(runner.CORPUS, "dev2", 2)
    monkeypatch.setattr(runner, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(reranker, "saved", None)
    monkeypatch.setattr("sys.argv", ["eval_retrieval", "--set", "dev2", "--name", "t"])
    with pytest.raises(SystemExit, match="corpus of 2 issues"):
        runner.main()
    assert not (tmp_path / "runs").exists()

def test_latency_leaves_out_reused_results(conn, monkeypatch):
    add_issue(conn, 1, "RuntimeError: CUDA out of memory when training")
    embed_missing(conn)
    monkeypatch.setattr(reranker, "saved", {})
    q = {"qid": 1, "query": "RuntimeError: CUDA out of memory", "relevant": [1]}
    first, again = evaluate(conn, [q], mode="rerank"), evaluate(conn, [q], mode="rerank")
    assert first["latency_ms"]["p50"] > 0 and again["latency_ms"] == {"p50": None, "p95": None}
    assert first["per_query"] == again["per_query"]
    assert runner.ms(None) == "-" and runner.ms(81.6) == "82"

def test_check_corpus_stops_on_another_size(conn, monkeypatch):
    add_issue(conn, 1, "tokenizer crash")
    with pytest.raises(SystemExit, match="issues_3shards"):
        runner.check_corpus(conn, "styles-dev")
    monkeypatch.setitem(runner.CORPUS, "dev2", 1)
    runner.check_corpus(conn, "dev2")

def test_every_set_names_its_corpus():
    assert runner.CORPUS == {"dev": 4469, "test": 4469, "styles-dev": 4469, "styles-test": 4469,
                             "dev2": 11709, "styles-dev2": 11709, "styles-test2": 11709}
