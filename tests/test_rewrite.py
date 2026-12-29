import json
from types import SimpleNamespace

import pytest

import scripts.eval_retrieval as runner
from engine import llm, rewrite
from engine import rerank as reranker
from engine.embed import embed_missing
from engine.search import search
from tests.helpers import add_issue

LINE = "ImportError: DLL load failed: The specified module could not be found."
DESCRIPTION = "Reading my CSV file crashes on the encoding of the file."


@pytest.fixture
def fake_llm(monkeypatch):
    """Stands in for Gemini, so no test touches the network: replies with fake.reply (raises it if it's an
    exception) and records every text it was asked about."""
    fake = SimpleNamespace(reply=LINE, asked=[])

    def complete(instructions, text):
        fake.asked.append(text)
        if isinstance(fake.reply, Exception):
            raise fake.reply
        return fake.reply

    monkeypatch.setattr(llm, "complete", complete)
    monkeypatch.setattr(rewrite, "saved", {})
    return fake


def test_ask_returns_the_guessed_line(fake_llm):
    assert rewrite.ask(DESCRIPTION) == LINE
    assert fake_llm.asked == [DESCRIPTION]


def test_ask_drops_backticks_and_keeps_the_last_line(fake_llm):
    fake_llm.reply = f"```\nKeyError: a first guess the model revised\n`{LINE}`\n```"
    assert rewrite.ask(DESCRIPTION) == LINE


@pytest.mark.parametrize("reply", ["NONE", "Probably a DLL problem on Windows.", ""])
def test_ask_none_without_an_exception_line(fake_llm, reply):
    fake_llm.reply = reply
    assert rewrite.ask(DESCRIPTION) is None


def test_guess_uses_saved_guesses_without_asking(fake_llm):
    rewrite.saved.update({DESCRIPTION: "KeyError: the saved guess for this text", "no clue here": None})
    assert rewrite.guess(DESCRIPTION) == "KeyError: the saved guess for this text"
    assert rewrite.guess("no clue here") is None  # a saved "no line" isn't asked again
    assert fake_llm.asked == []


def test_guess_falls_back_on_any_llm_error(fake_llm, caplog):
    fake_llm.reply = RuntimeError("no API key")
    assert rewrite.guess(DESCRIPTION) is None
    assert "rewrite skipped" in caplog.text


def test_prompt_id_names_the_prompt():
    assert len(rewrite.PROMPT_ID) == 8 and int(rewrite.PROMPT_ID, 16) >= 0


def seed(conn):
    add_issue(conn, 1, "import scipy.linalg fails on Windows", body=f"{LINE}\nwith the Microsoft Store Python",
              repo="scipy/scipy")
    add_issue(conn, 2, "read_csv UnicodeDecodeError",
              body="UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 0", repo="pandas-dev/pandas")
    embed_missing(conn)


def ids(hits):
    return [h.issue_id for h in hits]


def test_rewrite_searches_a_description_by_the_guessed_line(conn, fake_llm):
    seed(conn)
    assert ids(search(conn, DESCRIPTION, 2, "rerank"))[0] == 2  # as typed, the words point at the encoding issue
    assert ids(search(conn, DESCRIPTION, 2, "rewrite"))[0] == 1  # the guessed line points at the DLL issue
    assert fake_llm.asked == [DESCRIPTION]


def test_rewrite_never_asks_about_input_with_an_exception_line(conn, fake_llm):
    seed(conn)
    query = "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff"
    assert ids(search(conn, query, 2, "rewrite")) == ids(search(conn, query, 2, "rerank"))
    assert fake_llm.asked == []


def test_rewrite_falls_back_to_rerank_when_the_llm_fails(conn, fake_llm):
    seed(conn)
    fake_llm.reply = RuntimeError("network down")
    assert ids(search(conn, DESCRIPTION, 2, "rewrite")) == ids(search(conn, DESCRIPTION, 2, "rerank"))


def test_load_guesses_asks_only_for_missing_texts_and_appends(tmp_path, monkeypatch, fake_llm):
    monkeypatch.setattr(runner, "GUESSES", tmp_path / "guesses.jsonl")
    monkeypatch.setattr(runner, "PACE_S", 0)
    runner.GUESSES.write_text(json.dumps({"text": "asked in an earlier run", "line": None, "ms": 5}) + "\n")
    queries = [{"qid": 1, "query": "asked in an earlier run"},
               {"qid": 2, "query": DESCRIPTION, "group": LINE},
               {"qid": 3, "query": LINE},           # has an exception line: never asked
               {"qid": 4, "query": DESCRIPTION}]    # the same text again: asked once
    stats = runner.load_guesses(queries)
    assert fake_llm.asked == [DESCRIPTION]
    assert rewrite.saved == {"asked in an earlier run": None, DESCRIPTION: LINE}
    assert [json.loads(r)["text"] for r in runner.GUESSES.read_text().splitlines()] == [
        "asked in an earlier run", DESCRIPTION]
    # qid 4 has no group, so its group is its own text, which the guess doesn't match
    assert (stats["asked"], stats["got_line"], stats["exact_group"]) == (3, 2, 1)


def test_load_guesses_rerun_asks_nothing(tmp_path, monkeypatch, fake_llm):
    monkeypatch.setattr(runner, "GUESSES", tmp_path / "guesses.jsonl")
    monkeypatch.setattr(runner, "PACE_S", 0)
    runner.load_guesses([{"qid": 1, "query": DESCRIPTION}])
    runner.load_guesses([{"qid": 1, "query": DESCRIPTION}])
    assert fake_llm.asked == [DESCRIPTION]


def test_load_guesses_keeps_what_arrived_before_a_failure(tmp_path, monkeypatch, fake_llm):
    monkeypatch.setattr(runner, "GUESSES", tmp_path / "guesses.jsonl")
    monkeypatch.setattr(runner, "PACE_S", 0)
    second = "Saving the model crashes on a full disk."
    queries = [{"qid": 1, "query": DESCRIPTION}, {"qid": 2, "query": second}]
    answers = llm.complete

    def down_for_second(instructions, text):
        if text == second:
            raise RuntimeError("Gemini is down")
        return answers(instructions, text)

    monkeypatch.setattr(llm, "complete", down_for_second)
    with pytest.raises(RuntimeError):
        runner.load_guesses(queries)
    assert [json.loads(r)["text"] for r in runner.GUESSES.read_text().splitlines()] == [DESCRIPTION]
    monkeypatch.setattr(llm, "complete", answers)
    runner.load_guesses(queries)
    assert fake_llm.asked == [DESCRIPTION, second]


def test_dev2_run_never_asks_the_llm(conn, tmp_path, monkeypatch, fake_llm):
    add_issue(conn, 1, "tokenizer crash")
    embed_missing(conn)
    (tmp_path / "dev2.jsonl").write_text(json.dumps({"qid": 1, "query": "tokenizer crash", "relevant": [1]}) + "\n")
    monkeypatch.setenv("PGDATABASE", "issues_test")
    monkeypatch.setitem(runner.SETS, "dev2", tmp_path / "dev2.jsonl")
    monkeypatch.setitem(runner.CORPUS, "dev2", 1)
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    monkeypatch.setattr(runner, "GUESSES", tmp_path / "guesses.jsonl")  # a failure mustn't write to the committed file
    monkeypatch.setattr(reranker, "saved", None)  # main() turns reuse on; this turns it off again after the test
    monkeypatch.setattr("sys.argv", ["eval_retrieval", "--set", "dev2", "--name", "t"])
    runner.main()
    assert fake_llm.asked == []
    assert list(json.loads((tmp_path / "dev2-t.json").read_text())["results"]) == ["keyword", "vector", "hybrid"]
