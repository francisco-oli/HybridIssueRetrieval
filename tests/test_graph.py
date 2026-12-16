"""engine/agent.py, part 2: your graph (TODO 4) and answer() (TODO 5), with a fake model and a fake run_search."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError

import engine.agent as agent
from engine.agent import Answer, answer
from tests.helpers import FakeChat, hit, issue_url as url


def call(query, id="c1"): return {"name": "search_issues", "args": {"query": query}, "id": id}
def tools(*calls): return AIMessage(content="", tool_calls=list(calls))
def queries(searched): return [c.query for c in searched]

def run(model, question="my error"):
    """The graph on its own, started the way answer() starts it."""
    return agent.build_graph(None, model).invoke(
        {"messages": [HumanMessage(question)], "links": {}, "hits": [], "searches": 0},
        {"recursion_limit": agent.RECURSION_LIMIT})


# --- TODO 4: build_graph ---

def test_first_turn_must_search(searched):
    fake = FakeChat(replies=[tools(call("RuntimeError: a")), AIMessage("It's X [T1].")])
    out = run(fake)
    assert fake.tool_choices == ["any", "auto"] and queries(searched) == ["RuntimeError: a"]
    assert out["messages"][-1].text == "It's X [T1]."

def test_answers_after_two_searches_at_most(searched):
    fake = FakeChat(replies=[tools(call("a")), tools(call("b", "c2")), AIMessage("done")])
    run(fake)
    assert fake.tool_choices == ["any", "auto", "none"] and queries(searched) == ["a", "b"]

def test_second_call_in_one_reply_is_skipped(searched):
    fake = FakeChat(replies=[tools(call("a"), call("b", "c2")), AIMessage("done")])
    run(fake)
    assert queries(searched) == ["a"] and fake.tool_choices == ["any", "auto"]

def test_a_model_that_keeps_calling_cannot_search_a_third_time(searched):
    fake = FakeChat(replies=[tools(call("q", f"c{i}")) for i in range(20)])
    with pytest.raises(GraphRecursionError):
        run(fake)
    assert queries(searched) == ["q", "q"]

def test_the_agent_reads_the_rules_then_the_question(searched):
    fake = FakeChat(replies=[tools(call("a")), AIMessage("done")])
    run(fake)
    first = list(fake.seen[0])
    assert isinstance(first[0], SystemMessage) and first[0].content == agent.SYSTEM and "my error" in str(first[1:])


# --- TODO 5: answer ---

def test_answer_reports_dropped_citations_and_the_last_hits(searched):
    fake = FakeChat(replies=[tools(call("a")), AIMessage("X [T1] [T4]")])
    assert answer(None, "my error", model=fake) == Answer("X [T1]", [("T1", url(1))], 1, [hit(1)])

def test_answer_uses_gemini_when_no_model_is_given(searched, monkeypatch):
    fake = FakeChat(replies=[tools(call("a")), AIMessage("done")])
    monkeypatch.setattr(agent, "chat_model", lambda: fake)
    assert answer(None, "my error").text == "done"

def test_answer_stops_a_model_that_never_answers(searched):
    # 5 replies: with RECURSION_LIMIT (8 steps) the agent turns 4 times, then the limit ends the run. Without the
    # limit, the run would go on and the fake would run out of replies (IndexError) instead.
    fake = FakeChat(replies=[tools(call("q", f"c{i}")) for i in range(5)])
    with pytest.raises(GraphRecursionError):
        answer(None, "my error", model=fake)

def test_answer_fails_when_the_agent_never_searched(searched):
    # tool_choice "any" should make this impossible; when the model ignores it (or replies empty), the CLI must fall back
    for reply in (AIMessage(""), AIMessage("From memory: reinstall CUDA.")):
        with pytest.raises(RuntimeError):
            answer(None, "my error", model=FakeChat(replies=[reply]))
    assert searched == []

def test_answer_fails_on_an_empty_answer_after_a_search(searched):
    with pytest.raises(RuntimeError):
        answer(None, "my error", model=FakeChat(replies=[tools(call("a")), AIMessage("  ")]))
