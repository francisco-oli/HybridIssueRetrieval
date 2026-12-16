"""engine/agent.py, part 1: run_search and cite (Claude's), then your chat_model, AnswerState and search tool (TODOs 1-3)."""
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

import engine.agent as agent
from engine.agent import AnswerState, cite, run_search
from engine.llm import MODEL
from tests.helpers import add_comment, add_issue, hit, issue_url as url


def call(query, id="c1"): return {"name": "search_issues", "args": {"query": query}, "id": id}


@pytest.fixture
def fakes(conn, monkeypatch):
    """Search returns fakes.ids as hits and records its calls; the grader picks fakes.pick (issue IDs), with fakes.note."""
    for n in (1, 2, 3):
        add_issue(conn, n, f"title {n}", f"body {n}", refresh=False)
    add_comment(conn, 2, 21, "bob", "a comment", "2021-03-01 10:00:00+00:00")
    f = SimpleNamespace(conn=conn, ids=[1, 2, 3], pick=[2], note="", calls=[])
    def fake_search(conn, query, k, mode):
        f.calls.append((query, k, mode))
        return [hit(n) for n in f.ids]
    monkeypatch.setattr(agent, "search", fake_search)
    monkeypatch.setattr(agent.grader, "choose",
                        lambda model, q, threads: ([t for n in f.pick for t in threads if t.issue_id == n], f.note))
    return f


# --- run_search and cite (Claude's) ---

def test_run_search_returns_the_picked_threads_and_their_links(fakes):
    text, links, hits = run_search(fakes.conn, None, "RuntimeError: x", "question", {})
    assert '<thread id="T1"' in text and "title 2" in text and "title 1" not in text
    assert links == {"T1": url(2), "T1.c1": url(2) + "#issuecomment-21"}
    assert [h.issue_id for h in hits] == [1, 2, 3]
    assert fakes.calls == [("RuntimeError: x", 10, "rewrite")]

def test_run_search_continues_labels_and_keeps_a_shown_threads_label(fakes):
    fakes.pick = [1, 2]
    text, links, _ = run_search(fakes.conn, None, "q", "question", {"T1": url(2), "T1.c1": url(2) + "#issuecomment-21"})
    assert links["T2"] == url(1) and '<thread id="T1"' in text and '<thread id="T2"' in text

def test_run_search_without_hits(fakes):
    fakes.ids = []
    text, links, hits = run_search(fakes.conn, None, "q", "question", {})
    assert text.startswith("No results") and links == {} and hits == []

def test_run_search_when_nothing_matches_lists_the_titles(fakes):
    fakes.pick = []
    text, links, _ = run_search(fakes.conn, None, "q", "question", {})
    assert text.startswith("None of these 3 issues match") and "title 1" in text and links == {}

def test_run_search_passes_the_graders_note_on(fakes):
    fakes.note = "The grader failed (boom)"
    text, _, _ = run_search(fakes.conn, None, "q", "question", {})
    assert text.startswith("The grader failed (boom)")

def test_cite_keeps_known_labels_and_drops_unknown_ones():
    assert cite("Set it [T1.c2]. Or [T7].", {"T1.c2": "u2"}) == ("Set it [T1.c2]. Or.", [("T1.c2", "u2")], 1)

def test_cite_checks_each_label_and_leaves_code_alone():
    text, sources, dropped = cite("Use x[0] and [1, 2]; see [T1, T2.c1, T5].", {"T1": "u1", "T2.c1": "u3"})
    assert text == "Use x[0] and [1, 2]; see [T1, T2.c1]."
    assert sources == [("T1", "u1"), ("T2.c1", "u3")] and dropped == 1

def test_cite_lists_each_source_once_in_order():
    assert cite("a [T2] b [T1] c [T2]", {"T1": "u1", "T2": "u2"})[1] == [("T2", "u2"), ("T1", "u1")]


# --- TODO 1: chat_model ---

def test_chat_model_is_gemini_with_the_projects_model(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")   # never sent: building the model makes no call
    model = agent.chat_model()
    assert isinstance(model, ChatGoogleGenerativeAI) and model.model == MODEL


# --- TODO 2: AnswerState ---

def test_state_adds_searches_merges_links_and_keeps_the_latest_hits():
    graph = StateGraph(AnswerState)
    graph.add_node("first", lambda state: {"searches": 1, "links": {"T1": "u1"}, "hits": [hit(1)]})
    graph.add_node("second", lambda state: {"searches": 1, "links": {"T2": "u2"}, "hits": [hit(2)]})
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)
    out = graph.compile().invoke({"messages": [HumanMessage("q")], "links": {}, "hits": [], "searches": 0})
    assert (out["searches"], out["links"], out["hits"]) == (2, {"T1": "u1", "T2": "u2"}, [hit(2)])


# --- TODO 3: the search tool ---

def tools_only(tool):
    """A graph that is just a ToolNode, so the tool runs the way the agent's graph runs it."""
    graph = StateGraph(AnswerState)
    graph.add_node("tools", ToolNode([tool]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    return graph.compile()

def start(*calls, searches=0, links=None):
    """The state right after the model replied with `calls` to the user's message "my error"."""
    return {"messages": [HumanMessage("my error"), AIMessage(content="", tool_calls=list(calls))],
            "links": links or {}, "hits": [], "searches": searches}

def replies(out):
    return {m.tool_call_id: m.content for m in out["messages"] if isinstance(m, ToolMessage)}

def test_search_tool_shows_the_model_only_a_query():
    tool = agent.make_search_tool(None, None)
    assert tool.name == "search_issues" and tool.description == agent.TOOL_DESCRIPTION
    assert list(tool.tool_call_schema.model_json_schema()["properties"]) == ["query"]

def test_search_tool_searches_and_updates_the_state(searched):
    out = tools_only(agent.make_search_tool(None, None)).invoke(start(call("RuntimeError: a"), links={"T1": url(1)}))
    assert [(c.query, c.question, c.links) for c in searched] == [("RuntimeError: a", "my error", {"T1": url(1)})]
    assert replies(out) == {"c1": '<thread id="T2">…</thread>'}
    assert (out["links"], out["hits"], out["searches"]) == ({"T1": url(1), "T2": url(2)}, [hit(2)], 1)

def test_search_tool_runs_only_the_first_call_of_a_reply(searched):
    out = tools_only(agent.make_search_tool(None, None)).invoke(start(call("a"), call("b", "c2")))
    assert [c.query for c in searched] == ["a"] and out["searches"] == 1
    assert replies(out)["c2"] == agent.ONE_CALL_PER_REPLY

def test_search_tool_refuses_a_search_past_the_cap(searched):
    out = tools_only(agent.make_search_tool(None, None)).invoke(start(call("a"), searches=agent.MAX_SEARCHES))
    assert searched == [] and out["searches"] == agent.MAX_SEARCHES
    assert replies(out) == {"c1": agent.NO_MORE_SEARCHES}
