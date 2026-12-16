# Your LangGraph TODOs: the answer agent (stage 2.2)

You're building the agent behind `python -m scripts.ask "<error>"`. Gemini gets the user's error, must search GitHub
issues through one tool, may search once more, and then writes a "what fixed it" answer whose citations link to
the threads it was shown.

Everything is in [engine/agent.py](../../engine/agent.py), marked `TODO(human) n of 5`. Do them in order: each one
builds on the one before it.

**Already written (Claude's), and pinned by tests, so leave them as they are:**
- `run_search`: search → grader → `format_thread`;
- `cite`;
- `SYSTEM`, `TOOL_DESCRIPTION` and the two skip messages;
- `Answer`.

## The picture

```
answer(conn, question)
  │  starting state: messages=[HumanMessage(question)], links={}, hits=[], searches=0
  ▼
START ──► agent ──(does the reply have tool calls?)── yes ──► tools ──► agent ──► …
            │                                   └── no ───► END
            │ model.bind_tools([tool], tool_choice=…)          │
            │   searches 0 → "any", 1 → "auto", 2 → "none"     │ search_issues(query)
            ▼                                                  ▼
       an AIMessage (tool calls, or the answer)          run_search → ToolMessage + links, hits, searches
  ▼
final state ──► cite(last message's text, links) ──► Answer(text, sources, dropped, hits)
```

| TODO | What | Tests | Command |
|---|---|---|---|
| 1 | `chat_model()` | `test_chat_model_*` | `.venv/bin/pytest tests/test_agent.py -v` |
| 2 | `AnswerState`'s fields | `test_state_*` | same |
| 3 | `make_search_tool()` | `test_search_tool_*` | same |
| 4 | `build_graph()` | the first 5 in test_graph.py | `.venv/bin/pytest tests/test_graph.py -v` |
| 5 | `answer()` | `test_answer_*` | same |

Before you start, `test_agent.py` shows 8 passing tests (they cover Claude's `run_search` and `cite`) and 6 failing
(yours). `test_graph.py` fails all 8 until TODO 4 is in, and its last 3 need TODO 5. Run the commands after
`set -a && . ./.env && set +a`.

## TODO 1: the chat model

A LangChain chat model wraps a provider's SDK behind one interface:
- `.invoke(messages)`;
- `.bind_tools(...)`;
- `.with_structured_output(...)`.

That interface is all the agent and the grader use. It's also why `FakeChat` in `tests/helpers.py` can stand in for
Gemini.

The Gemini one is `ChatGoogleGenerativeAI` (`langchain_google_genai`). Its `model` parameter takes
`engine.llm.MODEL`. Building it makes no network call. It finds the key in `GOOGLE_API_KEY` or `GEMINI_API_KEY`
itself, and raises at once if neither is set.

## TODO 2: the state

In LangGraph, the **state** is a typed dict that every node reads. A node never edits it. Instead, a node returns a
small dict, an *update*, and LangGraph folds that update in, field by field:
- **No reducer:** the new value replaces the old one.
- **`Annotated[type, reducer]`:** LangGraph calls `reducer(old, new)` and keeps what it returns.

`MessagesState` already declares `messages` with the `add_messages` reducer. That's why a node returns
`{"messages": [reply]}` (one new message), not the whole list.

Your three fields, and why each needs its reducer:
- **`links`:** `cite()` runs at the end and must know every label shown in *either* search, so a search's new labels
  merge into the old ones. Write a small `(old, new) -> merged` function as its reducer.
- **`hits`:** the CLI prints the last search's hits, so a new search simply replaces them.
- **`searches`:** each search's update is `1`, and `operator.add` sums the updates.

  A node returns its *contribution*, not a new total: it never reads, adds and writes back. That keeps updates
  correct even when two of them land in the same step.

**Pitfall:** LangGraph silently drops any key the state doesn't declare. Until your fields exist,
`test_state_adds_searches_…` fails with a `KeyError` on `out["searches"]`, which says nothing about why.

## TODO 3: the search tool

- **`@tool(name, description=…)`** turns a function into a `BaseTool`. The tool's arguments come from the
  parameters' type hints. That schema plus the description is what Gemini sees as a function it can call.
- **Injected arguments** are hidden from that schema and filled in when the tool runs:
  - `Annotated[dict, InjectedState]` (from `langgraph.prebuilt`) gets the graph's state;
  - `Annotated[str, InjectedToolCallId]` (from `langchain_core.tools`) gets the id of the call being answered.

  `test_search_tool_shows_the_model_only_a_query` checks that the model sees only `query`.
- **`Command(update={...})`** (from `langgraph.types`):
  - A tool that returns a string gets that string wrapped in a `ToolMessage` for it.
  - A tool that returns a `Command` can update any state field (here `links`, `hits` and `searches`). In return, it
    must put its own `ToolMessage` in `update["messages"]`. Without one, `ToolNode` raises *"Expected to have a
    matching ToolMessage in Command.update"*.
- **Why skip a second call in the same reply:**
  - Gemini can return several function calls in one reply (parallel calling).
  - `ToolNode` runs all the calls of one reply in the same step, against the same state, so they all see the same
    `searches`. The cap alone wouldn't stop the second one.
  - A skipped call still gets a `ToolMessage` (the skip message), because Gemini expects one response per call.
- **The user's message** is `state["messages"][0].text`. In langchain-core 1.x, `.text` is a property, so no `()`.
- Call `run_search` by that name: the tests swap it for a fake.

## TODO 4: the graph

- **Building it:**
  - `StateGraph(AnswerState)`;
  - `.add_node(name, function)`;
  - `.add_edge(a, b)`;
  - `.add_conditional_edges(source, router)`;
  - `.compile()`.

  The compiled graph is a runnable like any other, so you run it with `.invoke(...)`. `START` comes from
  `langgraph.graph`. You don't need `END` here, because `tools_condition` routes to it.
- **`tools_condition`** is a ready-made router. It sends the run to the node named `"tools"` when the last message has
  tool calls, and to `END` otherwise. That's why the node must be called `"tools"`.
- **`ToolNode([tool])`** runs every tool call in the last AI message.
- **`model.bind_tools([tool], tool_choice=…)`** returns a new runnable that offers the tool. It leaves the model
  itself unchanged. Gemini's function-calling modes are:
  - `"any"`: it must call a tool;
  - `"auto"`: it decides;
  - `"none"`: it can't call one.

  The mode changes every turn, so bind inside the node.
- **`SYSTEM` goes in at the call, not into the state.** The state stays the conversation itself, and the rules are
  never stored twice.
- **Why the cap lives in code, not in the prompt:**
  - A prompt rule is a request.
  - `tool_choice` is enforced by the API.
  - The tool's refusal is the backstop for a model that calls anyway: `test_a_model_that_keeps_calling_…` fakes one.

## TODO 5: `answer()`

- **`graph.invoke(state, config)`:**
  - The config's `recursion_limit` caps the number of **steps** (node runs).
  - A run with two searches takes 5 steps (agent, tools, agent, tools, agent), so 8 leaves room and still stops a
    runaway model.
  - Past the limit, `GraphRecursionError` is raised. Let it propagate: the CLI (Task 7) turns it into the
    plain-search fallback.
- **`invoke` returns the final state** as a dict:
  - `["messages"][-1]` is the agent's last reply;
  - `["links"]` is every label shown;
  - `["hits"]` is the last search's hits.
- Use `chat_model()` only when `model is None`. The tests always pass a `FakeChat`, except one that swaps
  `chat_model` itself.

## Done

Both test files pass. In the full suite (`.venv/bin/pytest -q`), the only failure is the known
`test_cli_reads_stdin`. Tell me then, and I'll commit and go on to Task 7: the `ask` CLI and a real Gemini run.
