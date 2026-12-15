"""The grader: from the search's 10 hits, it picks the threads most likely to show how to fix the user's error.

It reads one short card per hit (engine.threads.cards), not whole threads, so its call stays small. The threads it
picks then go to the answer model in full. Unlike the reranker, which reads only exception lines, it reads the user's
whole message, so it can tell "same error, same cause" from "same error, different cause".
Spec: docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md, section "RAG answers (scoped 2026-12-15)".
"""
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage

from engine.threads import Thread, cards as card_text

MAX_PICKS = 2

PROMPT = """\
You help an engineer fix a Python error they hit with an ML library. After their message come numbered cards, one per \
GitHub issue that a search found for it. Each card shows the issue's title, the exception line in its opening post, and \
the comment by the person who closed the issue, which often holds the fix.

Pick the issues whose thread most likely shows how to fix the engineer's error in the engineer's situation: the same \
error with the same cause, not just the same exception type. Reply with at most 2 card numbers, best first. Reply with \
an empty list if no card matches."""


class Picks(BaseModel):
    picks: list[int] = Field(description="Card numbers of the matching issues, best first. Empty if none matches.")


def grade(model, question: str, cards: str) -> list[int]:
    """The card numbers the model picks for `question`, best first, exactly as it replied (choose() checks them).

    `model` is a LangChain chat model: ChatGoogleGenerativeAI in the product, FakeChat in the tests.
    """
    # TODO(human): ask `model` for a Picks object and return its picks.
    #   1. Build the messages: a SystemMessage holding PROMPT, then a HumanMessage holding the question and the cards.
    #   2. Wrap the model with with_structured_output(Picks), so it must reply by filling in a Picks.
    #   3. Invoke the wrapped model on the messages and return the result's .picks.

    sys_message = SystemMessage(PROMPT)
    hum_message = HumanMessage(f"{question}\n{cards}")

    structured_model = model.with_structured_output(Picks)

    result = structured_model.invoke([sys_message, hum_message]).picks

    return result
    


def choose(model, question: str, threads: list[Thread]) -> tuple[list[Thread], str]:
    """Up to MAX_PICKS of `threads`, best first, and a note that stays empty unless the grader failed.

    Card numbers outside 1..len(threads), and repeats, are dropped. If the grader call fails for any reason (no key,
    an API error, a reply that doesn't fit Picks), the search's own top MAX_PICKS are used, and the note says so.
    """
    try:
        numbers = grade(model, question, card_text(threads))
    except Exception as e:  # the search's own order is a sound fallback, so a grader failure must not stop the answer
        return threads[:MAX_PICKS], f"The grader failed ({type(e).__name__}: {e}), so these are the search's top {MAX_PICKS}."
    valid = list(dict.fromkeys(n for n in numbers if 1 <= n <= len(threads)))[:MAX_PICKS]
    return [threads[n - 1] for n in valid], ""
