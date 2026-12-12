"""A description has no error line to search by: an LLM guesses the exception line it most likely produced."""
import hashlib
import logging

from engine import llm
from engine.errors import error_lines

# Zero-shot on purpose: an example taken from the corpus could leak eval answers.
PROMPT = """\
An engineer describes, in words, a problem they hit with a Python ML library (PyTorch, TensorFlow, pandas, \
NumPy, scikit-learn, Hugging Face, Keras, Jupyter and similar). To search GitHub issues, they need the error itself.

Reply with the one Python exception line their code most likely printed: the last line of the traceback, \
exactly as Python prints it, in the form `ExceptionName: message`. Write the message the library itself \
would print, not a summary of the problem. Reply with that single line and nothing else. \
Even if the description is vague, reply with your best guess."""
PROMPT_ID = hashlib.sha256(PROMPT.encode()).hexdigest()[:8]  # names the eval's guesses file: a new prompt, a new file

saved: dict[str, str | None] = {}  # text -> guess; the eval fills it from its committed file, the CLI leaves it empty
log = logging.getLogger(__name__)


def ask(text: str) -> str | None:
    """The LLM's guess for `text`: the last exception line of its reply, or None. API errors propagate."""
    reply = llm.complete(PROMPT, text).replace("`", "")  # models like to wrap code in backticks
    lines = error_lines(reply, max_lines=1)
    return lines[0] if lines else None


def guess(text: str) -> str | None:
    """The saved guess if there is one, else ask(). Any failure (no key, network, API error) is None: search falls back."""
    if text in saved:
        return saved[text]
    try:
        return ask(text)
    except Exception as e:  # the fallback is the search as typed, so no LLM failure may stop a search
        log.warning("rewrite skipped (%s): searching the text as typed", e)
        return None
