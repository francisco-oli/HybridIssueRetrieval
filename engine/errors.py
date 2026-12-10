"""Find the Python exception lines in a pasted error or an issue body."""
import re

# Python twin of the Postgres pattern in scripts/build_eval_set.py: "SomeError: <at least 9 more characters>".
# [^\S\n] is whitespace except newline: a bare \s let each match start re-scan every later blank line (quadratic).
ERROR_LINE = re.compile(r"^[^\S\n]*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception): \S.{8,})$", re.MULTILINE)


def error_lines(text: str, max_lines: int = 3, max_chars: int = 1000) -> list[str]:
    """Distinct exception lines in order of first appearance: the last max_lines, each cut to max_chars."""
    distinct = list(dict.fromkeys(m.group(1).strip() for m in ERROR_LINE.finditer(text)))
    return [line[:max_chars] for line in distinct[-max_lines:]]


# About what bge-small reads whole (512 tokens): its tokenizer gives ~1,950 chars of prose, ~1,860 of traceback.
# shortcut: characters stand in for tokens, so unusually dense text can run slightly past 512; count tokens if that shows up.
FIT_CHARS = 1800


def search_text(text: str) -> str:
    """What a query is searched by: its exception lines if it has any, at any length; else as typed, or its tail.

    Stack frames and prose around the error mislead both searches (the reranker sweep, 2026-12-09), so they are dropped.
    """
    if lines := error_lines(text):
        return "\n".join(lines)
    return text if len(text) <= FIT_CHARS else text[-FIT_CHARS:].strip()
