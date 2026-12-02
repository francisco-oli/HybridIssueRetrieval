"""Find the Python exception lines in a pasted error or an issue body."""
import re

# Python twin of the Postgres pattern in scripts/build_eval_set.py: "SomeError: <at least 9 more characters>".
ERROR_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception): \S.{8,})$", re.MULTILINE)


def error_lines(text: str, max_lines: int = 3, max_chars: int = 1000) -> list[str]:
    """Distinct exception lines in order of first appearance: the last max_lines, each cut to max_chars."""
    distinct = list(dict.fromkeys(m.group(1).strip() for m in ERROR_LINE.finditer(text)))
    return [line[:max_chars] for line in distinct[-max_lines:]]


def search_text(text: str) -> str:
    """What a paste is searched by: its exception lines, or else its tail, where errors usually are."""
    return "\n".join(error_lines(text)) or text[-2000:].strip()
