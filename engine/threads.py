"""An issue's whole thread (opening post and comments), in the two forms the agent's context shows it.

cards() is the short form the grader picks from. format_thread() is the full form the answer model reads, with a label
on the post and on each comment, so that its citations can be checked and turned into links.
Spec: docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md, section "RAG answers (scoped 2026-12-15)".
"""
from dataclasses import dataclass

from engine.errors import error_lines

CAP_CHARS = 12_000      # post and comment text per thread, counted after cutting
POST_CHARS = 3_000      # the opening post, and each comment that isn't the fix
FIX_CHARS = 6_000       # the fix comment: the slice's longest comment is about 100k characters
CARD_FIX_CHARS = 600    # the fix comment on a grader's card


@dataclass(frozen=True)
class Comment:
    comment_id: int
    author: str
    body: str
    is_fix: bool


@dataclass(frozen=True)
class Thread:
    issue_id: int
    repo: str
    number: int
    title: str
    state: str
    author: str | None
    closed_by: str | None
    body: str
    comments: tuple[Comment, ...]

    @property
    def url(self) -> str:
        return f"https://github.com/{self.repo}/issues/{self.number}"

    def comment_url(self, comment_id: int) -> str:
        return f"{self.url}#issuecomment-{comment_id}"


def load_threads(conn, issue_ids: list[int]) -> list[Thread]:
    """The threads of issue_ids, in that order. IDs that aren't in `issues` are skipped."""
    comments: dict[int, list[Comment]] = {}
    for issue_id, *fields in conn.execute(
            "SELECT c.issue_id, c.comment_id, c.author, c.body, f.comment_id IS NOT NULL "
            "FROM issue_comments c LEFT JOIN fix_comments f ON f.comment_id = c.comment_id "
            "WHERE c.issue_id = ANY(%s) ORDER BY c.issue_id, c.created_at, c.comment_id", [issue_ids]):
        comments.setdefault(issue_id, []).append(Comment(*fields))
    issues = {row[0]: row for row in conn.execute(
        "SELECT issue_id, repo, number, title, state, author, closed_by, body FROM issues WHERE issue_id = ANY(%s)",
        [issue_ids])}
    return [Thread(*issues[i], tuple(comments.get(i, ()))) for i in issue_ids if i in issues]


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _safe(text: str) -> str:
    """Strangers wrote the thread text, so it must not open or close a <thread> wrapper of its own."""
    return text.replace("</thread", "‹/thread").replace("<thread", "‹thread")


def cards(threads: list[Thread]) -> str:
    """One short card per thread, numbered from 1: the title, the body's exception line and the fix comment."""
    out = []
    for n, t in enumerate(threads, start=1):
        lines = error_lines(t.body, max_lines=1)
        fix = next((c for c in t.comments if c.is_fix), None)
        out.append("\n".join([
            f"[{n}] {t.repo}#{t.number} ({t.state}) {t.title}",
            f"error: {lines[0] if lines else 'none'}",
            f"fix comment by {fix.author}: {_cut(fix.body, CARD_FIX_CHARS)}" if fix else "fix comment: none"]))
    return _safe("\n\n".join(out))


def format_thread(label: str, thread: Thread) -> tuple[str, dict[str, str]]:
    """The <thread> block the answer model reads, and the URL behind every label in it.

    The post and the fix comment always go in. The other comments follow in order until the next one would take the
    text past CAP_CHARS. What goes in is printed in thread order. Empty comments are left out but keep their numbers.
    """
    t = thread
    numbered = [(i, c) for i, c in enumerate(t.comments, start=1) if c.body.strip()]
    used = min(len(t.body), POST_CHARS) + sum(min(len(c.body), FIX_CHARS) for _, c in numbered if c.is_fix)
    keep = {i for i, c in numbered if c.is_fix}
    for i, c in numbered:
        if i in keep:
            continue
        size = min(len(c.body), POST_CHARS)
        if used + size > CAP_CHARS:
            break
        keep.add(i)
        used += size

    title = _safe(t.title).replace('"', "&quot;")
    lines = [f'<thread id="{label}" repo="{t.repo}" number="{t.number}" state="{t.state}" title="{title}">',
             f"[{label}] opened by {t.author or 'unknown'}: {_safe(_cut(t.body, POST_CHARS))}"]
    links = {label: t.url}
    for i, c in numbered:
        if i in keep:
            who = f"{c.author}, who closed the issue (fix comment)" if c.is_fix else c.author
            lines.append(f"[{label}.c{i}] {who}: {_safe(_cut(c.body, FIX_CHARS if c.is_fix else POST_CHARS))}")
            links[f"{label}.c{i}"] = t.comment_url(c.comment_id)
    if omitted := len(numbered) - len(keep):
        lines.append(f"[… {omitted} comments omitted …]")
    lines.append("</thread>")
    return "\n".join(lines), links
