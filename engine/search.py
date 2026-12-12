"""Hybrid search from Python: embed the query, call search_issues (SQL), add the fields people read; rerank on top.

The rewrite mode is rerank for a description searched by the error line an LLM guesses for it.
"""
from dataclasses import dataclass, replace

from pgvector.psycopg import register_vector

from engine.embed import embed_query, issue_text
from engine.errors import error_lines, search_text
from engine.rerank import rerank
from engine.rewrite import guess

RERANK_DEPTH = 100  # the whole hybrid list: search_issues' keyword top 50 plus its vector top 50


@dataclass(frozen=True)
class Hit:
    issue_id: int
    repo: str
    number: int
    title: str
    state: str
    score: float
    kw_rank: int | None
    vec_rank: int | None

    @property
    def url(self) -> str:
        return f"https://github.com/{self.repo}/issues/{self.number}"


def search(conn, query: str, k: int = 10, mode: str = "hybrid", kw_norm: int | None = None) -> list[Hit]:
    if mode == "rewrite":
        # Input with an exception line never reaches the LLM. Without a guess, it's rerank's path: searched as typed.
        if not error_lines(query) and (line := guess(query)):
            print(f"\nLLMs guess: {line}\n")
            query = line
        mode = "rerank"
    if mode == "rerank":
        return _rerank(conn, query, k, kw_norm)
    register_vector(conn)
    # A pasted trace is searched by its exception lines: the embedding keeps them, and a 10k-char paste stays fast.
    text = search_text(query)
    args, norm = [text, embed_query(text), k, mode], ""
    if kw_norm is not None:  # None leaves it out, so the SQL default applies
        args, norm = args + [kw_norm], ", kw_norm => %s"
    rows = conn.execute(
        "SELECT s.issue_id, i.repo, i.number, i.title, i.state, s.score, s.kw_rank, s.vec_rank "
        f"FROM search_issues(%s, %s, %s, %s{norm}) s JOIN issues i USING (issue_id) "
        "ORDER BY s.score DESC, s.issue_id",  # a JOIN may reorder rows, so sort again
        args).fetchall()
    return [Hit(*row) for row in rows]


def _rerank(conn, query: str, k: int, kw_norm: int | None) -> list[Hit]:
    """The hybrid list re-sorted by the cross-encoder, which reads the input's exception lines and each issue's passage.

    The reranker's query comes from error_lines, not search_text, so it doesn't depend on how the search text is chosen.
    Input without exception lines (a description) keeps the hybrid order: reranking it made it worse in the sweep.
    """
    lines = error_lines(query)
    hits = search(conn, query, RERANK_DEPTH if lines else k, "hybrid", kw_norm)
    if not lines or not hits:
        return hits
    passages = {i: issue_text(title, body) for i, title, body in conn.execute(
        "SELECT issue_id, title, body FROM issues WHERE issue_id = ANY(%s)", [[h.issue_id for h in hits]])}
    order = rerank("\n".join(lines), [passages[h.issue_id] for h in hits])
    return [replace(hits[i], score=score) for i, score in order][:k]
