"""Hybrid search from Python: embed the query, call search_issues (SQL), add the fields people read."""
from dataclasses import dataclass

from pgvector.psycopg import register_vector

from engine.embed import embed_query
from engine.errors import search_text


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
