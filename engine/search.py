"""Hybrid search from Python: embed the query, call search_issues (SQL), add the fields people read."""
from dataclasses import dataclass

from pgvector.psycopg import register_vector

from engine.embed import embed_query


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


def search(conn, query: str, k: int = 10, mode: str = "hybrid") -> list[Hit]:
    register_vector(conn)
    rows = conn.execute(
        "SELECT s.issue_id, i.repo, i.number, i.title, i.state, s.score, s.kw_rank, s.vec_rank "
        "FROM search_issues(%s, %s, %s, %s) s JOIN issues i USING (issue_id) "
        "ORDER BY s.score DESC, s.issue_id",  # a JOIN may reorder rows, so sort again
        (query, embed_query(query), k, mode)).fetchall()
    return [Hit(*row) for row in rows]
