"""Text -> vectors with BAAI/bge-small-en-v1.5, and the job that embeds issues into pgvector."""
from functools import cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector

from engine.errors import error_lines

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIM = 384
# bge models expect this prefix on search queries (never on the documents being searched).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@cache
def _model() -> TextEmbedding:
    # A fixed cache folder: fastembed's default lives in /tmp, which is wiped on reboot.
    return TextEmbedding(MODEL_NAME, cache_dir=str(Path.home() / ".cache" / "fastembed"))


def issue_text(title: str, body: str) -> str:
    # The model reads only the first 512 tokens, so the body's exception lines go up front, before it cuts off.
    lines = "\n".join(error_lines(body))
    return f"{title}\n\n{lines}\n\n{body}" if lines else f"{title}\n\n{body}"


def embed_passages(texts: list[str]) -> np.ndarray:
    m = np.array(list(_model().embed(texts)), dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def embed_query(text: str) -> np.ndarray:
    return embed_passages([QUERY_PREFIX + text])[0]


def embed_missing(conn, batch_size: int = 64) -> int:
    """Embed every issue that has no vector yet; returns how many were embedded."""
    register_vector(conn)
    rows = conn.execute(
        "SELECT i.issue_id, i.title, i.body FROM issues i "
        "LEFT JOIN issue_embeddings e USING (issue_id) WHERE e.issue_id IS NULL ORDER BY i.issue_id").fetchall()
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        vectors = embed_passages([issue_text(title, body) for _, title, body in batch])
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO issue_embeddings (issue_id, model, embedding) VALUES (%s, %s, %s)",
                            [(issue_id, MODEL_NAME, vec) for (issue_id, _, _), vec in zip(batch, vectors)])
        if not conn.autocommit:
            conn.commit()  # finished batches survive if a later batch fails
    return len(rows)
