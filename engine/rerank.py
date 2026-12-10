"""Re-sort candidate passages for a query with the cross-encoder Xenova/ms-marco-MiniLM-L-6-v2."""
from functools import cache
from pathlib import Path

from fastembed.rerank.cross_encoder import TextCrossEncoder

MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"


@cache
def _model() -> TextCrossEncoder:
    # A fixed cache folder: fastembed's default lives in /tmp, which is wiped on reboot.
    return TextCrossEncoder(MODEL_NAME, cache_dir=str(Path.home() / ".cache" / "fastembed"))


def rerank(query: str, passages: list[str]) -> list[tuple[int, float]]:
    """Indices of `passages`, best first, each with its score; ties keep the given order.

    The model reads query and passage together in 512 tokens and cuts what doesn't fit. Callers pass only the
    exception lines as the query: stack frames pull it toward issues with the same frames (the 2026-12-09 sweep).
    """
    if not passages:
        return []
    scores = [float(s) for s in _model().rerank(query, passages)]
    return sorted(enumerate(scores), key=lambda p: -p[1])  # sorted is stable: ties keep the given order
