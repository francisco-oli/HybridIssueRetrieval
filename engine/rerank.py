"""Re-sort candidate passages for a query with the cross-encoder Xenova/ms-marco-MiniLM-L-6-v2."""
from functools import cache
from pathlib import Path

from fastembed.rerank.cross_encoder import TextCrossEncoder

MODEL_NAME = "Xenova/ms-marco-MiniLM-L-6-v2"

# (query, passages) -> result. None, the product's setting, saves nothing; an eval run sets it to {}, because its
# styles often search by the same text. `reused` counts the calls answered from it.
saved: dict[tuple[str, tuple[str, ...]], list[tuple[int, float]]] | None = None
reused = 0


@cache
def _model() -> TextCrossEncoder:
    # A fixed cache folder: fastembed's default lives in /tmp, which is wiped on reboot.
    return TextCrossEncoder(MODEL_NAME, cache_dir=str(Path.home() / ".cache" / "fastembed"))


def rerank(query: str, passages: list[str]) -> list[tuple[int, float]]:
    """Indices of `passages`, best first, each with its score; ties keep the given order.

    The model reads query and passage together in 512 tokens and cuts what doesn't fit. Callers pass only the
    exception lines as the query: stack frames pull it toward issues with the same frames (the 2026-12-09 sweep).
    """
    global reused
    if not passages:
        return []
    key = (query, tuple(passages))
    if saved is not None and key in saved:
        reused += 1
        return saved[key]
    scores = [float(s) for s in _model().rerank(query, passages)]
    order = sorted(enumerate(scores), key=lambda p: -p[1])  # sorted is stable: ties keep the given order
    if saved is not None:
        saved[key] = order
    return order
