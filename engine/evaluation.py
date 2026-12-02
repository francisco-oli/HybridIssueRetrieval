"""Frozen retrieval eval: error lines from closed issues become queries; issues sharing a line are its answers."""
import random
import re
from collections import defaultdict
from statistics import mean

from engine.search import search

MIN_LEN = 25    # shorter masked lines ("KeyError: ''") say too little to search with
MAX_GROUP = 20  # lines shared by more issues are too generic to have a "right" answer

_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_HAS_SLASH = re.compile(r"\S*[/\\]\S*")
_HEX = re.compile(r"0x[0-9a-fA-F]+")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")


def mask_error_line(line: str) -> str:
    """Remove what is specific to one user's run (names, paths, addresses, numbers), keep the error's wording."""
    line = _QUOTED.sub(lambda m: m.group()[0] * 2, line)  # 'foo' -> '', "foo" -> ""
    line = _HAS_SLASH.sub("", line)
    line = _HEX.sub("", line)
    line = _NUMBER.sub("", line)
    return " ".join(line.split())


def _eligible_groups(rows: list[tuple[int, str]]) -> list[tuple[str, list[int]]]:
    groups = defaultdict(list)
    for issue_id, line in rows:
        groups[mask_error_line(line)].append(issue_id)
    return sorted((masked, ids) for masked, ids in groups.items()
                  if len(masked) >= MIN_LEN and len(ids) <= MAX_GROUP)


def build_queries(rows: list[tuple[int, str]], n: int = 200, seed: int = 42) -> list[dict]:
    kept = _eligible_groups(rows)
    sample = random.Random(seed).sample(kept, min(n, len(kept)))
    return [{"qid": i, "query": masked, "relevant": sorted(ids)} for i, (masked, ids) in enumerate(sample, start=1)]


def dev_queries(rows: list[tuple[int, str]], frozen: list[dict]) -> list[dict]:
    """The eligible groups the frozen (test) set did not sample: tuning data the reported numbers never see."""
    groups = {masked: sorted(ids) for masked, ids in _eligible_groups(rows)}
    for q in frozen:
        if groups.get(q["query"]) != q["relevant"]:  # the corpus changed, so the frozen set no longer means what it did
            raise ValueError(f"frozen query {q['qid']} no longer matches its group: {q['query']!r}")
    taken = {q["query"] for q in frozen}
    rest = [(masked, ids) for masked, ids in groups.items() if masked not in taken]
    return [{"qid": i, "query": masked, "relevant": ids} for i, (masked, ids) in enumerate(rest, start=1)]


def recall_at_k(ranked: list[int], relevant: list[int], k: int = 10) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr_at_k(ranked: list[int], relevant: list[int], k: int = 10) -> float:
    relevant = set(relevant)
    return next((1 / rank for rank, doc in enumerate(ranked[:k], start=1) if doc in relevant), 0.0)


def evaluate(conn, queries: list[dict], mode: str, k: int = 10) -> dict:
    """Run every query through search() and average recall@k and mrr@k."""
    ranked = [[hit.issue_id for hit in search(conn, q["query"], k, mode)] for q in queries]
    return {f"recall@{k}": mean(recall_at_k(r, q["relevant"], k) for r, q in zip(ranked, queries)),
            f"mrr@{k}": mean(mrr_at_k(r, q["relevant"], k) for r, q in zip(ranked, queries)),
            "n": len(queries)}
