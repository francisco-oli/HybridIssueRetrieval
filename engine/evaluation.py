"""Frozen retrieval eval: error lines from closed issues become queries; issues sharing a line are its answers."""
import random
import re
import time
from collections import defaultdict
from statistics import mean

import numpy as np

from engine.errors import ERROR_LINE
from engine.search import search

MIN_LEN = 25    # shorter masked lines ("KeyError: ''") say too little to search with
MAX_GROUP = 20  # lines shared by more issues are too generic to have a "right" answer
MIN_DESCRIPTION = 200  # shorter prose ("It crashes:") says too little to search with

_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_HAS_SLASH = re.compile(r"\S*[/\\]\S*")
_HEX = re.compile(r"0x[0-9a-fA-F]+")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
_HEADER = re.compile(r"Traceback \(most recent call last\):?")  # IPython and Colab print it without the colon
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)  # an unclosed fence runs to the end of the body


def _tracebacks(body: str):
    """(start, end) of each traceback: from its header's line through the exception line that closes it.

    end is None when the paste stops first. An exception line that opens a nested traceback (TensorFlow's
    "ImportError: Traceback (most recent call last):") doesn't close it. Not one DOTALL regex: ERROR_LINE's
    .{8,} would then run across lines.
    """
    pos = 0
    while header := _HEADER.search(body, pos):
        m = ERROR_LINE.search(body, header.end())
        while m and _HEADER.search(m.group()):
            m = ERROR_LINE.search(body, m.end())
        yield body.rfind("\n", 0, header.start()) + 1, m.end() if m else None
        if not m:
            return
        pos = m.end()


def traceback_query(body: str, group: str) -> str | None:
    """A's traceback as pasted: the first one holding an exception line that masks to A's group (a chain link)."""
    for start, end in _tracebacks(body):
        if end and any(mask_error_line(m.group(1)) == group for m in ERROR_LINE.finditer(body, start, end)):
            return body[start:end].strip()
    return None


def description_query(body: str) -> str | None:
    """A's prose: the body without code fences, tracebacks and exception lines; None if too little is left."""
    text = _FENCE.sub("\n", body)
    for start, end in reversed(list(_tracebacks(text))):  # back to front, so earlier offsets stay valid
        text = text[:start] + "\n" + text[end or len(text):]
    text = " ".join(ERROR_LINE.sub("", text).split())
    return text if len(text) >= MIN_DESCRIPTION else None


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


STYLES = ("line", "traceback", "description")


def style_queries(rows: list[tuple[int, str, str, str]], dev: list[dict],
                  test: list[dict]) -> tuple[list[dict], list[dict]]:
    """Each issue A in a dev/test group, searched as a line, a traceback and a description; answers: the group minus A."""
    members = defaultdict(list)
    for issue_id, state, body, line in sorted(rows):
        members[mask_error_line(line)].append((issue_id, state, body, line))
    out = []
    for entries in (dev, test):
        queries = []
        for entry in sorted(entries, key=lambda e: e["query"]):
            group = members.get(entry["query"], [])
            if sorted(i for i, state, _, _ in group if state == "closed") != entry["relevant"]:
                raise ValueError(f"query {entry['qid']} no longer matches its group: {entry['query']!r}")
            for issue_id, _, body, line in group:
                relevant = [r for r in entry["relevant"] if r != issue_id]
                if not relevant:  # A was the group's only closed issue: nothing else can answer it
                    continue
                texts = {"line": line.strip(), "traceback": traceback_query(body, entry["query"]),
                         "description": description_query(body)}
                queries += [{"group": entry["query"], "style": s, "source": issue_id, "query": texts[s],
                             "relevant": relevant} for s in STYLES if texts[s]]
        out.append([{"qid": i, **q} for i, q in enumerate(queries, start=1)])
    return out[0], out[1]


def recall_at_k(ranked: list[int], relevant: list[int], k: int = 10) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr_at_k(ranked: list[int], relevant: list[int], k: int = 10) -> float:
    relevant = set(relevant)
    return next((1 / rank for rank, doc in enumerate(ranked[:k], start=1) if doc in relevant), 0.0)


def bootstrap_ci(values: list[float], n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean: resample the queries, see how much the mean moves."""
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def paired_delta(base: list[dict], new: list[dict], metric: str) -> tuple[float, tuple[float, float]]:
    """Mean per-query change of `metric` between two runs on the same queries, with its bootstrap interval."""
    before = {q["qid"]: q[metric] for q in base}
    after = {q["qid"]: q[metric] for q in new}
    if before.keys() != after.keys():
        raise ValueError("the two runs cover different queries; compare runs on the same eval set")
    diffs = [after[qid] - before[qid] for qid in sorted(before)]
    return mean(diffs), bootstrap_ci(diffs)


def evaluate(conn, queries: list[dict], mode: str, k: int = 10, kw_norm: int | None = None) -> dict:
    """Run every query through search(): mean recall@k and mrr@k with bootstrap intervals, latency, per-query scores."""
    per_query, seconds = [], []
    for q in queries:
        start = time.perf_counter()
        source = q.get("source")  # the issue the query text came from: it would always find itself
        hits = search(conn, q["query"], k + (source is not None), mode, kw_norm)
        ranked = [hit.issue_id for hit in hits if hit.issue_id != source][:k]
        seconds.append(time.perf_counter() - start)
        per_query.append({"qid": q["qid"], "recall": recall_at_k(ranked, q["relevant"], k),
                          "rr": mrr_at_k(ranked, q["relevant"], k)})
    recalls, rrs = [p["recall"] for p in per_query], [p["rr"] for p in per_query]
    p50, p95 = np.percentile(np.array(seconds) * 1000, [50, 95])
    return {f"recall@{k}": mean(recalls), f"recall@{k}_ci": list(bootstrap_ci(recalls)),
            f"mrr@{k}": mean(rrs), f"mrr@{k}_ci": list(bootstrap_ci(rrs)),
            "n": len(queries), "latency_ms": {"p50": float(p50), "p95": float(p95)}, "per_query": per_query}


def group_scores(per_query: list[dict], queries: list[dict], metric: str,
                 against: list[dict] | None = None) -> list[float]:
    """One value per error group, in group order: the mean of `metric` over its queries (minus `against`'s, per source).

    Queries from one group share their answers and rise and fall together, so error bars resample groups, not queries.
    """
    meta = {q["qid"]: q for q in queries}
    line = {meta[p["qid"]]["source"]: p[metric] for p in against or []}
    groups = defaultdict(list)
    for p in per_query:
        q = meta[p["qid"]]
        groups[q["group"]].append(p[metric] - line[q["source"]] if against is not None else p[metric])
    return [mean(values) for _, values in sorted(groups.items())]


def _mean_ci(values: list[float]) -> tuple[float, list[float]]:
    return mean(values), list(bootstrap_ci(values))


def style_delta(new: list[dict], base: list[dict], queries: list[dict]) -> dict:
    """Change of recall and rr from `base` to `new` on one style's queries: per query, averaged per group, CIs over groups.

    Within one style each source issue has exactly one query, so pairing by source (group_scores) pairs by query.
    """
    if {p["qid"] for p in new} != {p["qid"] for p in base}:
        raise ValueError("the two runs cover different queries; compare runs on the same eval set")
    return {m: list(_mean_ci(group_scores(new, queries, m, against=base))) for m in ("recall", "rr")}


def evaluate_styles(conn, queries: list[dict], k: int = 10, kw_norm: int | None = None,
                    modes: tuple[str, ...] = ("keyword", "vector", "hybrid")) -> dict:
    """evaluate() for each style and mode, plus error bars over groups and each style's paired difference from `line`."""
    results = {}
    for style in [s for s in STYLES if any(q["style"] == s for q in queries)]:
        results[style] = {}
        for mode in modes:
            r = evaluate(conn, [q for q in queries if q["style"] == style], mode, k, kw_norm)
            (r_mean, r_ci), (m_mean, m_ci) = (_mean_ci(group_scores(r["per_query"], queries, m)) for m in ("recall", "rr"))
            r["groups"] = {"n": len({q["group"] for q in queries if q["style"] == style}),
                           f"recall@{k}": r_mean, f"recall@{k}_ci": r_ci, f"mrr@{k}": m_mean, f"mrr@{k}_ci": m_ci}
            if style != "line":  # every source issue has a line query, so each style pairs with it per source
                line = results["line"][mode]["per_query"]
                r["vs_line"] = {m: list(_mean_ci(group_scores(r["per_query"], queries, m, against=line)))
                                for m in ("recall", "rr")}
            results[style][mode] = r
    return results
