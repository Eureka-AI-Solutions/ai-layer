"""Quantitative retrieval / answer metrics."""
from __future__ import annotations

from statistics import mean
from typing import Sequence


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Fraction of the top-k retrieved chunks that are actually relevant."""
    if k <= 0:
        return 0.0
    top = list(retrieved_ids)[:k]
    if not top:
        return 0.0
    relevant = set(relevant_ids)
    hits = sum(1 for d in top if d in relevant)
    return hits / len(top)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Fraction of all relevant chunks that appear in the top-k retrieved."""
    relevant = set(relevant_ids)
    if not relevant:
        return 1.0  # nothing to find -> trivially satisfied
    top = set(list(retrieved_ids)[:k])
    return len(top & relevant) / len(relevant)


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolation percentile (p in [0, 100])."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    rank = (p / 100) * (len(xs) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(xs) - 1)
    frac = rank - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def latency_score(p95_ms: float, good_ms: float = 3000, bad_ms: float = 25000) -> float:
    """Maps p95 latency onto [0,1]: 1.0 at/under `good_ms`, 0.0 at/over `bad_ms`."""
    if p95_ms <= good_ms:
        return 1.0
    if p95_ms >= bad_ms:
        return 0.0
    return 1.0 - (p95_ms - good_ms) / (bad_ms - good_ms)


def verdict_from_scores(faithfulness: float, relevance: float) -> str:
    """Collapses faithfulness + relevance into the CRAG-style verdict the UI shows."""
    combined = 0.6 * faithfulness + 0.4 * relevance
    if combined >= 0.8:
        return "correct"
    if combined >= 0.5:
        return "ambiguous"
    return "incorrect"


def composite_quality(
    precision: float,
    recall: float,
    faithfulness: float,
    relevance: float,
    p95_ms: float,
) -> float:
    """Overall Quality Score - a single number for the gauge."""
    return round(
        0.35 * relevance
        + 0.30 * faithfulness
        + 0.20 * recall
        + 0.15 * latency_score(p95_ms),
        4,
    )
