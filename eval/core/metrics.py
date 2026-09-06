"""Metric definitions: pure functions, no LLM, no I/O, named after the RAGAS conventions."""
from __future__ import annotations

from statistics import mean
from typing import Sequence

# Published RAGAS guidance; a suite failing these is flagged in the report.
THRESHOLDS = {
    "faithfulness": 0.75,
    "answer_relevancy": 0.80,
    "context_precision": 0.70,
    # share of must_include facts the answer conveys, not ragas context_recall
    "key_fact_recall": 0.80,
    "answer_correctness": 0.70,
}


def claim_ratio(verdicts: Sequence[str], target: str = "supported") -> float:
    """Share of claims with the given verdict. 0.0 for an empty answer."""
    if not verdicts:
        return 0.0
    return sum(1 for v in verdicts if v == target) / len(verdicts)


def contradiction_rate(verdicts: Sequence[str]) -> float:
    """Share of claims the evidence actively refutes; kept apart from `unsupported`, which may just be missing evidence."""
    return claim_ratio(verdicts, "contradicted")


def context_precision(useful_flags: Sequence[bool]) -> float:
    """Share of retrieved chunks that were useful for the question."""
    if not useful_flags:
        return 0.0
    return sum(1 for f in useful_flags if f) / len(useful_flags)


def context_recall(covered: int, total: int) -> float:
    """Share of the facts needed to answer that appear in the retrieved context."""
    if total <= 0:
        return 1.0
    return covered / total


def key_fact_recall(covered_indices: Sequence[int], required: Sequence[str]) -> float:
    if not required:
        return 1.0
    return len({i for i in covered_indices if 0 <= i < len(required)}) / len(required)


def ordering_score(presented: Sequence[int]) -> float:
    """fraction of event pairs in the right order, 1.0 with fewer than two events"""
    pairs = correct = 0
    for i in range(len(presented)):
        for j in range(i + 1, len(presented)):
            pairs += 1
            if presented[i] < presented[j]:
                correct += 1
    return correct / pairs if pairs else 1.0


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


def aggregate(values: Sequence[float]) -> float:
    return round(mean(values), 3) if values else 0.0


def failing(scores: dict[str, float | None]) -> list[str]:
    """Metric names below their published threshold; a None metric was not applicable and is skipped."""
    return [
        name for name, threshold in THRESHOLDS.items()
        if scores.get(name) is not None and scores[name] < threshold
    ]
