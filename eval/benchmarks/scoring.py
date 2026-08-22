"""Answer-level scoring."""
from __future__ import annotations

import re
import string
from typing import Sequence


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: Sequence[str]) -> float:
    p = normalize(pred)
    return float(any(p == normalize(g) for g in golds if g))


def token_f1(pred: str, golds: Sequence[str]) -> float:
    best = 0.0
    pt = normalize(pred).split()
    for g in golds:
        gt = normalize(g).split()
        if not pt or not gt:
            best = max(best, float(pt == gt))
            continue
        num_same = 0
        gt_counts = {}
        for t in gt:
            gt_counts[t] = gt_counts.get(t, 0) + 1
        for t in pt:
            if gt_counts.get(t, 0) > 0:
                num_same += 1
                gt_counts[t] -= 1
        if num_same == 0:
            continue
        precision = num_same / len(pt)
        recall = num_same / len(gt)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


_ABSTAIN_MARKERS = [
    "not in the", "not contain", "no answer", "cannot find", "can't find",
    "not provided", "not mentioned", "not stated", "not specified", "not available",
    "unanswerable", "no information", "does not contain", "doesn't contain",
    "unable to answer", "insufficient", "not enough information", "i don't know",
    "not present", "cannot be determined", "not found in", "no relevant",
    "isn't in the", "is not in the",
]


def is_abstention(pred: str) -> bool:
    p = pred.lower()
    return any(m in p for m in _ABSTAIN_MARKERS)


def verdict(answerable: bool, f1: float, abstained: bool) -> str:
    """CRAG-style verdict grounded in the real correctness signal."""
    if not answerable:
        return "correct" if abstained else "incorrect"
    if abstained:
        return "incorrect"       # answerable but the model refused -> miss
    if f1 >= 0.6:
        return "correct"
    if f1 >= 0.3:
        return "ambiguous"
    return "incorrect"
