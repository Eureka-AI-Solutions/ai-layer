"""citation attribution: does a citation resolve to a passage or only a region"""
from __future__ import annotations

import re
from dataclasses import dataclass

# mirrors locatePassage.ts, keep them in sync
_HEAD_TAIL = 120
_MIN_ANCHOR = 24
_VERIFY_PREFIX = 40

_WHITESPACE = re.compile(r"\s+")

# Ranked best to worst.
METHODS = ("offsets", "exact", "fuzzy", "region", "unlocatable")
EXACT_METHODS = ("offsets", "exact")


@dataclass(frozen=True)
class Located:
    start: int
    end: int
    method: str


def _normalize_needle(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip().lower()


def _normalize(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace and lower-case, mapping back to real indices."""
    out: list[str] = []
    index_map: list[int] = []
    prev_space = False
    for i, ch in enumerate(text):
        if ch in " \n\t\r":
            if prev_space:
                continue
            out.append(" ")
            index_map.append(i)
            prev_space = True
        else:
            out.append(ch.lower())
            index_map.append(i)
            prev_space = False
    return "".join(out), index_map


def _offsets_look_right(text: str, start: int, end: int, chunk: str) -> bool:
    """offsets are verified, a re-indexed document would highlight the wrong text"""
    if start < 0 or end <= start or end > len(text):
        return False
    if not chunk:
        return True
    expected = _normalize_needle(chunk)[:_VERIFY_PREFIX]
    if not expected:
        return True
    return _normalize_needle(text[start:end]).startswith(expected)


def locate(text: str, start: int, end: int, chunk: str) -> Located | None:
    """None when nothing can be located."""
    if not text:
        return None

    offsets_usable = start >= 0 and end > start and end <= len(text)

    if _offsets_look_right(text, start, end, chunk):
        return Located(start, end, "offsets")

    def as_region() -> Located | None:
        if not offsets_usable:
            return None
        return Located(start, end, "region")

    needle_source = (chunk or "").strip()
    if not needle_source:
        return as_region()

    exact = text.find(needle_source)
    if exact >= 0:
        return Located(exact, exact + len(needle_source), "exact")

    norm, index_map = _normalize(text)
    needle = _normalize_needle(needle_source)
    if not needle:
        return as_region()

    def to_range(at: int, length: int) -> Located:
        last = min(at + length - 1, len(index_map) - 1)
        return Located(index_map[at], index_map[last] + 1, "fuzzy")

    whole = norm.find(needle)
    if whole >= 0:
        return to_range(whole, len(needle))

    head = needle[:_HEAD_TAIL]
    if len(head) < _MIN_ANCHOR:
        return as_region()
    head_at = norm.find(head)
    if head_at < 0:
        return as_region()

    tail = needle[-_HEAD_TAIL:]
    tail_at = norm.find(tail, head_at) if len(tail) >= _MIN_ANCHOR else -1
    length = (tail_at + len(tail) - head_at) if tail_at >= 0 else len(needle)
    return to_range(head_at, length)


def score_citations(text: str, citations: list[dict]) -> dict:
    """attribution profile for one answer, None when it has no citations"""
    if not citations:
        return {"citations": 0, "methods": {}, "exact_rate": None, "verifiable": None}

    counts = {m: 0 for m in METHODS}
    for c in citations:
        start = c.get("start_char")
        end = c.get("end_char")
        located = locate(
            text,
            -1 if start is None else int(start),
            -1 if end is None else int(end),
            c.get("chunk_content") or "",
        )
        counts[located.method if located else "unlocatable"] += 1

    exact = sum(counts[m] for m in EXACT_METHODS)
    return {
        "citations": len(citations),
        "methods": {k: v for k, v in counts.items() if v},
        "exact_rate": round(exact / len(citations), 3),
        "verifiable": exact > 0,
    }
