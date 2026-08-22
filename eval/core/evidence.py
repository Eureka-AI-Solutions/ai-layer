"""deterministic gold-evidence retrieval by keyword match"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

CHUNK_COLLECTION = "user_docs"


@dataclass
class Excerpt:
    page: int
    text: str

    def render(self) -> str:
        return f"[с. {self.page}]\n{self.text}"


async def load_document(client: AsyncQdrantClient, doc_name: str) -> tuple[str, list[tuple[int, int, int]]]:
    """returns (text, spans), spans are (start, end, page)"""
    chunks: list[tuple[int, int, int, str]] = []
    offset = None
    while True:
        points, offset = await client.scroll(
            collection_name=CHUNK_COLLECTION,
            scroll_filter=Filter(must=[FieldCondition(key="name", match=MatchValue(value=doc_name))]),
            limit=1000,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            payload = p.payload or {}
            raw = payload.get("_node_content")
            if not isinstance(raw, str):
                continue
            node = json.loads(raw)
            meta = node.get("metadata") or {}
            start = meta.get("start_char", node.get("start_char_idx"))
            end = meta.get("end_char", node.get("end_char_idx"))
            text = node.get("text", "")
            if start is None:
                continue
            chunks.append((int(start), int(end or start + len(text)), int(meta.get("page") or 0), text))
        if offset is None:
            break

    if not chunks:
        raise RuntimeError(f"no indexed chunks found for document {doc_name!r}")

    chunks.sort()
    size = max(end for _, end, _, _ in chunks)
    buf = [" "] * size
    for start, _end, _page, text in chunks:
        for i, ch in enumerate(text):
            if start + i < size:
                buf[start + i] = ch

    spans = [(s, e, pg) for s, e, pg, _ in chunks]
    return "".join(buf), spans


def _page_at(spans: list[tuple[int, int, int]], pos: int) -> int:
    for start, end, page in spans:
        if start <= pos < end:
            return page
    return 0


def gather(
    text: str,
    spans: list[tuple[int, int, int]],
    terms: list[str],
    window: int = 700,
    per_term: int = 3,
) -> list[Excerpt]:
    """Excerpts around each term's occurrences, de-overlapped and page-labelled."""
    ranges: list[tuple[int, int]] = []
    for term in terms:
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        for i, m in enumerate(pattern.finditer(text)):
            if i >= per_term:
                break
            ranges.append((max(0, m.start() - window // 2), min(len(text), m.end() + window // 2)))

    if not ranges:
        return []

    ranges.sort()
    merged: list[list[int]] = [list(ranges[0])]
    for start, end in ranges[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return [
        Excerpt(page=_page_at(spans, s), text=" ".join(text[s:e].split()))
        for s, e in merged
    ]
