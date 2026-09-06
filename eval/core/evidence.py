"""deterministic gold-evidence retrieval by keyword match"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

CHUNK_COLLECTION = "user_docs"


@dataclass
class Excerpt:
    page: int
    text: str
    # set for file-backed corpora, where a filename locates the excerpt better than a page
    source: str = ""

    def render(self) -> str:
        label = self.source or f"с. {self.page}"
        return f"[{label}]\n{self.text}"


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


def load_corpus(directory: str | Path) -> tuple[str, list[tuple[int, int, int]], dict[int, str]]:
    """build the reference text from files on disk, for systems never indexed here"""
    root = Path(directory)
    files = sorted(p for p in root.glob("*.md") if p.is_file())
    if not files:
        raise RuntimeError(f"no .md files found in corpus directory {root}")

    parts: list[str] = []
    spans: list[tuple[int, int, int]] = []
    labels: dict[int, str] = {}
    offset = 0

    for idx, path in enumerate(files):
        body = path.read_text(encoding="utf-8")
        header = f"\n\n===== {path.name} =====\n\n"
        parts.append(header)
        offset += len(header)
        parts.append(body)
        spans.append((offset, offset + len(body), idx))
        labels[idx] = path.name
        offset += len(body)

    return "".join(parts), spans, labels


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
    labels: dict[int, str] | None = None,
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
        Excerpt(
            page=_page_at(spans, s),
            text=" ".join(text[s:e].split()),
            source=(labels or {}).get(_page_at(spans, s), ""),
        )
        for s, e in merged
    ]
