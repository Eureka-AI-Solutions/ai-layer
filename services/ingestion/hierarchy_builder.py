"""two-level hierarchy: one summary per section and one overview per document"""

import asyncio
import uuid
from collections import defaultdict

from langsmith import traceable
from llama_index.embeddings.openai import OpenAIEmbedding
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct

from services.agent.prompts import (
    SECTION_SUMMARY_PROMPT,
    CLASSIFY_DOC_TYPE_PROMPT,
    DOCUMENT_OVERVIEW_NARRATIVE_PROMPT,
    DOCUMENT_OVERVIEW_INFORMATIONAL_PROMPT,
)
from services.llm_provider import get_llm
import config
from services.ratelimit import estimate_tokens, ingest_budget
from services.utils import retry_async, strip_think_tag

DOC_HIERARCHY_COLLECTION = "doc_hierarchy"

# Sections whose total content is below this threshold are likely mis-classified
_MIN_SECTION_CHARS = 150
_CONCURRENCY = 4

# split big sections into windows so a whole novel isn't one summary
_MAX_SECTION_CHUNKS = 50

# Source characters per section summary; windows are sized to this so every part is read.
_MAX_SECTION_CHARS = 24_000


def _clean_summary(summary: str) -> str:
    """a usable summary, or empty when the model output is degenerate"""
    text = (summary or "").strip()
    if not text:
        return ""

    words = text.split()
    if len(words) >= 20:
        # A summary where one token is most of the output is a degenerate loop.
        most_common = max(set(words), key=words.count)
        if words.count(most_common) / len(words) > 0.3:
            return ""

    return text


class HierarchyBuilder:
    def __init__(self, qdrant_client: AsyncQdrantClient, embed_model: OpenAIEmbedding):
        self.qdrant = qdrant_client
        self.embed_model = embed_model
        self.fast_llm = get_llm("ingest")
        self.reasoning_llm = get_llm("reasoning")

    @traceable(name="build_hierarchy", run_type="chain")
    async def build(
        self,
        doc_id: str,
        doc_name: str,
        nodes: list,
    ) -> dict:
        await self.delete_document(doc_id)

        # Group chunks by section_path
        by_section: dict[str, list] = defaultdict(list)
        for node in nodes:
            path = node.metadata.get("section_path", "")
            by_section[path].append(node)

        windows: list[tuple[str, list]] = []
        for path, section_nodes in by_section.items():
            windows.extend(self._split_oversized_section(path, section_nodes, doc_name))

        # Level 1: section summaries
        semaphore = asyncio.Semaphore(config.LLM_INGEST_CONCURRENCY)

        async def one(sub_path: str, sub_nodes: list):
            content = "\n\n".join(n.text for n in sub_nodes)
            if len(content.strip()) < _MIN_SECTION_CHARS:
                return None
            title = sub_path.split(" > ")[-1] if sub_path else doc_name
            async with semaphore:
                raw = await retry_async(
                    lambda: self._summarize_section(title, content), f"HierarchyBuilder section {sub_path!r}"
                )
            summary = _clean_summary(raw or "")
            if not summary:
                print(f"[HierarchyBuilder] Empty summary for {sub_path!r}, skipping section")
                return None
            chunk_ids = [n.node_id for n in sub_nodes]
            pages = [n.metadata.get("page") for n in sub_nodes if n.metadata.get("page")]
            starts = [n.metadata.get("start_char") for n in sub_nodes if n.metadata.get("start_char") is not None]
            ends = [n.metadata.get("end_char") for n in sub_nodes if n.metadata.get("end_char") is not None]
            return (
                sub_path, summary, chunk_ids,
                min(pages) if pages else 0, max(pages) if pages else 0,
                min(starts) if starts else -1, max(ends) if ends else -1,
            )

        results = await asyncio.gather(*(one(p, n) for p, n in windows))
        section_summaries: list[tuple[str, str, list[str], int, int, int, int]] = [r for r in results if r]
        failed = len(windows) - len(section_summaries)
        if not section_summaries:
            raise RuntimeError(f"no section summaries could be built for {doc_name} ({len(windows)} windows)")

        # Classify document type
        doc_type = await retry_async(
            lambda: self._classify_doc_type(section_summaries), "HierarchyBuilder classification"
        ) or "informational"
        print(f"[HierarchyBuilder] Classified '{doc_name}' as: {doc_type}")

        # Level 2: document overview
        combined = "\n\n".join(
            f"[{path or 'Document'}]\n{summary}"
            for path, summary, *_ in section_summaries
        )
        doc_overview = await retry_async(
            lambda: self._summarize_document(doc_name, combined, doc_type), "HierarchyBuilder overview"
        ) or ""

        # Embed and upsert
        points: list[PointStruct] = []

        for path, summary, chunk_ids, page_start, page_end, start_char, end_char in section_summaries:
            try:
                embedding = await self.embed_model.aget_text_embedding(summary)
            except Exception as e:
                # One unembeddable summary must cost one section, not the run.
                print(f"[HierarchyBuilder] Could not embed section {path!r}: {e}")
                continue
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload={
                    "type": "section",
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "section_path": path,
                    "title": path.split(" > ")[-1] if path else doc_name,
                    "summary": summary,
                    "child_chunk_ids": chunk_ids,
                    "page_start": page_start,
                    "page_end": page_end,
                    "start_char": start_char,
                    "end_char": end_char,
                },
            ))

        doc_embedding = None
        if doc_overview:
            try:
                doc_embedding = await self.embed_model.aget_text_embedding(doc_overview)
            except Exception as e:
                print(f"[HierarchyBuilder] Could not embed the overview: {e}")
        all_chunk_ids = [n.node_id for n in nodes]
        all_pages = [n.metadata.get("page") for n in nodes if n.metadata.get("page")]
        all_ends = [n.metadata.get("end_char") for n in nodes if n.metadata.get("end_char") is not None]
        if doc_embedding is not None:
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=doc_embedding,
                payload={
                    "type": "document",
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "doc_type": doc_type,
                    "section_path": "",
                    "title": doc_name,
                    "summary": doc_overview,
                    "child_chunk_ids": all_chunk_ids,
                    "page_start": min(all_pages) if all_pages else 0,
                    "page_end": max(all_pages) if all_pages else 0,
                    "start_char": 0,
                    "end_char": max(all_ends) if all_ends else -1,
                },
            ))

        if points:
            await self.qdrant.upsert(collection_name=DOC_HIERARCHY_COLLECTION, points=points)
        stats = {
            "sections": len(section_summaries), "failed_sections": failed,
            "overview": doc_embedding is not None, "points": len(points),
        }
        print(f"[HierarchyBuilder] {doc_name}: {stats}")
        return stats

    async def delete_document(self, doc_id: str) -> None:
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        await self.qdrant.delete(
            collection_name=DOC_HIERARCHY_COLLECTION,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )

    @staticmethod
    def _split_oversized_section(
        path: str,
        section_nodes: list,
        doc_name: str,
    ) -> list[tuple[str, list]]:
        """Split an oversized section into character-sized windows (page ranges fail on page-less text)."""
        if len(section_nodes) <= _MAX_SECTION_CHUNKS:
            total = sum(len(n.text) for n in section_nodes)
            if total <= _MAX_SECTION_CHARS:
                return [(path, section_nodes)]

        # Keep document order: prefer recorded offsets, fall back to page.
        ordered = sorted(
            section_nodes,
            key=lambda n: (
                n.metadata.get("start_char")
                if n.metadata.get("start_char") is not None
                else n.metadata.get("page", 0)
            ),
        )

        windows: list[tuple[str, list]] = []
        current: list = []
        current_chars = 0

        def flush():
            if not current:
                return
            pages = [n.metadata.get("page") for n in current if n.metadata.get("page")]
            label = path or doc_name
            if pages and min(pages) != max(pages):
                suffix = f"Pages {min(pages)}-{max(pages)}"
            elif pages:
                suffix = f"Page {pages[0]}"
            else:
                suffix = f"Part {len(windows) + 1}"
            windows.append((f"{label} > {suffix}", list(current)))

        for node in ordered:
            size = len(node.text)
            if current and (
                current_chars + size > _MAX_SECTION_CHARS
                or len(current) >= _MAX_SECTION_CHUNKS
            ):
                flush()
                current, current_chars = [], 0
            current.append(node)
            current_chars += size
        flush()

        print(f"[HierarchyBuilder] Split oversized section ({len(section_nodes)} chunks, "
              f"{sum(len(n.text) for n in section_nodes):,} chars) into {len(windows)} windows")
        return windows

    @traceable(name="summarize_section", run_type="llm")
    async def _summarize_section(self, title: str, content: str) -> str:
        # Trim to ~4000 words to stay within context
        words = content.split()
        if len(words) > 4000:
            content = " ".join(words[:4000]) + "..."
        prompt = SECTION_SUMMARY_PROMPT.format(section_title=title, content=content)
        await ingest_budget.acquire(estimate_tokens(prompt))
        response = await self.fast_llm.acomplete(prompt)
        return response.text.strip()

    async def _classify_doc_type(
        self,
        section_summaries: list[tuple[str, str, list[str], int, int, int, int]],
    ) -> str:
        """Classify document as 'narrative' or 'informational' from a sample of section summaries."""
        sample = section_summaries[:10]
        sample_text = "\n\n".join(f"[{path or 'Untitled'}] {summary}" for path, summary, *_ in sample)
        prompt = CLASSIFY_DOC_TYPE_PROMPT.format(summaries_sample=sample_text)
        await ingest_budget.acquire(estimate_tokens(prompt))
        response = await self.fast_llm.acomplete(prompt)
        result = response.text.strip().lower()
        return result if result in ("narrative", "informational") else "informational"

    @traceable(name="summarize_document", run_type="llm")
    async def _summarize_document(self, doc_name: str, summaries: str, doc_type: str = "informational") -> str:
        if doc_type == "narrative":
            prompt = DOCUMENT_OVERVIEW_NARRATIVE_PROMPT.format(doc_name=doc_name, summaries=summaries)
        else:
            prompt = DOCUMENT_OVERVIEW_INFORMATIONAL_PROMPT.format(doc_name=doc_name, summaries=summaries)
        response = await self.reasoning_llm.acomplete(prompt)
        return strip_think_tag(response.text.strip())
