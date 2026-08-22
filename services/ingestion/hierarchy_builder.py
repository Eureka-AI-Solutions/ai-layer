"""two-level hierarchy: one summary per section and one overview per document"""

import re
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
from services.utils import strip_think_tag

DOC_HIERARCHY_COLLECTION = "doc_hierarchy"

# Sections whose total content is below this threshold are likely mis-classified
_MIN_SECTION_CHARS = 150

# split big sections into windows so a whole novel isn't one summary
_MAX_SECTION_CHUNKS = 50

# Target number of pages per window when splitting oversized sections.
_PAGES_PER_WINDOW = 20


class HierarchyBuilder:
    def __init__(self, qdrant_client: AsyncQdrantClient, embed_model: OpenAIEmbedding):
        self.qdrant = qdrant_client
        self.embed_model = embed_model
        self.fast_llm = get_llm("fast")
        self.reasoning_llm = get_llm("reasoning")

    @traceable(name="build_hierarchy", run_type="chain")
    async def build(
        self,
        doc_id: str,
        doc_name: str,
        nodes: list,         
    ) -> None:
        # Group chunks by section_path
        by_section: dict[str, list] = defaultdict(list)
        for node in nodes:
            path = node.metadata.get("section_path", "")
            by_section[path].append(node)

        section_summaries: list[tuple[str, str, list[str], int, int, int, int]] = []

        for path, section_nodes in by_section.items():
            # Split oversized sections into page-based windows
            subsections = self._split_oversized_section(path, section_nodes, doc_name)

            for sub_path, sub_nodes in subsections:
                content = "\n\n".join(n.text for n in sub_nodes)

                if len(content.strip()) < _MIN_SECTION_CHARS:
                    continue

                title = sub_path.split(" > ")[-1] if sub_path else doc_name
                chunk_ids = [n.node_id for n in sub_nodes]

                pages = [n.metadata.get("page") for n in sub_nodes if n.metadata.get("page")]
                page_start = min(pages) if pages else 0
                page_end = max(pages) if pages else 0

                starts = [n.metadata.get("start_char") for n in sub_nodes if n.metadata.get("start_char") is not None]
                ends = [n.metadata.get("end_char") for n in sub_nodes if n.metadata.get("end_char") is not None]
                start_char = min(starts) if starts else -1
                end_char = max(ends) if ends else -1

                summary = await self._summarize_section(title, content)
                section_summaries.append(
                    (sub_path, summary, chunk_ids, page_start, page_end, start_char, end_char)
                )

        # ── Classify document type ────────────────────────────────────────────
        doc_type = await self._classify_doc_type(section_summaries)
        print(f"[HierarchyBuilder] Classified '{doc_name}' as: {doc_type}")

        # Level 2: document overview
        combined = "\n\n".join(
            f"[{path or 'Document'}]\n{summary}"
            for path, summary, *_ in section_summaries
        )
        doc_overview = await self._summarize_document(doc_name, combined, doc_type)

        # Embed and upsert
        points: list[PointStruct] = []

        for path, summary, chunk_ids, page_start, page_end, start_char, end_char in section_summaries:
            embedding = await self.embed_model.aget_text_embedding(summary)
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

        doc_embedding = await self.embed_model.aget_text_embedding(doc_overview)
        all_chunk_ids = [n.node_id for n in nodes]
        all_pages = [n.metadata.get("page") for n in nodes if n.metadata.get("page")]
        all_ends = [n.metadata.get("end_char") for n in nodes if n.metadata.get("end_char") is not None]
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
            return [(path, section_nodes)]

        # Sort nodes by page so windows are contiguous
        nodes_with_page = []
        for n in section_nodes:
            page = n.metadata.get("page", 0)
            nodes_with_page.append((page, n))
        nodes_with_page.sort(key=lambda x: x[0])

        if not nodes_with_page:
            return [(path, section_nodes)]

        min_page = nodes_with_page[0][0]
        max_page = nodes_with_page[-1][0]

        windows: list[tuple[str, list]] = []
        window_start = min_page

        while window_start <= max_page:
            window_end = window_start + _PAGES_PER_WINDOW - 1
            window_nodes = [n for pg, n in nodes_with_page if window_start <= pg <= window_end]

            if window_nodes:
                label = path or doc_name
                window_path = f"{label} > Pages {window_start}-{min(window_end, max_page)}"
                windows.append((window_path, window_nodes))

            window_start = window_end + 1

        print(f"[HierarchyBuilder] Split oversized section ({len(section_nodes)} chunks, "
              f"pages {min_page}-{max_page}) into {len(windows)} windows")
        return windows

    @traceable(name="summarize_section", run_type="llm")
    async def _summarize_section(self, title: str, content: str) -> str:
        # Trim to ~4000 words to stay within context
        words = content.split()
        if len(words) > 4000:
            content = " ".join(words[:4000]) + "…"
        prompt = SECTION_SUMMARY_PROMPT.format(section_title=title, content=content)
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
