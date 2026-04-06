"""two-level hierarchy: one summary per section and one overview per document"""

import re
import uuid
from collections import defaultdict

from langsmith import traceable
from llama_index.embeddings.openai import OpenAIEmbedding
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct

from services.agent.prompts import SECTION_SUMMARY_PROMPT, DOCUMENT_OVERVIEW_PROMPT
from services.llm_provider import get_llm
from services.utils import strip_think_tag

DOC_HIERARCHY_COLLECTION = "doc_hierarchy"

# Sections whose total content is below this threshold are likely mis-classified
_MIN_SECTION_CHARS = 150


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

        section_summaries: list[tuple[str, str, list[str], int, int]] = []  # (path, summary, chunk_ids, page_start, page_end)

        for path, section_nodes in by_section.items():
            content = "\n\n".join(n.text for n in section_nodes)

            if len(content.strip()) < _MIN_SECTION_CHARS:
                continue

            title = path.split(" > ")[-1] if path else doc_name
            chunk_ids = [n.node_id for n in section_nodes]

            pages = [n.metadata.get("page") for n in section_nodes if n.metadata.get("page")]
            page_start = min(pages) if pages else 0
            page_end = max(pages) if pages else 0

            summary = await self._summarize_section(title, content)
            section_summaries.append((path, summary, chunk_ids, page_start, page_end))

        # Level 2: document overview
        combined = "\n\n".join(
            f"[{path or 'Document'}]\n{summary}"
            for path, summary, *_ in section_summaries
        )
        doc_overview = await self._summarize_document(doc_name, combined)

        # Embed and upsert
        points: list[PointStruct] = []

        for path, summary, chunk_ids, page_start, page_end in section_summaries:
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
                },
            ))

        doc_embedding = await self.embed_model.aget_text_embedding(doc_overview)
        all_chunk_ids = [n.node_id for n in nodes]
        all_pages = [n.metadata.get("page") for n in nodes if n.metadata.get("page")]
        points.append(PointStruct(
            id=str(uuid.uuid4()),
            vector=doc_embedding,
            payload={
                "type": "document",
                "doc_id": doc_id,
                "doc_name": doc_name,
                "section_path": "",
                "title": doc_name,
                "summary": doc_overview,
                "child_chunk_ids": all_chunk_ids,
                "page_start": min(all_pages) if all_pages else 0,
                "page_end": max(all_pages) if all_pages else 0,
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

    @traceable(name="summarize_section", run_type="llm")
    async def _summarize_section(self, title: str, content: str) -> str:
        # Trim to ~4000 words to stay within context
        words = content.split()
        if len(words) > 4000:
            content = " ".join(words[:4000]) + "…"
        prompt = SECTION_SUMMARY_PROMPT.format(section_title=title, content=content)
        response = await self.fast_llm.acomplete(prompt)
        return response.text.strip()

    @traceable(name="summarize_document", run_type="llm")
    async def _summarize_document(self, doc_name: str, summaries: str) -> str:
        prompt = DOCUMENT_OVERVIEW_PROMPT.format(doc_name=doc_name, summaries=summaries)
        response = await self.reasoning_llm.acomplete(prompt)
        return strip_think_tag(response.text.strip())
