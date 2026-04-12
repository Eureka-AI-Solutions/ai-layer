"""whole-document summaries for global_summary queries"""

import asyncio
from typing import AsyncGenerator

from langsmith import traceable
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny
from llama_index.core.schema import TextNode, NodeWithScore

from services.agent.prompts import (
    MAP_SUMMARIZE_PROMPT,
    REDUCE_SUMMARIZE_PROMPT,
    SUMMARY_GENERATION_NARRATIVE_PROMPT,
    SUMMARY_GENERATION_INFORMATIONAL_PROMPT,
)
from services.agent.state import AgentState
from services.ingestion.hierarchy_builder import DOC_HIERARCHY_COLLECTION
from services.llm_provider import get_llm
import regex as re

from services.retrieval.hierarchical_searcher import HierarchicalSearcher
from services.retrieval.searcher import DocumentSearcher
from services.utils import strip_think_tag

MAX_SAMPLE_CHUNKS = 30
BATCH_SIZE = 3


class Summarizer:

    def __init__(self, hierarchical_searcher: HierarchicalSearcher, fast_searcher: DocumentSearcher, qdrant_client: AsyncQdrantClient | None = None):
        self.map_llm = get_llm("fast")
        self.reduce_llm = get_llm("reasoning")
        self.generation_llm = get_llm("generation")
        self.qdrant_client = qdrant_client
        self.hierarchical_searcher = hierarchical_searcher
        self.fast_searcher = fast_searcher

    @traceable(name="global_summary", run_type="chain")
    async def handle_global_summary(
        self, state: AgentState
    ) -> tuple[list[NodeWithScore], list[dict]]:
        """
        Map-reduce summarization path.
        Bypasses normal retrieval: fetches ALL chunks for the document(s)
        and runs map-reduce summarization.
        """
        print(f"[Agent] Global summary for {len(state.document_ids)} document(s)")

        # The document overview plus section summaries sampled across the whole document
        nodes = await self._summarize_from_hierarchy(
            document_ids=state.document_ids,
        )

        # Build citations from a small sample (don't fetch all chunks for hierarchy path)
        sample_nodes = await self.fast_searcher.fast_search(state.question, state.document_ids)
        doc_name = "Document"
        citations = []
        seen: set[str] = set()
        for i, node in enumerate(sample_nodes[:5]):
            n = node.node if hasattr(node, "node") else node
            meta = getattr(n, "metadata", {})
            doc_id = meta.get("id", "")
            if doc_id in seen:
                continue
            seen.add(doc_id)
            doc_name = meta.get("name", doc_name)
            citations.append({
                "document_id": doc_id,
                "document_name": doc_name,
                "chunk_content": getattr(n, "text", "")[:500],
                "chunk_index": i,
                "total_chunks": len(sample_nodes),
                "relevance_score": node.score or 1.0,
                "position": i,
            })
        return nodes, citations 




    @traceable(name="summarize_from_hierarchy", run_type="chain")
    async def _summarize_from_hierarchy(
        self,
        document_ids: list[str],
    ) -> list[NodeWithScore]:
        """overview plus section summaries as citable nodes"""
        if not self.qdrant_client:
            return []
        try:
            doc_summary_resp = await self.qdrant_client.scroll(
                collection_name=DOC_HIERARCHY_COLLECTION,
                scroll_filter=Filter(must=[
                    FieldCondition(key="type", match=MatchValue(value="document")),
                    FieldCondition(key="doc_id", match=MatchAny(any=document_ids)),
                ]),
                with_payload=True,
                with_vectors=False,
                limit=1,
            )

            raw_sections = []
            for doc_id in document_ids:
                section_summaries_resp = await self.hierarchical_searcher.fetch_distributed_sections(
                    doc_id=doc_id,
                    samples_per_zone=5,
                )
                for zone_points in section_summaries_resp.values():
                    for point in zone_points:
                        payload = point.payload or {}
                        summary = payload.get("summary", "")
                        if not summary:
                            continue
                        raw_sections.append({
                            "summary": summary,
                            "doc_name": payload.get("doc_name", ""),
                            "page_start": payload.get("page_start", 0),
                            "page_end": payload.get("page_end", 0),
                        })

            raw_sections.sort(key=lambda s: (s["page_start"], s["page_end"]))

            section_list = []
            for s in raw_sections:
                header_parts = []
                if s["doc_name"]:
                    header_parts.append(f"Source: {s['doc_name']}")
                if s["page_start"] != "" and s["page_end"] != "":
                    p_info = f"Page {s['page_start']}" if s["page_start"] == s["page_end"] else f"Pages {s['page_start']}-{s['page_end']}"
                    header_parts.append(f"[{p_info}]")
                header = " ".join(header_parts)
                section_list.append(f"{header}\nSummary: {s['summary'].strip()}\n---")

            points, _ = doc_summary_resp
            nodes = []

            for point in points:
                score = 1.0 / (1.0 + point["distance"] * 0.3) # type: ignore
                nodes.append(NodeWithScore(node=TextNode(point), score=score))
            return nodes
        except Exception as e:
            print(f"[Summarizer] Hierarchy lookup failed, falling back to map-reduce: {e}")
        return []

    @staticmethod
    async def _yield_text(text: str) -> AsyncGenerator[str, None]:
        yield text

    def _map_chunk(self, chunk_text: str) -> str:
        """Summarize a single chunk."""
        prompt = MAP_SUMMARIZE_PROMPT.format(chunk=chunk_text)
        try:
            return self.map_llm.complete(prompt).text.strip()
        except Exception as e:
            print(f"[Summarizer] Map failed for chunk: {e}")
            return ""

    @traceable(name="map_chunks", run_type="llm")
    async def _map_batched(self, chunks: list[str]) -> list[str]:
        """Map step - process chunks in small batches with delays to stay within Groq rate limits."""
        loop = asyncio.get_event_loop()
        results = []

        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            tasks = [
                loop.run_in_executor(None, self._map_chunk, chunk)
                for chunk in batch
            ]
            batch_results = await asyncio.gather(*tasks)
            results.extend(batch_results)

        return [r for r in results if r]

    @traceable(name="map_reduce_summarize", run_type="chain")
    async def summarize_stream(self, nodes: list, doc_name: str = "Document") -> AsyncGenerator[str, None]:
        """Stream the final summary."""
        chunks = [n.text if hasattr(n, "text") else str(n) for n in nodes]
        if not chunks:
            yield "No content available for this document."
            return

        summaries = await self._map_batched(chunks)

        if not summaries:
            yield "Failed to generate a summary for this document."
            return

        if len(summaries) == 1:
            yield summaries[0]
            return

        # Reduce with streaming
        print(f"[Summarizer] Reduce step (streaming): combining {len(summaries)} summaries")
        numbered = "\n\n".join(
            f"[Section {i+1}]\n{s}" for i, s in enumerate(summaries)
        )
        prompt = REDUCE_SUMMARIZE_PROMPT.format(
            doc_name=doc_name,
            summaries=numbered,
        )

        async for chunk in await self.reduce_llm.astream_complete(prompt):
            if chunk.delta:
                yield chunk.delta
