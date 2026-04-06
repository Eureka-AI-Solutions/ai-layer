"""whole-document summaries for global_summary queries"""

import asyncio
from typing import AsyncGenerator

from langsmith import traceable
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny

from services.agent.prompts import MAP_SUMMARIZE_PROMPT, REDUCE_SUMMARIZE_PROMPT, SUMMARY_GENERATION_PROMPT
from services.ingestion.hierarchy_builder import DOC_HIERARCHY_COLLECTION
from services.llm_provider import get_llm
import regex as re

from services.retrieval.hierarchical_searcher import HierarchicalSearcher
from services.utils import strip_think_tag

MAX_SAMPLE_CHUNKS = 30
BATCH_SIZE = 3


class MapReduceSummarizer:

    def __init__(self, hierarchical_searcher: HierarchicalSearcher, qdrant_client: AsyncQdrantClient | None = None):
        self.map_llm = get_llm("fast")
        self.reduce_llm = get_llm("reasoning")
        self.generation_llm = get_llm("generation")
        self.qdrant_client = qdrant_client
        self.hierarchical_searcher = hierarchical_searcher

    @traceable(name="summarize_from_hierarchy", run_type="chain")
    async def summarize_from_hierarchy(
        self,
        document_ids: list[str],
    ) -> AsyncGenerator[str, None] | None:
        """Return a pre-built document overview stream from doc_hierarchy, or None on miss."""
        if not self.qdrant_client:
            return None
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

            section_list = []
            for doc_id in document_ids:
                section_summaries_resp = await self.hierarchical_searcher.fetch_distributed_sections(
                    doc_id=doc_id,
                )
                for zone_points in section_summaries_resp.values():      
                    for point in zone_points:                            
                        summary = (point.payload or {}).get("summary", "")
                        if summary:
                            section_list.append(summary)

            points, _ = doc_summary_resp
            if points:
                summary = (points[0].payload or {}).get("summary", "")
                if summary:
                    prompt = SUMMARY_GENERATION_PROMPT.format(doc_summary=summary, section_summaries="\n\n".join(section_list))
                    result = (await self.generation_llm.acomplete(prompt=prompt)).text.strip()
                    print(f"[Summarizer] Generating from cached hierarchy overview for {document_ids}")
                    return self._yield_text(strip_think_tag(result))
        except Exception as e:
            print(f"[Summarizer] Hierarchy lookup failed, falling back to map-reduce: {e}")
        return None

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
