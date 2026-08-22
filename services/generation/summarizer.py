"""whole-document summaries for global_summary queries"""

import asyncio
import traceback
from typing import AsyncGenerator

from langsmith import traceable
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny
from llama_index.core.schema import TextNode, NodeWithScore

from services.agent.prompts import (
    MAP_SUMMARIZE_PROMPT,
    REDUCE_SUMMARIZE_PROMPT,
)
from services.agent.state import AgentState
from services.ingestion.hierarchy_builder import DOC_HIERARCHY_COLLECTION
from services.llm_provider import get_llm
import regex as re

from services.retrieval.hierarchical_searcher import HierarchicalSearcher
from services.retrieval.searcher import DocumentSearcher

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
        nodes = await self._summarize_from_hierarchy(document_ids=state.document_ids)

        if not nodes:
            # no hierarchy yet, summarise an even sample of chunks instead
            nodes = await self._sample_chunks_for_summary(state.document_ids)

        return nodes, self.build_citations(nodes)

    @staticmethod
    def build_citations(nodes: list[NodeWithScore]) -> list[dict]:
        """Citations that point at the span each summary was derived from"""
        citations = []
        for i, node in enumerate(nodes):
            n = node.node if hasattr(node, "node") else node
            meta = getattr(n, "metadata", {}) or {}
            start, end = meta.get("start_char"), meta.get("end_char")
            if start is None or end is None or end <= start:
                start = end = None

            citations.append({
                "document_id": meta.get("id", ""),
                "document_name": meta.get("name", "Document"),
                "chunk_content": getattr(n, "text", ""),
                "chunk_index": i,
                "total_chunks": len(nodes),
                "relevance_score": float(node.score or 1.0),
                "position": i,
                "chunk_id": getattr(n, "node_id", "") or "",
                "start_char": start,
                "end_char": end,
                "page": int(meta.get("page") or 0),
                "section_path": meta.get("section_path", "") or "",
            })
        return citations

    async def _sample_chunks_for_summary(self, document_ids: list[str]) -> list[NodeWithScore]:
        """Evenly spaced chunks across the document(s), as a hierarchy-less fallback."""
        all_nodes = await self.fast_searcher.fetch_all_nodes(document_ids)
        if not all_nodes:
            return []

        all_nodes.sort(key=lambda n: (n.metadata.get("start_char") or 0))
        if len(all_nodes) > MAX_SAMPLE_CHUNKS:
            step = len(all_nodes) / MAX_SAMPLE_CHUNKS
            all_nodes = [
                all_nodes[min(int(i * step), len(all_nodes) - 1)]
                for i in range(MAX_SAMPLE_CHUNKS)
            ]
        print(f"[Summarizer] No hierarchy — sampling {len(all_nodes)} chunks across the document")
        return [NodeWithScore(node=n, score=1.0) for n in all_nodes]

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
                            "doc_id": doc_id,
                            "doc_name": payload.get("doc_name", ""),
                            "section_path": payload.get("section_path", ""),
                            "page_start": payload.get("page_start", 0),
                            "page_end": payload.get("page_end", 0),
                            "start_char": payload.get("start_char", -1),
                            "end_char": payload.get("end_char", -1),
                        })

            raw_sections.sort(key=lambda s: (s["page_start"], s["page_end"]))

            nodes: list[NodeWithScore] = []

            doc_points, _ = doc_summary_resp
            for point in doc_points:
                payload = point.payload or {}
                summary = payload.get("summary", "")
                if not summary:
                    continue
                nodes.append(NodeWithScore(
                    node=TextNode(
                        text=f"[Overview of {payload.get('doc_name', 'the document')}]\n{summary}",
                        metadata={
                            "id": payload.get("doc_id", ""),
                            "name": payload.get("doc_name", ""),
                            "section_path": "",
                            "page": payload.get("page_start") or 0,
                            "start_char": payload.get("start_char", -1),
                            "end_char": payload.get("end_char", -1),
                        },
                    ),
                    score=1.0,
                ))

            for s in raw_sections:
                p_info = (
                    f"Page {s['page_start']}"
                    if s["page_start"] == s["page_end"]
                    else f"Pages {s['page_start']}-{s['page_end']}"
                )
                header = f"[{s['doc_name']} · {p_info}]" if s["doc_name"] else f"[{p_info}]"
                nodes.append(NodeWithScore(
                    node=TextNode(
                        text=f"{header}\n{s['summary'].strip()}",
                        metadata={
                            "id": s["doc_id"],
                            "name": s["doc_name"],
                            "section_path": s["section_path"],
                            "page": s["page_start"] or 0,
                            "start_char": s["start_char"],
                            "end_char": s["end_char"],
                        },
                    ),
                    score=0.9,
                ))

            if nodes:
                print(f"[Summarizer] Hierarchy hit: 1 overview + {len(raw_sections)} section summaries")
            return nodes
        except Exception as e:
            print(f"[Summarizer] Hierarchy lookup failed ({type(e).__name__}: {e}); falling back to chunk sampling")
            traceback.print_exc()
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
