"""
Three-step hierarchical retrieval:
  1. Search document-level summaries  -> which docs are relevant?
  2. Search section-level summaries   -> which sections are relevant?
  3. LLM depth decision               -> are summaries enough, or fetch full chunks?
"""

import random

from langsmith import traceable
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Direction, Filter, FieldCondition, MatchValue, MatchAny, Range, OrderBy

from services.agent.prompts import DEPTH_DECISION_PROMPT
from services.ingestion.hierarchy_builder import DOC_HIERARCHY_COLLECTION
from services.llm_provider import get_llm
from services.retrieval.searcher import DocumentSearcher


class HierarchicalSearcher:
    def __init__(
        self,
        qdrant_client: AsyncQdrantClient,
        embed_model: OpenAIEmbedding,
        searcher: DocumentSearcher,
    ):
        self.qdrant = qdrant_client
        self.embed_model = embed_model
        self.searcher = searcher
        self.fast_llm = get_llm("fast")

    @traceable(name="hierarchical_search", run_type="retriever")
    async def search(
        self,
        question: str,
        document_ids: list[str],
        doc_top_k: int = 5,
        section_top_k: int = 8,
        max_drill_sections: int = 3,
        max_drill_chunks: int = 50,
    ) -> tuple[list[NodeWithScore], str]:
        """
        Returns (nodes, depth) where depth is one of:
          "summary"  - answered from hierarchy summaries alone
          "chunks"   - drilled down to full text chunks
          ""         - no hierarchy data found (caller should fall back)
        """
        q_vector = await self.embed_model.aget_text_embedding(question)

        # == Step 1: document-level summaries ===================
        doc_response = await self.qdrant.query_points(
            collection_name=DOC_HIERARCHY_COLLECTION,
            query=q_vector,
            query_filter=Filter(must=[
                FieldCondition(key="type", match=MatchValue(value="document")),
                FieldCondition(key="doc_id", match=MatchAny(any=document_ids)),
            ]),
            limit=doc_top_k,
            with_payload=True,
        )
        doc_hits = doc_response.points
        if not doc_hits:
            return [], ""

        relevant_doc_ids = list({(h.payload or {})["doc_id"] for h in doc_hits})
        relevant_doc_summaries = "\n\n".join(list({(h.payload or {})["summary"] for h in doc_hits}))
    
        depth_verdict = await self._decide_depth(question, relevant_doc_summaries)
        if depth_verdict == "sufficient":
            return [self._to_node(h) for h in doc_hits], "summary"

        # == Step 2: section-level summaries ===================
        section_response = await self.qdrant.query_points(
            collection_name=DOC_HIERARCHY_COLLECTION,
            query=q_vector,
            query_filter=Filter(must=[
                FieldCondition(key="type", match=MatchValue(value="section")),
                FieldCondition(key="doc_id", match=MatchAny(any=relevant_doc_ids)),
            ]),
            limit=section_top_k,
            with_payload=True,
        )
        section_hits = section_response.points
        if not section_hits:
            # No sections; return doc summaries as nodes
            return [self._to_node(h) for h in doc_hits], "summary"

        # == Step 3: depth decision ===================
        summaries_text = "\n\n".join(
            f"[{(h.payload or {})['section_path'] or (h.payload or {}).get('title', 'Section')}]\n"
            f"{(h.payload or {})['summary']}"
            for h in section_hits[:5]
        )
        depth_verdict = await self._decide_depth(question, summaries_text)

        if depth_verdict == "sufficient":
            nodes = [self._to_node(h) for h in section_hits]
            return nodes, "summary"

        # == Step 4: drill down - search actual chunks ===================
        chunk_ids: list[str] = []
        for h in section_hits[:max_drill_sections]:
            chunk_ids.extend((h.payload or {})["child_chunk_ids"])

        chunk_nodes = await self.searcher.fetch_chunks_by_ids(
            chunk_ids[:max_drill_chunks]
        )
        return chunk_nodes, "chunks"
    
    @traceable(name="fetch_distributed_sections", run_type="retriever")
    async def fetch_distributed_sections(self, doc_id: str, samples_per_zone = 3) -> dict[str, list]:
        total_pages = await self._get_total_pages(doc_id=doc_id)

        third = max(total_pages // 3, 1)
        zones = {
            "start":  (1,           third),
            "middle": (third + 1,   third * 2),
            "end":    (third * 2 + 1, total_pages),
        }

        results = {}
        for zone_name, (zone_start, zone_end) in zones.items():
            resp = await self.qdrant.scroll(
                collection_name=DOC_HIERARCHY_COLLECTION,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                        FieldCondition(key="type", match=MatchValue(value="section")),
                        FieldCondition(key="page_start", range=Range(gte=zone_start, lte=zone_end))
                    ],
                ),
                with_payload=True,
                with_vectors=False,
                limit=50, 
            )

            points = resp[0]
            results[zone_name] = random.sample(points, min(samples_per_zone, len(points)))
        
        return results
    
    async def _get_total_pages(self, doc_id: str) -> int:
        resp = await self.qdrant.scroll(
        collection_name=DOC_HIERARCHY_COLLECTION,
        scroll_filter=Filter(
            must=[
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                FieldCondition(key="type", match=MatchValue(value="section")),
            ],
        ),
        with_payload=True,
        with_vectors=False,
        limit=100,
    )

        points = resp[0]
        if not points:
            return 1

        return max(
            (p.payload["page_end"] for p in points if p.payload and "page_end" in p.payload),
            default=1,
        )

    @traceable(name="decide_depth", run_type="llm")
    async def _decide_depth(self, question: str, summaries: str) -> str:
        prompt = DEPTH_DECISION_PROMPT.format(question=question, summaries=summaries)
        result = (await self.fast_llm.acomplete(prompt)).text.strip().lower()
        return "sufficient" if "sufficient" in result else "need_chunks"

    @staticmethod
    def _to_node(hit) -> NodeWithScore:
        payload = hit.payload or {}
        node = TextNode(
            text=payload.get("summary", ""),
            metadata={
                "section_path": payload.get("section_path", ""),
                "doc_id": payload.get("doc_id", ""),
                "doc_name": payload.get("doc_name", ""),
                "title": payload.get("title", ""),
                "source": "hierarchy_summary",
            },
            id_=str(hit.id),
        )
        return NodeWithScore(node=node, score=hit.score)
