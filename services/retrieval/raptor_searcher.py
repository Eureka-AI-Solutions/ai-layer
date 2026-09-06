"""collapsed-tree retrieval over a raptor index"""
from __future__ import annotations

from langsmith import traceable
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny

from services.ingestion.raptor_builder import DOC_RAPTOR_COLLECTION
from services.retrieval.searcher import DocumentSearcher


class RaptorSearcher:
    def __init__(
        self,
        qdrant_client: AsyncQdrantClient,
        embed_model: OpenAIEmbedding,
        searcher: DocumentSearcher,
    ):
        self.qdrant = qdrant_client
        self.embed_model = embed_model
        self.searcher = searcher

    @traceable(name="raptor_search", run_type="retriever")
    async def search(
        self,
        question: str,
        document_ids: list[str],
        top_k: int = 8,
        summary_penalty: float = 1.0,
    ) -> tuple[list[NodeWithScore], str]:
        """returns (nodes, depth) like HierarchicalSearcher.search, depth is collapsed or empty"""
        q_vector = await self.embed_model.aget_text_embedding(question)

        # Over-fetch both sides and cut after merging, so the leaf/summary ratio is not fixed in advance.
        summary_hits = await self._summary_hits(q_vector, document_ids, top_k * 2)
        leaf_nodes = await self.searcher.fast_search(question, document_ids, top_k=top_k * 2)

        if not summary_hits and not leaf_nodes:
            return [], ""

        merged = [*(self._to_node(h, summary_penalty) for h in summary_hits), *leaf_nodes]
        merged.sort(key=lambda n: n.score or 0.0, reverse=True)
        return merged[:top_k], "collapsed"

    async def _summary_hits(self, q_vector, document_ids: list[str], limit: int):
        try:
            response = await self.qdrant.query_points(
                collection_name=DOC_RAPTOR_COLLECTION,
                query=q_vector,
                query_filter=Filter(must=[
                    FieldCondition(key="doc_id", match=MatchAny(any=document_ids)),
                ]),
                limit=limit,
                with_payload=True,
            )
            return response.points
        except Exception as e:
            # Normal for a document indexed before RAPTOR was enabled.
            print(f"[RaptorSearcher] no RAPTOR index available: {e}")
            return []

    @staticmethod
    def _to_node(hit, summary_penalty: float) -> NodeWithScore:
        """payload keys (doc_id/doc_name) to metadata keys (id/name) for build_citations"""
        payload = hit.payload or {}
        node = TextNode(
            text=payload.get("summary", ""),
            metadata={
                "id": payload.get("doc_id", ""),
                "name": payload.get("doc_name", ""),
                "section_path": "",
                "page": payload.get("page_start") or 0,
                "start_char": payload.get("start_char", -1),
                "end_char": payload.get("end_char", -1),
                "title": payload.get("title", ""),
                "raptor_level": payload.get("level", 1),
                "member_count": payload.get("member_count", 0),
                # offsets are a hull, so the dashboard highlights a region
                "source": "raptor_summary",
            },
            id_=str(hit.id),
        )
        return NodeWithScore(node=node, score=(hit.score or 0.0) * summary_penalty)
