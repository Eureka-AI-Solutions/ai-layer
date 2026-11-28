"""collapsed-tree retrieval over a raptor index"""
from __future__ import annotations

import asyncio

import config as _cfg
from langsmith import traceable
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny

from services.retrieval.searcher import DocumentSearcher

DOC_RAPTOR_COLLECTION = "doc_raptor"
RRF_K = 60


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
        embed=None,
    ) -> tuple[list[NodeWithScore], str]:
        """returns (nodes, depth) like HierarchicalSearcher.search, depth is collapsed or empty"""
        q_vector = await embed(question) if embed else await self.embed_model.aget_text_embedding(question)

        # Over-fetch both sides and cut after merging, so the leaf/summary ratio is not fixed in advance.
        hybrid = _cfg.RAPTOR_LEAVES != "dense"
        fetch_leaves = self.searcher.hybrid_search if hybrid else self.searcher.fast_search
        summary_hits, leaf_nodes = await asyncio.gather(
            self._summary_hits(q_vector, document_ids, top_k * 2),
            fetch_leaves(question, document_ids, top_k=top_k * 2, embed=embed),
        )

        if not summary_hits and not leaf_nodes:
            return [], ""

        summary_nodes = [self._to_node(h, summary_penalty) for h in summary_hits]
        if hybrid:
            return self._fuse(summary_nodes, leaf_nodes)[:top_k], "collapsed"

        merged = [*summary_nodes, *leaf_nodes]
        merged.sort(key=lambda n: n.score or 0.0, reverse=True)
        return merged[:top_k], "collapsed"

    @staticmethod
    def _fuse(summaries: list[NodeWithScore], leaves: list[NodeWithScore]) -> list[NodeWithScore]:
        """rrf, leaf and summary scores aren't comparable"""
        fused: dict[str, float] = {}
        by_id: dict[str, NodeWithScore] = {}
        for ranked in (summaries, leaves):
            for rank, n in enumerate(ranked, start=1):
                fused[n.node.node_id] = fused.get(n.node.node_id, 0.0) + 1.0 / (RRF_K + rank)
                by_id.setdefault(n.node.node_id, n)
        order = sorted(fused, key=fused.__getitem__, reverse=True)
        return [NodeWithScore(node=by_id[i].node, score=fused[i]) for i in order]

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
