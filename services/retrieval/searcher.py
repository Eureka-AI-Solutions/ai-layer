import asyncio
import json
from typing import Awaitable, Callable

import config as _cfg
from langsmith import traceable
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.vector_stores import (
    MetadataFilters, MetadataFilter,
    FilterOperator,
)
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny

from services.retrieval import sparse_index


RRF_K = 60
SCROLL_PAGE = 2000

EmbedFn = Callable[[str], Awaitable[list[float]]]


async def _dense(retriever: VectorIndexRetriever, question: str, embed: EmbedFn | None) -> list[NodeWithScore]:
    if embed is None:
        return await retriever.aretrieve(question)
    vec = await embed(question)
    return await retriever.aretrieve(QueryBundle(query_str=question, embedding=vec))


def _point_to_node(p) -> TextNode:
    payload = p.payload or {}
    node_content = payload.get("_node_content", "{}")
    if isinstance(node_content, str):
        node_content = json.loads(node_content)
    return TextNode(
        text=node_content.get("text", ""),
        metadata=node_content.get("metadata", {}),
        id_=str(p.id),
    )


def rrf_fuse(dense: list[NodeWithScore], sparse: list[NodeWithScore], limit: int) -> list[NodeWithScore]:
    """Reciprocal-rank fusion of two result lists; dense ranks are kept on the nodes."""
    fused: dict[str, float] = {}
    by_id: dict[str, NodeWithScore] = {}
    for rank, node in enumerate(dense, 1):
        key = node.node.node_id
        by_id.setdefault(key, node)
        by_id[key].node.metadata["dense_rank"] = rank
        fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)
    for rank, node in enumerate(sparse, 1):
        key = node.node.node_id
        by_id.setdefault(key, node)
        fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)
    out = []
    for key in sorted(fused, key=lambda k: fused[k], reverse=True)[:limit]:
        node = by_id[key]
        node.score = fused[key]
        out.append(node)
    return out


class DocumentSearcher:
    """Handles all retrieval: vector search and hybrid search"""

    def __init__(self, index: VectorStoreIndex, vector_store: QdrantVectorStore, qdrant_client: AsyncQdrantClient):
        self.index = index
        self.vector_store = vector_store
        self.qdrant_client = qdrant_client

    @traceable(name="vector_search", run_type="retriever")
    async def fast_search(
        self, question: str, document_ids: list[str], top_k: int | None = None, embed: EmbedFn | None = None
    ) -> list[NodeWithScore]:
        """returns candidates for a reranker, not the final set"""
        retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=top_k or _cfg.VECTOR_CANDIDATES,
            filters=self._make_filters(document_ids),
        )
        return await _dense(retriever, question, embed)

    @traceable(name="hybrid_search", run_type="retriever")
    async def hybrid_search(
        self, question: str, document_ids: list[str], top_k: int | None = None, embed: EmbedFn | None = None
    ) -> list[NodeWithScore]:
        """dense and bm25 candidates fused by rrf, each node keeps its dense rank"""
        pool = top_k or _cfg.VECTOR_CANDIDATES
        if _cfg.BM25_BACKEND == "qdrant":
            return await self._hybrid_qdrant(question, document_ids, pool, embed)
        return await self._hybrid_memory(question, document_ids, pool, embed)

    async def _hybrid_qdrant(
        self, question: str, document_ids: list[str], pool: int, embed: EmbedFn | None = None
    ) -> list[NodeWithScore]:
        vector_retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=pool,
            filters=self._make_filters(document_ids),
        )
        dense, hits = await asyncio.gather(
            _dense(vector_retriever, question, embed),
            sparse_index.search(self.qdrant_client, question, document_ids, pool),
        )
        sparse = [NodeWithScore(node=_point_to_node(p), score=p.score) for p in hits]
        return rrf_fuse(dense, sparse, pool)

    async def _hybrid_memory(
        self, question: str, document_ids: list[str], pool: int, embed: EmbedFn | None = None
    ) -> list[NodeWithScore]:
        all_nodes = await self.fetch_all_nodes(document_ids)

        vector_retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=pool,
            filters=self._make_filters(document_ids),
        )
        bm25_retriever = await asyncio.to_thread(
            BM25Retriever.from_defaults,
            nodes=all_nodes,
            similarity_top_k=pool,
        )
        dense, sparse = await asyncio.gather(
            _dense(vector_retriever, question, embed),
            asyncio.to_thread(bm25_retriever.retrieve, question),
        )
        return rrf_fuse(dense, sparse, pool)

    async def fetch_all_nodes(self, document_ids: list[str]) -> list:
        points = []
        offset = None
        while True:
            page, offset = await self.qdrant_client.scroll(
                collection_name="user_docs",
                scroll_filter=Filter(
                    should=[
                        FieldCondition(key="id", match=MatchAny(any=document_ids))
                    ]
                ),
                with_payload=True,
                with_vectors=False,
                limit=SCROLL_PAGE,
                offset=offset,
            )
            points.extend(page)
            if offset is None:
                break

        return [_point_to_node(p) for p in points]

    async def fetch_chunks_by_ids(self, chunk_ids: list[str]) -> list[NodeWithScore]:
        """Retrieve specific chunks by their Qdrant point IDs."""
        if not chunk_ids:
            return []
        points = await self.qdrant_client.retrieve(
            collection_name="user_docs",
            ids=chunk_ids,
            with_payload=True,
            with_vectors=False,
        )
        return [NodeWithScore(node=_point_to_node(p), score=1.0) for p in points]

    def _make_filters(self, document_ids: list[str]) -> MetadataFilters:
        # a single MatchAny, an OR of 217 equals took 1.7 s
        return MetadataFilters(filters=[MetadataFilter(key="id", value=list(document_ids), operator=FilterOperator.IN)])