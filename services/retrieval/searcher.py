import asyncio
import json

import config as _cfg
from langsmith import traceable
from llama_index.core.retrievers import VectorIndexRetriever, QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.vector_stores import (
    MetadataFilters, MetadataFilter,
    FilterCondition,
)
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny


class DocumentSearcher:
    """Handles all retrieval: vector search and hybrid search"""

    def __init__(self, index: VectorStoreIndex, vector_store: QdrantVectorStore, qdrant_client: AsyncQdrantClient):
        self.index = index
        self.vector_store = vector_store
        self.qdrant_client = qdrant_client

    @traceable(name="vector_search", run_type="retriever")
    async def fast_search(
        self, question: str, document_ids: list[str], top_k: int | None = None
    ) -> list[NodeWithScore]:
        """returns candidates for a reranker, not the final set"""
        retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=top_k or _cfg.VECTOR_CANDIDATES,
            filters=self._make_filters(document_ids),
        )
        return await retriever.aretrieve(question)

    @traceable(name="hybrid_search", run_type="retriever")
    async def hybrid_search(
        self, question: str, document_ids: list[str], top_k: int | None = None
    ) -> list[NodeWithScore]:
        pool = top_k or _cfg.VECTOR_CANDIDATES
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

        fusion = QueryFusionRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            similarity_top_k=pool,
            num_queries=1,  # >1 makes a sync LLM call inside aretrieve and adds drifted queries
            mode=FUSION_MODES.RECIPROCAL_RANK,
            use_async=True,
        )
        return await fusion.aretrieve(question)

    async def fetch_all_nodes(self, document_ids: list[str]) -> list:
        points, _ = await self.qdrant_client.scroll(
            collection_name="user_docs",
            scroll_filter=Filter(
                should=[
                    FieldCondition(key="id", match=MatchAny(any=document_ids))
                ]
            ),
            with_payload=True,
            with_vectors=False,
            limit=10000,
        )

        nodes = []
        for p in points:
            payload = p.payload or {}
            node_content = payload.get("_node_content", "{}")
            if isinstance(node_content, str):
                node_content = json.loads(node_content)

            nodes.append(TextNode(
                text=node_content.get("text", ""),
                metadata=node_content.get("metadata", {}),
                id_=str(p.id),
            ))
    
        return nodes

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
        nodes = []
        for p in points:
            payload = p.payload or {}
            node_content = payload.get("_node_content", "{}")
            if isinstance(node_content, str):
                node_content = json.loads(node_content)
            node = TextNode(
                text=node_content.get("text", ""),
                metadata=node_content.get("metadata", {}),
                id_=str(p.id),
            )
            nodes.append(NodeWithScore(node=node, score=1.0))
        return nodes

    def _make_filters(self, document_ids: list[str]) -> MetadataFilters:
        return MetadataFilters(
            filters=[
                MetadataFilter(key="id", value=doc_id)
                for doc_id in document_ids
            ],
            condition=FilterCondition.OR,
        )