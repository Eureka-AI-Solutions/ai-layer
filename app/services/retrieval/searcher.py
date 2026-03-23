import json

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
    """Handles all retrieval - vector search and hybrid search."""

    def __init__(self, index: VectorStoreIndex, vector_store: QdrantVectorStore, qdrant_client: AsyncQdrantClient):
        self.index = index
        self.vector_store = vector_store
        self.qdrant_client = qdrant_client

    async def fast_search(
        self, question: str, document_ids: list[str]
    ) -> list[NodeWithScore]:
        retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=6,
            filters=self._make_filters(document_ids),
        )
        return await retriever.aretrieve(question)

    async def hybrid_search(
        self, question: str, document_ids: list[str]
    ) -> list[NodeWithScore]:
        all_nodes = await self.fetch_all_nodes(document_ids)

        vector_retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=10,
            filters=self._make_filters(document_ids),
        )

        bm25_retriever = BM25Retriever.from_defaults(
            nodes=all_nodes,
            similarity_top_k=10,
        )

        fusion = QueryFusionRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            similarity_top_k=10,
            num_queries=3,
            mode=FUSION_MODES.RECIPROCAL_RANK,
            use_async=True,
        )
        return await fusion.aretrieve(question)

    async def fetch_all_nodes(self, document_ids: list[str]) -> list:
        points, _ = await self.qdrant_client.scroll(
            collection_name="user_docs",
            scroll_filter=Filter(
                should=[
                    FieldCondition(key="document_id", match=MatchAny(any=document_ids))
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

    def _make_filters(self, document_ids: list[str]) -> MetadataFilters:
        return MetadataFilters(
            filters=[
                MetadataFilter(key="id", value=doc_id)
                for doc_id in document_ids
            ],
            condition=FilterCondition.OR,
        )