from llama_index.core.retrievers import VectorIndexRetriever, QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.vector_stores import (
    MetadataFilters, MetadataFilter,
    FilterOperator, VectorStoreQuery, FilterCondition,
)
from llama_index.core.schema import NodeWithScore
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core import VectorStoreIndex


class DocumentSearcher:
    """Handles all retrieval - vector search and hybrid search."""

    def __init__(self, index: VectorStoreIndex, vector_store: PGVectorStore):
        self.index = index
        self.vector_store = vector_store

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
        vector_retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=10,
            filters=self._make_filters(document_ids),
        )

        bm25_retriever = BM25Retriever.from_defaults(
            nodes=self._fetch_all_nodes(document_ids),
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

    def _fetch_all_nodes(self, document_ids: list[str]) -> list:
        result = self.vector_store.query(
            VectorStoreQuery(
                filters=self._make_filters(document_ids),
                similarity_top_k=9999,
            )
        )
        return result.nodes or []

    def _make_filters(self, document_ids: list[str]) -> MetadataFilters:
        return MetadataFilters(
            filters=[
                MetadataFilter(key="id", value=doc_id)
                for doc_id in document_ids
            ],
            condition=FilterCondition.OR,
        )