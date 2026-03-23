import asyncio
import json

from docling.document_converter import DocumentConverter
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.vector_stores import (
    VectorStoreQuery,
    MetadataFilters,
    MetadataFilter,
)
from llama_index.core.node_parser import SentenceSplitter
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http.models import FieldCondition, MatchAny, Filter

import config
from app.clients.api_client import APIClient
from app.handlers.base import BaseHandler
from app.services.graph.entity_extractor import EntityExtractor
from app.services.graph.relationship_extractor import RelationshipExtractor
from app.services.graph.knowledge_graph import KnowledgeGraph
from models.events.document import DocumentDeletedEvent, DocumentCreatedEvent
from llama_index.core import Document as LlamaDocument, Settings

from models.routing_keys import RoutingKeys


class DocumentHandler(BaseHandler):
    handles_events = [RoutingKeys.DOCUMENT_CREATED, RoutingKeys.DOCUMENT_DELETED]

    def __init__(self):
        self.document_converter = DocumentConverter()
        self.document_parser = SentenceSplitter(chunk_size=1024, chunk_overlap=100)

        self.embed_model = OllamaEmbedding(
            model_name="qwen3-embedding:4b",
            base_url="http://localhost:11434",
            embed_batch_size=64
        )
        Settings.embed_model = self.embed_model

        self.qdrant_client = AsyncQdrantClient(url=config.QDRANT_STORE_URL)
        self.qdrant_sync_client = QdrantClient(url=config.QDRANT_STORE_URL)
        self.vector_store = QdrantVectorStore(
            client=self.qdrant_sync_client,
            aclient=self.qdrant_client,
            collection_name="user_docs",
        )
        self.index = VectorStoreIndex(
            nodes=[],
            storage_context=StorageContext.from_defaults(vector_store=self.vector_store),
            aclient=self.qdrant_client
        )
        self.api_client = APIClient()

        from app.services.llm_provider import get_llm
        Settings.llm = get_llm("fast")

        # Graph RAG components
        self.knowledge_graph = self._init_knowledge_graph()
        self.entity_extractor = EntityExtractor()
        self.relationship_extractor = RelationshipExtractor()

    def _init_knowledge_graph(self) -> KnowledgeGraph | None:
        """Initialize Neo4j connection. Returns None if unavailable."""
        if not config.NEO4J_URI:
            return None
        try:
            return KnowledgeGraph()
        except Exception as e:
            print(f"[DocumentHandler] Neo4j unavailable, graph features disabled: {e}")
            return None

    async def _on_document_created(self, document: DocumentCreatedEvent):
        doc_id = document.id

        try:
            await self.api_client.update_document_status(doc_id, "processing", 10)

            # Convert document to markdown
            md_document = self.document_converter.convert(document.url).document.export_to_markdown()
            await self.api_client.update_document_status(doc_id, "processing", 40)

            doc = LlamaDocument(
                text=md_document,
                metadata={
                    "id": doc_id,
                    "name": document.name,
                    "ext": document.ext
                })

            # Process and index document
            nodes = await self.__insert_nodes_if_not_exist(doc)

            await self.api_client.update_document_status(doc_id, "ready", 100)

            # Build graph in background - don't block the "ready" status
            if self.knowledge_graph and nodes:
                await asyncio.create_task(self._build_graph(nodes, doc_id))
            print(f"Document {doc_id} processed successfully")

        except Exception as e:
            print(f"Document processing failed: {e}")
            await self.api_client.update_document_status(doc_id, "failed", 0)

    async def _on_document_deleted(self, document: DocumentDeletedEvent):
        if not document.id:
            return

        self.vector_store.delete_nodes(
            filters=MetadataFilters(filters=[
                MetadataFilter(key="id", value=document.id)
            ])
        )

        # Clean up graph
        if self.knowledge_graph:
            try:
                await self.knowledge_graph.delete_document_entities(document.id)
            except Exception as e:
                print(f"[DocumentHandler] Graph cleanup failed: {e}")

    async def __insert_nodes_if_not_exist(self, document: LlamaDocument) -> list:
        doc_id = document.metadata["id"]
        points, _ = await self.qdrant_client.scroll(
            collection_name="user_docs",
            scroll_filter=Filter(
                should=[
                    FieldCondition(key="document_id", match=MatchAny(any=[doc_id]))
                ]
            ),
            with_payload=True,
            with_vectors=False,
            limit=10000,
        )

        if points:
            return [
                TextNode(
                    text=json.loads(p.payload.get("_node_content", "{}")).get("text", ""),
                    metadata=p.payload.get("metadata", {}),
                    id_=str(p.id),
                )
                for p in points
            ]


        # Parse into nodes
        nodes = self.document_parser.get_nodes_from_documents([document])
        await self.api_client.update_document_status(doc_id, "processing", 60)

        # Insert into vector store
        self.index.insert_nodes(nodes)
        await self.api_client.update_document_status(doc_id, "processing", 95)

        return nodes

    async def _build_graph(self, nodes: list, doc_id: str):
        MAX_GRAPH_CHUNKS = 10
        BATCH_SIZE = 2

        try:
            sampled = nodes
            if len(nodes) > MAX_GRAPH_CHUNKS:
                step = len(nodes) / MAX_GRAPH_CHUNKS
                sampled = [nodes[min(int(i * step), len(nodes) - 1)] for i in range(MAX_GRAPH_CHUNKS)]

            # 10 chunks / 5 per batch = 8 LLM calls instead of 40
            print(f"[Graph] Extracting entities from {len(sampled)} chunks in batches of {BATCH_SIZE}")

            all_entities = []
            for i in range(0, len(sampled), BATCH_SIZE):
                batch = sampled[i:i + BATCH_SIZE]
                texts = [n.text for n in batch]
                metadatas = [getattr(n, "metadata", {}) for n in batch]

                entities = self.entity_extractor.extract_batch(texts, metadatas)
                all_entities.extend(entities)

                if entities:
                    relationships = self.relationship_extractor.extract(
                        "\n\n".join(texts), entities
                    )
                    if relationships:
                        await self.knowledge_graph.add_relationships(relationships)

                print(f"[Graph] Processed batch {i // BATCH_SIZE + 1}/{-(-len(sampled) // BATCH_SIZE)}")

            if all_entities:
                # Deduplicate by name+type before saving
                seen = set()
                unique_entities = []
                for ent in all_entities:
                    key = (ent["name"].lower(), ent["type"])
                    if key not in seen:
                        seen.add(key)
                        unique_entities.append(ent)

                await self.knowledge_graph.add_entities(unique_entities, doc_id)
                print(f"[Graph] Added {len(unique_entities)} unique entities ({len(all_entities)} raw)")
            else:
                print(f"[Graph] No entities found for {doc_id}")

        except Exception as e:
            print(f"[Graph] Failed (non-blocking): {e}")