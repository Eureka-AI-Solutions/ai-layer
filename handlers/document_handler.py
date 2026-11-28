import asyncio
import bisect
import io
import json
import traceback

import httpx
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.vector_stores import (
    MetadataFilters,
    MetadataFilter,
)
from llama_index.core.node_parser import SentenceSplitter
from qdrant_client import AsyncQdrantClient, QdrantClient, models
from qdrant_client.http.models import FieldCondition, MatchAny, Filter

import config
from clients.api_client import APIClient
from handlers.base import BaseHandler
from services.graph.entity_extractor import EntityExtractor
from services.graph.relationship_extractor import RelationshipExtractor
from services.graph.knowledge_graph import KnowledgeGraph
from models.events.document import DocumentDeletedEvent, DocumentCreatedEvent
from llama_index.core import Document as LlamaDocument, Settings

from models.routing_keys import RoutingKeys
from services.ingestion.structure_parser import MarkdownStructureParser
from services.ingestion.hierarchy_builder import HierarchyBuilder, DOC_HIERARCHY_COLLECTION
from services.retrieval.raptor_searcher import DOC_RAPTOR_COLLECTION
from services.retrieval import sparse_index
from services.retrieval.searcher import SCROLL_PAGE


class DocumentHandler(BaseHandler):
    handles_events = [RoutingKeys.DOCUMENT_CREATED, RoutingKeys.DOCUMENT_DELETED]

    def __init__(self):
        # Strong refs to detached tasks so the event loop can't GC them mid-flight.
        self._background_tasks: set[asyncio.Task] = set()
        self._document_converter = None
        self.document_splitter = SentenceSplitter(
            chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
        )
        self.markdown_structure_parser = MarkdownStructureParser()

        self.embed_model = OpenAIEmbedding(
            api_base="https://openrouter.ai/api/v1",
            api_key=config.OPEN_ROUTER_API_KEY,
            model_name=config.EMBEDDING_MODEL,
            dimensions=config.EMBEDDING_DIMENSIONS
        )
        assert self.embed_model.dimensions is not None

        Settings.embed_model = self.embed_model

        self.qdrant_client = AsyncQdrantClient(url=config.QDRANT_STORE_URL)
        self.qdrant_sync_client = QdrantClient(url=config.QDRANT_STORE_URL)

        if not self.qdrant_sync_client.collection_exists("user_docs"):
            self.qdrant_sync_client.create_collection(
                collection_name="user_docs",
                vectors_config=models.VectorParams(size=self.embed_model.dimensions, distance=models.Distance.COSINE),
                sparse_vectors_config=sparse_index.SPARSE_CONFIG,
            )

        if not self.qdrant_sync_client.collection_exists(DOC_HIERARCHY_COLLECTION):
            self.qdrant_sync_client.create_collection(
                collection_name=DOC_HIERARCHY_COLLECTION,
                vectors_config=models.VectorParams(size=self.embed_model.dimensions, distance=models.Distance.COSINE)
            )
            self.qdrant_sync_client.create_payload_index(
                collection_name=DOC_HIERARCHY_COLLECTION,
                field_name="page_end",
                field_schema=models.PayloadSchemaType.INTEGER
            )

        # RAPTOR has its own collection so both trees can coexist over one corpus.
        if not self.qdrant_sync_client.collection_exists(DOC_RAPTOR_COLLECTION):
            self.qdrant_sync_client.create_collection(
                collection_name=DOC_RAPTOR_COLLECTION,
                vectors_config=models.VectorParams(size=self.embed_model.dimensions, distance=models.Distance.COSINE)
            )
            self.qdrant_sync_client.create_payload_index(
                collection_name=DOC_RAPTOR_COLLECTION,
                field_name="level",
                field_schema=models.PayloadSchemaType.INTEGER
            )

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

        from services.llm_provider import get_llm
        Settings.llm = get_llm("fast")

        self.hierarchy_builder = HierarchyBuilder(self.qdrant_client, self.embed_model)
        self.raptor_builder = self._init_raptor_builder()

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

    def _init_raptor_builder(self):
        # lazy import, scikit-learn is only needed for raptor
        if config.HIERARCHY_MODE not in ("raptor", "both"):
            return None
        from services.ingestion.raptor_builder import RaptorBuilder
        return RaptorBuilder(self.qdrant_client, self.embed_model)

    @property
    def document_converter(self):
        # docling pulls torch/transformers; only load it for non-plain-text uploads.
        if self._document_converter is None:
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            # Digital PDFs carry a text layer; OCR only burns CPU.
            pdf_options = PdfPipelineOptions()
            pdf_options.do_ocr = False
            self._document_converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options)}
            )
        return self._document_converter

    async def _on_document_created(self, document: DocumentCreatedEvent):
        doc_id = document.id

        try:
            await self.api_client.update_document_status(doc_id, "processing", 10)

            # Download and convert document to markdown
            async with httpx.AsyncClient() as client:
                resp = await client.get(document.url)
                resp.raise_for_status()
            # docling has no plain-text reader; .txt/.md are used as markdown directly.
            name_lower = (document.name or "").lower()
            is_plain_text = name_lower.endswith((".txt", ".md", ".markdown", ".text"))

            # Build page map: list of (char_offset_in_clean_md, 1-based page_no)
            page_map: list[tuple[int, int]] = []

            if is_plain_text:
                md_document = resp.content.decode("utf-8", errors="replace")
                page_map.append((0, 1))

                def _page_at(offset: int) -> int:
                    return 1
            else:
                from docling_core.types.io import DocumentStream
                source = DocumentStream(name=document.name, stream=io.BytesIO(resp.content))
                _PAGE_MARKER = "<<<PAGE_BREAK>>>"
                md_with_markers = await asyncio.to_thread(self._convert_to_markdown, source, _PAGE_MARKER)

                clean_offset = 0
                for page_idx, part in enumerate(md_with_markers.split(_PAGE_MARKER)):
                    page_map.append((clean_offset, page_idx + 1))
                    clean_offset += len(part) + 2  # +2 for the '\n\n' join separator

                def _page_at(offset: int) -> int:
                    idx = bisect.bisect_right(page_map, (offset, float("inf"))) - 1
                    return page_map[max(0, idx)][1]

                md_document = "\n\n".join(md_with_markers.split(_PAGE_MARKER))

            # the dashboard highlights citations by offsets into this exact string
            await self.api_client.save_document_content(doc_id, md_document)
            await self.api_client.update_document_status(doc_id, "processing", 40)

            doc = LlamaDocument(
                text=md_document,
                metadata={
                    "id": doc_id,
                    "name": document.name,
                    "ext": document.ext
                })

            # tag before indexing, otherwise the metadata never reaches qdrant
            nodes = await self.__insert_nodes_if_not_exist(
                doc,
                tag_nodes=lambda ns: self.__tag_nodes(ns, md_document, _page_at),
            )
            section_counters = {
                n.metadata["section_path"]: n.metadata.get("section_index", 1)
                for n in nodes if n.metadata.get("section_path")
            }

            if config.HIERARCHY_MODE in ("structural", "raptor", "both"):
                await self.api_client.update_document_status(doc_id, "summarizing", 95)
            else:
                await self.api_client.update_document_status(doc_id, "ready", 100)

            # Register Section nodes in Neo4j
            if self.knowledge_graph:
                for path in section_counters:
                    title = path.split(" > ")[-1] if path else document.name
                    try:
                        await self.knowledge_graph.add_section(doc_id, path, title)
                    except Exception as e:
                        print(f"[DocumentHandler] Section graph upsert failed: {e}")

            # trees build in the background, the document stays summarizing until they finish
            self._spawn_background(
                self._build_trees(doc_id, document.name, nodes), f"tree builds for {doc_id}"
            )
            if self.knowledge_graph and nodes:
                self._spawn_background(
                    self._build_graph(nodes, doc_id), f"graph build for {doc_id}"
                )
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

        # Both trees are cleaned regardless of HIERARCHY_MODE: it may have changed since ingestion.
        try:
            await self.hierarchy_builder.delete_document(document.id)
        except Exception as e:
            print(f"[DocumentHandler] Hierarchy cleanup failed: {e}")
        # skipped when HIERARCHY_MODE excludes raptor
        if self.raptor_builder:
            try:
                await self.raptor_builder.delete_document(document.id)
            except Exception as e:
                print(f"[DocumentHandler] RAPTOR cleanup failed: {e}")

        # Clean up graph
        if self.knowledge_graph:
            try:
                await self.knowledge_graph.delete_document_entities(document.id)
            except Exception as e:
                print(f"[DocumentHandler] Graph cleanup failed: {e}")

    def _convert_to_markdown(self, source, page_marker: str) -> str:
        parsed = self.document_converter.convert(source).document
        return parsed.export_to_markdown(page_break_placeholder=page_marker)

    async def _build_trees(self, doc_id: str, doc_name: str, nodes: list, skip_existing: bool = False) -> None:
        mode = config.HIERARCHY_MODE
        try:
            if mode in ("structural", "both") and not (skip_existing and await self._has_points("doc_hierarchy", doc_id)):
                try:
                    await self.hierarchy_builder.build(doc_id, doc_name, nodes)
                except Exception as e:
                    print(f"[DocumentHandler] hierarchy build for {doc_id} failed: {e!r}")
            if mode in ("raptor", "both") and self.raptor_builder is not None and not (
                skip_existing and await self._has_points("doc_raptor", doc_id)
            ):
                try:
                    await self.raptor_builder.build(doc_id, doc_name, nodes)
                except Exception as e:
                    print(f"[DocumentHandler] raptor build for {doc_id} failed: {e!r}")
        finally:
            await self.api_client.update_document_status(doc_id, "ready", 100)

    async def _has_points(self, collection: str, doc_id: str) -> bool:
        try:
            result = await self.qdrant_client.count(
                collection_name=collection,
                count_filter=Filter(must=[FieldCondition(key="doc_id", match=MatchAny(any=[doc_id]))]),
                exact=True,
            )
            return result.count > 0
        except Exception as e:
            print(f"[DocumentHandler] count on {collection} failed: {e!r}")
            return False

    async def resume_tree_builds(self) -> int:
        from services.retrieval.searcher import DocumentSearcher

        try:
            stuck = await self.api_client.get_documents_by_status("summarizing")
        except Exception as e:
            print(f"[DocumentHandler] could not list documents to resume: {e!r}")
            return 0
        searcher = DocumentSearcher(index=self.index, vector_store=self.vector_store, qdrant_client=self.qdrant_client)
        for doc in stuck:
            nodes = await searcher.fetch_all_nodes([doc.id])
            if not nodes:
                await self.api_client.update_document_status(doc.id, "failed", 0)
                continue
            nodes.sort(key=lambda n: n.metadata.get("start_char") or 0)
            print(f"[DocumentHandler] resuming tree builds for {doc.name} ({len(nodes)} chunks)")
            self._spawn_background(self._build_trees(doc.id, doc.name, nodes, skip_existing=True), f"resumed tree builds for {doc.id}")
        return len(stuck)

    def _spawn_background(self, coro, label: str) -> None:
        """Run a coroutine detached, but surface its failure instead of dropping it."""
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)

        def _done(t: asyncio.Task):
            self._background_tasks.discard(t)
            if t.cancelled():
                return
            exc = t.exception()
            if exc:
                print(f"[DocumentHandler] {label} failed: {exc!r}")
                traceback.print_exception(type(exc), exc, exc.__traceback__)

        task.add_done_callback(_done)

    def __tag_nodes(self, nodes: list, md_document: str, page_at) -> None:
        """attach section path, page and char offsets to each chunk"""
        section_roots = self.markdown_structure_parser.parse(md_document)
        section_counters: dict[str, int] = {}

        for node in nodes:
            # SentenceSplitter records offsets, other parsers need a text probe
            pos = node.start_char_idx
            if pos is None:
                probe = node.text[:80].strip()
                pos = md_document.find(probe) if probe else -1
            if pos is None or pos < 0:
                continue

            end = node.end_char_idx
            if end is None or end <= pos:
                end = pos + len(node.text)

            # label by the chunk's midpoint, its start may sit in the previous section's tail
            path = self.markdown_structure_parser.section_path(section_roots, (pos + end) // 2)
            section_counters[path] = section_counters.get(path, 0) + 1

            node.metadata["section_path"] = path
            node.metadata["section_index"] = section_counters[path]
            node.metadata["page"] = page_at(pos)
            node.metadata["start_char"] = pos
            node.metadata["end_char"] = end

    async def __insert_nodes_if_not_exist(self, document: LlamaDocument, tag_nodes=None) -> list:
        doc_id = document.metadata["id"]
        # Filter on `id` (ours), not `document_id` (llama-index's per-event ref_doc_id).
        points = []
        offset = None
        while True:
            page, offset = await self.qdrant_client.scroll(
                collection_name="user_docs",
                scroll_filter=Filter(
                    must=[FieldCondition(key="id", match=MatchAny(any=[doc_id]))]
                ),
                with_payload=True,
                with_vectors=False,
                limit=SCROLL_PAGE,
                offset=offset,
            )
            points.extend(page)
            if offset is None:
                break

        if points:
            print(f"[DocumentHandler] {doc_id} already indexed "
                  f"({len(points)} chunks); reusing them")
            # Qdrant stores metadata flattened at the top level of the payload.
            reused = []
            sparse_items = []
            for p in points:
                payload = dict(p.payload or {})
                content = json.loads(payload.pop("_node_content", "{}") or "{}")
                sparse_items.append((str(p.id), sparse_index.bm25_text(
                    content.get("text", ""), content.get("metadata") or {})))
                payload.pop("_node_type", None)
                reused.append(TextNode(
                    text=content.get("text", ""),
                    metadata={**(content.get("metadata") or {}), **payload},
                    id_=str(p.id),
                ))
            await sparse_index.add_vectors(self.qdrant_client, sparse_items)
            return reused


        # Parse into nodes
        nodes = await asyncio.to_thread(self.document_splitter.get_nodes_from_documents, [document])
        await self.api_client.update_document_status(doc_id, "processing", 60)

        if tag_nodes:
            tag_nodes(nodes)

        # Insert into vector store
        await asyncio.to_thread(self.index.insert_nodes, nodes)
        await sparse_index.upsert_nodes(self.qdrant_client, nodes)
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
            seen_entities: set[tuple] = set()
            for i in range(0, len(sampled), BATCH_SIZE):
                batch = sampled[i:i + BATCH_SIZE]
                texts = [n.text for n in batch]
                metadatas = [getattr(n, "metadata", {}) for n in batch]
                section_path = batch[0].metadata.get("section_path") if batch else None

                entities = self.entity_extractor.extract_batch(texts, metadatas)
                all_entities.extend(entities)

                if entities and self.knowledge_graph:
                    # Deduplicate within this batch before writing
                    unique_batch: list[dict] = []
                    for ent in entities:
                        key = (ent["name"].lower(), ent["type"])
                        if key not in seen_entities:
                            seen_entities.add(key)
                            unique_batch.append(ent)
                    await self.knowledge_graph.add_entities(unique_batch, doc_id, section_path)

                    relationships = self.relationship_extractor.extract(
                        "\n\n".join(texts), entities
                    )
                    if relationships:
                        await self.knowledge_graph.add_relationships(relationships)

                print(f"[Graph] Processed batch {i // BATCH_SIZE + 1}/{-(-len(sampled) // BATCH_SIZE)}")

            if all_entities:
                print(f"[Graph] Added {len(seen_entities)} unique entities ({len(all_entities)} raw)")
            else:
                print(f"[Graph] No entities found for {doc_id}")

        except Exception as e:
            print(f"[Graph] Failed (non-blocking): {e}")