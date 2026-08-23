"""in-process runner: drives the real AgentExecutor, skipping go, rabbitmq and sse"""
from __future__ import annotations

import os
import time

os.environ.setdefault("LLM_PROVIDER", "groq")

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

import config
from clients.api_client import APIClient
from services.agent.agent_executor import AgentExecutor
from services.agent.state import AgentState
from services.llm_provider import get_llm

from eval.runners.base import RunOutcome

COLLECTION = "user_docs"


class PipelineRunner:
    name = "pipeline"

    def __init__(self, client: AsyncQdrantClient):
        self.client = client
        embed = OpenAIEmbedding(
            api_base="https://openrouter.ai/api/v1",
            api_key=config.OPEN_ROUTER_API_KEY,
            model_name="qwen/qwen3-embedding-8b",
            dimensions=2560,
        )
        Settings.embed_model = embed
        Settings.llm = get_llm("fast")

        sync_client = QdrantClient(url=config.QDRANT_STORE_URL)
        store = QdrantVectorStore(client=sync_client, aclient=client, collection_name=COLLECTION)
        index = VectorStoreIndex(
            nodes=[],
            storage_context=StorageContext.from_defaults(vector_store=store),
            aclient=client,
        )
        self.agent = AgentExecutor(
            index=index,
            vector_store=store,
            qdrant_client=client,
            knowledge_graph=None,      # NEO4J_URI is empty -> the app runs graph-less
            api_client=APIClient(),
        )

    async def resolve_document(self, doc_name: str) -> str:
        points, _ = await self.client.scroll(
            collection_name=COLLECTION,
            scroll_filter=Filter(must=[FieldCondition(key="name", match=MatchValue(value=doc_name))]),
            limit=1, with_payload=True, with_vectors=False,
        )
        if not points:
            raise SystemExit(
                f"Document {doc_name!r} is not indexed in Qdrant.\n"
                f"Upload it through the app first, or fix `document.name` in the suite."
            )
        return (points[0].payload or {}).get("id", "")

    async def ask(self, question: str, doc_id: str) -> RunOutcome:
        # Suppress SSE step callbacks: there is no Go API session behind this
        self.agent._msg_id = None
        self.agent._sess_id = None

        state = AgentState(question=question, document_ids=[doc_id], history=[])
        started = time.perf_counter()
        try:
            await self.agent._plan(state)
            answer = ""
            async for chunk in self.agent._stream_response(state):
                answer += chunk
            return RunOutcome(
                answer=answer.strip(),
                route=state.route,
                strategy=state.strategy,
                contexts=[n.node.get_content() for n in state.nodes],
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception as e:
            return RunOutcome(
                answer="", route=state.route or "error", strategy=state.strategy,
                contexts=[], latency_ms=int((time.perf_counter() - started) * 1000),
                error=f"{type(e).__name__}: {e}",
            )

    async def aclose(self) -> None:
        return None
