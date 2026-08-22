"""Drives the REAL EurekaAI pipeline (services.agent.AgentExecutor) over benchmark cases."""
from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass, field

# Match the app's provider defaults before importing anything model-related.
os.environ.setdefault("LLM_PROVIDER", "groq")

import config
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client import models as qmodels

from clients.api_client import APIClient
from services.agent.agent_executor import AgentExecutor
from services.agent.state import AgentState
from services.llm_provider import get_llm
import services.llm_provider as _lp

from eval.benchmarks.hf_datasets import EvalCase

COLLECTION = "user_docs"

if os.getenv("EVAL_REASONING_MODEL"):
    _lp._PROVIDERS["groq"]["models"]["reasoning"] = os.environ["EVAL_REASONING_MODEL"]


def clean_answer(text: str) -> str:
    """Strip the generator's markdown scaffolding + citation markers for scoring."""
    t = re.sub(r"【[^】]*】", "", text)          # 【Source 1】 markers
    t = re.sub(r"\[[Ss]ource[^\]]*\]", "", t)
    t = re.sub(r"^#+\s.*$", "", t, flags=re.MULTILINE)  # markdown headings
    t = re.sub(r"[*_`>#]", "", t)
    return " ".join(t.split()).strip()


@dataclass
class RunResult:
    case: EvalCase
    doc_id: str
    answer: str
    route: str
    strategy: str
    strategies_tried: list[str]
    crag_verdict: str
    confidence: float
    retrieved_pids: list[str]
    retrieved_scores: list[float]
    retrieved_titles: list[str]
    latency_ms: int
    stage_ms: dict = field(default_factory=dict)
    error: str = ""


class Engine:
    """Holds the same components document_handler.py wires up."""

    def __init__(self):
        self.embed_model = OpenAIEmbedding(
            api_base="https://openrouter.ai/api/v1",
            api_key=config.OPEN_ROUTER_API_KEY,
            model_name="qwen/qwen3-embedding-8b",
            dimensions=2560,
        )
        Settings.embed_model = self.embed_model
        Settings.llm = get_llm("fast")

        self.async_client = AsyncQdrantClient(url=config.QDRANT_STORE_URL)
        self.sync_client = QdrantClient(url=config.QDRANT_STORE_URL)
        if not self.sync_client.collection_exists(COLLECTION):
            self.sync_client.create_collection(
                collection_name=COLLECTION,
                vectors_config=qmodels.VectorParams(size=2560, distance=qmodels.Distance.COSINE),
            )
        self.vector_store = QdrantVectorStore(
            client=self.sync_client, aclient=self.async_client, collection_name=COLLECTION,
        )
        self.index = VectorStoreIndex(
            nodes=[],
            storage_context=StorageContext.from_defaults(vector_store=self.vector_store),
            aclient=self.async_client,
        )
        self.agent = AgentExecutor(
            index=self.index,
            vector_store=self.vector_store,
            qdrant_client=self.async_client,
            knowledge_graph=None,          # NEO4J_URI is empty -> app runs graph-less
            api_client=APIClient(),
        )
        self.judge_llm = get_llm("reasoning")

    # -- ingestion --------------------------------------------------------
    def ingest(self, case: EvalCase) -> str:
        """Insert a case's candidate passages as one 'document'."""
        doc_id = f"evalset-{uuid.uuid4().hex[:12]}"
        nodes = []
        for p in case.passages:
            nodes.append(TextNode(
                text=p.text,
                metadata={"id": doc_id, "pid": p.pid, "title": p.title,
                          "gold": bool(p.is_gold), "document_name": p.title},
                excluded_embed_metadata_keys=["id", "pid", "gold", "document_name"],
                excluded_llm_metadata_keys=["id", "pid", "gold", "document_name"],
            ))
        self.index.insert_nodes(nodes)
        return doc_id

    def cleanup(self, doc_ids: list[str]):
        if not doc_ids:
            return
        try:
            self.sync_client.delete(
                collection_name=COLLECTION,
                points_selector=qmodels.FilterSelector(filter=qmodels.Filter(
                    must=[qmodels.FieldCondition(key="id", match=qmodels.MatchAny(any=doc_ids))]
                )),
            )
        except Exception as e:
            print(f"[cleanup] failed to delete eval points: {e}")

    # -- run one case through the real agent ------------------------------
    async def run(self, case: EvalCase, doc_id: str) -> RunResult:
        agent = self.agent
        agent._msg_id = None      # disables SSE step emission (no Go API calls)
        agent._sess_id = None
        state = AgentState(question=case.question, document_ids=[doc_id], history=[])
        stage = {}
        t_all = time.perf_counter()
        try:
            t = time.perf_counter()
            await agent._plan(state)                 # real route + retrieval loop
            stage["retrieve"] = int((time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            await agent._crag_evaluate(state)        # real corrective-RAG grade
            stage["grade"] = int((time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            answer = ""
            async for chunk in agent._stream_response(state):
                answer += chunk
            stage["generate"] = int((time.perf_counter() - t) * 1000)

            pids, scores, titles = [], [], []
            for n in state.nodes:
                md = n.node.metadata or {}
                pids.append(md.get("pid", ""))
                titles.append(md.get("title", ""))
                scores.append(float(n.score or 0.0))

            return RunResult(
                case=case, doc_id=doc_id, answer=answer.strip(),
                route=state.route, strategy=state.strategy,
                strategies_tried=list(state.strategies_tried),
                crag_verdict=state.crag_verdict, confidence=state.confidence,
                retrieved_pids=pids, retrieved_scores=scores, retrieved_titles=titles,
                latency_ms=int((time.perf_counter() - t_all) * 1000), stage_ms=stage,
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            return RunResult(
                case=case, doc_id=doc_id, answer="", route=state.route or "error",
                strategy=state.strategy, strategies_tried=list(state.strategies_tried),
                crag_verdict="incorrect", confidence=0.0,
                retrieved_pids=[], retrieved_scores=[], retrieved_titles=[],
                latency_ms=int((time.perf_counter() - t_all) * 1000),
                stage_ms=stage, error=str(e)[:200],
            )

    # -- faithfulness judge (uses the app's own reasoning LLM) ------------
    def faithfulness(self, question: str, answer: str, contexts: list[str]) -> float:
        ctx = "\n\n".join(contexts).strip()
        if not ctx or not answer:
            return 0.0
        prompt = (
            "You are a strict fact-checker. Only the CONTEXT counts as truth.\n\n"
            f"CONTEXT:\n{ctx[:6000]}\n\nQUESTION: {question}\nANSWER: {answer}\n\n"
            "How well is every claim in the ANSWER supported by the CONTEXT? "
            "Reply with ONLY a number from 0.0 (unsupported) to 1.0 (fully supported)."
        )
        try:
            raw = self.judge_llm.complete(prompt).text.strip()
            m = re.search(r"[01](?:\.\d+)?", raw)
            if m:
                return max(0.0, min(1.0, float(m.group())))
        except Exception:
            pass
        return 0.5

    def correctness(self, question: str, answer: str, gold_answers: list[str]) -> float:
        """LLM answer-correctness judge (RAGAS-style): 1.0 correct, 0.5 partial, 0.0 wrong."""
        if not answer:
            return 0.0
        gold = " | ".join(g for g in gold_answers if g)
        prompt = (
            "Compare a model ANSWER to the GOLD answer for a question. Judge only "
            "whether the ANSWER conveys the gold information (ignore extra wording, "
            "formatting, or citations).\n\n"
            f"QUESTION: {question}\nGOLD: {gold}\nANSWER: {answer}\n\n"
            "Reply with ONLY one word: correct, partial, or incorrect."
        )
        try:
            raw = self.judge_llm.complete(prompt).text.strip().lower()
            if "correct" in raw and "incorrect" not in raw:
                return 1.0
            if "partial" in raw:
                return 0.5
            return 0.0
        except Exception:
            return 0.0
