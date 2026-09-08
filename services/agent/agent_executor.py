import re
import time
from typing import AsyncGenerator

from langsmith import traceable
from llama_index.core import VectorStoreIndex
from qdrant_client import AsyncQdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore

from clients.api_client import APIClient
from models.events.message import ChatHistoryMessage
from services.agent.state import AgentState
from services.agent.answer_controls import resolve_focus_strategy
from services.agent.tools import AgentTools
from services.agent.prompts import (
    ABSTAIN_PROMPT,
    CONDENSE_QUESTION_PROMPT,
    ROUTE_PROMPT,
    CRAG_EVAL_PROMPT,
    REFORMULATE_PROMPT,
    STRATEGY_LABELS,
    UPDATE_CHAT_TITLE_PROMPT,
    TITLE_UNCHANGED_CONSTANT
)
from services import instrumentation
from services.retrieval.reranker import Reranker, get_reranker
from services.retrieval.searcher import DocumentSearcher
from services.retrieval.hierarchical_searcher import HierarchicalSearcher
from services.retrieval.raptor_searcher import RaptorSearcher
from services.generation.generator import AnswerGenerator
from services.generation.summarizer import Summarizer
from services.web.web_searcher import WebSearcher
from services.graph.knowledge_graph import KnowledgeGraph
from services.llm_provider import get_llm
import config as _cfg



VALID_ROUTES = ("conversational", "factual", "conceptual", "multi_hop", "comparison", "summarization", "web")
CRAG_VERDICTS = ("correct", "ambiguous", "incorrect")

# the grader sees whole chunks up to a total budget, a mid-chunk cut can flip the verdict
_CRAG_TOTAL_CHARS = 18_000
_CRAG_MAX_CHUNKS = 5

FALLBACK_STRATEGIES = ["hierarchical_search", "hybrid_search", "vector_search", "global_summary", "web_search"]
GRAPH_STRATEGIES = ["hybrid_graph_search", "graph_search"]


class AgentExecutor:
    """agentic rag orchestrator: a reasoning loop that picks retrieval strategies"""

    def __init__(
        self,
        index: VectorStoreIndex,
        vector_store: QdrantVectorStore,
        qdrant_client: AsyncQdrantClient,
        api_client: APIClient,
        knowledge_graph: KnowledgeGraph | None = None,
        reranker: Reranker | None = None,
    ):
        self._msg_id = None
        self._sess_id = None
        self.fast_llm = get_llm("fast")
        self.reasoning_llm = get_llm("reasoning")
        self.generator = AnswerGenerator(llm=get_llm("generation"))
        self.has_graph = knowledge_graph is not None

        self.searcher = DocumentSearcher(index=index, vector_store=vector_store, qdrant_client=qdrant_client)
        self.web_searcher = WebSearcher()

        from llama_index.embeddings.openai import OpenAIEmbedding
        import config as _config
        _embed = OpenAIEmbedding(
            api_base="https://openrouter.ai/api/v1",
            api_key=_config.OPEN_ROUTER_API_KEY,
            model_name="qwen/qwen3-embedding-8b",
            dimensions=2560,
        )
        self.hierarchical_searcher = HierarchicalSearcher(
            qdrant_client=qdrant_client,
            embed_model=_embed,
            searcher=self.searcher,
        )

        # One tree is wired in; with "both" built, RAPTOR is the arm under test.
        self.raptor_searcher = (
            RaptorSearcher(
                qdrant_client=qdrant_client,
                embed_model=_embed,
                searcher=self.searcher,
            )
            if _config.HIERARCHY_MODE in ("raptor", "both") else None
        )
        # `global_summary` needs section summaries in document order, which only the structural tree has.
        self.fallback_strategies = list(FALLBACK_STRATEGIES)
        if self.raptor_searcher:
            self.fallback_strategies[0] = "raptor_search"

        self.summarizer = Summarizer(
            qdrant_client=qdrant_client,
            hierarchical_searcher=self.hierarchical_searcher,
            fast_searcher=self.searcher
        )

        self.reranker = reranker or get_reranker(
            _cfg.RERANKER_BACKEND, _cfg.RERANKER_MODEL
        )

        self.tools = AgentTools(
            searcher=self.searcher,
            web_searcher=self.web_searcher,
            knowledge_graph=knowledge_graph,
            hierarchical_searcher=self.hierarchical_searcher,
            raptor_searcher=self.raptor_searcher,
            summarizer=self.summarizer,
            reranker=self.reranker,
            rerank_top_n=_cfg.RERANKER_TOP_N,
        )
        self.api_client = api_client

    async def run_stream(
        self,
        question: str,
        document_ids: list[str],
        user_id: str,
        history: list[ChatHistoryMessage] | None = None,
        message_id: str | None = None,
        session_id: str | None = None,
        socratic: bool = False,
        retrieval_focus: str = "auto",
        answer_style: str = "standard",
    ) -> tuple[AsyncGenerator[str, None] | None, list[dict]]:
        """
        Main entry point. Returns (stream_generator, citations)
        """
        if answer_style == "standard" and socratic:
            answer_style = "socratic"

        state = AgentState(
            question=question,
            document_ids=document_ids,
            history=history or [],
            socratic=socratic,
            answer_style=answer_style,
        )

        pinned = resolve_focus_strategy(retrieval_focus)
        if pinned:
            state.force_strategy = pinned
            state.strategy_pinned_by = "user"

        # Store for step reporting
        self._msg_id = message_id
        self._sess_id = session_id

        if not document_ids:
            print("> No document ids attached to the session, searching for user docs stored in the DB...")
            await self._emit_step("Looking up your documents")
            stored_user_documents = await self.api_client.get_user_document_ids(user_id)
            document_ids = [doc.id for doc in stored_user_documents]
            print("> Found {} user documents.".format(len(document_ids)))

        state.document_ids = document_ids

        if len(document_ids) == 0:
            await self._emit_step("Searching the web")
            return await self._stream_from_web_search(state)

        await self._emit_step("Analyzing your question")

        # adjusts the state
        await self._plan(state)

        if state.strategy != "direct_answer":
            if not state.nodes:
                if state.rejected_by_crag:
                    print("[Agent] Sources rejected as irrelevant, abstaining")
                    await self._emit_step("No relevant passages found")
                    return self._stream_abstention(state), []

                await self._emit_step("Searching the web")
                return await self._stream_from_web_search(state)

            state.citations = self.generator.build_citations(state.nodes)

        await self._emit_step("Generating response")
        return self._stream_response(state), state.citations
    
    async def update_chat_title(self, curr_title: str, latest_messages: list[ChatHistoryMessage]):
        formatted = "\n".join(f"{m.role.upper()}: {m.content}" for m in latest_messages)
        prompt = UPDATE_CHAT_TITLE_PROMPT.format(
            curr_title=curr_title,
            messages=formatted,
            TITLE_UNCHANGED_CONSTANT=TITLE_UNCHANGED_CONSTANT
        )
        result = (await self.fast_llm.acomplete(prompt)).text.strip()
        
        if result == TITLE_UNCHANGED_CONSTANT or result == curr_title:
            return
        
        await self.api_client.update_chat_title(self._sess_id, result)

    async def _emit_step(self, step: str):
        """Send a pipeline step update to the client via SSE."""
        if self._msg_id and self._sess_id:
            await self.api_client.send_step(
                message_id=self._msg_id,
                session_id=self._sess_id,
                step=step,
            )

    @traceable(name="plan", run_type="chain")
    async def _plan(self, state: AgentState):
        """Route + retrieve. Returns a dict describing the action taken."""
        with instrumentation.stage("condense"):
            await self._condense_question(state)
        with instrumentation.stage("route"):
            await self._route(state)

        if state.strategy == "direct_answer":
            return

        while state.has_budget:
            state.iteration += 1
            print(f"[Agent] Iteration {state.iteration}/{state.max_iterations}, " f"strategy={state.strategy}")

            await self._emit_step(STRATEGY_LABELS.get(state.strategy, "Retrieving context"))
            with instrumentation.stage("retrieve"):
                state.nodes = await self.tools.execute(state.strategy, state)

            state.strategies_tried.append(state.strategy)

            if state.nodes and self._should_grade(state.strategy):
                await self._emit_step("Checking the sources")
                with instrumentation.stage("grade"):
                    await self._crag_evaluate(state)
                print(f"[Agent] CRAG verdict: {state.crag_verdict} "
                      f"(confidence {state.confidence:.2f}) for {state.strategy}")
                if state.crag_verdict == "incorrect":
                    state.rejected_by_crag = True
                    state.nodes = []

            if not state.nodes:
                next_strategy = self._next_strategy(state)
                if next_strategy:
                    state.strategy = next_strategy
                else:
                    await self._emit_step("Reformulating query")
                    with instrumentation.stage("reformulate"):
                        await self._reformulate(state)
                    state.strategy = "hybrid_search"
            else:
                break

    @traceable(name="condense_question", run_type="llm")
    async def _condense_question(self, state: AgentState) -> None:
        """Resolve a follow-up against the conversation; retrieval only ever sees the query text."""
        if not state.history:
            return

        formatted = "\n".join(
            f"{m.role.upper()}: {m.content[:600]}" for m in state.history[-6:]
        )
        try:
            rewritten = (await self.fast_llm.acomplete(
                CONDENSE_QUESTION_PROMPT.format(history=formatted, question=state.question)
            )).text.strip().strip('"')
        except Exception as e:
            print(f"[Agent] Question condensation failed, using it as typed: {e}")
            return

        # A rewrite that lost the question entirely is worse than no rewrite.
        if not rewritten or len(rewritten) > 400:
            return

        if rewritten != state.question:
            print(f"[Agent] Condensed: {state.question!r} -> {rewritten!r}")
        state.standalone_question = rewritten

    @staticmethod
    def _crag_chunks(nodes: list) -> str:
        """render every chunk the generator will see for the grader"""
        parts: list[str] = []
        used = 0
        for node in nodes[:_CRAG_MAX_CHUNKS]:
            text = node.text
            if parts and used + len(text) > _CRAG_TOTAL_CHARS:
                break
            parts.append(f"[Chunk {len(parts) + 1}]\n{text[:_CRAG_TOTAL_CHARS]}")
            used += len(text)
        return "\n\n".join(parts)

    @staticmethod
    def _should_grade(strategy: str) -> bool:
        """summaries aren't graded, they are about the document by definition"""
        return strategy not in ("global_summary", "direct_answer")

    @traceable(name="route", run_type="llm")
    async def _route(self, state: AgentState) -> dict:
        """classify the query and pick the first strategy, a pin overrides it"""
        prompt = ROUTE_PROMPT.format(question=state.question)
        result = (await self.fast_llm.acomplete(prompt)).text.strip().lower()
        route = result if result in VALID_ROUTES else "conceptual"

        if state.force_strategy:
            if route == "conversational":
                state.route = "conversational"
                state.strategy = "direct_answer"
            else:
                state.route = "forced"
                state.strategy = state.force_strategy
            print(f"[Agent] Route: {state.route}, strategy: {state.strategy} "
                  f"(pinned by {state.strategy_pinned_by or 'unknown'})")
            return {"route": state.route, "strategy": state.strategy}

        # With documents attached, search them first; the no-nodes fallback still reaches the web.

        if route == "web" and state.document_ids:
            print("[Agent] Documents attached, overriding 'web' route to 'multi_hop'")
            route = "multi_hop"

        state.route = route
        state.strategy = self.tools.get_strategy_for_route(state.route)
    
        print(f"[Agent] Route: {state.route}, strategy: {state.strategy}")
        return {"route": state.route, "strategy": state.strategy}

    @traceable(name="crag_evaluate", run_type="llm")
    async def _crag_evaluate(self, state: AgentState):
        """Score retrieved chunks for relevance (Corrective RAG)."""
        if not state.nodes:
            state.crag_verdict = "incorrect"
            state.confidence = 0.0
            return

        # don't put reranker scores in the prompt, they're raw logits
        chunks_text = self._crag_chunks(state.nodes)
        prompt = CRAG_EVAL_PROMPT.format(
            question=state.current_query,
            chunks=chunks_text,
        )

        try:
            result = (await self.reasoning_llm.acomplete(prompt)).text.strip().lower()
            state.crag_verdict = "ambiguous"
            for verdict in ("incorrect", "ambiguous", "correct"):
                if re.search(rf"\b{verdict}\b", result):
                    state.crag_verdict = verdict
                    break
        except Exception as e:
            print(f"[Agent] CRAG evaluation failed: {e}")
            # grader failed: fall back to the reranker score, rrf ranks carry no relevance
            scored = [n for n in state.nodes if n.node.metadata.get("rerank_score") is not None]
            if not scored:
                state.crag_verdict = "ambiguous"
            else:
                best = max(n.node.metadata["rerank_score"] for n in scored)
                normalised = best if 0.0 <= best <= 1.0 else 1.0 / (1.0 + pow(2.718281828, -best))
                if normalised >= 0.5:
                    state.crag_verdict = "correct"
                elif normalised >= 0.05:
                    state.crag_verdict = "ambiguous"
                else:
                    state.crag_verdict = "incorrect"

        # Confidence: based on CRAG verdict (the LLM evaluation is the real signal)
        verdict_confidence = {"correct": 0.9, "ambiguous": 0.5, "incorrect": 0.1}
        state.confidence = verdict_confidence.get(state.crag_verdict, 0.5)

    @traceable(name="reformulate", run_type="llm")
    async def _reformulate(self, state: AgentState):
        """Rewrite the query for better retrieval."""
        prompt = REFORMULATE_PROMPT.format(
            question=state.current_query,
        )
        try:
            new_query = (await self.fast_llm.acomplete(prompt)).text.strip()
            if new_query and new_query != state.current_query:
                state.reformulated_queries.append(new_query)
                print(f"[Agent] Reformulated query")
        except Exception as e:
            print(f"[Agent] Reformulation failed: {e}")

    async def _stream_abstention(self, state: AgentState) -> AsyncGenerator[str, None]:
        """Tell the user the documents do not cover the question, in their language."""
        prompt = ABSTAIN_PROMPT.format(question=state.question)
        try:
            response = await self.generator.llm.astream_complete(prompt)
            async for chunk in response:
                if chunk.delta:
                    yield chunk.delta
        except Exception as e:
            print(f"[Agent] Abstention generation failed: {e}")
            yield "I couldn't find anything about that in your documents."

    async def _stream_from_web_search(self, state: AgentState) -> tuple[AsyncGenerator[str, None] | None, list[dict]]:
        print(f"[Agent] Falling back to web search for: {state.current_query[:80]}")
        nodes, citations = await self.web_searcher.search(state.current_query)

        state.nodes = nodes
        state.citations = citations

        stream = self._stream_response(state)
        return stream, state.citations

    def _next_strategy(self, state: AgentState) -> str | None:
        """Return next untried strategy, or None."""
        strategies = getattr(self, "fallback_strategies", FALLBACK_STRATEGIES).copy()
        if self.has_graph:
            strategies.extend(GRAPH_STRATEGIES)
        for s in strategies:
            if s not in state.strategies_tried:
                return s
        return None

    async def _stream_response(self, state: AgentState) -> AsyncGenerator[str, None]:
        """Generate answer, collecting text for self-RAG check after streaming."""
        print("> Streaming response...")
        selected = self.generator.select_source_nodes(state.nodes)
        instrumentation.note_context(
            chars=sum(len(n.text) for n in selected),
            nodes=len(selected),
        )

        full_text = ""
        _gen_started = time.perf_counter()
        async for chunk in self.generator.generate_stream(
            question=state.question,
            nodes=state.nodes,
            history=state.history,
            style=state.answer_style or "standard",
            socratic=state.socratic,
        ):
            instrumentation.mark_first_token()
            full_text += chunk
            yield chunk
        instrumentation.record_stage("generate", (time.perf_counter() - _gen_started) * 1000)