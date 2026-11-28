import re
import time
import traceback
from typing import AsyncGenerator

from langsmith import traceable
from llama_index.core import VectorStoreIndex
from qdrant_client import AsyncQdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore

from clients.api_client import APIClient
from models.events.message import ChatHistoryMessage, RetrievalSettings
from services.agent.state import AgentState
from services.agent.answer_controls import RETRIEVAL_FOCUS, resolve_focus_strategy, resolve_settings
from services.agent.batch import run_batch, split_questions
from services.agent.tools import AgentTools
from services.agent.prompts import (
    ABSTAIN_PROMPT,
    CONDENSE_QUESTION_PROMPT,
    DECOMPOSE_PROMPT,
    ROUTE_PROMPT,
    CRAG_EVAL_PROMPT,
    REFORMULATE_PROMPT,
    STRATEGY_LABELS,
    UPDATE_CHAT_TITLE_PROMPT,
    TITLE_UNCHANGED_CONSTANT
)
from services import instrumentation
from services.retrieval.query_embeddings import QueryEmbeddings
from services.retrieval.reranker import Reranker, get_reranker
from services.retrieval.searcher import DocumentSearcher
from services.retrieval.hierarchical_searcher import HierarchicalSearcher
from services.retrieval.raptor_searcher import RaptorSearcher
from services.generation.generator import AnswerGenerator
from services.generation.summarizer import Summarizer
from services.web.web_searcher import WebSearcher
from services.graph.knowledge_graph import KnowledgeGraph
from services.llm_provider import get_llm
from services.utils import dominant_script
import config as _cfg


VALID_ROUTES = ("conversational", "factual", "conceptual", "multi_hop", "comparison", "summarization", "web")
POSITIONS = ("start", "end")
CRAG_VERDICTS = ("correct", "ambiguous", "incorrect")

# the grader sees whole chunks up to a total budget, a mid-chunk cut can flip the verdict
_CRAG_TOTAL_CHARS = 18_000
_CRAG_MAX_CHUNKS = 12
# each passage is shown as its opening plus windows around the question's terms
_CRAG_WINDOWS = 2
_CRAG_STEM_CHARS = 5
_CRAG_MIN_CHARS = 600

# fallback ladder: configured tree first, then broader. only graded strategies belong here
MAX_TRACE_STEPS = 6
MAX_SUB_QUERIES = 3
DECOMPOSED_ROUTES = ("multi_hop", "comparison")
POSITIONAL_ROUTES = ("comparison", "summarization", "conceptual", "multi_hop")
TREE_STRATEGIES = ("hierarchical_search", "raptor_search")
FALLBACK_STRATEGIES = ["hierarchical_search", "hybrid_search", "vector_search"]
GRAPH_STRATEGIES = ["hybrid_graph_search", "graph_search"]
MULTI_QUERY_STRATEGIES = ("vector_search", "hybrid_search", "hybrid_graph_search")


def _script(text: str) -> str:
    return dominant_script(text)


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
        self.fast_llm = get_llm("fast")
        self.reasoning_llm = get_llm("reasoning")
        self.grader_llm = get_llm(_cfg.LLM_GRADER_PRESET)
        self.generator = AnswerGenerator(llm=get_llm("generation"))
        self.has_graph = knowledge_graph is not None

        self.searcher = DocumentSearcher(index=index, vector_store=vector_store, qdrant_client=qdrant_client)
        self.web_searcher = WebSearcher()

        from llama_index.embeddings.openai import OpenAIEmbedding
        import config as _config
        _embed = OpenAIEmbedding(
            api_base="https://openrouter.ai/api/v1",
            api_key=_config.OPEN_ROUTER_API_KEY,
            model_name=_config.EMBEDDING_MODEL,
            dimensions=_config.EMBEDDING_DIMENSIONS,
        )
        self.embed_model = _embed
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
        retrieval_settings: RetrievalSettings | None = None,
        state_out: list[AgentState] | None = None,
    ) -> tuple[AsyncGenerator[str, None] | None, list[dict]]:
        """
        Main entry point. Returns (stream_generator, citations)
        """
        if answer_style == "standard" and socratic:
            answer_style = "socratic"

        # The Go API appends the current message to `history`; prior turns must mean prior.
        if history and history[-1].role == "user" and history[-1].content == question:
            history = history[:-1]

        state = AgentState(
            question=question,
            document_ids=document_ids,
            history=history or [],
            socratic=socratic,
            answer_style=answer_style,
            message_id=message_id,
            session_id=session_id,
            settings=resolve_settings(retrieval_settings),
            retrieval_focus=retrieval_focus if retrieval_focus in RETRIEVAL_FOCUS else "auto",
        )
        state.embeddings = QueryEmbeddings(self.embed_model)
        if state_out is not None:
            state_out.append(state)

        pinned = resolve_focus_strategy(retrieval_focus)
        if pinned:
            state.force_strategy = pinned
            state.strategy_pinned_by = "user"

        if not document_ids:
            print("> No document ids attached to the session, searching for user docs stored in the DB...")
            await self._emit_step(state, "Looking up your documents")
            stored_user_documents = await self.api_client.get_user_document_ids(user_id)
            document_ids = [doc.id for doc in stored_user_documents]
            print("> Found {} user documents.".format(len(document_ids)))

        state.document_ids = document_ids

        await self._emit_step(state, "Analyzing your question")

        if len(document_ids) == 0:
            with instrumentation.stage("condense"):
                await self._condense_question(state)
            with instrumentation.stage("route"):
                await self._route(state)
            if state.strategy == "direct_answer":
                await self._emit_step(state, "Generating response")
                return self._stream_response(state), []
            await self._emit_step(state, "Searching the web")
            return await self._stream_from_web_search(state)

        questions = split_questions(question)
        if questions:
            await self._emit_step(state, f"Answering {len(questions)} questions")
            return await run_batch(self, state, questions)

        # adjusts the state
        await self._plan(state)

        if state.strategy != "direct_answer":
            if not state.nodes:
                if state.rejected_by_crag:
                    print("[Agent] Sources rejected as irrelevant, abstaining")
                    await self._emit_step(state, "No relevant passages found")
                    return self._abstain(state)

                await self._emit_step(state, "Searching the web")
                return await self._stream_from_web_search(state)

            state.citations = self.generator.build_citations(state.nodes, self._top_n(state))

        await self._emit_step(state, "Generating response")
        return self._stream_response(state), state.citations
    
    async def update_chat_title(self, session_id: str, curr_title: str, latest_messages: list[ChatHistoryMessage]):
        formatted = "\n".join(f"{m.role.upper()}: {m.content}" for m in latest_messages)
        prompt = UPDATE_CHAT_TITLE_PROMPT.format(
            curr_title=curr_title,
            messages=formatted,
            TITLE_UNCHANGED_CONSTANT=TITLE_UNCHANGED_CONSTANT
        )
        result = (await self.fast_llm.acomplete(prompt)).text.strip()
        
        if result == TITLE_UNCHANGED_CONSTANT or result == curr_title:
            return
        
        await self.api_client.update_chat_title(session_id, result)

    async def _emit_step(self, state: AgentState, step: str):
        """Send a pipeline step update to the client via SSE."""
        if state.message_id and state.session_id:
            await self.api_client.send_step(
                message_id=state.message_id,
                session_id=state.session_id,
                step=step,
            )

    @traceable(name="plan", run_type="chain")
    async def _plan(self, state: AgentState):
        """Route + retrieve. Returns a dict describing the action taken."""
        # the embedding only needs the text, so it overlaps the route call
        if state.embeddings and not state.history:
            state.embeddings.prefetch([state.question])
        with instrumentation.stage("condense"):
            await self._condense_question(state)
        if state.embeddings and state.history:
            state.embeddings.prefetch([state.current_query])
        with instrumentation.stage("route"):
            await self._route(state)

        if state.strategy == "direct_answer":
            return

        if state.route in DECOMPOSED_ROUTES:
            with instrumentation.stage("decompose"):
                await self._decompose(state)
            if state.embeddings:
                state.embeddings.prefetch(state.sub_queries)

        while state.has_budget:
            state.iteration += 1
            print(f"[Agent] Iteration {state.iteration}/{state.max_iterations}, " f"strategy={state.strategy}")

            await self._emit_step(state, STRATEGY_LABELS.get(state.strategy, "Retrieving context"))
            step_started = time.perf_counter()
            query = state.current_query
            with instrumentation.stage("retrieve"):
                try:
                    state.nodes = await self.tools.execute(state.strategy, state)
                except Exception as e:
                    # a failing strategy counts as empty so the ladder moves on
                    print(f"[Agent] {state.strategy} failed ({type(e).__name__}: {e}); treating as no results")
                    traceback.print_exc()
                    state.nodes = []

            state.strategies_tried.append(state.strategy)
            crag = None

            # Corrective RAG: similar is not the same as relevant; irrelevant context counts as none.
            if state.nodes and self._should_grade(state.strategy) and self._relevance_check_on(state):
                await self._emit_step(state, "Checking the sources")
                with instrumentation.stage("grade"):
                    await self._crag_evaluate(state)
                print(f"[Agent] CRAG verdict: {state.crag_verdict} "
                      f"(confidence {state.confidence:.2f}) for {state.strategy}")
                crag = {"verdict": state.crag_verdict, "confidence": state.confidence}

            # record the step before a rejection empties nodes
            self._record_step(state, query, crag, step_started)

            if crag and state.crag_verdict == "incorrect":
                state.rejected_by_crag = True
                state.nodes = []

            if not state.nodes:
                next_strategy = self._next_strategy(state)
                if next_strategy:
                    state.strategy = next_strategy
                else:
                    await self._emit_step(state, "Reformulating query")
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
        if _script(rewritten) != _script(state.question):
            print(f"[Agent] Condensed question changed script, using it as typed: {rewritten!r}")
            return

        if rewritten != state.question:
            print(f"[Agent] Condensed: {state.question!r} -> {rewritten!r}")
        state.standalone_question = rewritten

    @staticmethod
    def _crag_chunks(nodes: list, query: str = "") -> str:
        """render every chunk the generator will see for the grader"""
        chosen = nodes[:_CRAG_MAX_CHUNKS]
        if not chosen:
            return ""
        stems = {w[:_CRAG_STEM_CHARS] for w in re.findall(r"[^\W\d_]+", (query or "").lower()) if len(w) >= 4}
        allowance = max(_CRAG_MIN_CHARS, _CRAG_TOTAL_CHARS // len(chosen))
        parts = [f"[Chunk {i}]\n{AgentExecutor._crag_excerpt(node.text or '', stems, allowance)}" for i, node in enumerate(chosen, 1)]
        return "\n\n".join(parts)

    @staticmethod
    def _crag_excerpt(text: str, stems: set[str], allowance: int) -> str:
        if len(text) <= allowance:
            return text
        head_len = allowance // 3
        head = text[:head_len]
        if not stems:
            return head
        lowered = text.lower()
        hits = sorted({m.start() for s in stems for m in re.finditer(re.escape(s), lowered) if m.start() >= head_len})
        window = (allowance - head_len) // _CRAG_WINDOWS
        windows: list[tuple[int, int]] = []
        for h in hits:
            lo, hi = max(head_len, h - window // 4), min(len(text), h - window // 4 + window)
            if windows and lo <= windows[-1][1]:
                continue
            windows.append((lo, hi))
            if len(windows) == _CRAG_WINDOWS:
                break
        pieces = [head] + [text[lo:hi] for lo, hi in windows]
        return " [...] ".join(p.strip() for p in pieces)

    @staticmethod
    def _generation_llm(state: AgentState):
        model = state.settings.generation_model if state.settings else None
        return get_llm("generation", model=model) if model else None

    def _top_n(self, state: AgentState) -> int | None:
        base = state.settings.top_n if state.settings else None
        if state.passage_cap and base:
            return max(base, state.passage_cap)
        return base

    def _kept(self, state: AgentState) -> int:
        return len(self.generator.select_source_nodes(state.nodes, top_n=self._top_n(state)))

    def _record_step(self, state: AgentState, query: str, crag: dict | None, started: float) -> None:
        if len(state.steps) >= MAX_TRACE_STEPS:
            return
        state.steps.append({
            "strategy": state.strategy,
            "query": query,
            "depth": state.retrieval_depth if state.strategy in TREE_STRATEGIES else "",
            "candidates": self.tools.candidates_for(state.strategy, state),
            "kept": self._kept(state),
            "crag": crag,
            "ms": int((time.perf_counter() - started) * 1000),
            "queries": list(state.sub_queries) if state.strategy in MULTI_QUERY_STRATEGIES else [],
            "coverage": list(state.coverage) if state.strategy == "global_summary" else [],
        })

    @staticmethod
    def _relevance_check_on(state: AgentState) -> bool:
        return state.settings is None or state.settings.relevance_check

    @staticmethod
    def _should_grade(strategy: str) -> bool:
        """summaries aren't graded, they are about the document by definition"""
        return strategy not in ("global_summary", "direct_answer")

    @traceable(name="route", run_type="llm")
    async def _route(self, state: AgentState) -> dict:
        """classify the query and pick the first strategy, a pin overrides it"""
        prompt = ROUTE_PROMPT.format(question=state.current_query)
        tokens = (await self.fast_llm.acomplete(prompt)).text.strip().lower().replace(",", " ").split()
        route = tokens[0] if tokens and tokens[0] in VALID_ROUTES else "conceptual"
        state.position = tokens[1] if len(tokens) > 1 and tokens[1] in POSITIONS else ""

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
        if route in POSITIONAL_ROUTES and state.position:
            state.strategy = "global_summary"
    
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
        chunks_text = self._crag_chunks(state.nodes, state.current_query)
        prompt = CRAG_EVAL_PROMPT.format(
            question=state.current_query,
            chunks=chunks_text,
        )

        try:
            result = (await self.grader_llm.acomplete(prompt)).text.strip().lower()
            # Word-bounded, "incorrect" first: "correct" is a substring of "incorrect".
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

    @traceable(name="decompose", run_type="llm")
    async def _decompose(self, state: AgentState) -> None:
        try:
            raw = (await self.fast_llm.acomplete(DECOMPOSE_PROMPT.format(question=state.current_query))).text
        except Exception as e:
            print(f"[Agent] Decomposition failed: {e}")
            return
        script = _script(state.current_query)
        seen = {state.current_query.strip().lower()}
        queries = []
        for line in raw.splitlines():
            q = line.strip().lstrip("-*0123456789.) ").strip().strip('"')
            if not q or len(q) > 300 or q.lower() in seen or _script(q) != script:
                continue
            seen.add(q.lower())
            queries.append(q)
        state.sub_queries = queries[:MAX_SUB_QUERIES]
        if state.sub_queries:
            print(f"[Agent] Sub-queries: {state.sub_queries}")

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
        query = state.current_query
        started = time.perf_counter()
        nodes, citations = await self.web_searcher.search(query)

        state.nodes = nodes
        state.citations = citations
        state.strategy = "web_search"
        self._record_step(state, query, None, started)

        if not nodes:
            print("[Agent] Web search returned nothing, abstaining")
            await self._emit_step(state, "No sources found")
            return self._abstain(state)

        stream = self._stream_response(state)
        return stream, state.citations

    def _abstain(self, state: AgentState) -> tuple[AsyncGenerator[str, None], list[dict]]:
        state.abstained = True
        state.nodes = []
        state.citations = []
        return self._stream_abstention(state), []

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
        selected = self.generator.select_source_nodes(state.nodes, top_n=self._top_n(state))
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
            temperature=state.settings.temperature if state.settings else None,
            top_n=self._top_n(state),
            llm=self._generation_llm(state),
        ):
            instrumentation.mark_first_token()
            full_text += chunk
            yield chunk
        instrumentation.record_stage("generate", (time.perf_counter() - _gen_started) * 1000)