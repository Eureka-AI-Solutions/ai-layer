from typing import AsyncGenerator

from langsmith import traceable
from llama_index.core import VectorStoreIndex
from qdrant_client import AsyncQdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore

from clients.api_client import APIClient
from models.events.message import ChatHistoryMessage
from services.agent.state import AgentState
from services.agent.tools import AgentTools
from services.agent.prompts import (
    ROUTE_PROMPT,
    CRAG_EVAL_PROMPT,
    REFORMULATE_PROMPT,
    UPDATE_CHAT_TITLE_PROMPT,
    TITLE_UNCHANGED_CONSTANT
)
from services.retrieval.searcher import DocumentSearcher
from services.retrieval.hierarchical_searcher import HierarchicalSearcher
from services.generation.generator import AnswerGenerator
from services.generation.summarizer import MapReduceSummarizer
from services.web.web_searcher import WebSearcher
from services.graph.knowledge_graph import KnowledgeGraph
from services.llm_provider import get_llm


VALID_ROUTES = ("factual", "conceptual", "multi_hop", "comparison", "global_summary", "out_of_scope", "web")
CRAG_VERDICTS = ("correct", "ambiguous", "incorrect")

# Strategy fallback order - hierarchical first, then progressively broader
FALLBACK_STRATEGIES = ["hierarchical_search", "hybrid_search", "vector_search", "web"]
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

        self.tools = AgentTools(
            searcher=self.searcher,
            web_searcher=self.web_searcher,
            knowledge_graph=knowledge_graph,
            hierarchical_searcher=self.hierarchical_searcher,
        )
        self.summarizer = MapReduceSummarizer(qdrant_client=qdrant_client, hierarchical_searcher=self.hierarchical_searcher)
        self.api_client = api_client

    async def run_stream(
        self,
        question: str,
        document_ids: list[str],
        user_id: str,
        history: list[ChatHistoryMessage] | None = None,
        message_id: str | None = None,
        session_id: str | None = None,
    ) -> tuple[AsyncGenerator[str, None] | None, list[dict]]:
        """
        Main entry point. Returns (stream_generator, citations)
        """

        state = AgentState(
            question=question,
            document_ids=document_ids,
            history=history or [],
        )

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
        plan = await self._plan(state)

        if plan["action"] == "web":
            await self._emit_step("Searching the web")
            return await self._stream_from_web_search(state)

        if plan["action"] == "global_summary":
            await self._emit_step("Summarizing documents")
            return await self._handle_global_summary(state)

        if not state.nodes:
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
        print("LATEST MESSAGES: ", latest_messages)
        print("RESULT OF UPDATING CHAT TITLE", result)
        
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
    async def _plan(self, state: AgentState) -> dict:
        """Route + retrieve. Returns a dict describing the action taken."""
        await self._route(state)

        if state.route in ("out_of_scope", "web_search"):
            return {"action": "web", "route": state.route}

        if state.route == "global_summary":
            return {"action": "global_summary", "route": state.route}

        strategy_labels = {
            "vector_search": "Searching documents",
            "hybrid_search": "Running hybrid search",
            "graph_search": "Searching knowledge graph",
            "hybrid_graph_search": "Searching documents and knowledge graph",
            "hierarchical_search": "Scanning document structure",
        }

        while state.has_budget:
            state.iteration += 1
            print(f"[Agent] Iteration {state.iteration}/{state.max_iterations}, "
                  f"strategy={state.strategy}, query={state.current_query[:80]}")

            if state.strategy == "web_search":
                return {"action": "web", "route": state.route}

            await self._emit_step(strategy_labels.get(state.strategy, "Retrieving context"))
            nodes = await self.tools.execute(state.strategy, state)
            state.nodes = nodes
            state.strategies_tried.append(state.strategy)

            if not nodes:
                next_strategy = self._next_strategy(state)
                if next_strategy:
                    state.strategy = next_strategy
                else:
                    await self._emit_step("Reformulating query")
                    await self._reformulate(state)
                    state.strategy = "hybrid_search"
            else:
                break

        return {
            "action": "generate",
            "route": state.route,
            "strategy": state.strategy,
            "strategies_tried": state.strategies_tried,
            "nodes_retrieved": len(state.nodes),
            "retrieval_depth": state.retrieval_depth,
        }

    @traceable(name="route", run_type="llm")
    async def _route(self, state: AgentState) -> dict:
        """classify the query and pick the first strategy, a pin overrides it"""
        prompt = ROUTE_PROMPT.format(question=state.question)
        result = (await self.fast_llm.acomplete(prompt)).text.strip().lower()
        state.route = result if result in VALID_ROUTES else "conceptual"
        state.strategy = self.tools.get_strategy_for_route(state.route)
        print(f"[Agent] Route: {state.route}, strategy: {state.strategy}")
        return {"route": state.route, "strategy": state.strategy}

    @traceable(name="global_summary", run_type="chain")
    async def _handle_global_summary(
        self, state: AgentState
    ) -> tuple[AsyncGenerator[str, None], list[dict]]:
        """Map-reduce summarization path."""
        print(f"[Agent] Global summary for {len(state.document_ids)} document(s)")

        # Try hierarchy first
        stream = await self.summarizer.summarize_from_hierarchy(
            document_ids=state.document_ids,
        )

        # Build citations from a small sample (don't fetch all chunks for hierarchy path)
        sample_nodes = await self.searcher.fast_search(state.question, state.document_ids)
        doc_name = "Document"
        citations = []
        seen: set[str] = set()
        for i, node in enumerate(sample_nodes[:5]):
            n = node.node if hasattr(node, "node") else node
            meta = getattr(n, "metadata", {})
            doc_id = meta.get("id", "")
            if doc_id in seen:
                continue
            seen.add(doc_id)
            doc_name = meta.get("name", doc_name)
            citations.append({
                "document_id": doc_id,
                "document_name": doc_name,
                "chunk_content": getattr(n, "text", "")[:500],
                "chunk_index": i,
                "total_chunks": len(sample_nodes),
                "relevance_score": node.score or 1.0,
                "position": i,
            })

        # If hierarchy miss, re-run with actual nodes for map-reduce
        if stream is None:
            all_nodes = await self.searcher.fetch_all_nodes(state.document_ids)
            if not all_nodes:
                async def no_content():
                    yield "No content found for the selected document(s)."
                return no_content(), []
            print(f"[Agent] Map-reduce fallback over {len(all_nodes)} chunks for '{doc_name}'")
            stream = self.summarizer.summarize_stream(all_nodes, doc_name)

        async def stream_response():
            full_text = ""
            async for chunk in stream:
                full_text += chunk
                yield chunk

        return stream_response(), citations

    @traceable(name="crag_evaluate", run_type="llm")
    async def _crag_evaluate(self, state: AgentState):
        """Score retrieved chunks for relevance (Corrective RAG)."""
        if not state.nodes:
            state.crag_verdict = "incorrect"
            state.confidence = 0.0
            return

        # don't put reranker scores in the prompt, they're raw logits
        chunks_text = "\n\n".join(
            f"[Chunk {i+1}]\n{n.text[:400]}"
            for i, n in enumerate(state.nodes[:5])
        )
        prompt = CRAG_EVAL_PROMPT.format(
            question=state.current_query,
            chunks=chunks_text,
        )

        try:
            result = self.reasoning_llm.complete(prompt).text.strip().lower()
            # Extract just the verdict word - LLM sometimes adds explanation
            for v in CRAG_VERDICTS:
                if v in result:
                    state.crag_verdict = v
                    break
            else:
                state.crag_verdict = "ambiguous"
        except Exception as e:
            print(f"[Agent] CRAG evaluation failed: {e}")
            avg_score = sum(n.score or 0 for n in state.nodes) / len(state.nodes)
            if avg_score > 0:
                state.crag_verdict = "correct"
            elif avg_score > -5:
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
            new_query = self.fast_llm.complete(prompt).text.strip()
            if new_query and new_query != state.current_query:
                state.reformulated_queries.append(new_query)
                print(f"[Agent] Reformulated: {new_query[:80]}")
        except Exception as e:
            print(f"[Agent] Reformulation failed: {e}")

    async def _stream_from_web_search(self, state: AgentState) -> tuple[AsyncGenerator[str, None] | None, list[dict]]:
        print(f"[Agent] Falling back to web search for: {state.current_query[:80]}")
        nodes, citations = await self.web_searcher.search(state.current_query)

        state.nodes = nodes
        state.citations = citations

        stream = self._stream_response(state)
        return stream, state.citations

    def _next_strategy(self, state: AgentState) -> str | None:
        """Return next untried strategy, or None."""
        strategies = FALLBACK_STRATEGIES.copy()
        if self.has_graph:
            strategies.extend(GRAPH_STRATEGIES)
        for s in strategies:
            if s not in state.strategies_tried:
                return s
        return None

    async def _stream_response(self, state: AgentState) -> AsyncGenerator[str, None]:
        """Generate answer, collecting text for self-RAG check after streaming."""
        print("> Streaming response...")
        full_text = ""
        async for chunk in self.generator.generate_stream(
            question=state.question,
            nodes=state.nodes,
            history=state.history,
        ):
            full_text += chunk
            yield chunk