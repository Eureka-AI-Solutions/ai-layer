"""
Tools the agent can invoke. Each tool is a retrieval strategy
that returns NodeWithScore results.
"""

import time

from langsmith import traceable
from llama_index.core.schema import NodeWithScore

from services.generation.summarizer import Summarizer
from services.retrieval.reranker import Reranker
from services.retrieval.searcher import DocumentSearcher
from services.retrieval.hierarchical_searcher import HierarchicalSearcher
from services.retrieval.raptor_searcher import RaptorSearcher
from services.graph.graph_retriever import GraphRetriever
from services.graph.knowledge_graph import KnowledgeGraph
from services import instrumentation
from services.agent.state import AgentState
from services.web.web_searcher import WebSearcher


PER_DOCUMENT_ROUTES = ("comparison", "multi_hop", "summarization")


def keep_dense_top(ranked: list[NodeWithScore], candidates: list[NodeWithScore], top_n: int) -> list[NodeWithScore]:
    """reranked top-n plus any dense top-n hit the reranker dropped"""
    kept = {n.node.node_id for n in ranked}
    extra = [n for n in candidates if n.node.node_id not in kept and (n.node.metadata.get("dense_rank") or 10**9) <= top_n]
    extra.sort(key=lambda n: n.node.metadata["dense_rank"])
    for n in extra:
        n.node.metadata["selection"] = "dense"
    # extras go after the reranker's best half, so the budget cut drops weak reranked passages first
    head = max(1, top_n // 2)
    return list(ranked[:head]) + extra + list(ranked[head:])


class AgentTools:
    """Wraps retrieval strategies as callable tools for the agent."""

    def __init__(
        self,
        searcher: DocumentSearcher,
        web_searcher: WebSearcher,
        summarizer: Summarizer,
        knowledge_graph: KnowledgeGraph | None = None,
        hierarchical_searcher: HierarchicalSearcher | None = None,
        raptor_searcher: RaptorSearcher | None = None,
        reranker: Reranker | None = None,
        rerank_top_n: int = 6,
    ):
        self.searcher = searcher
        self.web_searcher = web_searcher
        self.graph_retriever = GraphRetriever(knowledge_graph) if knowledge_graph else None
        self.hierarchical_searcher = hierarchical_searcher
        # None unless HIERARCHY_MODE selects RAPTOR; then "raptor_search" is never chosen.
        self.raptor_searcher = raptor_searcher
        self.summarizer = summarizer
        # Injected; a disabled reranker is a pass-through Reranker, never None.
        self.reranker = reranker or Reranker(backend="off")
        self.rerank_top_n = rerank_top_n

    def top_n_for(self, state: AgentState) -> int:
        return state.settings.top_n if state.settings else self.rerank_top_n

    def raptor_pool_for(self, state: AgentState) -> int:
        return max(4 * self.top_n_for(state), 24)

    def candidates_for(self, strategy: str, state: AgentState) -> int | None:
        if strategy == "raptor_search":
            return self.raptor_pool_for(state)
        if strategy in ("vector_search", "hybrid_search", "hybrid_graph_search") and state.settings:
            return state.settings.candidates
        return None

    @staticmethod
    def _pool_kwargs(state: AgentState) -> dict:
        return {"top_k": state.settings.candidates} if state.settings else {}

    async def _rerank(
        self, state: AgentState, nodes: list[NodeWithScore], top_n: int | None = None
    ) -> list[NodeWithScore]:
        top_n = top_n or self.top_n_for(state)
        if state.settings and not state.settings.rerank:
            return sorted(nodes, key=lambda n: n.score or 0.0, reverse=True)[:top_n]
        started = time.perf_counter()
        try:
            return await self.reranker.rerank(state.current_query, nodes, top_n)
        finally:
            instrumentation.record_rerank((time.perf_counter() - started) * 1000)

    async def vector_search(self, state: AgentState) -> list[NodeWithScore]:
        return await self._search(state, self.searcher.fast_search)

    async def hybrid_search(self, state: AgentState) -> list[NodeWithScore]:
        return await self._search(state, self.searcher.hybrid_search)

    def _document_groups(self, state: AgentState) -> list[list[str]]:
        if len(state.document_ids) > 1 and state.route in PER_DOCUMENT_ROUTES:
            return [[d] for d in state.document_ids]
        return [list(state.document_ids)]

    async def _search(self, state: AgentState, search) -> list[NodeWithScore]:
        groups = self._document_groups(state)
        queries = [state.current_query, *state.sub_queries]
        pool = state.settings.candidates if state.settings else None
        if pool and len(groups) > 1:
            pool = max(pool // len(groups), 6)
        kwargs = {"top_k": pool} if pool else {}
        top_n = self.top_n_for(state)
        per_group = max(top_n // len(groups), 2) if len(groups) > 1 else top_n

        out: list[NodeWithScore] = []
        for group in groups:
            merged: dict[str, NodeWithScore] = {}
            for query in queries:
                for node in await search(query, group, **kwargs):
                    key = node.node.node_id
                    if key not in merged or (node.score or 0.0) > (merged[key].score or 0.0):
                        merged[key] = node
            ranked = await self._rerank(state, list(merged.values()), top_n=per_group)
            out.extend(keep_dense_top(ranked, list(merged.values()), per_group))
        if len(out) > top_n:
            state.passage_cap = len(out)
        return out

    async def graph_search(self, state: AgentState) -> list[NodeWithScore]:
        """Search the knowledge graph for entity relationships."""
        if not self.graph_retriever:
            return []
        return await self.graph_retriever.retrieve(state.current_query, state.document_ids)

    async def hybrid_graph_search(self, state: AgentState) -> list[NodeWithScore]:
        """Combine hybrid text search with graph search for richer context."""
        text_nodes = await self.hybrid_search(state)
        graph_nodes = await self.graph_search(state)

        # Merge: text nodes first, then graph context
        seen_ids = {n.node.metadata.get("id") for n in text_nodes}
        for gn in graph_nodes:
            gid = gn.node.metadata.get("id")
            if gid not in seen_ids:
                text_nodes.append(gn)
                seen_ids.add(gid)

        return text_nodes

    async def hierarchical_search(self, state: AgentState) -> list[NodeWithScore]:
        """3-step hierarchical search: doc summaries -> section summaries -> chunks if needed"""
        if not self.hierarchical_searcher:
            return await self.hybrid_search(state)

        nodes, depth = await self.hierarchical_searcher.search(
            state.current_query, state.document_ids
        )
        state.retrieval_depth = depth

        if not nodes:
            # No hierarchy data yet - fall back to hybrid
            return await self.hybrid_search(state)

        # rerank chunks only, summary nodes are one per section already
        if depth == "chunks":
            return await self._rerank(state, nodes)
        return nodes

    async def raptor_search(self, state: AgentState) -> list[NodeWithScore]:
        """collapsed-tree retrieval: one query across leaves and every summary level"""
        if not self.raptor_searcher:
            return await self.hybrid_search(state)

        nodes, depth = await self.raptor_searcher.search(
            state.current_query,
            state.document_ids,
            top_k=self.raptor_pool_for(state),
        )
        state.retrieval_depth = depth

        if not nodes:
            return await self.hybrid_search(state)
        return await self._rerank(state, nodes)

    async def web_search(self, state: AgentState) -> list[NodeWithScore]:
        nodes, _ = await self.web_searcher.search(state.current_query)
        return nodes
    
    async def summarization(self, state: AgentState) -> list[NodeWithScore]:
        nodes, _ = await self.summarizer.handle_global_summary(state)
        return nodes

    def get_strategy_for_route(self, route: str) -> str:
        """Map a route classification to an initial retrieval strategy."""
        if route == "conversational":
            return "direct_answer"
        if route == "factual":
            return "hybrid_search"
        if route == "web":
            return "web_search"
        if route == "summarization":
            return "global_summary"
        if route == "conceptual":
            # Exactly one tree is wired in per run.
            if self.raptor_searcher:
                return "raptor_search"
            if self.hierarchical_searcher:
                return "hierarchical_search"
        return "hybrid_search"

    @traceable(name="tool_execute", run_type="retriever")
    async def execute(self, strategy: str, state: AgentState) -> list[NodeWithScore]:
        """Execute a named strategy."""
        fn = {
            "vector_search": self.vector_search,
            "hybrid_search": self.hybrid_search,
            "graph_search": self.graph_search,
            "hybrid_graph_search": self.hybrid_graph_search,
            "hierarchical_search": self.hierarchical_search,
            "raptor_search": self.raptor_search,
            "global_summary": self.summarization,
            "web_search": self.web_search,
        }.get(strategy)

        if fn is None:
            return []
        return await fn(state)
