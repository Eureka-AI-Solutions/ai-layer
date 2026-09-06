"""
Tools the agent can invoke. Each tool is a retrieval strategy
that returns NodeWithScore results.
"""

from langsmith import traceable
from llama_index.core.schema import NodeWithScore

from services.generation.summarizer import Summarizer
from services.retrieval.reranker import Reranker
from services.retrieval.searcher import DocumentSearcher
from services.retrieval.hierarchical_searcher import HierarchicalSearcher
from services.retrieval.raptor_searcher import RaptorSearcher
from services.graph.graph_retriever import GraphRetriever
from services.graph.knowledge_graph import KnowledgeGraph
from services.agent.state import AgentState
from services.web.web_searcher import WebSearcher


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

    async def vector_search(self, state: AgentState) -> list[NodeWithScore]:
        nodes = await self.searcher.fast_search(
            state.current_query, state.document_ids
        )
        return await self.reranker.rerank(state.current_query, nodes, self.rerank_top_n)

    async def hybrid_search(self, state: AgentState) -> list[NodeWithScore]:
        nodes = await self.searcher.hybrid_search(
            state.current_query, state.document_ids
        )
        return await self.reranker.rerank(state.current_query, nodes, self.rerank_top_n)

    async def graph_search(self, state: AgentState) -> list[NodeWithScore]:
        """Search the knowledge graph for entity relationships."""
        if not self.graph_retriever:
            return []
        return await self.graph_retriever.retrieve(state.current_query)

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
            return await self.reranker.rerank(state.current_query, nodes, self.rerank_top_n)
        return nodes

    async def raptor_search(self, state: AgentState) -> list[NodeWithScore]:
        """collapsed-tree retrieval: one query across leaves and every summary level"""
        if not self.raptor_searcher:
            return await self.hybrid_search(state)

        nodes, depth = await self.raptor_searcher.search(
            state.current_query, state.document_ids
        )
        state.retrieval_depth = depth

        if not nodes:
            return await self.hybrid_search(state)
        return await self.reranker.rerank(state.current_query, nodes, self.rerank_top_n)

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
            return "vector_search"
        if route == "web":
            return "web_search"
        if route == "summarization":
            return "global_summary"
        if route in ("conceptual", "multi_hop", "comparison"):
            # Exactly one tree is wired in per run.
            if self.raptor_searcher:
                return "raptor_search"
            if self.hierarchical_searcher:
                return "hierarchical_search"
            if self.graph_retriever and route in ("multi_hop", "comparison"):
                return "hybrid_graph_search"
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
