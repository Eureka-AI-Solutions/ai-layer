"""
Tools the agent can invoke. Each tool is a retrieval strategy
that returns NodeWithScore results.
"""

from llama_index.core.schema import NodeWithScore
from llama_index.core.postprocessor import SentenceTransformerRerank

from app.services.retrieval.searcher import DocumentSearcher
from app.services.graph.graph_retriever import GraphRetriever
from app.services.graph.knowledge_graph import KnowledgeGraph
from app.services.agent.state import AgentState
from app.services.web.web_searcher import WebSearcher


class AgentTools:
    """Wraps retrieval strategies as callable tools for the agent."""

    def __init__(self, searcher: DocumentSearcher, web_searcher: WebSearcher, knowledge_graph: KnowledgeGraph | None = None):
        self.searcher = searcher
        self.web_searcher = web_searcher
        self.graph_retriever = GraphRetriever(knowledge_graph) if knowledge_graph else None

    async def vector_search(self, state: AgentState) -> list[NodeWithScore]:
        nodes = await self.searcher.fast_search(
            state.current_query, state.document_ids
        )
        return nodes

    async def hybrid_search(self, state: AgentState) -> list[NodeWithScore]:
        nodes = await self.searcher.hybrid_search(
            state.current_query, state.document_ids
        )
        return nodes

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

    async def web_search(self, state: AgentState) -> list[NodeWithScore]:
        nodes, scores = self.web_searcher.search(state.current_query)
        return nodes


    def get_strategy_for_route(self, route: str) -> str:
        """Map a route classification to an initial retrieval strategy."""
        if route == "factual":
            return "vector_search"
        if route == "web":
            return "web_search"
        if route == "multi_hop" and self.graph_retriever:
            return "hybrid_graph_search"
        if route == "comparison" and self.graph_retriever:
            return "hybrid_graph_search"
        return "hybrid_search"

    async def execute(self, strategy: str, state: AgentState) -> list[NodeWithScore]:
        """Execute a named strategy."""
        fn = {
            "vector_search": self.vector_search,
            "hybrid_search": self.hybrid_search,
            "graph_search": self.graph_search,
            "hybrid_graph_search": self.hybrid_graph_search,
            "web:": self.web_search
        }.get(strategy)

        if fn is None:
            return []
        return await fn(state)
