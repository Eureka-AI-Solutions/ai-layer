"""
Web search fallback using Tavily API.
Used when document retrieval fails or query is out-of-scope.
"""

import asyncio

from llama_index.core.schema import NodeWithScore

import config
from tavily import TavilyClient

from services.web.web_processor import web_results_to_nodes, build_web_citations


class WebSearcher:
    """Async Tavily search client."""
    def __init__(self):
        self.client = TavilyClient(config.TAVILY_API_KEY)

    async def search(self, query: str, max_results: int = 5) -> tuple[list[NodeWithScore], list[dict]]:
        """
        Search the web. Returns list of results with:
        - title, url, content, score
        """
        # Every return has to be a (nodes, citations) pair; callers unpack it.
        if not config.TAVILY_API_KEY:
            print("[WebSearch] No TAVILY API configured, skipping web search")
            return [], []

        # tavily's client is sync, run it off the event loop
        response = await asyncio.to_thread(
            self.client.search,
            query=query,
            search_depth="advanced",
        )
        results = response.get("results") or []
        if not results:
            return [], []

        results = results[:max_results]

        nodes = web_results_to_nodes(results)
        citations = build_web_citations(results)

        return nodes, citations


