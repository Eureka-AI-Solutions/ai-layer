"""
Web search fallback using Tavily API.
Used when document retrieval fails or query is out-of-scope.
"""

import httpx
from llama_index.core.schema import NodeWithScore

import config
from tavily import TavilyClient

from app.services.web.web_processor import web_results_to_nodes, build_web_citations


class WebSearcher:
    """Async Tavily search client."""
    def __init__(self):
        self.client = TavilyClient(config.TAVILY_API_KEY)

    async def search(self, query: str, max_results: int = 5) -> tuple[list[NodeWithScore], list[dict]]:
        """
        Search the web. Returns list of results with:
        - title, url, content, score
        """
        if not self.client:
            print("[WebSearch] No TAVILY API configured, skipping web search")
            return []

        response = self.client.search(
            query=query,
            search_depth="advanced"
        )
        if not response["results"]:
            return []

        if len(response["results"]) > max_results:
            return response["results"][:max_results]

        nodes = web_results_to_nodes(response["results"])
        citations = build_web_citations(response["results"])

        return nodes, citations


