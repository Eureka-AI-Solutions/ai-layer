"""
Processes web search results into a format the generator can use.
Converts Tavily results into NodeWithScore-like context.
"""

from llama_index.core.schema import NodeWithScore, TextNode


def web_results_to_nodes(results: list[dict]) -> list[NodeWithScore]:
    """Convert web search results to LlamaIndex nodes for the generator."""
    nodes = []
    for i, r in enumerate(results):
        content = r.get("content", "")
        title = r.get("title", "Web result")
        url = r.get("url", "")
        score = r.get("score", 0.5)

        node = TextNode(
            text=content,
            metadata={
                "name": title,
                "url": url,
                "source_type": "web",
                "id": f"web-{i}",
            },
        )
        nodes.append(NodeWithScore(node=node, score=score))

    return nodes


def build_web_citations(results: list[dict]) -> list[dict]:
    """Build citation payloads from web search results."""
    return [
        {
            "document_id": f"web-{i}",
            "document_name": r.get("title", "Web result"),
            "chunk_content": r.get("content", "")[:500],
            "chunk_index": i,
            "total_chunks": len(results),
            "relevance_score": r.get("score", 0.5),
            "position": i,
            "url": r.get("url", ""),
            "source_type": "web",
        }
        for i, r in enumerate(results)
    ]
