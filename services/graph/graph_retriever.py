"""
Graph-aware retrieval: extracts entities from the query,
looks them up in the knowledge graph, and assembles context
from related entities and their source documents.
"""

import json
from llama_index.core.schema import NodeWithScore, TextNode

from services.graph.knowledge_graph import KnowledgeGraph
from services.llm_provider import get_llm


ENTITY_EXTRACT_PROMPT = """Extract the key entities (names, concepts, technologies) from this question.
Return as a JSON array of strings.

Question: {question}

Reply with ONLY a JSON array, e.g. ["entity1", "entity2"]"""


class GraphRetriever:

    def __init__(self, knowledge_graph: KnowledgeGraph):
        self.kg = knowledge_graph
        self.llm = get_llm("fast")

    async def retrieve(self, question: str, document_ids: list[str]) -> list[NodeWithScore]:
        """
        1. Extract entities from the question
        2. Search the knowledge graph, restricted to the selected documents
        3. Return results as NodeWithScore for the generator
        """
        # Extract query entities
        entities = self._extract_query_entities(question)
        if not entities:
            return []

        # Search graph
        results = await self.kg.search(entities, document_ids, max_hops=2)
        if not results:
            return []

        # Convert to nodes
        nodes = []
        for r in results:
            text = f"{r['name']} ({r['type']}): {r['description']}"
            node = TextNode(
                text=text,
                metadata={
                    "name": r["name"],
                    "type": r["type"],
                    "source_type": "graph",
                    "document_ids": r.get("document_ids", []),
                    "id": f"graph-{r['name']}",
                },
            )
            # Score inversely proportional to graph distance
            distance = r.get("distance", 1)
            score = 1.0 / (1.0 + distance * 0.3)
            nodes.append(NodeWithScore(node=node, score=score))

        return nodes

    def _extract_query_entities(self, question: str) -> list[str]:
        """Extract entity names from a question using LLM."""
        prompt = ENTITY_EXTRACT_PROMPT.format(question=question)
        try:
            result = self.llm.complete(prompt).text.strip()
            if result.startswith("```"):
                result = result.split("```")[1]
                if result.startswith("json"):
                    result = result[4:]
            return json.loads(result)
        except Exception:
            # Fallback: split question into significant words
            stop_words = {"what", "is", "are", "how", "does", "the", "a", "an", "in", "of", "for", "to", "and", "or"}
            return [w for w in question.lower().split() if w not in stop_words and len(w) > 2]
