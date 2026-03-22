"""
LLM-based relationship extraction between entities.
Given entities and text, extracts relationships for the knowledge graph.
"""

import json
from app.services.llm_provider import get_llm

RELATIONSHIP_PROMPT = """Given these entities extracted from a text, identify relationships between them.

Entities:
{entities}

Original text:
{text}

For each relationship, provide:
- source: source entity name (must match an entity above)
- target: target entity name (must match an entity above)
- relationship: short label (e.g., "USES", "PART_OF", "CREATED_BY", "RELATED_TO", "DEPENDS_ON", "IMPLEMENTS", "CONTAINS")
- description: one-sentence description of the relationship

Reply with a JSON array only, no markdown:
[{{"source": "...", "target": "...", "relationship": "...", "description": "..."}}]

If no relationships found, reply with: []"""


class RelationshipExtractor:

    def __init__(self):
        self.llm = get_llm("reasoning")

    def extract(self, text: str, entities: list[dict]) -> list[dict]:
        """Extract relationships between entities from a text chunk."""
        if len(entities) < 2:
            return []

        entities_text = "\n".join(
            f"- {e['name']} ({e['type']}): {e.get('description', '')}"
            for e in entities
        )
        prompt = RELATIONSHIP_PROMPT.format(
            entities=entities_text,
            text=text[:3000],
        )

        try:
            result = self.llm.complete(prompt).text.strip()
            if result.startswith("```"):
                result = result.split("```")[1]
                if result.startswith("json"):
                    result = result[4:]
            return json.loads(result)
        except (json.JSONDecodeError, Exception) as e:
            print(f"[RelationshipExtractor] Failed to parse: {e}")
            return []
