"""
LLM-based entity extraction from document chunks.
Extracts named entities with types for the knowledge graph.
"""

import json
from app.services.llm_provider import get_llm

BATCH_EXTRACT_PROMPT = """Extract all named entities from these text sections. For each entity provide:
- name: normalized, title case
- type: one of PERSON, CONCEPT, TECHNOLOGY, EVENT, ORGANIZATION, PROCESS, LOCATION, DOCUMENT
- description: one-sentence description

Sections:
{sections}

Reply with a JSON array only, no markdown:
[{{"name": "...", "type": "...", "description": "..."}}]

Deduplicate — if the same entity appears in multiple sections, return it once."""


class EntityExtractor:

    def __init__(self):
        self.llm = get_llm("reasoning")
        self.BATCH_SIZE = 5  # chunks per LLM call
        self.CHUNK_CHAR_LIMIT = 800  # truncate each chunk tighter since we're batching

    def extract_batch(self, texts: list[str], chunk_metadatas: list[dict]) -> list[dict]:
        """Extract entities from multiple chunks in a single LLM call."""
        sections = "\n\n---\n\n".join(t[:self.CHUNK_CHAR_LIMIT] for t in texts)
        prompt = BATCH_EXTRACT_PROMPT.format(sections=sections)

        try:
            result = self.llm.complete(prompt).text.strip()
            if result.startswith("```"):
                result = result.split("```")[1]
                if result.startswith("json"):
                    result = result[4:]
            entities = json.loads(result)

            doc_id = (chunk_metadatas[0] or {}).get("id", "")
            for ent in entities:
                ent["source_document_id"] = doc_id

            return entities
        except Exception as e:
            print(f"[EntityExtractor] Batch failed: {e}")
            return []
