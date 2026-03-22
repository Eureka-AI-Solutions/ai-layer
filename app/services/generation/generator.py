from typing import AsyncGenerator
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore


class AnswerGenerator:
    """Generates final answer with citations from retrieved chunks."""

    SYSTEM_PROMPT = """You are an expert educational tutor.

RULES — follow strictly:
1. Answer ONLY using the provided sources. Never use outside knowledge.
2. If sources don't contain enough info, say: "The provided documents don't cover this topic."
3. Always format your response in Markdown: use headings (##, ###), bullet points, bold, and code blocks where appropriate.
4. Structure answers clearly, don't provide false information about your answers.
5. Don't provide redundnant information about your answers.
6. Be concise and direct.
7. Answer in the same language as the question."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def generate(
        self,
        question: str,
        nodes: list[NodeWithScore],
        history: list[dict],
    ) -> str:
        context = self._build_context(nodes)
        history_text = self._build_history(history)

        user_prompt = (
            f"Previous conversation:\n{history_text}\n\n"
            f"Sources:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer (with inline citations):"
        )

        response = self.llm.complete(
            self.SYSTEM_PROMPT + "\n\n" + user_prompt
        ).text

        return response

    async def generate_stream(
        self,
        question: str,
        nodes: list[NodeWithScore],
        history: list[dict],
    ) -> AsyncGenerator[str, None]:
        """Stream the answer chunk by chunk."""
        context = self._build_context(nodes)
        history_text = self._build_history(history)

        user_prompt = (
            f"Previous conversation:\n{history_text}\n\n"
            f"Sources:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer (with inline citations):"
        )

        full_prompt = self.SYSTEM_PROMPT + "\n\n" + user_prompt

        response_stream = self.llm.stream_complete(full_prompt)
        for chunk in response_stream:
            yield chunk.delta

    def _build_context(self, nodes: list[NodeWithScore]) -> str:
        parts = []
        for i, node in enumerate(nodes, 1):
            source = node.metadata.get("name", "Unknown document")
            parts.append(f"[Source {i}: {source}]\n{node.text}")
        return "\n\n---\n\n".join(parts)

    def _build_history(self, history: list[dict]) -> str:
        if not history:
            return ""
        return "\n".join([
            f"{m['role'].title()}: {m['content']}"
            for m in history[-6:]
        ])

    def build_citations(self, nodes: list[NodeWithScore]) -> list[dict]:
        """Build citation payloads for the API."""
        citations = []
        seen_docs = set()

        for i, node in enumerate(nodes):
            doc_id = node.metadata.get("id", "")
            doc_name = node.metadata.get("name", "Unknown")

            if doc_id in seen_docs:
                continue
            seen_docs.add(doc_id)

            citations.append({
                "document_id": doc_id,
                "document_name": doc_name,
                "chunk_content": node.text[:500],
                "chunk_index": i,
                "total_chunks": len(nodes),
                "relevance_score": float(node.score or 0),
                "position": i,
            })

        return citations
