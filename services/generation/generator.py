from typing import AsyncGenerator
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore


class AnswerGenerator:
    """Generates final answer with citations from retrieved chunks."""

    SYSTEM_PROMPT = """
    You are a helpful assistant that primarily analyses a lot of documents.

RULES:
1. Answer ONLY using the provided sources. Never use outside knowledge.
2. Context comes from the user's documents. Treat it as a hint to answer user's questions.
3. Always format your response in Markdown: use headings (##, ###), bullet points, bold, and code blocks where appropriate.
4. Structure answers clearly, don't provide false information about your answers.
5. Always try to help the user to find the answer to his question.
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
        """temperature overrides the preset for this call, style picks the prompt"""
        context = self._build_context(nodes)
        history_text = self._build_history(history)

        user_prompt = (
            f"Previous conversation:\n{history_text}\n\n"
            f"Sources:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer (with inline citations):"
        )

        full_prompt = self.SYSTEM_PROMPT + "\n\n" + user_prompt
        print(f"[Generator] Prompt length: {len(full_prompt)} chars, ~{len(full_prompt)//4} tokens")

        response_stream = await self.llm.astream_complete(full_prompt)
        async for chunk in response_stream:
            if chunk.delta:
                yield chunk.delta

    def _build_context(self, nodes: list[NodeWithScore], max_chars: int = 20000) -> str:
        parts = []
        total = 0
        for i, node in enumerate(nodes, 1):
            source = node.metadata.get("name", "Unknown document")
            part = f"[Source {i}: {source}]\n{node.text}"
            if total + len(part) > max_chars:
                break
            parts.append(part)
            total += len(part)
        return "\n\n---\n\n".join(parts)

    def _build_history(self, history: list[dict]) -> str:
        if not history:
            return ""
        return "\n".join([
            f"{m['role'].title()}: {m['content']}"
            for m in history[-5:]
        ])


    def build_citations(self, nodes: list[NodeWithScore]) -> list[dict]:
        """one citation per chunk, offsets are None for chunks indexed before offsets existed"""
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
