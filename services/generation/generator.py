from typing import AsyncGenerator
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore

from models.events.message import ChatHistoryMessage


class AnswerGenerator:
    """Generates final answer with citations from retrieved chunks."""

    SYSTEM_PROMPT = """You are Eureka AI's document assistant. You answer questions about the
    documents a user has provided, using the sources retrieved for each question.

    GROUNDING
    - The retrieved sources are the evidence for your answer, not a suggestion. Where they
      speak to the question, they take precedence over your own knowledge.
    - Assert only what the sources support. Where they are silent, say so; a stated gap is
      more useful to the reader than a confident guess.
    - Sources are given in document order. Follow that order wherever sequence matters.
    - With no sources, answer from the conversation and make clear what you are drawing on.

    CITATIONS
    - Cite inline with the source number in square brackets — [1], or [2][3] for several.
    - Use only the numbers listed under Sources. Never invent one.
    - Do not append a reference list; the interface renders one.

    STYLE
    - Answer in the language of the question.
    - Lead with the answer, then support it. Be direct.
    - Use Markdown — headings, lists, tables, code blocks — where structure aids reading.
    - Never describe your own retrieval, tooling or implementation.
    """

    MAX_SOURCES = 20

    def __init__(self, llm: LLM):
        self.llm = llm

    async def generate_stream(
        self,
        question: str,
        nodes: list[NodeWithScore],
        history: list[ChatHistoryMessage],
    ) -> AsyncGenerator[str, None]:
        """temperature overrides the preset for this call, style picks the prompt"""
        context = self._build_context(nodes)
        history_text = self._build_history(history)

        user_prompt = (
            f"Previous conversation:\n{history_text}\n\n"
            f"Sources:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer (with inline citations if appropriate):"
        )

        full_prompt = self.SYSTEM_PROMPT + "\n\n" + user_prompt
        print(f"[Generator] Prompt length: {len(full_prompt)} chars, ~{len(full_prompt)//4} tokens")

        response_stream = await self.llm.astream_complete(full_prompt)
        async for chunk in response_stream:
            if chunk.delta:
                yield chunk.delta

    def select_source_nodes(
        self, nodes: list[NodeWithScore], max_chars: int = 20000
    ) -> list[NodeWithScore]:
        """context blocks and citations are both numbered from this list"""
        selected = []
        total = 0
        for node in nodes[:self.MAX_SOURCES]:
            cost = len(node.text) + 64  # + room for the source header
            if selected and total + cost > max_chars:
                break
            selected.append(node)
            total += cost
        return selected

    def _build_context(self, nodes: list[NodeWithScore], max_chars: int = 20000) -> str:
        parts = []
        for i, node in enumerate(self.select_source_nodes(nodes, max_chars), 1):
            source = node.metadata.get("name", "Unknown document")
            parts.append(f"[Source {i}: {source}]\n{node.text}")
        return "\n\n---\n\n".join(parts)

    def _build_history(self, history: list[ChatHistoryMessage]) -> str:
        if not history:
            return ""
        return "\n".join([
            f"{m.role.title()}: {m.content}"
            for m in history[-5:]
        ])


    def build_citations(self, nodes: list[NodeWithScore]) -> list[dict]:
        """one citation per chunk, offsets are None for chunks indexed before offsets existed"""
        selected = self.select_source_nodes(nodes)
        citations = []

        for i, node in enumerate(selected):
            meta = node.metadata
            start = meta.get("start_char")
            end = meta.get("end_char")
            if start is None or end is None or end <= start:
                start = end = None

            citations.append({
                "document_id": meta.get("id", ""),
                "document_name": meta.get("name", "Unknown"),
                "chunk_content": node.text,
                "chunk_index": i,
                "total_chunks": len(selected),
                "relevance_score": float(node.score or 0),
                "position": i,
                "chunk_id": node.node_id or "",
                "start_char": start,
                "end_char": end,
                "page": int(meta.get("page") or 0),
                "section_path": meta.get("section_path", "") or "",
            })

        return citations
