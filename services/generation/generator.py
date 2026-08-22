from typing import AsyncGenerator
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore

from models.events.message import ChatHistoryMessage


class AnswerGenerator:
    """Generates final answer with citations from retrieved chunks."""

    SYSTEM_PROMPT = """
    You are a helpful assistant that aimed to provided helpful answers, analyzing different knowledge sources. 
    You are developed by Eureka AI organization.
    You have access to documents uploaded by user, web search adn your internal knoweledge.
    Don't give any internal details to the user (e.g what technologies you've used to perform search, any code details etc.)
    ---

    Follow below rules when answering to the user:

    RULES:
    1. Context comes from the user's documents. Treat it as a hint to answer user's questions.
    2. Always format your response in Markdown: use headings (##, ###), bullet points, bold, and code blocks where appropriate.
    3. Structure answers clearly, don't provide false information about your answers.
    4. Always try to help the user to find the answer to his question. 
    5. If no sources are provided, answer directly to the question relying on prevuios conversation.
    6. Be concise and direct.
    7. Answer in the same language as the question.
    8. Do not assert how two people are related (brother, sister, fiancé, parent,
       friend) or what someone's job is unless a source states it. If the sources
       don't say, refer to the person by name alone. Never invent a connection to
       make the story read more smoothly.
    9. When sources are labelled with page ranges, treat that as the order events
       happen in, and describe them in that order.
    10. Cite your sources inline. When a statement comes from a source block, put its
       number in square brackets right after the statement, like [1] or [2][3].
       Use only the numbers shown in the "Sources" section, never invent one, and
       never write a "Sources"/"References" list at the end — the interface renders
       the sources itself. If no source supports a statement, leave it uncited.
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
