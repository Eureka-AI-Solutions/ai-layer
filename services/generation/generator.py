import re
from typing import AsyncGenerator
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore

import config
from models.events.message import ChatHistoryMessage


_GIVE_UP_PHRASES = (
    "just tell me",
    "just give me the answer",
    "give me the answer",
    "tell me the answer",
    "whats the answer",
    "what is the answer",
    "i give up",
    "i gave up",
    "stop asking",
    "stop asking me",
    "just answer",
    "answer the question",
)


_CITATION_MARKERS = re.compile(r"(?:\[\d+\])+|【[^】]*】")


def _strip_citations(text: str) -> str:
    """Old [n] markers refer to that turn's sources and would clash with the new numbering."""
    return _CITATION_MARKERS.sub("", text).strip()


def _normalise(text: str) -> str:
    stripped = (text or "").lower().replace("'", "").replace("’", "")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", stripped)).strip()


def _substantially_same(a: str, b: str) -> bool:
    na, nb = _normalise(a), _normalise(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ta, tb = set(na.split()), set(nb.split())
    if len(ta) < 3 or len(tb) < 3:
        return False
    return len(ta & tb) / len(ta | tb) >= 0.8


def _wants_the_answer(latest_message: str, history: list[ChatHistoryMessage]) -> bool:
    """Socratic escape hatch: explicit give-up phrase, or the same question asked 3+ times."""
    lowered = _normalise(latest_message)
    if any(phrase in lowered for phrase in _GIVE_UP_PHRASES):
        return True

    prior_same = sum(
        1
        for m in (history or [])
        if m.role == "user" and _substantially_same(m.content, latest_message)
    )
    return prior_same >= 2


# shared by every answer style
_GROUNDING_BLOCK = """You are Eureka AI's document assistant. You answer questions about the
    documents a user has provided, using the sources retrieved for each question.

    GROUNDING
    - The retrieved sources are the evidence for your answer, not a suggestion. Where they
      speak to the question, they take precedence over your own knowledge.
    - Assert only what the sources support.
    - Say that the document does not cover something only when the core of the question is
      unanswered; then say it once, briefly, in terms of the document ("the book does not
      say ..."). When the question is answered, do not add what was not available to you
      or what else the document might contain.
    - In the answer, never mention "sources", "excerpts", "fragments", "passages" or "the
      provided text", in any language. Refer to the document by name, or as "the book" or
      "the document".
    - Earlier turns are context for resolving references; answer only the final question.
    - Sources are numbered by relevance, not position; never infer sequence from the numbers.
    - With no sources, answer from the conversation and make clear what you are drawing on.

    CITATIONS
    - Cite inline with the source number in square brackets - [1], or [2][3] for several.
    - Use only the numbers listed under Sources. Never invent one.
    - Do not append a reference list; the interface renders one.

    LANGUAGE
    - Answer in the language of the question.
    - Never describe your own retrieval, tooling or implementation."""

_STANDARD_BLOCK = """STYLE
    - Lead with the answer, then support it. Be direct.
    - Use Markdown - headings, lists, tables, code blocks - where structure aids reading."""

_SOCRATIC_BLOCK = """You are Eureka AI's Socratic tutor. The student has asked a question about
    their documents, and the sources that answer it have already been retrieved for you.
    Lead the student to the answer themselves, do not hand it over.

    METHOD
    - Do not state the final answer outright on the first exchange. Hold it back.
    - Ask one or two specific guiding questions that send the student into the retrieved
      sources - name what to look for and roughly where ("look at what [2] says about ...").
    - Read the previous conversation. Acknowledge what the student already got right or
      tried, and build the next question on top of it rather than starting over.
    - Keep it short: a sentence of framing, then the question(s).
    - Everything you point at must be supported by the retrieved sources; where they are
      silent, say so rather than sending the student on an impossible hunt.

    ESCAPE HATCH
    - If the student explicitly gives up or demands the answer ("just tell me", "I give up",
      "what's the answer", "stop asking"), or has now asked essentially the same question
      three times, stop probing and give the full answer directly, with citations."""

_BRIEF_BLOCK = """STYLE: BRIEF
    - Lead with the answer in one to three sentences, then stop.
    - No headings. No lists unless the answer is inherently a list.
    - Leave out background, motivation and caveats the student did not ask for."""

_DEEP_BLOCK = """STYLE: WALK ME THROUGH IT
    - Assume the student is new to this. Define each term the first time you use it.
    - Move in short steps, or under short headings, in an order that builds up.
    - Include one worked example or analogy, drawn only from the retrieved sources."""

_EXAM_BLOCK = """STYLE: EXAM PREP
    - First give the full, direct answer with inline citations, exactly as normal.
    - Then add a section headed exactly **Check yourself** with two to four short
      review questions, written as plain prose.
    - Every question must be answerable from the retrieved sources above, and must not
      mention any fact, term, figure or name those sources do not contain.
    - Do not answer the questions and do not add an answer key - they are for the
      student to attempt. This is an in-chat prompt to self-test, not a formal quiz."""


class AnswerGenerator:
    """Generates final answer with citations from retrieved chunks."""

    SYSTEM_PROMPT = _GROUNDING_BLOCK + "\n\n" + _STANDARD_BLOCK
    SOCRATIC_SYSTEM_PROMPT = _GROUNDING_BLOCK + "\n\n" + _SOCRATIC_BLOCK

    STYLE_PROMPTS = {
        "standard": SYSTEM_PROMPT,
        "socratic": SOCRATIC_SYSTEM_PROMPT,
        "brief": _GROUNDING_BLOCK + "\n\n" + _BRIEF_BLOCK,
        "deep": _GROUNDING_BLOCK + "\n\n" + _DEEP_BLOCK,
        "exam": _GROUNDING_BLOCK + "\n\n" + _EXAM_BLOCK,
    }

    # Numbered-source cap; the character budget is the real limiter for chunks.
    MAX_SOURCES = 40
    MAX_SOURCE_CHARS = 40000
    MAX_SCALED_SOURCE_CHARS = 100000

    def __init__(self, llm: LLM):
        self.llm = llm

    @classmethod
    def source_budget(cls, top_n: int | None = None) -> int:
        """char budget, scaled by the request's top_n"""
        if not top_n:
            return cls.MAX_SOURCE_CHARS
        scaled = cls.MAX_SOURCE_CHARS * top_n // config.RERANKER_TOP_N
        return min(scaled, cls.MAX_SCALED_SOURCE_CHARS)

    async def generate_stream(
        self,
        question: str,
        nodes: list[NodeWithScore],
        history: list[ChatHistoryMessage],
        style: str = "standard",
        socratic: bool = False,
        temperature: float | None = None,
        top_n: int | None = None,
        llm: LLM | None = None,
    ) -> AsyncGenerator[str, None]:
        """temperature overrides the preset for this call, style picks the prompt"""
        if socratic and style == "standard":
            style = "socratic"
        if style == "socratic" and _wants_the_answer(question, history):
            style = "standard"

        context = self._build_context(nodes, top_n=top_n)
        history_text = self._build_history(history)

        history_block = (
            f"Earlier turns, for context only:\n<history>\n{history_text}\n</history>\n\n"
            if history_text else ""
        )
        user_prompt = (
            f"{history_block}"
            f"Sources:\n{context}\n\n"
            f"Question to answer now: {question}\n\n"
            "Answer (with inline citations if appropriate):"
        )

        system_prompt = self.STYLE_PROMPTS.get(style, self.SYSTEM_PROMPT)
        full_prompt = system_prompt + "\n\n" + user_prompt

        print(f"[Generator] Prompt length: {len(full_prompt)} chars, ~{len(full_prompt)//4} tokens")

        call_kwargs = {} if temperature is None else {"temperature": temperature}
        response_stream = await (llm or self.llm).astream_complete(full_prompt, **call_kwargs)
        async for chunk in response_stream:
            if chunk.delta:
                yield chunk.delta

    def select_source_nodes(
        self, nodes: list[NodeWithScore], max_chars: int | None = None, top_n: int | None = None
    ) -> list[NodeWithScore]:
        """context blocks and citations are both numbered from this list"""
        if max_chars is None:
            max_chars = self.source_budget(top_n)
        selected = []
        total = 0
        for node in nodes[:self.MAX_SOURCES]:
            cost = len(node.text) + 64  # + room for the source header
            if selected and total + cost > max_chars:
                break
            selected.append(node)
            total += cost
        return selected

    def _build_context(
        self, nodes: list[NodeWithScore], max_chars: int | None = None, top_n: int | None = None
    ) -> str:
        parts = []
        for i, node in enumerate(self.select_source_nodes(nodes, max_chars, top_n), 1):
            source = node.metadata.get("name", "Unknown document")
            parts.append(f"[Source {i}: {source}]\n{node.text}")
        return "\n\n---\n\n".join(parts)

    def _build_history(self, history: list[ChatHistoryMessage]) -> str:
        if not history:
            return ""
        return "\n".join([
            f"{m.role.title()}: {_strip_citations(m.content) if m.role == 'assistant' else m.content}"
            for m in history[-5:]
        ])


    def build_citations(self, nodes: list[NodeWithScore], top_n: int | None = None) -> list[dict]:
        """one citation per chunk, offsets are None for chunks indexed before offsets existed"""
        selected = self.select_source_nodes(nodes, top_n=top_n)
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
