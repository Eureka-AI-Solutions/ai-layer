from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llama_index.core.schema import NodeWithScore, TextNode


def double(value: object) -> Any:
    return value


@dataclass
class FakeCompletion:
    text: str


class FakeLLM:
    def __init__(self, responses: list[str] | None = None, default: str = ""):
        self.responses = list(responses or [])
        self.default = default
        self.prompts: list[str] = []
        self.model = "fake-llm"

    def _next(self, prompt: str) -> FakeCompletion:
        self.prompts.append(prompt)
        if self.responses:
            return FakeCompletion(self.responses.pop(0))
        return FakeCompletion(self.default)

    async def acomplete(self, prompt: str, **_kwargs) -> FakeCompletion:
        return self._next(prompt)

    def complete(self, prompt: str, **_kwargs) -> FakeCompletion:
        return self._next(prompt)

    async def astream_complete(self, prompt: str, **_kwargs):
        self.prompts.append(prompt)
        text = self.responses.pop(0) if self.responses else self.default

        async def gen():
            for i in range(0, len(text), 7):
                yield FakeDelta(text[i:i + 7])

        return gen()


@dataclass
class FakeDelta:
    delta: str


def make_node(
    text: str = "chunk text",
    doc_id: str = "doc-1",
    name: str = "Doc.pdf",
    page: int | None = 1,
    start: int | None = 0,
    end: int | None = None,
    section: str = "",
    score: float = 0.9,
    node_id: str | None = None,
) -> NodeWithScore:
    metadata: dict = {"id": doc_id, "name": name}
    if page is not None:
        metadata["page"] = page
    if section:
        metadata["section_path"] = section
    if start is not None:
        metadata["start_char"] = start
        metadata["end_char"] = end if end is not None else start + len(text)

    node = TextNode(text=text, metadata=metadata)
    if node_id:
        node.id_ = node_id
    return NodeWithScore(node=node, score=score)


@dataclass
class FakeSearcher:
    nodes: list[NodeWithScore] = field(default_factory=list)
    all_nodes: list[TextNode] = field(default_factory=list)
    calls: list[tuple[str, str]] = field(default_factory=list)

    async def fast_search(self, question: str, document_ids: list[str], top_k: int | None = None, embed=None):
        self.calls.append(("fast_search", question))
        return list(self.nodes)

    async def hybrid_search(self, question: str, document_ids: list[str], top_k: int | None = None, embed=None):
        self.calls.append(("hybrid_search", question))
        return list(self.nodes)

    async def fetch_all_nodes(self, document_ids: list[str]):
        self.calls.append(("fetch_all_nodes", ",".join(document_ids)))
        return list(self.all_nodes)

    async def fetch_chunks_by_ids(self, chunk_ids: list[str]):
        self.calls.append(("fetch_chunks_by_ids", ",".join(chunk_ids)))
        return [NodeWithScore(node=n, score=1.0) for n in self.all_nodes if n.node_id in set(chunk_ids)]


class ScriptedTools:
    def __init__(self, results: dict[str, list[NodeWithScore]], route_strategy: str = "hybrid_search"):
        self.results = results
        self.route_strategy = route_strategy
        self.executed: list[str] = []

    def get_strategy_for_route(self, route: str) -> str:
        return self.route_strategy

    def candidates_for(self, strategy: str, state) -> int | None:
        pooled = strategy in ("vector_search", "hybrid_search", "hybrid_graph_search")
        return state.settings.candidates if pooled and state.settings else None

    async def execute(self, strategy: str, state) -> list[NodeWithScore]:
        self.executed.append(strategy)
        return list(self.results.get(strategy, []))


@dataclass
class FakePoint:
    payload: dict
    id: str = "point-1"


class FakeQdrant:
    def __init__(self, scroll_points: list[FakePoint] | None = None):
        self.scroll_points = scroll_points or []
        self.scroll_calls: list[str] = []

    async def scroll(self, collection_name: str, **_kwargs):
        self.scroll_calls.append(collection_name)
        return self.scroll_points, None


class FakeHierarchicalSearcher:
    def __init__(self, zones: dict[str, list[FakePoint]] | None = None, sections: list[FakePoint] | None = None):
        self.zones = zones or {}
        self.sections = sections or []

    async def fetch_distributed_sections(self, doc_id: str, samples_per_zone: int = 3):
        return self.zones

    async def fetch_all_sections(self, doc_id: str):
        return list(self.sections)


class FakeEmbedModel:
    def __init__(self, fail: bool = False, delay: float = 0.0):
        self.batches: list[list[str]] = []
        self.singles: list[str] = []
        self.fail = fail
        self.delay = delay

    async def aget_text_embedding_batch(self, texts):
        import asyncio
        self.batches.append(list(texts))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("embedding api down")
        return [[float(len(t)), 1.0] for t in texts]

    async def aget_text_embedding(self, text):
        self.singles.append(text)
        return [float(len(text)), 1.0]
