import pytest
from llama_index.core.schema import TextNode
from services.ingestion import hierarchy_builder as hb
from services.ingestion.hierarchy_builder import HierarchyBuilder


class _Qdrant:
    def __init__(self):
        self.upserted = []
        self.deleted = []

    async def upsert(self, collection_name, points):
        self.upserted.append((collection_name, points))

    async def delete(self, collection_name, points_selector):
        self.deleted.append(collection_name)


class _Embed:
    async def aget_text_embedding(self, text):
        return [0.1, 0.2]


class _LLM:
    def __init__(self, fail_on=(), text="A summary with several facts about the section and its people."):
        self.fail_on = set(fail_on)
        self.text = text
        self.calls = 0

    async def acomplete(self, prompt):
        self.calls += 1

        class R:
            text = self.text
        for marker in self.fail_on:
            if marker in prompt:
                raise RuntimeError(f"boom on {marker}")
        return R()


def _nodes(sections=4, per_section=2):
    out = []
    for s in range(sections):
        for i in range(per_section):
            idx = s * per_section + i
            out.append(TextNode(
                text=f"Section {s} chunk {i} " + "word " * 80,
                metadata={"section_path": f"Chapter {s}", "page": idx + 1,
                          "start_char": idx * 500, "end_char": idx * 500 + 499},
                id_=f"c{idx}",
            ))
    return out


def _builder(fast, reasoning=None, monkeypatch=None):
    b = HierarchyBuilder.__new__(HierarchyBuilder)
    b.qdrant = _Qdrant()
    b.embed_model = _Embed()
    b.fast_llm = fast
    b.reasoning_llm = reasoning or fast
    return b


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    import asyncio

    async def _instant(_):
        return None
    monkeypatch.setattr(asyncio, "sleep", _instant)


def _payloads(builder):
    return [p.payload for _, pts in builder.qdrant.upserted for p in pts]


class TestResilience:
    async def test_one_failing_section_costs_one_section(self):
        b = _builder(_LLM(fail_on=("Section title: Chapter 1",)))
        stats = await b.build("d", "Book.pdf", _nodes())
        types = [p["type"] for p in _payloads(b)]
        assert types.count("section") == 3 and types.count("document") == 1
        assert stats["sections"] == 3 and stats["failed_sections"] == 1 and stats["overview"] is True


class TestIdempotence:
    async def test_build_clears_the_previous_tree_first(self):
        b = _builder(_LLM())
        await b.build("d", "Book.pdf", _nodes())
        assert b.qdrant.deleted == [hb.DOC_HIERARCHY_COLLECTION]
