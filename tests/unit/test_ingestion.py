import pytest
from services.ingestion.structure_parser import MarkdownStructureParser
from llama_index.core.schema import TextNode
from services.ingestion import hierarchy_builder as hb
from services.ingestion.hierarchy_builder import HierarchyBuilder


@pytest.fixture
def parser():
    return MarkdownStructureParser()


class TestParse:
    def test_document_with_no_headings_becomes_one_section(self, parser):
        roots = parser.parse("Just prose, no headings at all.\n\nA second paragraph.")
        assert len(roots) == 1
        assert roots[0].title == "Document"
        assert roots[0].start == 0
        assert roots[0].end == len("Just prose, no headings at all.\n\nA second paragraph.")

    def test_deeper_headings_nest_under_shallower_ones(self, parser):
        roots = parser.parse("# Chapter\nintro\n\n## Part A\na\n\n## Part B\nb")
        assert len(roots) == 1
        assert roots[0].title == "Chapter"
        assert [c.title for c in roots[0].children] == ["Part A", "Part B"]

    def test_sections_span_up_to_the_next_heading(self, parser):
        text = "# One\naaaa\n\n# Two\nbbbb"
        roots = parser.parse(text)
        assert roots[0].start == 0
        assert roots[0].end == text.index("# Two")
        assert roots[1].end == len(text)

    @pytest.mark.parametrize("line", [
        "- А що сталося?",
        "— Це не заголовок",
        "09:42, вона сказала",
    ])
    def test_prose_that_looks_like_a_heading_is_rejected(self, parser, line):
        roots = parser.parse(f"# Real Heading\ntext\n\n# {line}\nmore text")
        titles = [s.title for s in roots]
        assert "Real Heading" in titles
        assert line not in titles


class TestSectionPath:
    def test_builds_a_breadcrumb_through_nested_sections(self, parser):
        text = "# Chapter One\nintro\n\n## Section A\nbody text here\n"
        roots = parser.parse(text)
        offset = text.index("body text here")
        assert parser.section_path(roots, offset) == "Chapter One > Section A"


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
