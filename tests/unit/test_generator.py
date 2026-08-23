import pytest

from services.generation.generator import AnswerGenerator
from tests.fakes import FakeLLM, double, make_node


@pytest.fixture
def generator():
    return AnswerGenerator(llm=double(FakeLLM()))


class TestSelectSourceNodes:
    def test_keeps_nodes_within_the_character_budget(self, generator):
        nodes = [make_node("a" * 100, start=i * 100) for i in range(5)]
        assert len(generator.select_source_nodes(nodes, max_chars=20000)) == 5

    def test_always_keeps_at_least_one_node(self, generator):
        nodes = [make_node("a" * 50000)]
        assert len(generator.select_source_nodes(nodes, max_chars=100)) == 1

    def test_never_exceeds_max_sources(self, generator):
        nodes = [make_node("short", start=i * 10) for i in range(60)]
        selected = generator.select_source_nodes(nodes, max_chars=10**6)
        assert len(selected) == AnswerGenerator.MAX_SOURCES


class TestBuildCitations:
    def test_emits_one_citation_per_chunk_not_per_document(self, generator):
        nodes = [
            make_node("first passage", doc_id="doc-1", start=0),
            make_node("second passage", doc_id="doc-1", start=500),
            make_node("third passage", doc_id="doc-1", start=900),
        ]
        assert len(generator.build_citations(nodes)) == 3

    def test_citation_order_matches_context_numbering(self, generator):
        nodes = [
            make_node("alpha text", name="A.pdf"),
            make_node("beta text", name="B.pdf"),
            make_node("gamma text", name="C.pdf"),
        ]
        context = generator._build_context(nodes)
        citations = generator.build_citations(nodes)

        for i, citation in enumerate(citations, start=1):
            marker = f"[Source {i}: {citation['document_name']}]"
            assert marker in context, f"citation {i} does not match its context block"

    def test_missing_offsets_become_none_not_zero(self, generator):
        [citation] = generator.build_citations([make_node("body", start=None)])
        assert citation["start_char"] is None
        assert citation["end_char"] is None

    def test_inverted_offsets_are_rejected(self, generator):
        [citation] = generator.build_citations([make_node("body", start=900, end=100)])
        assert citation["start_char"] is None


class TestGenerateStream:
    async def test_prompt_contains_the_question_and_the_context(self):
        llm = FakeLLM(responses=["ok"])
        generator = AnswerGenerator(llm=double(llm))
        [_ async for _ in generator.generate_stream("What is X?", [make_node("evidence body")], [])]

        prompt = llm.prompts[0]
        assert "What is X?" in prompt
        assert "evidence body" in prompt
