import pytest
from models.events.message import ChatHistoryMessage
from services.generation.generator import AnswerGenerator
from tests.fakes import FakeLLM, double, make_node
from services.generation.generator import _wants_the_answer


def _history(*turns: tuple[str, str]) -> list[ChatHistoryMessage]:
    return [ChatHistoryMessage(role=r, content=c) for r, c in turns]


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


class TestAnswerStyles:
    STYLES = ("standard", "socratic", "brief", "deep", "exam")

    async def _prompt_for(self, style, question="How does X work?", history=None):
        llm = FakeLLM(responses=["ok"])
        generator = AnswerGenerator(llm=double(llm))
        [_ async for _ in generator.generate_stream(
            question, [make_node("ctx")], history or [], style=style
        )]
        return llm.prompts[0]

    async def test_unknown_style_falls_back_to_standard(self):
        prompt = await self._prompt_for("nonsense")
        assert "STYLE\n" in prompt
        assert "BRIEF" not in prompt

    async def test_style_arg_selects_socratic(self):
        prompt = await self._prompt_for(
            "socratic", history=_history(("user", "hi"), ("assistant", "hello"))
        )
        assert "Socratic tutor" in prompt

    async def test_socratic_give_up_reverts_to_standard(self):
        prompt = await self._prompt_for("socratic", question="just tell me the answer")
        assert "Socratic tutor" not in prompt


class TestHistoryCitationMarkers:
    def _history(self):
        from models.events.message import ChatHistoryMessage
        return [
            ChatHistoryMessage(role="user", content="What is in [1] the doc?"),
            ChatHistoryMessage(role="assistant", content="The retry budget is three [1][2]. Also 【3†L1-L2】 it resets."),
        ]

    def test_assistant_markers_are_stripped(self):
        from services.generation.generator import AnswerGenerator
        text = AnswerGenerator(llm=None)._build_history(self._history())
        assert "[1][2]" not in text and "【" not in text
        assert "The retry budget is three" in text


class TestWantsTheAnswer:
    @pytest.mark.parametrize("message", [
        "Just tell me!",
        "I give up",
        "ok fine, give me the answer",
    ])
    def test_explicit_give_up_phrases(self, message):
        assert _wants_the_answer(message, []) is True

    def test_same_question_three_times_triggers(self):
        q = "What is the escalation window for a sev-2 incident?"
        history = _history(("user", q), ("assistant", "..."), ("user", q), ("assistant", "..."))
        assert _wants_the_answer(q, history) is True

    def test_same_question_twice_does_not_trigger(self):
        q = "What is the escalation window for a sev-2 incident?"
        history = _history(("user", q), ("assistant", "..."))
        assert _wants_the_answer(q, history) is False
