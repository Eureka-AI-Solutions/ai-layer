import pytest
from services.agent.answer_controls import resolve_answer_style, resolve_focus_strategy
import config
from models.events.message import ChatMessageCreatedEvent
from services.agent.answer_controls import resolve_settings
import asyncio
from models.events.message import RetrievalSettings
from services.agent.state import AgentState
from services.agent.tools import AgentTools
from tests.fakes import FakeLLM, ScriptedTools, double, make_node
from tests.unit.test_agent_executor import build_agent


class TestResolveAnswerStyle:
    @pytest.mark.parametrize("style,socratic,expected", [
        ("brief", True, "brief"),
        ("", True, "socratic"),
        ("", False, "standard"),
        ("bogus", False, "standard"),
    ])
    def test_precedence(self, style, socratic, expected):
        assert resolve_answer_style(style, socratic) == expected


class TestResolveFocusStrategy:
    @pytest.mark.parametrize("focus", ["auto", "", "nonsense"])
    def test_auto_and_unknown_leave_the_router_in_charge(self, focus):
        assert resolve_focus_strategy(focus) == ""


def _event(**extra):
    return ChatMessageCreatedEvent(
        id="1", event_type="chat.message.created", message_id="m", content="q",
        session_id="s", session_title="T", user_id="u", **extra,
    )


class TestParsing:
    def test_absent_settings_are_all_unset(self):
        assert _event().retrieval_settings == RetrievalSettings()

    @pytest.mark.parametrize("junk", [
        "x", None,
        {"candidates": "many", "top_n": [], "rerank": "yes", "relevance_check": 1, "temperature": "hot"},
        {"candidates": True, "top_n": 2.5, "temperature": float("nan")},
    ])
    def test_junk_never_raises(self, junk):
        s = _event(retrieval_settings=junk).retrieval_settings
        assert isinstance(s, RetrievalSettings)
        assert s.rerank is None and s.relevance_check is None
        assert s.candidates is None and s.top_n is None and s.temperature is None


class TestResolver:
    @pytest.mark.parametrize("given,expected", [
        ({"candidates": 1}, 6), ({"candidates": 500}, 100), ({"candidates": 40}, 40),
    ])
    def test_candidates_clamped(self, given, expected):
        assert resolve_settings(RetrievalSettings(**given)).candidates == expected

    @pytest.mark.parametrize("given,expected", [({"top_n": 0}, 3), ({"top_n": 99}, 30), ({"top_n": 7}, 7)])
    def test_top_n_clamped(self, given, expected):
        assert resolve_settings(RetrievalSettings(**given)).top_n == expected

    def test_top_n_never_exceeds_candidates(self):
        e = resolve_settings(RetrievalSettings(candidates=6, top_n=12))
        assert (e.candidates, e.top_n) == (6, 6)


class TestGenerationModel:
    def test_unlisted_model_is_dropped(self, monkeypatch):
        monkeypatch.setattr(config, "LLM_GENERATION_CHOICES", ["openai/gpt-5"])
        assert resolve_settings(RetrievalSettings(generation_model="evil/model")).generation_model is None
        assert resolve_settings(RetrievalSettings(generation_model="openai/gpt-5")).generation_model == "openai/gpt-5"


class RecordingSearcher:
    def __init__(self, nodes=None, delay=0.0):
        self.nodes = nodes or []
        self.delay = delay
        self.calls: list[tuple] = []

    async def fast_search(self, question, document_ids, top_k=None, embed=None):
        self.calls.append(("fast_search", question, top_k))
        await asyncio.sleep(self.delay)
        return list(self.nodes)

    async def hybrid_search(self, question, document_ids, top_k=None, embed=None):
        self.calls.append(("hybrid_search", question, top_k))
        await asyncio.sleep(self.delay)
        return list(self.nodes)


class RecordingReranker:
    def __init__(self):
        self.calls: list[tuple] = []

    async def rerank(self, query, nodes, top_n=6):
        self.calls.append((query, len(nodes), top_n))
        return list(reversed(nodes))[:top_n]


def _pool(n=20):
    return [make_node(f"c{i}", score=1.0 - i / 100, node_id=f"n{i}") for i in range(n)]


def _tools(searcher=None, reranker=None, raptor=None, top_n=None):
    return AgentTools(
        searcher=double(searcher or RecordingSearcher(_pool())),
        web_searcher=double(None),
        summarizer=double(None),
        raptor_searcher=double(raptor),
        reranker=double(reranker or RecordingReranker()),
        rerank_top_n=config.RERANKER_TOP_N if top_n is None else top_n,
    )


def _state(settings=None):
    return AgentState(question="q", document_ids=["d"], settings=settings)


class TestPerRequestApplication:
    @pytest.mark.parametrize("strategy", ["vector_search", "hybrid_search"])
    async def test_candidates_and_top_n_reach_the_searcher_and_reranker(self, strategy):
        s, r = RecordingSearcher(_pool()), RecordingReranker()
        settings = resolve_settings(RetrievalSettings(candidates=50, top_n=9))
        out = await _tools(s, r).execute(strategy, _state(settings))
        assert s.calls[0][2] == 50
        assert r.calls == [("q", 20, 9)]
        assert len(out) == 9

    async def test_shared_objects_are_never_mutated(self):
        tools = _tools(top_n=6)
        before = (config.VECTOR_CANDIDATES, config.RERANKER_TOP_N, config.RERANKER_BACKEND)
        settings = resolve_settings(RetrievalSettings(candidates=99, top_n=11, rerank=False))
        await tools.execute("hybrid_search", _state(settings))
        assert tools.rerank_top_n == 6
        assert (config.VECTOR_CANDIDATES, config.RERANKER_TOP_N, config.RERANKER_BACKEND) == before

    async def test_concurrent_requests_keep_their_own_settings(self):
        s, r = RecordingSearcher(_pool(), delay=0.01), RecordingReranker()
        tools = _tools(s, r)
        a = _state(resolve_settings(RetrievalSettings(candidates=10, top_n=3)))
        b = _state(resolve_settings(RetrievalSettings(candidates=80, top_n=12)))
        out_a, out_b = await asyncio.gather(
            tools.execute("hybrid_search", a), tools.execute("hybrid_search", b)
        )
        assert sorted(c[2] for c in s.calls) == [10, 80]
        assert (len(out_a), len(out_b)) == (3, 12)
        assert sorted(c[2] for c in r.calls) == [3, 12]


class TestRelevanceCheck:
    async def test_off_skips_the_grader_and_keeps_the_passages(self):
        agent = build_agent("factual", ScriptedTools({"hybrid_search": [make_node()]}))
        agent.grader_llm = double(FakeLLM(default="incorrect"))
        state = _state(resolve_settings(RetrievalSettings(relevance_check=False)))

        await agent._plan(state)

        assert agent.grader_llm.prompts == []
        assert state.nodes and not state.rejected_by_crag
        assert state.crag_verdict == ""
