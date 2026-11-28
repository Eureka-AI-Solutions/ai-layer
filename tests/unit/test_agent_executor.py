import pytest
from services.agent.agent_executor import AgentExecutor, FALLBACK_STRATEGIES
from models.events.message import ChatHistoryMessage
from services.agent.state import AgentState
from services.generation.generator import AnswerGenerator
from tests.fakes import FakeLLM
from services.agent.answer_controls import resolve_focus_strategy
from tests.fakes import make_node
import asyncio
from tests.fakes import FakeEmbedModel, ScriptedTools, double


def build_agent(route: str, tools: ScriptedTools, extra_responses: list[str] | None = None):
    agent = AgentExecutor.__new__(AgentExecutor)
    agent.fast_llm = double(FakeLLM(responses=[route, *(extra_responses or [])], default="reformulated query"))
    agent.grader_llm = double(FakeLLM(default="correct"))
    agent.embed_model = FakeEmbedModel()
    agent.tools = double(tools)
    agent.has_graph = False
    agent.generator = AnswerGenerator(llm=double(FakeLLM()))
    return agent


class TestRouting:
    async def test_router_classifies_the_condensed_question(self):
        tools = ScriptedTools({"hybrid_search": [make_node()]})
        agent = build_agent("factual", tools)
        state = AgentState(question="and why was that changed?", document_ids=["doc-1"])
        state.standalone_question = "Why was the retry budget changed?"

        await agent._route(state)

        prompt = agent.fast_llm.prompts[0]
        assert "Why was the retry budget changed?" in prompt
        assert "and why was that changed?" not in prompt

    async def test_unrecognised_output_falls_back_to_conceptual(self):
        tools = ScriptedTools({"hybrid_search": [make_node()]})
        agent = build_agent("banana", tools)
        state = AgentState(question="q", document_ids=["doc-1"])

        await agent._route(state)
        assert state.route == "conceptual"

    async def test_web_route_is_overridden_when_documents_are_attached(self):
        tools = ScriptedTools({"hybrid_search": [make_node()]})
        agent = build_agent("web", tools)
        state = AgentState(question="which company supplies X?", document_ids=["doc-1"])

        await agent._route(state)
        assert state.route == "multi_hop"


class TestPlanLoop:
    async def test_stops_as_soon_as_a_strategy_returns_nodes(self):
        tools = ScriptedTools({"hybrid_search": [make_node("found it")]})
        agent = build_agent("conceptual", tools)
        state = AgentState(question="q", document_ids=["doc-1"])

        await agent._plan(state)

        assert tools.executed == ["hybrid_search"]
        assert len(state.nodes) == 1

    async def test_falls_through_to_the_next_strategy_when_empty(self):
        tools = ScriptedTools(
            {"hybrid_search": [], "hierarchical_search": [], "vector_search": [make_node("found")]},
        )
        agent = build_agent("conceptual", tools)
        state = AgentState(question="q", document_ids=["doc-1"])

        await agent._plan(state)

        assert "vector_search" in tools.executed
        assert len(state.nodes) == 1

    async def test_conversational_route_skips_retrieval_entirely(self):
        tools = ScriptedTools({}, route_strategy="direct_answer")
        agent = build_agent("conversational", tools)
        state = AgentState(question="hello", document_ids=["doc-1"])

        await agent._plan(state)

        assert tools.executed == [], "a greeting must not trigger retrieval"

    async def test_respects_the_iteration_budget(self):
        tools = ScriptedTools({})
        agent = build_agent("conceptual", tools)
        state = AgentState(question="q", document_ids=["doc-1"], max_iterations=3)

        await agent._plan(state)

        assert state.iteration <= 3
        assert len(tools.executed) <= 3


class RaisingTools(ScriptedTools):
    def __init__(self, results, failing):
        super().__init__(results)
        self.failing = failing

    async def execute(self, strategy, state):
        if strategy in self.failing:
            self.executed.append(strategy)
            raise RuntimeError("embedding API unavailable")
        return await super().execute(strategy, state)


class TestRetrieverFailure:
    async def test_a_raising_strategy_is_treated_as_empty_and_the_ladder_continues(self):
        tools = RaisingTools({"vector_search": [make_node("found")]}, failing={"hybrid_search", "hierarchical_search"})
        agent = build_agent("conceptual", tools)
        state = AgentState(question="q", document_ids=["doc-1"])

        await agent._plan(state)

        assert tools.executed[:3] == ["hybrid_search", "hierarchical_search", "vector_search"]
        assert [n.text for n in state.nodes] == ["found"]


class TestFallbackConfiguration:
    def test_every_fallback_strategy_is_a_real_tool(self):
        from services.agent.tools import AgentTools

        known = {
            "vector_search", "hybrid_search", "graph_search", "hybrid_graph_search",
            "hierarchical_search", "global_summary", "web_search",
        }
        unknown = [s for s in FALLBACK_STRATEGIES if s not in known]
        assert unknown == [], f"strategies no tool implements: {unknown}"
        assert hasattr(AgentTools, "execute")


class TestCorrectiveRag:
    def build(self, route: str, tools: ScriptedTools, verdict: str):
        agent = build_agent(route, tools)
        agent.grader_llm = double(FakeLLM(default=verdict))
        return agent

    async def test_irrelevant_context_is_discarded(self):
        tools = ScriptedTools({"hybrid_search": [make_node("a different character's dog")]})
        agent = self.build("conceptual", tools, "incorrect")
        state = AgentState(question="whose dog is it?", document_ids=["doc-1"])

        await agent._plan(state)

        assert state.rejected_by_crag
        assert state.nodes == [], "rejected context must not reach the generator"

    async def test_ambiguous_context_is_still_used(self):
        tools = ScriptedTools({"hybrid_search": [make_node("partly relevant")]})
        agent = self.build("conceptual", tools, "ambiguous")
        state = AgentState(question="q", document_ids=["doc-1"])

        await agent._plan(state)

        assert len(state.nodes) == 1

    async def test_rejection_triggers_the_next_strategy(self):
        tools = ScriptedTools({
            "hybrid_search": [make_node("wrong thing")],
            "vector_search": [make_node("wrong thing")],
        })
        agent = self.build("conceptual", tools, "incorrect")
        state = AgentState(question="q", document_ids=["doc-1"])

        await agent._plan(state)

        assert len(tools.executed) > 1, "a rejected result should not end the loop"


class TestCurrentMessageInHistory:
    async def _run(self, history):
        tools = ScriptedTools({"hybrid_search": [make_node("irrelevant")]})
        agent = build_agent("conceptual", tools)
        agent.grader_llm = double(FakeLLM(default="incorrect"))
        agent.generator = AnswerGenerator(llm=double(FakeLLM(default="nothing")))
        stream, _ = await agent.run_stream(
            question="whose dog is it?", document_ids=["doc-1"], user_id="u1", history=history,
        )
        [_ async for _ in stream]
        return agent

    async def test_first_turn_makes_no_condense_call(self):
        agent = await self._run([ChatHistoryMessage(role="user", content="whose dog is it?")])
        assert not any("USER: whose dog is it?" in p for p in agent.fast_llm.prompts)


class TestAbstention:
    async def test_rejected_sources_produce_an_abstention_not_a_web_answer(self):
        tools = ScriptedTools({})
        agent = build_agent("conceptual", tools)
        agent.grader_llm = double(FakeLLM(default="incorrect"))
        agent.generator = double(FakeLLM(responses=["The documents do not mention this."]))
        agent.generator.llm = FakeLLM(responses=["The documents do not mention this."])

        state = AgentState(question="whose dog is it?", document_ids=["doc-1"])
        state.rejected_by_crag = True

        answer = "".join([c async for c in agent._stream_abstention(state)])

        assert "do not mention" in answer

    async def test_abstention_falls_back_to_a_plain_message_on_failure(self):
        agent = build_agent("conceptual", ScriptedTools({}))

        class Exploding:
            async def astream_complete(self, *_a, **_k):
                raise RuntimeError("model unavailable")

        agent.generator = AnswerGenerator(llm=double(Exploding()))
        state = AgentState(question="q", document_ids=["doc-1"])

        answer = "".join([c async for c in agent._stream_abstention(state)])
        assert answer, "an abstention must still say something"


class TestCragVerdictParsing:
    async def grade(self, response: str) -> str:
        agent = build_agent("conceptual", ScriptedTools({}))
        agent.grader_llm = double(FakeLLM(default=response))
        state = AgentState(question="q", document_ids=["doc-1"])
        state.nodes = [make_node("some context")]
        await agent._crag_evaluate(state)
        return state.crag_verdict

    @pytest.mark.parametrize("response,expected", [
        ("correct", "correct"),
        ("INCORRECT", "incorrect"),
        ("The verdict is: incorrect", "incorrect"),
        ("correct, the chunks answer the question", "correct"),
    ])
    async def test_verdict_is_read_correctly(self, response, expected):
        assert await self.grade(response) == expected

    async def test_unparseable_response_defaults_to_ambiguous(self):
        assert await self.grade("I am not sure about this one") == "ambiguous"


class TestGraderRendering:
    def _nodes(self, n, size=3600, needle_at=None, needle="Tibby warned Harry Potter"):
        from llama_index.core.schema import NodeWithScore, TextNode
        out = []
        for i in range(n):
            body = (f"chunk {i} filler. " * (size // 16))[:size]
            if needle_at is not None and i == needle_at:
                body = body[:1800] + " " + needle + " " + body[1800:]
            out.append(NodeWithScore(node=TextNode(text=body), score=1.0))
        return out

    def test_the_answering_line_deep_in_a_late_chunk_is_visible(self):
        text = AgentExecutor._crag_chunks(self._nodes(12, needle_at=10), "Which house-elf warns Harry not to return?")
        assert "Tibby warned Harry Potter" in text
        assert text.index("[Chunk 11]") < text.index("Tibby warned")


PINS = [
    ("pinpoint", "vector_search"),
    ("conceptual", "raptor_search"),
    ("compare", "hybrid_graph_search"),
    ("summary", "global_summary"),
    ("web", "web_search"),
]


def _pinned_state(focus: str, question: str = "q") -> AgentState:
    return AgentState(
        question=question,
        document_ids=["doc-1"],
        force_strategy=resolve_focus_strategy(focus),
        strategy_pinned_by="user",
    )


class TestPinnedStrategyIsTriedFirst:
    @pytest.mark.parametrize("focus,strategy", PINS)
    async def test_focus_pins_the_first_strategy(self, focus, strategy):
        tools = ScriptedTools({strategy: [make_node("hit")]})
        agent = build_agent("factual", tools)
        state = _pinned_state(focus)

        await agent._plan(state)

        assert state.strategies_tried[0] == strategy
        assert state.route == "forced"

    async def test_auto_runs_the_router_instead(self):
        tools = ScriptedTools({"hybrid_search": [make_node()]})
        agent = build_agent("conceptual", tools)
        state = AgentState(question="q", document_ids=["doc-1"])

        await agent._route(state)

        assert state.route == "conceptual"


class TestConversationalStillWins:
    async def test_conversational_classifier_beats_a_pin(self):
        agent = build_agent("conversational", ScriptedTools({}))
        state = _pinned_state("pinpoint", question="thanks, that helps!")

        await agent._route(state)

        assert state.strategy == "direct_answer"
        assert state.route == "conversational"


class TestPinnedResultWalksTheLadder:
    async def test_empty_pin_falls_through_to_the_next_strategy(self):
        tools = ScriptedTools({"vector_search": [], "hybrid_search": [make_node("found")]})
        agent = build_agent("factual", tools)
        state = _pinned_state("pinpoint")

        await agent._plan(state)

        assert tools.executed[0] == "vector_search"
        assert len(tools.executed) > 1
        assert state.nodes


class RecordingApi:
    def __init__(self):
        self.titles: list[tuple[str, str]] = []
        self.steps: list[tuple[str, str, str]] = []
        self.events: list[str] = []

    async def update_chat_title(self, session_id, title):
        self.titles.append((session_id, title))
        self.events.append("title")

    async def send_step(self, message_id, session_id, step):
        self.steps.append((message_id, session_id, step))


class TestStepRouting:
    async def test_steps_carry_the_ids_of_their_own_request(self):
        agent = build_agent("conceptual", ScriptedTools({}))
        agent.api_client = double(RecordingApi())

        a = AgentState(question="q", document_ids=["d"], message_id="m-A", session_id="s-A")
        b = AgentState(question="q", document_ids=["d"], message_id="m-B", session_id="s-B")
        await asyncio.gather(agent._emit_step(a, "one"), agent._emit_step(b, "two"))

        assert sorted(agent.api_client.steps) == [("m-A", "s-A", "one"), ("m-B", "s-B", "two")]

    def test_executor_holds_no_per_request_ids(self):
        assert not hasattr(build_agent("conceptual", ScriptedTools({})), "_sess_id")
