import pytest
from services.agent.agent_executor import AgentExecutor, FALLBACK_STRATEGIES
from services.agent.state import AgentState
from tests.fakes import FakeLLM
from services.agent.answer_controls import resolve_focus_strategy
from tests.fakes import make_node
import asyncio
from tests.fakes import ScriptedTools, double


def build_agent(route: str, tools: ScriptedTools, extra_responses: list[str] | None = None):
    agent = AgentExecutor.__new__(AgentExecutor)
    agent.fast_llm = double(FakeLLM(responses=[route, *(extra_responses or [])], default="reformulated query"))
    agent.reasoning_llm = double(FakeLLM(default="correct"))
    agent.tools = double(tools)
    agent.has_graph = False
    agent._msg_id = None
    agent._sess_id = None
    return agent


class TestRouting:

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
