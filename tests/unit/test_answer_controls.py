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
