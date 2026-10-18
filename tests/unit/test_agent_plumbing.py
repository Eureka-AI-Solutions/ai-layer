import pytest

from handlers.base import BaseHandler
from handlers.dispatcher import EventDispatcher
from models.events.base import BaseEvent
from models.routing_keys import RoutingKeys
from services.agent.tools import AgentTools
from tests.fakes import FakeSearcher, double


@pytest.fixture
def tools():
    return AgentTools(
        searcher=double(FakeSearcher()),
        web_searcher=double(None),
        summarizer=double(None),
        knowledge_graph=None,
        hierarchical_searcher=None,
    )


class TestStrategyForRoute:
    @pytest.mark.parametrize("route", ["multi_hop", "comparison"])
    def test_multi_document_routes_stay_on_hybrid_even_with_a_tree(self, route):
        tools = AgentTools(
            searcher=double(FakeSearcher()),
            web_searcher=double(None),
            summarizer=double(None),
            hierarchical_searcher=double(object()),
            raptor_searcher=double(object()),
        )
        assert tools.get_strategy_for_route(route) == "hybrid_search"

    @pytest.mark.parametrize("trees,expected", [
        ({"raptor_searcher": double(object())}, "raptor_search"),
        ({"hierarchical_searcher": double(object())}, "hierarchical_search"),
    ])
    def test_conceptual_route_uses_the_tree(self, trees, expected):
        tools = AgentTools(
            searcher=double(FakeSearcher()),
            web_searcher=double(None),
            summarizer=double(None),
            **trees,
        )
        assert tools.get_strategy_for_route("conceptual") == expected

    def test_unknown_route_falls_back_to_hybrid(self, tools):
        assert tools.get_strategy_for_route("nonsense") == "hybrid_search"


class RecordingHandler(BaseHandler):
    handles_events = [RoutingKeys.DOCUMENT_CREATED, RoutingKeys.DOCUMENT_DELETED]

    def __init__(self):
        self.seen: list[str] = []

    async def _on_document_created(self, event):
        self.seen.append("created")

    async def _on_document_deleted(self, event):
        self.seen.append("deleted")


class TestDispatcher:
    async def test_routes_an_event_to_the_matching_method(self):
        handler = RecordingHandler()
        dispatcher = EventDispatcher(handlers=[handler])

        await dispatcher.dispatch(BaseEvent(event_type=RoutingKeys.DOCUMENT_CREATED))

        assert handler.seen == ["created"]

    async def test_unregistered_event_is_ignored_without_raising(self):
        dispatcher = EventDispatcher(handlers=[RecordingHandler()])
        await dispatcher.dispatch(BaseEvent(event_type="chat_message_created"))
