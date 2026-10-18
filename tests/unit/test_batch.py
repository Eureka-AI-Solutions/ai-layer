import pytest

from services import instrumentation
from services.agent.batch import split_questions
from services.generation.generator import AnswerGenerator
from tests.fakes import FakeLLM, ScriptedTools, double, make_node
from tests.unit.test_agent_executor import build_agent


class StepApi:
    def __init__(self):
        self.steps = []

    async def send_step(self, **kw):
        self.steps.append(kw.get("step"))

    async def get_user_document_ids(self, user_id):
        return []


LIST = """answer the next questions based on the document
1. What is the name of Harry's owl?
2. What is Ron's pet rat called?
3. On which street do the Dursleys live?"""


class TestSplit:
    def test_numbered_list_with_preamble(self):
        assert split_questions(LIST) == [
            "What is the name of Harry's owl?", "What is Ron's pet rat called?", "On which street do the Dursleys live?",
        ]

    @pytest.mark.parametrize("text", [
        "What is the name of Harry's owl?",
        "1. Introduction\n2. Methods\n3. Results",
    ])
    def test_single_questions_and_outlines_are_not_split(self, text):
        assert split_questions(text) == []



def _agent(results=None, answer="The answer [1]."):
    agent = build_agent("factual", ScriptedTools(results if results is not None else {"hybrid_search": [make_node("owl text", node_id="n1")]}))
    agent.fast_llm = double(FakeLLM(default="factual"))
    agent.reasoning_llm = double(FakeLLM(default="correct"))
    agent.generator = AnswerGenerator(llm=double(FakeLLM(default=answer)))
    agent.api_client = double(StepApi())
    return agent


async def _run(agent, text):
    states = []
    with instrumentation.request_meter() as meter:
        stream, citations = await agent.run_stream(question=text, document_ids=["d"], user_id="u", state_out=states, message_id="m", session_id="s")
        out = "".join([c async for c in stream])
    return states[0], meter, out, citations


class TestRun:
    async def test_unanswerable_items_abstain_without_poisoning_the_rest(self):
        agent = _agent(results={})
        agent.generator = AnswerGenerator(llm=double(FakeLLM(default="Nothing in the book covers this.")))
        state, _, out, citations = await _run(agent, LIST)
        assert citations == [] and all(item["abstained"] for item in state.batch)
        assert out.count("Nothing in the book covers this.") == 3

