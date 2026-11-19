import json
from services.quiz.generator import MAX_ATTEMPTS, QuizGenerator
from tests.fakes import FakeHierarchicalSearcher, FakeLLM, double, make_node
from handlers.quiz_handler import QuizHandler
from models.events.quiz import QuizRequestedEvent
from services.quiz.generator import QuizQuestion


class _FakeSummarizer:
    def __init__(self, nodes=None):
        self._nodes = nodes or []

    async def _sample_chunks_for_summary(self, document_ids):
        return list(self._nodes)


def _q(stem, correct=0, source_number=1, opts=None):
    return {
        "stem": stem,
        "options": opts or ["a", "b", "c", "d"],
        "correct_index": correct,
        "explanation": "because the material says so",
        "source_number": source_number,
    }


def _json(*questions):
    return json.dumps(list(questions))


def _build(llm, *, sections=None, chunks=None):
    hs = FakeHierarchicalSearcher(zones=sections or {})
    return QuizGenerator(
        hierarchical_searcher=double(hs),
        summarizer=double(_FakeSummarizer(chunks or [])),
        llm=double(llm),
    )


class TestParse:
    def test_accepts_a_plain_json_array(self):
        got = QuizGenerator._parse(_json(_q("What is X?"), _q("What is Y?")))
        assert [type(x) for x in got] == [QuizQuestion, QuizQuestion]

    def test_drops_items_with_the_wrong_option_count(self):
        got = QuizGenerator._parse(_json(
            _q("Good?"),
            _q("Bad?", opts=["only", "three", "here"]),
        ))
        assert [x.stem for x in got] == ["Good?"]

    def test_drops_items_with_near_duplicate_options(self):
        cases = [
            ["Paris", "Paris ", "Lyon", "Nice"],
            ["Yes", "yes.", "No", "Maybe"],
            ["Photosynthesis", "photosynthesis", "A", "B"],
            ["one two", "one  two", "three", "four"],
        ]
        for opts in cases:
            assert QuizGenerator._parse(_json(_q("Near dup?", opts=opts))) == [], opts

    def test_drops_items_with_an_out_of_range_index(self):
        got = QuizGenerator._parse(_json(_q("Bad?", correct=7)))
        assert got == []


class TestGenerate:
    async def test_happy_path_returns_n_questions(self):
        llm = FakeLLM(responses=[_json(_q("Q1?"), _q("Q2?"), _q("Q3?"))])
        gen = _build(llm, chunks=[make_node("body", node_id="c0", start=0, end=4)])

        out = await gen.generate(["doc-1"], n=3)

        assert len(out) == 3
        assert all(isinstance(x, QuizQuestion) for x in out)

    async def test_short_batch_tops_up_to_n(self):
        llm = FakeLLM(responses=[
            _json(_q("Only one?")),
            _json(
                _q("Define osmosis."),
                _q("Explain tectonic drift."),
                _q("Name the largest planet."),
            ),
        ])
        gen = _build(llm, chunks=[make_node("body", node_id="c0")])

        out = await gen.generate(["doc-1"], n=3)

        assert len(llm.prompts) == 2
        assert len(out) == 3

    async def test_topup_loop_is_bounded_when_the_llm_returns_nothing(self):
        llm = FakeLLM(responses=[], default="sorry, no quiz")
        gen = _build(llm, chunks=[make_node("body", node_id="c0")])

        out = await gen.generate(["doc-1"], n=20)
        assert out == []
        assert len(llm.prompts) <= MAX_ATTEMPTS

    async def test_source_number_resolves_to_char_span(self):
        llm = FakeLLM(responses=[_json(_q("From block 2?", source_number=2))])
        gen = _build(llm, chunks=[
            make_node("first", node_id="c0", start=0, end=10),
            make_node("second", node_id="c1", start=100, end=400),
        ])

        [q] = await gen.generate(["doc-1"], n=1)
        assert (q.source_start_char, q.source_end_char) == (100, 400)
        assert q.source_document_id == "doc-1"
        assert q.source_chunk_id == "c1"


class FakeQuizAPI:
    def __init__(self):
        self.calls: list[dict] = []

    async def post_quiz_questions(self, quiz_id, questions=None, error=None):
        self.calls.append({"quiz_id": quiz_id, "questions": questions, "error": error})
        return True


class StubGenerator:
    def __init__(self, result=None, raises=None):
        self.result = result if result is not None else []
        self.raises = raises
        self.seen: dict | None = None

    async def generate(self, document_ids, n, difficulty, topic):
        self.seen = {"document_ids": document_ids, "n": n, "difficulty": difficulty, "topic": topic}
        if self.raises:
            raise self.raises
        return self.result


def build_handler(generator) -> QuizHandler:
    h = QuizHandler.__new__(QuizHandler)
    h.api_client = FakeQuizAPI()
    h.generator = generator
    return h


def _event(**kw) -> QuizRequestedEvent:
    base = dict(
        event_type="quiz_requested", quiz_id="quiz-1", user_id="u",
        document_ids=["doc-1"], num_questions=3, difficulty="hard", topic="cells",
    )
    base.update(kw)
    return QuizRequestedEvent(**base)


def _question(stem="Q?") -> QuizQuestion:
    return QuizQuestion(
        stem=stem, options=["a", "b", "c", "d"], correct_index=1, explanation="x",
        source_document_id="doc-1", source_chunk_id="c1",
        source_start_char=10, source_end_char=40,
    )


class TestQuizHandler:
    async def test_posts_generated_questions_on_success(self):
        questions = [_question("Q1?"), _question("Q2?")]
        handler = build_handler(StubGenerator(result=questions))

        await handler.handle(_event())

        [call] = handler.api_client.calls
        assert call["quiz_id"] == "quiz-1"
        assert call["questions"] == questions
        assert call["error"] is None

    async def test_posts_an_error_when_the_generator_raises(self):
        handler = build_handler(StubGenerator(raises=RuntimeError("qdrant down")))

        await handler.handle(_event())

        [call] = handler.api_client.calls
        assert call["questions"] is None
        assert "qdrant down" in call["error"]

    async def test_posts_an_error_when_no_questions_could_be_made(self):
        handler = build_handler(StubGenerator(result=[]))

        await handler.handle(_event())

        [call] = handler.api_client.calls
        assert call["questions"] is None
        assert call["error"]


class TestQuizRequestedEvent:
    def test_parses_a_full_go_payload(self):
        event = QuizRequestedEvent(
            event_type="quiz_requested",
            quiz_id="quiz-1",
            user_id="user-1",
            document_ids=["doc-1", "doc-2"],
            num_questions=5,
            difficulty="hard",
            topic="photosynthesis",
        )
        assert event.quiz_id == "quiz-1"
        assert event.document_ids == ["doc-1", "doc-2"]
        assert event.num_questions == 5
        assert event.difficulty == "hard"
        assert event.topic == "photosynthesis"


class TestConsumerAcksBeforeHandling:
    class _Message:
        def __init__(self, body: bytes):
            self.body = body
            self.acked = False
            self.rejected = None

        async def ack(self):
            self.acked = True

        async def reject(self, requeue=False):
            self.rejected = requeue

    class _Dispatcher:
        def __init__(self, fail=False):
            self.fail = fail
            self.seen_acked = None

        async def dispatch(self, event):
            self.seen_acked = event._acked_at_dispatch
            if self.fail:
                raise RuntimeError("handler exploded")

    async def _run(self, body, dispatcher):
        from consumer import MessageConsumer
        import json
        consumer = MessageConsumer(dispatcher)
        message = self._Message(json.dumps(body).encode())
        original = dispatcher.dispatch

        async def dispatch(event):
            event._acked_at_dispatch = message.acked
            return await original(event)
        dispatcher.dispatch = dispatch
        await consumer._MessageConsumer__handle_message(message)
        return message

    async def test_ack_happens_before_the_handler_runs(self):
        from models.routing_keys import RoutingKeys
        dispatcher = self._Dispatcher()
        body = {"event_type": RoutingKeys.CHAT_MESSAGE_DELETED.value, "id": "1", "message_id": "m", "session_id": "s"}
        message = await self._run(body, dispatcher)
        assert message.acked is True and dispatcher.seen_acked is True

    async def test_handler_failure_does_not_requeue(self):
        from models.routing_keys import RoutingKeys
        dispatcher = self._Dispatcher(fail=True)
        body = {"event_type": RoutingKeys.CHAT_MESSAGE_DELETED.value, "id": "1", "message_id": "m", "session_id": "s"}
        message = await self._run(body, dispatcher)
        assert message.acked is True and message.rejected is None

    async def test_undecodable_message_is_dropped_not_requeued(self):
        from consumer import MessageConsumer
        consumer = MessageConsumer(self._Dispatcher())
        message = self._Message(b"not json")
        await consumer._MessageConsumer__handle_message(message)
        assert message.acked is False and message.rejected is False
