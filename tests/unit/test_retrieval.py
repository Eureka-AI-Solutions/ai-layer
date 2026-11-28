import asyncio
from llama_index.core.schema import TextNode
from services.retrieval.reranker import Reranker
import threading
from services.retrieval import searcher as searcher_module
from services.retrieval.searcher import DocumentSearcher
from services.agent.tools import keep_dense_top
from services.retrieval.searcher import rrf_fuse
from services.agent.state import AgentState
from services.agent.tools import AgentTools
from services.graph.knowledge_graph import KnowledgeGraph
from llama_index.core.schema import NodeWithScore
from services.agent.answer_controls import resolve_settings
from tests.fakes import double, make_node


def nodes(*texts: str) -> list[NodeWithScore]:
    return [
        NodeWithScore(node=TextNode(text=t, metadata={"id": str(i)}), score=0.5)
        for i, t in enumerate(texts)
    ]


class ScriptedReranker(Reranker):
    def __init__(self, scores: list[float]):
        super().__init__(backend="flashrank")
        self._scores = scores
        self._impl = object()
        self._attempted = True
        self.calls: list[tuple[str, int]] = []

    def _score(self, query, texts):
        self.calls.append((query, len(texts)))
        return self._scores[: len(texts)]


class ExplodingReranker(Reranker):
    def __init__(self):
        super().__init__(backend="flashrank")
        self._impl = object()
        self._attempted = True

    def _score(self, query: str, texts: list[str]) -> list[float]:
        raise RuntimeError("model died")


class TestOrdering:
    async def test_model_rank_is_fused_with_retrieval_rank(self):
        r = ScriptedReranker([0.1, 0.9, 0.4])
        out = await r.rerank("q", nodes("first", "second", "third"), top_n=3)
        assert [n.text for n in out] == ["second", "first", "third"]

    async def test_truncates_to_top_n(self):
        r = ScriptedReranker([0.1, 0.9, 0.4])
        assert len(await r.rerank("q", nodes("a", "b", "c"), top_n=2)) == 2


class TestDegradation:
    async def test_disabled_backend_passes_through_in_order(self):
        r = Reranker(backend="off")
        out = await r.rerank("q", nodes("a", "b", "c"), top_n=2)
        assert [n.text for n in out] == ["a", "b"]
        assert not r.enabled

    async def test_scoring_failure_keeps_retrieval_order(self):
        r = ExplodingReranker()
        assert [n.text for n in await r.rerank("q", nodes("a", "b"), top_n=2)] == ["a", "b"]


def english_only(scores):
    r = ScriptedReranker(scores)
    r.model = "ms-marco-MiniLM-L-12-v2"
    return r


class TestCyrillicGate:
    async def test_cyrillic_query_keeps_retrieval_order(self):
        r = english_only([0.1, 0.9, 0.4])
        out = await r.rerank("Хто власник собаки?", nodes("one", "two", "three"), top_n=2)
        assert [n.text for n in out] == ["one", "two"]
        assert r.calls == []


class TestRankFusion:
    async def test_top_retrieval_hit_is_never_pushed_to_the_bottom(self):
        scores = [0.0] + [1.0 - i / 100 for i in range(29)]
        r = english_only(scores)
        out = await r.rerank("q", nodes(*[f"n{i}" for i in range(30)]), top_n=30)
        assert [n.text for n in out].index("n0") < 15


class FakeVector:
    kwargs: dict = {}

    def __init__(self, **kwargs):
        FakeVector.kwargs = kwargs

    async def aretrieve(self, question):
        return [NodeWithScore(node=TextNode(text="dense hit", id_="d1"), score=1.0)]


class FakeBM25:
    kwargs: dict = {}

    def __init__(self, **kwargs):
        FakeBM25.kwargs = kwargs

    def retrieve(self, question):
        return [NodeWithScore(node=TextNode(text="sparse hit", id_="s1"), score=1.0)]


def _searcher(monkeypatch, build_thread: list):
    monkeypatch.setattr(searcher_module._cfg, "BM25_BACKEND", "memory")
    s = DocumentSearcher(double(None), double(None), double(None))

    async def fetch_all_nodes(_ids):
        return [TextNode(text="a")]

    def build(**kwargs):
        build_thread.append(threading.current_thread())
        return FakeBM25(**kwargs)

    monkeypatch.setattr(s, "fetch_all_nodes", fetch_all_nodes)
    monkeypatch.setattr(s, "_make_filters", lambda _ids: None)
    monkeypatch.setattr(searcher_module, "VectorIndexRetriever", FakeVector)
    monkeypatch.setattr(searcher_module.BM25Retriever, "from_defaults", staticmethod(build))
    return s


async def test_both_retrievers_feed_the_fusion_and_dense_rank_is_kept(monkeypatch):
    s = _searcher(monkeypatch, [])
    out = await s.hybrid_search("q", ["d"])
    assert {n.node.node_id for n in out} == {"d1", "s1"}
    dense = next(n for n in out if n.node.node_id == "d1")
    assert dense.node.metadata["dense_rank"] == 1


def node(i, **meta):
    return NodeWithScore(node=TextNode(text=f"passage {i}", id_=f"n{i}", metadata=meta), score=1.0)


class TestRrfFuse:
    def test_dense_rank_is_recorded_and_order_is_reciprocal_rank(self):
        dense = [node(1), node(2), node(3)]
        sparse = [node(3), node(4)]
        out = rrf_fuse(dense, sparse, limit=10)
        assert [n.node.node_id for n in out][:2] == ["n3", "n1"], "n3 is in both lists, so it fuses highest"
        assert out[0].node.metadata["dense_rank"] == 3
        assert "dense_rank" not in next(n for n in out if n.node.node_id == "n4").node.metadata

class TestKeepDenseTop:
    def test_dense_top_n_dropped_by_the_reranker_is_appended(self):
        candidates = [node(i, dense_rank=i) for i in range(1, 21)]
        ranked = [candidates[i] for i in (0, 4, 14)]
        out = keep_dense_top(ranked, candidates, top_n=3)
        assert [n.node.node_id for n in out] == ["n1", "n2", "n3", "n5", "n15"], "extras follow the re-ranker's best half"
        assert out[1].node.metadata["selection"] == "dense"


class FakeResult:
    def __aiter__(self):
        async def gen():
            return
            yield
        return gen()


class FakeSession:
    def __init__(self, calls):
        self.calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def run(self, query, **params):
        self.calls.append((str(query), params))
        return FakeResult()


class FakeDriver:
    def __init__(self):
        self.calls: list = []

    def session(self):
        return FakeSession(self.calls)


class TestGraphScope:
    async def test_cypher_filters_seeds_and_results_to_the_selected_documents(self):
        kg = KnowledgeGraph.__new__(KnowledgeGraph)
        kg.driver = FakeDriver()

        await kg.search(["Ruth"], ["doc-1", "doc-2"])

        query, params = kg.driver.calls[0]
        assert params["doc_ids"] == ["doc-1", "doc-2"]
        assert query.count("IN $doc_ids") == 2, "both the seed match and the related match must be scoped"
        assert "OPTIONAL MATCH (related)-[:MENTIONED_IN]" not in query

    async def test_graph_search_tool_scopes_to_the_state_documents(self):
        seen = {}

        class FakeRetriever:
            async def retrieve(self, question, document_ids):
                seen["document_ids"] = document_ids
                return []

        tools = AgentTools(double(None), double(None), double(None))
        tools.graph_retriever = double(FakeRetriever())

        await tools.graph_search(AgentState(question="q", document_ids=["doc-9"]))
        assert seen["document_ids"] == ["doc-9"]


class RecordingSearcher:
    def __init__(self, by_doc: dict[str, list[NodeWithScore]]):
        self.by_doc = by_doc
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    async def hybrid_search(self, question, document_ids, top_k=None, embed=None):
        self.calls.append((question, tuple(document_ids)))
        return [n for d in document_ids for n in self.by_doc.get(d, [])]

    fast_search = hybrid_search


def tools_with(searcher):
    return AgentTools(
        searcher=double(searcher), web_searcher=double(object()), summarizer=double(object()),
        reranker=Reranker(backend="off"), rerank_top_n=4,
    )


class TestMultiQuery:
    async def test_sub_queries_each_hit_the_index_and_results_merge_by_node(self):
        shared = make_node("shared", node_id="n-shared", score=0.5)
        searcher = RecordingSearcher({"d": [shared, make_node("a", node_id="n-a", score=0.9)]})
        tools = tools_with(searcher)
        state = AgentState(question="q", document_ids=["d"], route="multi_hop")
        state.sub_queries = ["sub one", "sub two"]

        out = await tools.hybrid_search(state)

        assert [q for q, _ in searcher.calls] == ["q", "sub one", "sub two"]
        assert sorted(n.node.node_id for n in out) == ["n-a", "n-shared"]

    async def test_comparison_searches_the_whole_selection_once_per_query(self):
        searcher = RecordingSearcher({
            "a": [make_node(f"a{i}", doc_id="a", node_id=f"a{i}", score=0.9) for i in range(6)],
            "b": [make_node(f"b{i}", doc_id="b", node_id=f"b{i}", score=0.1) for i in range(6)],
        })
        tools = tools_with(searcher)
        state = AgentState(question="compare", document_ids=["a", "b"], route="comparison")
        state.sub_queries = ["about a", "about b"]
        state.settings = resolve_settings(type("R", (), {"candidates": 20, "top_n": 4})())

        out = await tools.hybrid_search(state)

        # the cost no longer grows with the number of documents
        assert searcher.calls == [("compare", ("a", "b")), ("about a", ("a", "b")), ("about b", ("a", "b"))]
        assert len(out) == 4
