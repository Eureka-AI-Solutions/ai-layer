from __future__ import annotations

import numpy as np
import pytest
from llama_index.core.schema import TextNode

from services.ingestion.clustering import cluster
from services.ingestion.raptor_builder import RaptorBuilder
from services.retrieval.raptor_searcher import RaptorSearcher


def _three_blobs(per_blob: int = 8, dim: int = 32, seed: int = 0) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    centres = np.eye(3, dim) * 10.0
    return [
        (centres[i] + rng.normal(0, 0.25, dim)).tolist()
        for i in range(3)
        for _ in range(per_blob)
    ]


class TestClustering:
    def test_recovers_planted_clusters(self):
        clusters = cluster(_three_blobs())
        assert len(clusters) >= 3, f"expected to find the three blobs, got {clusters}"

    def test_is_deterministic(self):
        embeddings = _three_blobs()
        assert cluster(embeddings) == cluster(embeddings)


class _FakeEmbed:
    def __init__(self):
        self.calls = 0

    async def aget_text_embedding_batch(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            low = t.lower()
            vec = [0.0] * 8
            vec[0] = 10.0 if "oncall" in low else 0.0
            vec[1] = 10.0 if "invoice" in low else 0.0
            vec[2] = float(len(t) % 3)
            out.append(vec)
        return out


class _FakeLLM:
    def __init__(self):
        self.prompts = []

    async def acomplete(self, prompt):
        self.prompts.append(prompt)

        class R:
            text = "A summary that mentions 12 minutes and invoice terms."

        return R()


class _CapturingQdrant:
    def __init__(self):
        self.upserted = []

    async def upsert(self, collection_name, points):
        self.upserted.append((collection_name, points))

    async def delete(self, **kwargs):
        return None


def _leaves(n: int = 12) -> list[TextNode]:
    nodes = []
    for i in range(n):
        topic = "oncall escalation" if i % 2 == 0 else "invoice payment terms"
        nodes.append(TextNode(
            text=f"{topic} paragraph {i} with enough words to be a real chunk",
            metadata={"start_char": i * 100, "end_char": i * 100 + 90, "page": i // 4 + 1},
            id_=f"leaf-{i}",
        ))
    return nodes


def _builder():
    b = RaptorBuilder.__new__(RaptorBuilder)
    b.qdrant = _CapturingQdrant()
    b.embed_model = _FakeEmbed()
    b.fast_llm = _FakeLLM()
    return b


@pytest.mark.asyncio
class TestBuild:
    async def test_builds_a_tree_and_indexes_it(self):
        b = _builder()
        stats = await b.build("doc-1", "runbook.md", _leaves())
        assert stats["levels"] >= 1
        assert stats["nodes"] > 0
        collection, points = b.qdrant.upserted[0]
        assert collection == "doc_raptor"
        assert len(points) == stats["nodes"]

    async def test_a_permanently_failing_cluster_costs_one_node_not_the_tree(self, monkeypatch):
        import asyncio

        async def _instant(_):
            return None
        monkeypatch.setattr(asyncio, "sleep", _instant)
        b = _builder()

        class Broken:
            async def acomplete(self, prompt):
                if "paragraph 0 " in prompt:
                    raise RuntimeError("provider blew up")

                class R:
                    text = "A perfectly good summary of the passages."

                return R()

        b.fast_llm = Broken()
        stats = await b.build("doc-1", "runbook.md", _leaves())
        assert stats["nodes"] > 0, "one failed cluster took the whole tree down"


class TestCollapsedRetrieval:
    @pytest.fixture(autouse=True)
    def dense_leaves(self, monkeypatch):
        monkeypatch.setattr("config.RAPTOR_LEAVES", "dense")

    async def test_leaves_and_summaries_compete_in_one_ranking(self):
        searcher = RaptorSearcher.__new__(RaptorSearcher)

        class Emb:
            async def aget_text_embedding(self, q):
                return [0.0] * 8

        class Hit:
            id = "s1"
            score = 0.40
            payload = {"summary": "summary text", "doc_id": "d", "doc_name": "n",
                       "start_char": 0, "end_char": 10, "page_start": 1}

        class Q:
            async def query_points(self, **kw):
                class R:
                    points = [Hit()]

                return R()

        leaf = TextNode(text="leaf text", metadata={"id": "d", "name": "n"}, id_="l1")
        from llama_index.core.schema import NodeWithScore

        class Leaves:
            async def fast_search(self, q, ids, top_k=6, embed=None):
                return [NodeWithScore(node=leaf, score=0.95)]

        searcher.qdrant, searcher.embed_model, searcher.searcher = Q(), Emb(), Leaves()
        nodes, depth = await searcher.search("q", ["d"], top_k=5)

        assert depth == "collapsed"
        assert nodes[0].node.text == "leaf text", "score order was not respected"
        assert len(nodes) == 2

    @pytest.mark.asyncio
    async def test_missing_index_degrades_to_leaves(self):
        searcher = RaptorSearcher.__new__(RaptorSearcher)

        class Emb:
            async def aget_text_embedding(self, q):
                return [0.0] * 8

        class Broken:
            async def query_points(self, **kw):
                raise RuntimeError("collection doc_raptor does not exist")

        from llama_index.core.schema import NodeWithScore
        leaf = TextNode(text="leaf", metadata={"id": "d", "name": "n"}, id_="l1")

        class Leaves:
            async def fast_search(self, q, ids, top_k=6, embed=None):
                return [NodeWithScore(node=leaf, score=0.5)]

        searcher.qdrant, searcher.embed_model, searcher.searcher = Broken(), Emb(), Leaves()
        nodes, depth = await searcher.search("q", ["d"])
        assert depth == "collapsed" and len(nodes) == 1
