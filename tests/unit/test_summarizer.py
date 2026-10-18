from llama_index.core.schema import TextNode

from services.generation.generator import AnswerGenerator
from services.generation.summarizer import Summarizer
from tests.fakes import FakeHierarchicalSearcher, FakePoint, FakeQdrant, FakeSearcher, double


def build_summarizer(qdrant=None, hierarchical=None, searcher=None) -> Summarizer:
    s = Summarizer.__new__(Summarizer)
    s.qdrant_client = double(qdrant)
    s.hierarchical_searcher = double(hierarchical)
    s.fast_searcher = double(searcher)
    return s


def doc_point(summary="Whole-book overview.", doc_id="doc-1"):
    return FakePoint(payload={
        "type": "document", "doc_id": doc_id, "doc_name": "Book.pdf",
        "summary": summary, "start_char": 0, "end_char": 90000, "page_start": 1,
    })


def section_point(summary, page_start, page_end, start, end, doc_id="doc-1"):
    return FakePoint(payload={
        "type": "section", "doc_id": doc_id, "doc_name": "Book.pdf",
        "summary": summary, "section_path": f"p{page_start}",
        "page_start": page_start, "page_end": page_end,
        "start_char": start, "end_char": end,
    })


class TestSummarizeFromHierarchy:
    async def test_returns_the_overview_plus_every_section(self):
        qdrant = FakeQdrant(scroll_points=[doc_point()])
        hierarchical = FakeHierarchicalSearcher(zones={
            "start":  [section_point("early events", 1, 20, 0, 20000)],
            "middle": [section_point("middle events", 100, 120, 40000, 60000)],
            "end":    [section_point("late events", 200, 220, 70000, 90000)],
        })
        summarizer = build_summarizer(qdrant, hierarchical)

        nodes = await summarizer._summarize_from_hierarchy(["doc-1"])

        assert len(nodes) == 4, "expected 1 overview + 3 sections"
        assert "Whole-book overview." in nodes[0].node.get_content()

    async def test_empty_hierarchy_returns_nothing_so_callers_can_fall_back(self):
        summarizer = build_summarizer(FakeQdrant(scroll_points=[]), FakeHierarchicalSearcher())
        assert await summarizer._summarize_from_hierarchy(["doc-1"]) == []


class TestHandleGlobalSummary:
    async def test_falls_back_to_sampled_chunks_without_a_hierarchy(self):
        from services.agent.state import AgentState

        chunks = [
            TextNode(text=f"chunk {i}", metadata={"id": "doc-1", "name": "Book.pdf", "start_char": i * 100})
            for i in range(10)
        ]
        summarizer = build_summarizer(
            FakeQdrant(scroll_points=[]), FakeHierarchicalSearcher(), FakeSearcher(all_nodes=chunks)
        )

        nodes, citations = await summarizer.handle_global_summary(
            AgentState(question="what is this about?", document_ids=["doc-1"])
        )

        assert len(nodes) == 10
        assert len(citations) == 10


class TestWholeDocumentCoverage:
    async def test_one_overview_per_selected_document(self):
        qdrant = FakeQdrant(scroll_points=[doc_point(doc_id="doc-2"), doc_point(doc_id="doc-1")])
        hierarchical = FakeHierarchicalSearcher(zones={"z": [section_point("s", 1, 1, 0, 10)]})
        summarizer = build_summarizer(qdrant, hierarchical)

        nodes = await summarizer._summarize_from_hierarchy(["doc-1", "doc-2"])

        overviews = [n for n in nodes if n.node.get_content().startswith("[Overview of")]
        assert [n.node.metadata["id"] for n in overviews] == ["doc-1", "doc-2"]

    async def test_sampled_chunks_all_fit_the_prompt_budget(self):
        chunks = [
            TextNode(text="x" * 3500, metadata={"id": "doc-1", "start_char": i * 4000})
            for i in range(300)
        ]
        summarizer = build_summarizer(searcher=FakeSearcher(all_nodes=chunks))

        sampled = await summarizer._sample_chunks_for_summary(["doc-1"])
        selected = AnswerGenerator(llm=double(None)).select_source_nodes(sampled)

        assert len(selected) == len(sampled), "the tail of the document must not be cut by the budget"
        assert sampled[-1].node.metadata["start_char"] > 1_000_000
