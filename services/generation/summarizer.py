"""whole-document summaries for global_summary queries"""

import re
import traceback

from langsmith import traceable
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny
from llama_index.core.schema import TextNode, NodeWithScore

from services.agent.state import AgentState
from services.generation.generator import AnswerGenerator
from services.ingestion.hierarchy_builder import DOC_HIERARCHY_COLLECTION
from services.llm_provider import get_llm

from services.retrieval.hierarchical_searcher import HierarchicalSearcher
from services.retrieval.searcher import DocumentSearcher

# Anything beyond the generator's source caps is cut from the tail of the document.
MAX_SAMPLE_CHUNKS = AnswerGenerator.MAX_SOURCES
_SOURCE_HEADER_CHARS = 64
BATCH_SIZE = 3
MIN_FOCUSED_SECTIONS = 1
STEM_CHARS = 5
POSITIONAL_SECTIONS = 3
POSITIONAL_CHUNKS = 6
FOCUSED_SECTIONS = 10
FOCUSED_CHUNKS = 12


class Summarizer:
    def __init__(self, hierarchical_searcher: HierarchicalSearcher, fast_searcher: DocumentSearcher, qdrant_client: AsyncQdrantClient):
        self.map_llm = get_llm("fast")
        self.qdrant_client = qdrant_client
        self.hierarchical_searcher = hierarchical_searcher
        self.fast_searcher = fast_searcher

    @traceable(name="global_summary", run_type="chain")
    async def handle_global_summary(
        self, state: AgentState
    ) -> tuple[list[NodeWithScore], list[dict]]:
        """
        Map-reduce summarization path.
        Bypasses normal retrieval: fetches ALL chunks for the document(s)
        and runs map-reduce summarization.
        """
        print(f"[Agent] Global summary for {len(state.document_ids)} document(s)")

        # The document overview plus section summaries sampled across the whole document
        nodes = await self._summarize_from_hierarchy(
            document_ids=state.document_ids, query=state.current_query, coverage=state.coverage,
            position=state.position,
        )

        if not nodes:
            # no hierarchy yet, summarise an even sample of chunks instead
            nodes = await self._sample_chunks_for_summary(state.document_ids)

        return nodes, self.build_citations(nodes)

    @staticmethod
    def build_citations(nodes: list[NodeWithScore]) -> list[dict]:
        """Citations that point at the span each summary was derived from"""
        citations = []
        for i, node in enumerate(nodes):
            n = node.node if hasattr(node, "node") else node
            meta = getattr(n, "metadata", {}) or {}
            start, end = meta.get("start_char"), meta.get("end_char")
            if start is None or end is None or end <= start:
                start = end = None

            citations.append({
                "document_id": meta.get("id", ""),
                "document_name": meta.get("name", "Document"),
                "chunk_content": getattr(n, "text", ""),
                "chunk_index": i,
                "total_chunks": len(nodes),
                "relevance_score": float(node.score or 1.0),
                "position": i,
                "chunk_id": getattr(n, "node_id", "") or "",
                "start_char": start,
                "end_char": end,
                "page": int(meta.get("page") or 0),
                "section_path": meta.get("section_path", "") or "",
            })
        return citations

    async def _sample_chunks_for_summary(self, document_ids: list[str]) -> list[NodeWithScore]:
        """Evenly spaced chunks across the document(s), as a hierarchy-less fallback."""
        all_nodes = await self.fast_searcher.fetch_all_nodes(document_ids)
        if not all_nodes:
            return []

        all_nodes.sort(key=lambda n: (n.metadata.get("id") or "", n.metadata.get("start_char") or 0))
        if len(all_nodes) > MAX_SAMPLE_CHUNKS:
            step = len(all_nodes) / MAX_SAMPLE_CHUNKS
            all_nodes = [
                all_nodes[min(int(i * step), len(all_nodes) - 1)]
                for i in range(MAX_SAMPLE_CHUNKS)
            ]
        print(f"[Summarizer] No hierarchy; sampling {len(all_nodes)} chunks across the document")

        per_chunk = max(300, AnswerGenerator.MAX_SOURCE_CHARS // len(all_nodes) - _SOURCE_HEADER_CHARS)
        return [
            NodeWithScore(
                node=TextNode(text=n.text[:per_chunk], metadata=n.metadata, id_=n.node_id),
                score=1.0,
            )
            for n in all_nodes
        ]

    @traceable(name="summarize_from_hierarchy", run_type="chain")
    async def _summarize_from_hierarchy(
        self,
        document_ids: list[str],
        query: str = "",
        coverage: list[dict] | None = None,
        position: str = "",
    ) -> list[NodeWithScore]:
        """overview plus section summaries as citable nodes"""
        try:
            doc_summary_resp = await self.qdrant_client.scroll(
                collection_name=DOC_HIERARCHY_COLLECTION,
                scroll_filter=Filter(must=[
                    FieldCondition(key="type", match=MatchValue(value="document")),
                    FieldCondition(key="doc_id", match=MatchAny(any=document_ids)),
                ]),
                with_payload=True,
                with_vectors=False,
                limit=len(document_ids),
            )

            # Overview + sections must fit the generator's source cap
            n_docs = len(document_ids)
            doc_order = {d: i for i, d in enumerate(document_ids)}
            samples_per_zone = max(1, (AnswerGenerator.MAX_SOURCES - n_docs) // (3 * n_docs))

            doc_points, _ = doc_summary_resp
            overview_ids = {(p.payload or {}).get("doc_id") for p in doc_points if (p.payload or {}).get("summary")}

            raw_sections = []
            chunk_nodes: list[NodeWithScore] = []
            cue = position
            per_doc_chunks = max(6, (AnswerGenerator.MAX_SOURCES - n_docs) // n_docs)
            for doc_id in document_ids:
                before_chunks = len(chunk_nodes)
                points = None
                if cue:
                    points = await self._positional_sections(doc_id, cue)
                if points is None:
                    points = await self._focused_sections(doc_id, query, FOCUSED_SECTIONS)
                    if points is not None:
                        chunk_nodes.extend(await self._matching_chunks(points, query, FOCUSED_CHUNKS))
                else:
                    chunk_nodes.extend(await self._edge_chunks(points, cue, POSITIONAL_CHUNKS))
                if points is None:
                    zones = await self.hierarchical_searcher.fetch_distributed_sections(
                        doc_id=doc_id,
                        samples_per_zone=samples_per_zone,
                    )
                    points = [p for zone_points in zones.values() for p in zone_points]
                if not points:
                    chunk_nodes.extend(await self._chunks_without_hierarchy(doc_id, query, cue, per_doc_chunks))
                if coverage is not None:
                    name = next((((p.payload or {}).get("doc_name")) for p in points if p.payload), "") or next(
                        (n.node.metadata.get("name", "") for n in chunk_nodes[before_chunks:]), ""
                    )
                    coverage.append({
                        "id": doc_id, "name": name,
                        "overview": doc_id in overview_ids,
                        "sections": len(points),
                        "chunks": len(chunk_nodes) - before_chunks,
                    })
                for point in points:
                    payload = point.payload or {}
                    summary = payload.get("summary", "")
                    if not summary:
                        continue
                    raw_sections.append({
                        "summary": summary,
                        "doc_id": doc_id,
                        "doc_name": payload.get("doc_name", ""),
                        "section_path": payload.get("section_path", ""),
                        "page_start": payload.get("page_start", 0),
                        "page_end": payload.get("page_end", 0),
                        "start_char": payload.get("start_char", -1),
                        "end_char": payload.get("end_char", -1),
                    })

            raw_sections.sort(key=lambda s: (doc_order[s["doc_id"]], s["start_char"]))

            nodes: list[NodeWithScore] = []

            # overview first, then sections in document order
            doc_points = sorted(doc_points, key=lambda p: doc_order.get((p.payload or {}).get("doc_id"), 0))
            for point in doc_points:
                payload = point.payload or {}
                summary = payload.get("summary", "")
                if not summary:
                    continue
                nodes.append(NodeWithScore(
                    node=TextNode(
                        text=f"[Overview of {payload.get('doc_name', 'the document')}]\n{summary}",
                        metadata={
                            "id": payload.get("doc_id", ""),
                            "name": payload.get("doc_name", ""),
                            "section_path": "",
                            "page": payload.get("page_start") or 0,
                            "start_char": payload.get("start_char", -1),
                            "end_char": payload.get("end_char", -1),
                        },
                    ),
                    score=1.0,
                ))

            for s in raw_sections:
                p_info = (
                    f"Page {s['page_start']}"
                    if s["page_start"] == s["page_end"]
                    else f"Pages {s['page_start']}-{s['page_end']}"
                )
                header = f"[{s['doc_name']} - {p_info}]" if s["doc_name"] else f"[{p_info}]"
                nodes.append(NodeWithScore(
                    node=TextNode(
                        text=f"{header}\n{s['summary'].strip()}",
                        metadata={
                            "id": s["doc_id"],
                            "name": s["doc_name"],
                            "section_path": s["section_path"],
                            "page": s["page_start"] or 0,
                            "start_char": s["start_char"],
                            "end_char": s["end_char"],
                        },
                    ),
                    score=0.9,
                ))

            chunk_nodes.sort(key=lambda n: (doc_order.get(n.node.metadata.get("id"), 0), n.node.metadata.get("start_char") or 0))
            nodes.extend(chunk_nodes)

            if nodes:
                print(f"[Summarizer] Hierarchy hit: {len(doc_points)} overview(s) + {len(raw_sections)} section summaries + {len(chunk_nodes)} chunks")
            return nodes
        except Exception as e:
            print(f"[Summarizer] Hierarchy lookup failed ({type(e).__name__}: {e}); falling back to chunk sampling")
            traceback.print_exc()
        return []

    async def _chunks_without_hierarchy(self, doc_id: str, query: str, cue: str, quota: int) -> list[NodeWithScore]:
        all_nodes = [n for n in await self.fast_searcher.fetch_all_nodes([doc_id]) if n.metadata.get("id") == doc_id]
        if not all_nodes:
            return []
        all_nodes.sort(key=lambda n: n.metadata.get("start_char") or 0)
        if cue == "end":
            picked = all_nodes[-quota:]
        elif cue == "start":
            picked = all_nodes[:quota]
        else:
            stems = _stems(query)
            matched = [n for n in all_nodes if any(stem in (n.text or "").lower() for stem in stems)] if stems else []
            if len(matched) >= MIN_FOCUSED_SECTIONS:
                step = max(len(matched) / quota, 1)
                picked = [matched[min(int(i * step), len(matched) - 1)] for i in range(min(quota, len(matched)))]
            else:
                step = max(len(all_nodes) / quota, 1)
                picked = [all_nodes[min(int(i * step), len(all_nodes) - 1)] for i in range(min(quota, len(all_nodes)))]
        per_chunk = max(400, AnswerGenerator.MAX_SOURCE_CHARS // (2 * len(picked)) - _SOURCE_HEADER_CHARS)
        print(f"[Summarizer] No section index for {doc_id}; using {len(picked)} raw chunks")
        return [
            NodeWithScore(node=TextNode(text=n.text[:per_chunk], metadata=n.metadata, id_=n.node_id), score=0.8)
            for n in picked
        ]

    async def _positional_sections(self, doc_id: str, cue: str) -> list | None:
        points = await self.hierarchical_searcher.fetch_all_sections(doc_id)
        if not points:
            return None
        return points[-POSITIONAL_SECTIONS:] if cue == "end" else points[:POSITIONAL_SECTIONS]

    async def _edge_chunks(self, points: list, cue: str, limit: int) -> list[NodeWithScore]:
        ids = [cid for p in points for cid in ((p.payload or {}).get("child_chunk_ids") or [])]
        if not ids:
            return []
        chunks = await self.fast_searcher.fetch_chunks_by_ids(ids)
        chunks.sort(key=lambda n: n.node.metadata.get("start_char") or 0)
        picked = chunks[-limit:] if cue == "end" else chunks[:limit]
        for n in picked:
            n.score = 0.8
        return picked

    async def _matching_chunks(self, points: list, query: str, limit: int) -> list[NodeWithScore]:
        stems = _stems(query)
        ids = [cid for p in points for cid in ((p.payload or {}).get("child_chunk_ids") or [])]
        if not ids:
            return []
        chunks = await self.fast_searcher.fetch_chunks_by_ids(ids)
        scored = []
        for n in chunks:
            text = (n.node.text or "").lower()
            hits = sum(1 for stem in stems if stem in text)
            if hits:
                scored.append((hits, n))
        scored.sort(key=lambda h: -h[0])
        picked = [n for _, n in scored[:limit]]
        for n in picked:
            n.score = 0.8
        return picked

    async def _focused_sections(self, doc_id: str, query: str, limit: int) -> list | None:
        stems = _stems(query)
        if not stems:
            return None
        points = await self.hierarchical_searcher.fetch_all_sections(doc_id)
        scored = []
        for point in points:
            summary = ((point.payload or {}).get("summary") or "").lower()
            hits = sum(1 for stem in stems if stem in summary)
            if hits:
                scored.append((hits, point))
        if len(scored) < MIN_FOCUSED_SECTIONS:
            return None
        if len(scored) > limit:
            cutoff = sorted((h for h, _ in scored), reverse=True)[limit - 1]
            scored = [(h, p) for h, p in scored if h >= cutoff][:limit]
        print(f"[Summarizer] {len(scored)} of {len(points)} sections match the question")
        return [p for _, p in scored]


def _stems(text: str) -> set[str]:
    words = re.findall(r"[^\W\d_]+", (text or "").lower())
    return {w[:STEM_CHARS] for w in words if len(w) >= 4}
