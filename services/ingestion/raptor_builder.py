"""raptor tree: cluster, summarise, embed and recurse up to MAX_LEVELS"""
from __future__ import annotations

import asyncio
import uuid

from langsmith import traceable
from llama_index.embeddings.openai import OpenAIEmbedding
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, PointStruct

from services.ingestion.clustering import REDUCER, cluster
from services.ingestion.hierarchy_builder import _clean_summary
from services.agent.prompts import RAPTOR_CLUSTER_SUMMARY_PROMPT
from services.llm_provider import get_llm
from services.retrieval.raptor_searcher import DOC_RAPTOR_COLLECTION
import config
from services.ratelimit import estimate_tokens, ingest_budget
from services.utils import retry_async, strip_think_tag

MAX_LEVELS = 5
# matches HierarchyBuilder's section budget so costs are comparable
MAX_SUMMARY_INPUT_CHARS = 24_000
CONCURRENCY = 4


class RaptorBuilder:
    def __init__(self, qdrant_client: AsyncQdrantClient, embed_model: OpenAIEmbedding):
        self.qdrant = qdrant_client
        self.embed_model = embed_model
        self.fast_llm = get_llm("ingest")

    @traceable(name="build_raptor", run_type="chain")
    async def build(self, doc_id: str, doc_name: str, nodes: list) -> dict:
        """Build the tree and index every summary node; leaves stay in user_docs."""
        await self.delete_document(doc_id)

        leaves = [n for n in nodes if (n.text or "").strip()]
        if not leaves:
            return {"levels": 0, "nodes": 0, "reducer": REDUCER}

        texts = [n.text for n in leaves]
        spans = [(n.metadata.get("start_char", -1), n.metadata.get("end_char", -1),
                  n.metadata.get("page") or 0, n.node_id) for n in leaves]
        embeddings = await self._embed_all(texts)

        payloads: list[dict] = []
        vectors: list = []
        per_level: list[int] = []

        for level in range(1, MAX_LEVELS + 1):
            clusters = cluster(embeddings)
            if len(clusters) <= 1 and level > 1:
                break  # converged: re-summarising a single summary adds nothing

            summaries = await self._summarise_clusters(clusters, texts, level)

            kept_texts: list[str] = []
            kept_spans: list[tuple] = []
            for members, summary in zip(clusters, summaries):
                if not summary:
                    continue
                member_spans = [spans[i] for i in members]
                kept_texts.append(summary)
                kept_spans.append((*_hull(member_spans), f"raptor-l{level}-{uuid.uuid4()}"))
                payloads.append(self._payload(
                    doc_id, doc_name, level, summary, member_spans,
                    [spans[i][3] for i in members],
                ))

            if not kept_texts:
                break
            per_level.append(len(kept_texts))

            texts, spans = kept_texts, kept_spans
            embeddings = await self._embed_all(texts)
            # The same vectors index this level's points; no second embedding pass.
            vectors.extend(embeddings)
            if len(texts) == 1:
                break

        points = [
            PointStruct(id=str(uuid.uuid4()), vector=vector, payload=payload)
            for payload, vector in zip(payloads, vectors)
            if vector is not None
        ]
        if points:
            await self.qdrant.upsert(collection_name=DOC_RAPTOR_COLLECTION, points=points)

        stats = {
            "levels": len(per_level), "nodes": len(points),
            "nodes_per_level": per_level, "leaves": len(leaves), "reducer": REDUCER,
        }
        print(f"[RaptorBuilder] {doc_name}: {stats}")
        return stats

    def _payload(self, doc_id: str, doc_name: str, level: int, summary: str,
                 member_spans: list[tuple], child_ids: list[str]) -> dict:
        start, end, page_start, page_end = _hull(member_spans, with_pages=True)
        return {
            "type": "raptor",
            "level": level,
            # storage names, RaptorSearcher._to_node maps them to id/name
            "doc_id": doc_id,
            "doc_name": doc_name,
            "section_path": "",
            "title": f"{doc_name} - cluster summary (level {level})",
            "summary": summary,
            "child_chunk_ids": child_ids,
            "member_count": len(member_spans),
            # start/end is a hull over scattered members, not a quotable range
            "member_spans": [[s, e] for s, e, _, _ in member_spans],
            "page_start": page_start,
            "page_end": page_end,
            "start_char": start,
            "end_char": end,
        }

    async def _embed_all(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_model.aget_text_embedding_batch(texts)

    async def _summarise_clusters(self, clusters: list[list[int]], texts: list[str],
                                  level: int) -> list[str]:
        semaphore = asyncio.Semaphore(config.LLM_INGEST_CONCURRENCY)

        async def summarise(parts: list[str]) -> str:
            async with semaphore:
                body = "\n\n---\n\n".join(parts)
                prompt = RAPTOR_CLUSTER_SUMMARY_PROMPT.format(
                    level=level, count=len(parts),
                    content=body[:MAX_SUMMARY_INPUT_CHARS],
                )
                async def call():
                    await ingest_budget.acquire(estimate_tokens(prompt))
                    return await self.fast_llm.acomplete(prompt)

                response = await retry_async(call, f"RaptorBuilder level {level} cluster summary")
                if response is None:
                    return ""
                return _clean_summary(strip_think_tag(response.text))

        async def one(members: list[int]) -> str:
            parts = [texts[i] for i in members]
            batches = _batches(parts, MAX_SUMMARY_INPUT_CHARS)
            if len(batches) == 1:
                return await summarise(batches[0])
            partial = [s for s in await asyncio.gather(*(summarise(b) for b in batches)) if s]
            if not partial:
                return ""
            return await summarise(partial)

        return await asyncio.gather(*(one(m) for m in clusters))

    async def delete_document(self, doc_id: str) -> None:
        await self.qdrant.delete(
            collection_name=DOC_RAPTOR_COLLECTION,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )


def _batches(parts: list[str], max_chars: int) -> list[list[str]]:
    batches: list[list[str]] = [[]]
    used = 0
    for part in parts:
        if batches[-1] and used + len(part) > max_chars:
            batches.append([])
            used = 0
        batches[-1].append(part)
        used += len(part)
    return batches


def _hull(member_spans: list[tuple], with_pages: bool = False):
    """Tightest range containing every member."""
    starts = [s for s, _, _, _ in member_spans if s is not None and s >= 0]
    ends = [e for _, e, _, _ in member_spans if e is not None and e >= 0]
    pages = [p for _, _, p, _ in member_spans if p]
    start = min(starts) if starts else -1
    end = max(ends) if ends else -1
    page_start = min(pages) if pages else 0
    page_end = max(pages) if pages else 0
    if with_pages:
        return start, end, page_start, page_end
    return start, end, page_start
