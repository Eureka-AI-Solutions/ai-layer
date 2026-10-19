from __future__ import annotations

import asyncio
import logging
import os
import threading
from contextlib import contextmanager
from typing import Any

from llama_index.core.schema import NodeWithScore

from services.utils import dominant_script

import config as _cfg

# Passage prefix the cross-encoder reads; models truncate to their own limit anyway.
MAX_PASSAGE_CHARS = 3_000
# One gate for every Reranker in the process: scoring threads beyond this wait.
_scoring_gate = threading.BoundedSemaphore(max(1, _cfg.RERANKER_CONCURRENCY))

DEFAULT_MODELS = {
    "flashrank": "ms-marco-MiniLM-L-12-v2",
    "mxbai": "mixedbread-ai/mxbai-rerank-base-v2",
}

_ENGLISH_ONLY_MODELS = ("ms-marco-MiniLM-L-12-v2", "ms-marco-TinyBERT-L-2-v2")
_SCRIPT_SAMPLE_CHARS = 500
# The cross-encoder's rank is fused with the retrieval rank rather than replacing it.
RRF_K = 60


def _non_latin(text: str) -> bool:
    script = dominant_script(text[:_SCRIPT_SAMPLE_CHARS])
    return bool(script) and script != "LATIN"


_DISABLED = ("", "off", "none", "false", "0")


@contextmanager
def _root_logging_preserved():
    """Undo any global logging reconfiguration a library performs on import."""
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    try:
        yield
    finally:
        root.setLevel(level)
        for handler in list(root.handlers):
            if handler not in handlers:
                root.removeHandler(handler)


class Reranker:
    """reorders passages by cross-encoder relevance, a pass-through when off or unavailable"""

    def __init__(self, backend: str = "flashrank", model: str = ""):
        self.backend = (backend or "").strip().lower()
        if self.backend in _DISABLED:
            self.backend = "off"
        self.model = model or DEFAULT_MODELS.get(self.backend, "")
        self._impl: Any = None
        self._attempted = self.backend == "off"
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"Reranker({self.backend}{':' + self.model if self.model else ''})"

    @property
    def enabled(self) -> bool:
        return self.backend != "off"

    def _load(self) -> None:
        """Load the model once, on first use, so a download never happens during wiring."""
        if self._attempted:
            return
        with self._lock:
            if self._attempted:
                return
            self._attempted = True  # a failed load must not retry on every query
            try:
                if self.backend == "flashrank":
                    from flashrank import Ranker
                    import config
                    cache_dir = config.RERANKER_CACHE_DIR
                    os.makedirs(cache_dir, exist_ok=True)
                    with _root_logging_preserved():
                        self._impl = Ranker(
                            model_name=self.model,
                            cache_dir=cache_dir,
                            log_level="warning",
                        )
                elif self.backend == "mxbai":
                    from sentence_transformers import CrossEncoder
                    self._impl = CrossEncoder(self.model)
                else:
                    print(f"[Reranker] unknown backend {self.backend!r}; passing through")
                    return
                print(f"[Reranker] {self.backend} | {self.model} ready")
            except Exception as e:
                print(f"[Reranker] unavailable ({type(e).__name__}: {e}); passing through")
                self._impl = None

    def _score(self, query: str, texts: list[str]) -> list[float]:
        # scored in slices, memory grows with batch size
        size = max(1, _cfg.RERANKER_BATCH)
        scores: list[float] = []
        for start in range(0, len(texts), size):
            scores.extend(self._score_batch(query, texts[start:start + size]))
        return scores

    def _score_batch(self, query: str, texts: list[str]) -> list[float]:
        if self.backend == "flashrank":
            from flashrank import RerankRequest

            passages = [{"id": i, "text": t} for i, t in enumerate(texts)]
            ranked = self._impl.rerank(RerankRequest(query=query, passages=passages))
            # flashrank reorders, map back to input positions
            scores = [0.0] * len(texts)
            for row in ranked:
                scores[int(row["id"])] = float(row["score"])
            return scores

        return [float(s) for s in self._impl.predict([(query, t) for t in texts])]

    def _rerank_sync(self, query: str, nodes: list[NodeWithScore], top_n: int) -> list[NodeWithScore]:
        self._load()
        if self._impl is None:
            return nodes[:top_n] if top_n else nodes

        texts = [(n.text or "")[:MAX_PASSAGE_CHARS] for n in nodes]
        try:
            with _scoring_gate:
                scores = self._score(query, texts)
        except Exception as e:
            print(f"[Reranker] scoring failed ({type(e).__name__}: {e}); keeping retrieval order")
            return nodes[:top_n] if top_n else nodes

        by_model = sorted(range(len(nodes)), key=lambda i: scores[i], reverse=True)
        model_rank = {i: r for r, i in enumerate(by_model)}
        fused = {i: 1 / (RRF_K + i + 1) + 1 / (RRF_K + model_rank[i] + 1) for i in range(len(nodes))}
        order = sorted(range(len(nodes)), key=lambda i: fused[i], reverse=True)
        out: list[NodeWithScore] = []
        for rank, i in enumerate(order[:top_n] if top_n else order):
            node = nodes[i]
            node.score = fused[i]
            node.node.metadata["rerank_score"] = scores[i]
            node.node.metadata["rerank_position"] = rank
            out.append(node)
        return out

    def _skips_non_latin(self, query: str, nodes: list[NodeWithScore]) -> bool:
        """The English-only FlashRank models score non-Latin text near chance, so the retrieval order is better."""
        if self.backend != "flashrank" or self.model not in _ENGLISH_ONLY_MODELS:
            return False
        non_latin = sum(_non_latin(n.text or "") for n in nodes)
        return _non_latin(query) or non_latin * 2 > len(nodes)

    async def rerank(
        self, query: str, nodes: list[NodeWithScore], top_n: int = 6
    ) -> list[NodeWithScore]:
        """Reorder passages by relevance and keep the top N; loading and scoring run off the event loop."""
        if not nodes or not query.strip():
            return nodes[:top_n] if top_n else nodes
        if self._skips_non_latin(query, nodes):
            return nodes[:top_n] if top_n else nodes
        return await asyncio.to_thread(self._rerank_sync, query, nodes, top_n)


_instance: Reranker | None = None
_instance_lock = threading.Lock()


def get_reranker(backend: str = "", model: str = "") -> Reranker:
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = Reranker(backend=backend, model=model)
    return _instance


def set_reranker(reranker: Reranker | None) -> None:
    """Replace the process-wide instance. For tests and benchmarks."""
    global _instance
    with _instance_lock:
        _instance = reranker
