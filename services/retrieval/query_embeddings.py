"""one embedding per distinct query text for a chat message, started early and shared"""
from __future__ import annotations

import asyncio

from services import instrumentation


class QueryEmbeddings:
    def __init__(self, embed_model):
        self._model = embed_model
        self._futures: dict[str, asyncio.Future] = {}
        self._tasks: set[asyncio.Task] = set()

    def prefetch(self, texts: list[str]) -> None:
        """starts one batched call for the texts not requested yet"""
        new = list(dict.fromkeys(t for t in texts if t and t not in self._futures))
        if not new:
            return
        loop = asyncio.get_running_loop()
        futures = {t: loop.create_future() for t in new}
        for fut in futures.values():
            # read the exception so an unawaited failure is not logged
            fut.add_done_callback(lambda f: f.cancelled() or f.exception())
        self._futures.update(futures)
        task = loop.create_task(self._run(new, futures))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _run(self, texts: list[str], futures: dict[str, asyncio.Future]) -> None:
        try:
            with instrumentation.stage("embed"):
                vectors = await self._model.aget_text_embedding_batch(texts)
            for text, vec in zip(texts, vectors):
                futures[text].set_result(vec)
        except BaseException as e:
            for fut in futures.values():
                if not fut.done():
                    fut.set_exception(e if isinstance(e, Exception) else RuntimeError("embedding cancelled"))
            if not isinstance(e, Exception):
                raise

    async def get(self, text: str) -> list[float]:
        if text not in self._futures:
            self.prefetch([text])
        return await self._futures[text]
