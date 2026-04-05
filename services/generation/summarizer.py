"""whole-document summaries for global_summary queries"""

import asyncio
from typing import AsyncGenerator

from services.agent.prompts import MAP_SUMMARIZE_PROMPT, REDUCE_SUMMARIZE_PROMPT
from services.llm_provider import get_llm

MAX_SAMPLE_CHUNKS = 30
BATCH_SIZE = 3


def _sample_chunks(chunks: list[str], max_n: int) -> list[str]:
    """Evenly sample chunks across the document to get a representative subset."""
    total = len(chunks)
    if total <= max_n:
        return chunks
    step = (total - 1) / (max_n - 1)
    indices = sorted({min(int(i * step), total - 1) for i in range(max_n)})
    return [chunks[i] for i in indices]


class MapReduceSummarizer:

    def __init__(self):
        self.map_llm = get_llm("fast")
        self.reduce_llm = get_llm("reasoning")

    def _map_chunk(self, chunk_text: str) -> str:
        """Summarize a single chunk."""
        prompt = MAP_SUMMARIZE_PROMPT.format(chunk=chunk_text[:2000])
        try:
            return self.map_llm.complete(prompt).text.strip()
        except Exception as e:
            print(f"[Summarizer] Map failed for chunk: {e}")
            return ""

    async def _map_batched(self, chunks: list[str]) -> list[str]:
        """Map step - process chunks in small batches with delays to stay within Groq rate limits."""
        loop = asyncio.get_event_loop()
        results = []

        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            tasks = [
                loop.run_in_executor(None, self._map_chunk, chunk)
                for chunk in batch
            ]
            batch_results = await asyncio.gather(*tasks)
            results.extend(batch_results)

        return [r for r in results if r]

    async def summarize_stream(self, nodes: list, doc_name: str = "Document") -> AsyncGenerator[str, None]:
        """Stream the final summary."""
        chunks = [n.text if hasattr(n, "text") else str(n) for n in nodes]
        if not chunks:
            yield "No content available for this document."
            return

        summaries = await self._map_batched(chunks)

        if not summaries:
            yield "Failed to generate a summary for this document."
            return

        if len(summaries) == 1:
            yield summaries[0]
            return

        # Reduce with streaming
        print(f"[Summarizer] Reduce step (streaming): combining {len(summaries)} summaries")
        numbered = "\n\n".join(
            f"[Section {i+1}]\n{s}" for i, s in enumerate(summaries)
        )
        prompt = REDUCE_SUMMARIZE_PROMPT.format(
            doc_name=doc_name,
            summaries=numbered,
        )

        async for chunk in await self.reduce_llm.astream_complete(prompt):
            if chunk.delta:
                yield chunk.delta
