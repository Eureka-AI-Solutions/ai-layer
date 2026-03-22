"""Map-Reduce summarizer for global document description queries."""

import asyncio
from typing import AsyncGenerator

from app.services.agent.prompts import MAP_SUMMARIZE_PROMPT, REDUCE_SUMMARIZE_PROMPT
from app.services.llm_provider import get_llm

# Max chunks to summarize - evenly sampled from the full document
MAX_SAMPLE_CHUNKS = 30
# How many map calls to run concurrently
BATCH_SIZE = 3
# Delay between batches (seconds) to stay under Groq TPM limits
BATCH_DELAY = 2.0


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

        # Sample for large documents
        sampled = _sample_chunks(chunks, MAX_SAMPLE_CHUNKS)
        print(f"[Summarizer] Map step: {len(sampled)} chunks "
              f"(sampled from {len(chunks)}) for '{doc_name}'")

        summaries = await self._map_batched(sampled)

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

        for chunk in self.reduce_llm.stream_complete(prompt):
            yield chunk.delta
