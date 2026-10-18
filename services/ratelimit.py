import asyncio
import time
from collections import deque

import config

WINDOW_SECONDS = 60.0


class TokenBudget:
    """Sliding-window tokens-per-minute budget shared by concurrent callers."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._events: deque[tuple[float, int]] = deque()
        self._lock = asyncio.Lock()

    def _used(self, now: float) -> int:
        while self._events and now - self._events[0][0] > WINDOW_SECONDS:
            self._events.popleft()
        return sum(t for _, t in self._events)

    async def acquire(self, tokens: int) -> None:
        if self.per_minute <= 0:
            return
        while True:
            async with self._lock:
                now = time.monotonic()
                if self._used(now) + tokens <= self.per_minute or not self._events:
                    self._events.append((now, tokens))
                    return
                wait = WINDOW_SECONDS - (now - self._events[0][0])
            await asyncio.sleep(min(max(wait, 0.1), 5.0))


def estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1


ingest_budget = TokenBudget(config.LLM_INGEST_TPM)
