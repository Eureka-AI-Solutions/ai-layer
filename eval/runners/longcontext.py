"""long-context runner: the whole corpus in the prompt, no retrieval"""
from __future__ import annotations

import asyncio
import os
import re
import time
from collections import deque

from eval.core import evidence
from eval.runners.base import RunOutcome

# free tiers are strict (gemini allows 5 rpm), so pace and retry

_RATE_LIMIT_MARKERS = (
    "429", "rate limit", "rate_limit", "resource_exhausted",
    "quota", "too many requests", "overloaded",
)

# Providers state how long to wait, in a few different shapes.
_RETRY_AFTER_PATTERNS = (
    re.compile(r"retry in\s+([\d.]+)\s*s", re.I),
    re.compile(r"retryDelay['\"]?\s*:\s*['\"]?([\d.]+)s", re.I),
    re.compile(r"retry-after['\"]?\s*:\s*['\"]?([\d.]+)", re.I),
)


def _is_rate_limit(exc: Exception) -> bool:
    blob = f"{type(exc).__name__} {exc}".lower()
    return any(marker in blob for marker in _RATE_LIMIT_MARKERS)


def _retry_after(exc: Exception) -> float | None:
    blob = str(exc)
    for pattern in _RETRY_AFTER_PATTERNS:
        m = pattern.search(blob)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


class _MinuteLimiter:
    """Keep at most `rpm` calls in any rolling 60 seconds. 0 disables."""

    def __init__(self, rpm: int):
        self.rpm = max(0, rpm)
        self._calls: deque[float] = deque()

    async def acquire(self) -> None:
        if not self.rpm:
            return
        while True:
            now = time.monotonic()
            while self._calls and now - self._calls[0] >= 60.0:
                self._calls.popleft()
            if len(self._calls) < self.rpm:
                self._calls.append(now)
                return
            wait = 60.0 - (now - self._calls[0]) + 0.25
            print(f"  [rate] {self.rpm}/min reached, waiting {wait:.0f}s")
            await asyncio.sleep(wait)

# usd per million tokens (input, output), override with LC_PRICING
_DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    "gemini-2.5-pro":       (1.25, 10.00),
    "gemini-2.5-flash":     (0.30, 2.50),
    "gpt-5":                (1.25, 10.00),
    "gpt-5-mini":           (0.25, 2.00),
    "anthropic/claude-sonnet-4.5": (3.00, 15.00),
    "anthropic/claude-opus-4.5":   (5.00, 25.00),
    # Rates as published August 2026; re-check before quoting a cost figure.
    "o4-mini":              (1.10, 4.40),
    "gpt-5.4-nano":         (0.20, 1.25),
    "anthropic/claude-sonnet-5":  (2.00, 10.00),
    "anthropic/claude-3-haiku":   (0.25, 1.25),
    "anthropic/claude-opus-5":    (5.00, 25.00),
}

# An unpriced model is recorded as cost UNKNOWN, never as zero.
UNPRICED = None

PROMPT = (
    "Answer using only the documents provided. Do not use web search and do not "
    "use prior knowledge. If the documents do not contain the answer, say so "
    "explicitly rather than inferring one.\n\n"
    "Question: {question}"
)

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-pro",
    "openai": "gpt-5",
    "claude": "anthropic/claude-sonnet-4.5",
}


def _pricing() -> tuple[dict[str, tuple[float, float]], str]:
    raw = os.getenv("LC_PRICING")
    if not raw:
        return dict(_DEFAULT_PRICING), "built-in estimates (verify before publishing)"
    import json
    try:
        blob = json.loads(raw)
        table = dict(_DEFAULT_PRICING)
        table.update({k: (float(v[0]), float(v[1])) for k, v in blob.items()})
        return table, "LC_PRICING override"
    except Exception as e:
        print(f"[longcontext] bad LC_PRICING ({e}); using built-in table")
        return dict(_DEFAULT_PRICING), "built-in estimates (LC_PRICING was invalid)"


class LongContextRunner:
    """One question, one API call, whole corpus in the prompt."""

    def __init__(self, system: str, corpus_dir: str, model: str = "", rpm: int = 0, max_retries: int = 5):
        if not corpus_dir:
            raise SystemExit(
                "--runner longcontext requires --corpus <dir>: the whole corpus "
                "goes into every prompt, so it must be readable from disk."
            )
        self.system = system
        self.model = model or os.getenv("LC_MODEL") or DEFAULT_MODELS.get(system, "")
        if not self.model:
            raise SystemExit(f"no model for system {system!r}; set LC_MODEL")

        self.pricing, self.pricing_source = _pricing()
        self.priced = self.model in self.pricing
        if not self.priced:
            print(
                f"[longcontext] WARNING: no price for {self.model!r}. Token counts stay exact, "
                f"but cost will be reported as UNKNOWN rather than $0; a run without a "
                f"price cannot appear in a cost comparison. Fix with:\n"
                f"    export LC_PRICING='{{\"{self.model}\": [<$/M in>, <$/M out>]}}'"
            )

        # same concatenation as evidence.load_corpus, so the model and the judge read the same text
        self.corpus, _, labels = evidence.load_corpus(corpus_dir)
        self.corpus_files = len(labels)
        self.name = f"longcontext:{system}:{self.model}"

        self._client = None
        self._limiter = _MinuteLimiter(rpm)
        self._max_retries = max_retries
        print(
            f"[longcontext] {system} | {self.model} | corpus "
            f"{len(self.corpus):,} chars across {self.corpus_files} files"
            + (f" | pacing {rpm} req/min" if rpm else " | unpaced")
        )

    # backends

    def _gemini(self, prompt: str) -> tuple[str, int, int]:
        from google import genai

        if self._client is None:
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                raise SystemExit("GEMINI_API_KEY is not set")
            self._client = genai.Client(api_key=key)

        resp = self._client.models.generate_content(model=self.model, contents=prompt)
        usage = getattr(resp, "usage_metadata", None)
        return (
            (resp.text or "").strip(),
            int(getattr(usage, "prompt_token_count", 0) or 0),
            int(getattr(usage, "candidates_token_count", 0) or 0),
        )

    def _openai_compatible(self, prompt: str, base_url: str | None, key_env: str) -> tuple[str, int, int]:
        from openai import OpenAI

        if self._client is None:
            key = os.getenv(key_env)
            if not key:
                raise SystemExit(f"{key_env} is not set")
            self._client = OpenAI(api_key=key, base_url=base_url) if base_url else OpenAI(api_key=key)

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        usage = resp.usage
        return (
            (resp.choices[0].message.content or "").strip(),
            int(getattr(usage, "prompt_tokens", 0) or 0),
            int(getattr(usage, "completion_tokens", 0) or 0),
        )

    def _call(self, prompt: str) -> tuple[str, int, int]:
        if self.system == "gemini":
            return self._gemini(prompt)
        if self.system == "openai":
            return self._openai_compatible(prompt, None, "OPENAI_API_KEY")
        if self.system == "claude":
            # Routed through OpenRouter so no separate Anthropic key is needed.
            return self._openai_compatible(
                prompt, "https://openrouter.ai/api/v1", "OPEN_ROUTER_API_KEY"
            )
        raise SystemExit(f"unknown system {self.system!r} (expected: gemini, openai, claude)")

    # runner interface

    async def resolve_document(self, doc_name: str) -> str:
        return doc_name

    async def _call_with_retry(self, prompt: str) -> tuple[str, int, int]:
        """One answer, retrying on rate limits; latency covers the successful attempt only."""
        attempt = 0
        while True:
            await self._limiter.acquire()
            try:
                started = time.perf_counter()
                answer, in_tok, out_tok = await asyncio.to_thread(self._call, prompt)
                self._last_call_ms = (time.perf_counter() - started) * 1000
                return answer, in_tok, out_tok
            except Exception as e:
                if not _is_rate_limit(e) or attempt >= self._max_retries:
                    raise
                delay = _retry_after(e) or min(60.0, 2.0 ** attempt * 5.0)
                attempt += 1
                print(
                    f"  [rate] {type(e).__name__}, waiting {delay:.0f}s, "
                    f"retry {attempt}/{self._max_retries}"
                )
                await asyncio.sleep(delay + 0.5)

    async def ask(self, question: str, doc_id: str) -> RunOutcome:
        prompt = f"{self.corpus}\n\n---\n\n{PROMPT.format(question=question)}"
        self._last_call_ms = 0.0

        try:
            answer, in_tok, out_tok = await self._call_with_retry(prompt)
        except Exception as e:
            return RunOutcome(answer="", error=f"{type(e).__name__}: {e}")

        elapsed_ms = self._last_call_ms
        if self.priced:
            rate_in, rate_out = self.pricing[self.model]
            cost = round((in_tok * rate_in + out_tok * rate_out) / 1_000_000, 6)
        else:
            cost = UNPRICED

        return RunOutcome(
            answer=answer,
            route="long_context",
            strategy=self.model,
            # no retrieval, so faithfulness and context_precision are n/a
            contexts=[],
            latency_ms=int(elapsed_ms),
            meter={
                "cost_usd": cost,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "llm_calls": 1,
                # non-streaming, so ttft equals total time
                "ttft_ms": int(elapsed_ms),
                "total_ms": int(elapsed_ms),
                "context_chars": len(self.corpus),
                "nodes_retrieved": 0,
                "stages_ms": {"generate": int(elapsed_ms)},
                "cost_by_preset": {"long_context": cost} if cost is not None else {},
                "tokens_by_preset": {
                    "long_context": {"input": in_tok, "output": out_tok, "calls": 1}
                },
            },
        )

    async def aclose(self) -> None:
        return None
