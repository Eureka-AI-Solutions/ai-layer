"""per-query cost and latency accounting"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from services import pricing


def pricing_source() -> str:
    return pricing.describe()


@dataclass
class Call:
    preset: str
    model: str
    input_tokens: int
    output_tokens: int
    provider: str = ""
    billed_usd: float | None = None

    @property
    def cost_source(self) -> str:
        """'billed' (the provider reported the charge), 'live' (fetched price), 'table' (static), or '' (unpriced)."""
        if self.billed_usd is not None:
            return "billed"
        return pricing.rate_for(self.model, self.provider)[1]

    @property
    def cost_usd(self) -> float | None:
        """None, not zero, for a model with no rate anywhere: unpriced is not free."""
        if self.billed_usd is not None:
            return self.billed_usd
        rate, _ = pricing.rate_for(self.model, self.provider)
        if rate is None:
            return None
        return (self.input_tokens * rate[0] + self.output_tokens * rate[1]) / 1_000_000


@dataclass
class QueryMeter:
    """Accounting for one question, start to finish."""

    stages: dict[str, float] = field(default_factory=dict)
    calls: list[Call] = field(default_factory=list)
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    split_rerank: bool = False
    context_chars: int = 0
    nodes_retrieved: int = 0
    _started: float = field(default_factory=time.perf_counter)

    # totals

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    @property
    def unpriced_models(self) -> list[str]:
        return sorted({c.model for c in self.calls if c.cost_usd is None})

    @property
    def cost_usd(self) -> float | None:
        """None if any call used a model with no published rate; a partial total would under-report."""
        if not self.calls or self.unpriced_models:
            return None
        return sum(c.cost_usd or 0.0 for c in self.calls)

    @property
    def llm_calls(self) -> int:
        return len(self.calls)

    def cost_sources(self) -> dict[str, int]:
        """How many calls were priced each way; the trace shows this next to the total."""
        out: dict[str, int] = {}
        for c in self.calls:
            key = c.cost_source or "unpriced"
            out[key] = out.get(key, 0) + 1
        return out

    def cost_by_preset(self) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for c in self.calls:
            if c.cost_usd is None:
                out[c.preset] = None
            elif out.get(c.preset, 0.0) is not None:
                out[c.preset] = (out.get(c.preset) or 0.0) + c.cost_usd
        return out

    def tokens_by_preset(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for c in self.calls:
            row = out.setdefault(c.preset, {"input": 0, "output": 0, "calls": 0})
            row["input"] += c.input_tokens
            row["output"] += c.output_tokens
            row["calls"] += 1
        return out

    def as_dict(self) -> dict:
        return {
            "cost_usd": None if self.cost_usd is None else round(self.cost_usd, 6),
            "unpriced_models": self.unpriced_models,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "llm_calls": self.llm_calls,
            "ttft_ms": int(self.ttft_ms),
            "total_ms": int(self.total_ms),
            "context_chars": self.context_chars,
            "nodes_retrieved": self.nodes_retrieved,
            "stages_ms": {k: int(v) for k, v in self.stages.items()},
            "cost_by_preset": {k: (None if v is None else round(v, 6)) for k, v in self.cost_by_preset().items()},
            "tokens_by_preset": self.tokens_by_preset(),
            "cost_sources": self.cost_sources(),
        }

    # recording

    def record_stage(self, name: str, ms: float) -> None:
        self.stages[name] = self.stages.get(name, 0.0) + ms

    def mark_first_token(self) -> None:
        if self.ttft_ms == 0.0:
            self.ttft_ms = (time.perf_counter() - self._started) * 1000

    def record_rerank(self, ms: float) -> None:
        if self.split_rerank:
            self.record_stage("rerank", ms)
            self.record_stage("retrieve", -ms)

    def finish(self, sink: list | None = None) -> None:
        self.total_ms = (time.perf_counter() - self._started) * 1000
        if sink is None:
            self.collect_tokens()
        else:
            self.calls.extend(Call(*row) for row in sink)

    def collect_tokens(self) -> None:
        """Drain the per-preset token handlers into this meter."""
        from services.llm_provider import drain_token_events

        for row in drain_token_events():
            self.calls.append(Call(*row))


# Ambient meter: a context variable, so no signature carries a measurement concern

_current: ContextVar[QueryMeter | None] = ContextVar("query_meter", default=None)


def current() -> QueryMeter | None:
    return _current.get()


@contextmanager
def measure_query():
    """Scope one question. Yields the meter; totals are final on exit."""
    from services.llm_provider import reset_token_handlers

    reset_token_handlers()
    meter = QueryMeter()
    token = _current.set(meter)
    try:
        yield meter
    finally:
        meter.finish()
        _current.reset(token)


@contextmanager
def request_meter():
    from services.llm_provider import token_sink

    meter = QueryMeter(split_rerank=True)
    token = _current.set(meter)
    try:
        with token_sink() as sink:
            try:
                yield meter
            finally:
                meter.finish(sink)
    finally:
        _current.reset(token)


@contextmanager
def stage(name: str):
    """Time a named pipeline stage into the ambient meter, if one is active."""
    started = time.perf_counter()
    try:
        yield
    finally:
        meter = _current.get()
        if meter is not None:
            meter.record_stage(name, (time.perf_counter() - started) * 1000)


def record_stage(name: str, ms: float) -> None:
    """Record a stage timed by hand, for spans a `with` block cannot wrap."""
    meter = _current.get()
    if meter is not None:
        meter.record_stage(name, ms)


def record_rerank(ms: float) -> None:
    meter = _current.get()
    if meter is not None:
        meter.record_rerank(ms)


def note_context(chars: int, nodes: int) -> None:
    meter = _current.get()
    if meter is not None:
        meter.context_chars = chars
        meter.nodes_retrieved = nodes


def mark_first_token() -> None:
    meter = _current.get()
    if meter is not None:
        meter.mark_first_token()
