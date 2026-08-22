"""Shared runner result type."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RunOutcome:
    answer: str
    route: str = ""
    strategy: str = ""
    contexts: list[str] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    latency_ms: int = 0
    error: str = ""
