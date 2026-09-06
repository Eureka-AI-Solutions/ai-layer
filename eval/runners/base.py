"""Shared runner result type."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RunOutcome:
    answer: str
    route: str = ""
    strategy: str = ""
    # Which level of the tree answered, for the hierarchy ablation.
    depth: str = ""
    # retrieved node counts by origin, leaves vs summaries
    node_sources: dict = field(default_factory=dict)
    contexts: list[str] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    latency_ms: int = 0
    error: str = ""
    # cost and stage latency, empty for transcript runs
    meter: dict = field(default_factory=dict)
