"""
Agent state. Tracks the reasoning loop: what was tried, retrieved docs,
confidence level, and iteration count.
"""

from dataclasses import dataclass, field
from llama_index.core.schema import NodeWithScore

from models.events.message import ChatHistoryMessage


@dataclass
class AgentState:
    """Mutable state carried through one agent execution."""

    question: str
    document_ids: list[str]
    history: list[ChatHistoryMessage] = field(default_factory=list)

    route: str = ""
    strategy: str = ""  # current retrieval strategy being tried

    # Retrieved context
    nodes: list[NodeWithScore] = field(default_factory=list)
    web_results: list[dict] = field(default_factory=list)

    # CRAG evaluation
    crag_verdict: str = ""  # "correct", "ambiguous", "incorrect"
    confidence: float = 0.0

    # Grader rejected retrieved chunks: abstain rather than fall back to the web.
    rejected_by_crag: bool = False

    # Loop control
    iteration: int = 0
    max_iterations: int = 5
    strategies_tried: list[str] = field(default_factory=list)
    reformulated_queries: list[str] = field(default_factory=list)

    # Retrieval depth tracking
    retrieval_depth: str = ""

    # Final output
    citations: list[dict] = field(default_factory=list)

    @property
    def has_budget(self) -> bool:
        return self.iteration < self.max_iterations

    @property
    def current_query(self) -> str:
        """the text retrieval searches: latest rewrite, else the standalone question, else the raw one"""
        return self.reformulated_queries[-1] if self.reformulated_queries else self.question
