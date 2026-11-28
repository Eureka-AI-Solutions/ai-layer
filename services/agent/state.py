"""
Agent state. Tracks the reasoning loop: what was tried, retrieved docs,
confidence level, and iteration count.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from llama_index.core.schema import NodeWithScore

from models.events.message import ChatHistoryMessage
from services.agent.answer_controls import EffectiveSettings

if TYPE_CHECKING:
    from services.retrieval.query_embeddings import QueryEmbeddings


@dataclass
class AgentState:
    """Mutable state carried through one agent execution."""

    question: str
    document_ids: list[str]
    history: list[ChatHistoryMessage] = field(default_factory=list)

    # The follow-up resolved against `history`; retrieval searches this.
    standalone_question: str = ""

    # set when the dense union returned more than top_n, the generator budget scales to it
    passage_cap: int = 0

    # one per chat message, shared by every retrieval and sub-state
    embeddings: "QueryEmbeddings | None" = None

    # Per request: the executor is shared by every concurrent chat.
    message_id: str | None = None
    session_id: str | None = None

    # None means "as configured" (eval harness, older callers).
    settings: EffectiveSettings | None = None

    retrieval_focus: str = "auto"
    steps: list[dict] = field(default_factory=list)
    abstained: bool = False

    # socratic changes only the final generation prompt
    socratic: bool = False

    # standard | socratic | brief | deep | exam
    answer_style: str = "standard"

    # Pins the initial strategy (eval harness or per-message focus); conversational turns still short-circuit.
    force_strategy: str = ""
    strategy_pinned_by: str = ""  # "" | "eval" | "user"
    route: str = ""
    position: str = ""  # "start" | "end" when the question targets a document's edges
    strategy: str = ""  # current retrieval strategy being tried

    # Retrieved context
    nodes: list[NodeWithScore] = field(default_factory=list)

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
    sub_queries: list[str] = field(default_factory=list)
    coverage: list[dict] = field(default_factory=list)
    batch: list[dict] = field(default_factory=list)

    # Tree level that answered: "summary" | "chunks" (structural), "collapsed" (RAPTOR), "" otherwise.
    retrieval_depth: str = ""

    # Final output
    citations: list[dict] = field(default_factory=list)

    @property
    def has_budget(self) -> bool:
        return self.iteration < self.max_iterations

    @property
    def current_query(self) -> str:
        """the text retrieval searches: latest rewrite, else the standalone question, else the raw one"""
        if self.reformulated_queries:
            return self.reformulated_queries[-1]
        return self.standalone_question or self.question
