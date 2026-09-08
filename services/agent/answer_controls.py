"""the two per-message answer controls: retrieval focus and answer style"""

# Retrieval focus -> UI metadata. Order matters: `auto` first.
RETRIEVAL_FOCUS: dict[str, dict] = {
    "auto": {
        "label": "Auto",
        "best_for": "Let the system pick based on your question.",
    },
    "pinpoint": {
        "label": "Pinpoint a fact",
        "best_for": "One specific definition, date, number, or name from a document.",
    },
    "conceptual": {
        "label": "Explain a concept",
        "best_for": "How or why something works — ideas spread across sections.",
    },
    "compare": {
        "label": "Compare & connect",
        "best_for": "Weighing two topics, or combining facts across documents.",
    },
    "summary": {
        "label": "Whole document",
        "best_for": "What a document is about overall — its purpose, main points.",
    },
    "web": {
        "label": "Search the web",
        "best_for": "Something outside your uploaded material.",
    },
}

# Answer style -> UI metadata. Order matters: `standard` first.
ANSWER_STYLE: dict[str, dict] = {
    "standard": {
        "label": "Standard",
        "best_for": "A direct, grounded answer.",
    },
    "socratic": {
        "label": "Socratic",
        "best_for": "Guides you with questions instead of giving the answer outright.",
    },
    "brief": {
        "label": "Brief",
        "best_for": "Just the answer, no elaboration.",
    },
    "deep": {
        "label": "Walk me through it",
        "best_for": "Step by step, with terms defined and an example.",
    },
    "exam": {
        "label": "Exam prep",
        "best_for": "The answer, then a few self-check questions to test yourself.",
    },
}

# Focus value -> pinned strategy; tree/graph strategies degrade to hybrid_search when absent.
FOCUS_STRATEGY: dict[str, str] = {
    "auto": "",
    "pinpoint": "vector_search",
    "conceptual": "raptor_search",
    "compare": "hybrid_graph_search",
    "summary": "global_summary",
    "web": "web_search",
}


def resolve_answer_style(answer_style: str, socratic_mode: bool) -> str:
    """A known non-empty style wins; else fall back to the session's socratic_mode."""
    if answer_style in ANSWER_STYLE:
        return answer_style
    if socratic_mode:
        return "socratic"
    return "standard"


def resolve_focus_strategy(retrieval_focus: str) -> str:
    """Pinned strategy for a focus value; unknown or `auto` gives "" (router decides)."""
    return FOCUS_STRATEGY.get(retrieval_focus, "")
