"""the two per-message answer controls: retrieval focus and answer style"""

from dataclasses import dataclass

# Retrieval focus -> UI metadata. Order matters: `auto` first.
RETRIEVAL_FOCUS: dict[str, dict] = {
    "auto": {
        "label": "Auto",
        "best_for": "Let the system pick based on your question.",
    },
    "pinpoint": {
        "label": "Pinpoint a fact",
        "best_for": "One specific definition or statement, matched by meaning.",
    },
    "exact": {
        "label": "Exact terms + meaning",
        "best_for": "Names, numbers, codes or exact phrases: keyword and meaning search combined.",
    },
    "conceptual": {
        "label": "Explain a concept",
        "best_for": "How or why something works - ideas spread across sections.",
    },
    "compare": {
        "label": "Compare & connect",
        "best_for": "Weighing two topics, or combining facts across documents.",
    },
    "summary": {
        "label": "Whole document",
        "best_for": "What a document is about overall - its purpose, main points.",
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
    "exact": "hybrid_search",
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


CANDIDATES_RANGE = (6, 100)
TOP_N_RANGE = (3, 30)
TEMPERATURE_RANGE = (0.0, 1.0)

_RERANKER_OFF = ("", "off", "none", "false", "0")


@dataclass(frozen=True)
class EffectiveSettings:
    candidates: int
    top_n: int
    rerank: bool
    relevance_check: bool
    temperature: float | None
    generation_model: str | None = None


def _clamp(value, bounds):
    return max(bounds[0], min(bounds[1], value))


def resolve_settings(requested=None) -> EffectiveSettings:
    """unset fields keep config defaults, chosen ones are clamped and top_n never exceeds candidates"""
    import config

    def get(name):
        return getattr(requested, name, None) if requested is not None else None

    candidates, top_n = get("candidates"), get("top_n")
    cand_set, top_set = candidates is not None, top_n is not None
    candidates = _clamp(candidates, CANDIDATES_RANGE) if cand_set else config.VECTOR_CANDIDATES
    top_n = _clamp(top_n, TOP_N_RANGE) if top_set else config.RERANKER_TOP_N
    if cand_set or top_set:
        top_n = min(top_n, candidates)

    reranker_on = (config.RERANKER_BACKEND or "").strip().lower() not in _RERANKER_OFF
    rerank = get("rerank")
    temperature = get("temperature")
    relevance_check = get("relevance_check")
    generation_model = get("generation_model")
    if generation_model not in config.LLM_GENERATION_CHOICES:
        generation_model = None
    return EffectiveSettings(
        candidates=candidates,
        top_n=top_n,
        rerank=reranker_on and (True if rerank is None else rerank),
        relevance_check=True if relevance_check is None else relevance_check,
        temperature=None if temperature is None else _clamp(float(temperature), TEMPERATURE_RANGE),
        generation_model=generation_model,
    )
