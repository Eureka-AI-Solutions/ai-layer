"""per-answer trace the inspector renders, no chunk text"""
from __future__ import annotations

import config
from services.agent.answer_controls import resolve_settings
from services.agent.state import AgentState
from services.instrumentation import QueryMeter
from services.llm_provider import model_for
from services.retrieval.reranker import DEFAULT_MODELS

TRACE_VERSION = 1
EMBEDDING_MODEL = config.EMBEDDING_MODEL
STAGES = ("condense", "route", "embed", "retrieve", "rerank", "grade", "generate")
MAX_TEXT = 500
_RERANKER_OFF = ("", "off", "none", "false", "0")


def _reranker_label() -> str:
    backend = (config.RERANKER_BACKEND or "").strip().lower()
    if backend in _RERANKER_OFF:
        return "off"
    model = config.RERANKER_MODEL or DEFAULT_MODELS.get(backend, "")
    return f"{backend}:{model}" if model else backend


def _meter_block(meter: QueryMeter | None) -> dict:
    if meter is None:
        return {"ttft_ms": 0, "total_ms": 0, "stages_ms": {s: 0 for s in STAGES}, "calls": [], "cost_usd": None,
                "cost_sources": {}}
    stages = {s: 0 for s in STAGES}
    stages.update({k: max(0, int(v)) for k, v in meter.stages.items()})
    cost = meter.cost_usd
    return {
        "ttft_ms": int(meter.ttft_ms),
        "total_ms": int(meter.total_ms),
        "stages_ms": stages,
        "calls": [
            {
                "preset": c.preset,
                "model": c.model,
                "input_tokens": c.input_tokens,
                "output_tokens": c.output_tokens,
                "cost_usd": None if c.cost_usd is None else round(c.cost_usd, 6),
                "cost_source": c.cost_source,
            }
            for c in meter.calls
        ],
        "cost_usd": None if cost is None else round(cost, 6),
        "cost_sources": meter.cost_sources(),
    }


def build_trace(state: AgentState, meter: QueryMeter | None) -> dict:
    settings = state.settings or resolve_settings(None)
    return {
        "v": TRACE_VERSION,
        "route": state.route,
        "position": state.position,
        "strategy_pinned_by": state.strategy_pinned_by if state.strategy_pinned_by == "user" else "",
        "standalone_question": (state.standalone_question or state.question)[:MAX_TEXT],
        "settings": {
            "retrieval_focus": state.retrieval_focus,
            "answer_style": state.answer_style,
            "candidates": settings.candidates,
            "top_n": settings.top_n,
            "rerank": settings.rerank,
            "relevance_check": settings.relevance_check,
            "temperature": settings.temperature,
            "generation_model": settings.generation_model,
        },
        "steps": [{**step, "query": (step.get("query") or "")[:MAX_TEXT]} for step in state.steps],
        "batch": [{**item, "question": (item.get("question") or "")[:MAX_TEXT]} for item in state.batch],
        "abstained": state.abstained,
        "sources_in_prompt": len(state.citations),
        "meter": _meter_block(meter),
        "models": {
            "fast": model_for("fast"),
            "reasoning": model_for("reasoning"),
            "grader": model_for(config.LLM_GRADER_PRESET),
            "generation": settings.generation_model or model_for("generation"),
            "embedding": EMBEDDING_MODEL,
            "reranker": _reranker_label(),
        },
    }
