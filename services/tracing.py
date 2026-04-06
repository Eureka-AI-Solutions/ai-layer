"""langsmith integration via llamaindex's instrumentation dispatcher"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from llama_index_instrumentation.event_handlers.base import BaseEventHandler
from llama_index.core.schema import TextNode
from llama_index_instrumentation.base.event import BaseEvent
from llama_index.core.instrumentation.events.llm import (
    LLMCompletionEndEvent,
    LLMChatEndEvent,
)
from llama_index.core.instrumentation.events.retrieval import RetrievalEndEvent


class LangSmithEventHandler(BaseEventHandler):
    """forwards llamaindex llm and retrieval events to langsmith as child runs"""

    @classmethod
    def class_name(cls) -> str:
        return "LangSmithEventHandler"

    def handle(self, event: BaseEvent, **kwargs: Any) -> None:
        try:
            from langsmith.run_helpers import get_current_run_tree
            parent = get_current_run_tree()
            if parent is None:
                return

            if isinstance(event, LLMCompletionEndEvent):
                self._log_completion(parent, event)
            elif isinstance(event, LLMChatEndEvent):
                self._log_chat(parent, event)
            elif isinstance(event, RetrievalEndEvent):
                self._log_retrieval(parent, event)
        except Exception:
            pass  # never break the pipeline over tracing

    # LLM completion

    def _log_completion(self, parent: Any, event: LLMCompletionEndEvent) -> None:
        usage = self._extract_usage(event.response)
        model = self._extract_model(event.response)
        now = datetime.now(timezone.utc)

        child = parent.create_child(
            name=f"llm/{model or 'complete'}",
            run_type="llm",
            inputs={"prompt": event.prompt},
            outputs={"text": event.response.text},
            extra={"metadata": {"model": model, **usage}},
            start_time=now,
            end_time=now,
        )
        child.post()

    # LLM chat

    def _log_chat(self, parent: Any, event: LLMChatEndEvent) -> None:
        messages = [
            {"role": m.role.value, "content": str(m.content)}
            for m in event.messages
        ]
        response_text = ""
        if event.response and event.response.message:
            response_text = str(event.response.message.content)

        usage = self._extract_usage(event.response) if event.response else {}
        model = self._extract_model(event.response) if event.response else None
        now = datetime.now(timezone.utc)

        child = parent.create_child(
            name=f"llm/{model or 'chat'}",
            run_type="llm",
            inputs={"messages": messages},
            outputs={"text": response_text},
            extra={"metadata": {"model": model, **usage}},
            start_time=now,
            end_time=now,
        )
        child.post()

    # Retrieval

    def _log_retrieval(self, parent: Any, event: RetrievalEndEvent) -> None:
        query = (
            event.str_or_query_bundle
            if isinstance(event.str_or_query_bundle, str)
            else event.str_or_query_bundle.query_str
        )
        
        docs: list[dict[str, Any]] = []
        for n in event.nodes[:10]:
            # 1. Determine the text for THIS specific node
            if hasattr(n.node, "get_content"):
                node_text = n.node.get_content()[:300]
            elif hasattr(n.node, "text"):
                node_text = getattr(n.node, "text")[:300]
            else:
                node_text = ""

            docs = [
                {
                    "text": node_text,
                    "score": round(n.score, 4) if n.score else None,
                    "source": n.node.metadata.get("name", ""),
                }
                for n in event.nodes[:10]
            ]

        now = datetime.now(timezone.utc)
        child = parent.create_child(
            name="retrieval",
            run_type="retriever",
            inputs={"query": query},
            outputs={"documents": docs, "count": len(event.nodes)},
            start_time=now,
            end_time=now,
        )
        child.post()

    # helpers

    @staticmethod
    def _extract_usage(response: Any) -> dict:
        raw = getattr(response, "raw", None)
        if raw is None:
            return {}
        usage = getattr(raw, "usage", None)
        if usage is None:
            # some providers put usage in additional_kwargs
            kw = getattr(response, "additional_kwargs", {})
            usage = kw.get("usage", {})
            if not usage:
                return {}
        return {
            "prompt_tokens": getattr(usage, "prompt_tokens", usage.get("prompt_tokens") if isinstance(usage, dict) else None),
            "completion_tokens": getattr(usage, "completion_tokens", usage.get("completion_tokens") if isinstance(usage, dict) else None),
            "total_tokens": getattr(usage, "total_tokens", usage.get("total_tokens") if isinstance(usage, dict) else None),
        }

    @staticmethod
    def _extract_model(response: Any) -> str | None:
        raw = getattr(response, "raw", None)
        if raw is None:
            return None
        return getattr(raw, "model", None)


def setup_tracing() -> None:
    """Register the LangSmith event handler with LlamaIndex's dispatcher."""
    import config
    if not (config.LANGSMITH_TRACING and config.LANGSMITH_API_KEY):
        return

    from llama_index_instrumentation import get_dispatcher
    dispatcher = get_dispatcher()

    # Avoid double-registering on hot reload
    for h in dispatcher.event_handlers:
        if isinstance(h, LangSmithEventHandler):
            return

    dispatcher.add_event_handler(LangSmithEventHandler())
    print("[LangSmith] LlamaIndex event handler registered — LLM calls will appear as child runs")
