import math
from typing import Any, List, Optional

from pydantic import BaseModel, Field, field_validator

from models.events.base import BaseEvent


class ChatHistoryMessage(BaseModel):
    role: str
    content: str


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value == int(value):
        return int(value)
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


class RetrievalSettings(BaseModel):
    """every field is optional, a parse failure would drop the message"""

    candidates: Optional[int] = None
    top_n: Optional[int] = None
    rerank: Optional[bool] = None
    relevance_check: Optional[bool] = None
    temperature: Optional[float] = None
    generation_model: Optional[str] = None

    @field_validator("generation_model", mode="before")
    @classmethod
    def _model_or_none(cls, value: Any) -> str | None:
        return value.strip()[:200] if isinstance(value, str) and value.strip() else None

    @field_validator("candidates", "top_n", mode="before")
    @classmethod
    def _int_or_none(cls, value: Any) -> int | None:
        return _as_int(value)

    @field_validator("temperature", mode="before")
    @classmethod
    def _float_or_none(cls, value: Any) -> float | None:
        return _as_float(value)

    @field_validator("rerank", "relevance_check", mode="before")
    @classmethod
    def _bool_or_none(cls, value: Any) -> bool | None:
        return value if isinstance(value, bool) else None


class ChatMessageCreatedEvent(BaseEvent):
    message_id: str
    content: str
    session_id: str
    session_title: str
    user_id: str
    # go omits history on a session's first message (omitempty)
    history: List[ChatHistoryMessage] = Field(default_factory=list)
    document_ids: Optional[List[str]] = None
    socratic_mode: bool = False
    retrieval_focus: str = "auto"
    answer_style: str = "standard"
    retrieval_settings: RetrievalSettings = Field(default_factory=RetrievalSettings)

    @field_validator("retrieval_settings", mode="before")
    @classmethod
    def _settings_never_fail(cls, value: Any) -> Any:
        return value if isinstance(value, (dict, RetrievalSettings)) else {}


class ChatMessageDeletedEvent(BaseEvent):
    message_id: str
    session_id: str
