from typing import List, Optional

from pydantic import BaseModel, Field

from models.events.base import BaseEvent


class ChatHistoryMessage(BaseModel):
    role: str
    content: str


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


class ChatMessageDeletedEvent(BaseEvent):
    message_id: str
    session_id: str
