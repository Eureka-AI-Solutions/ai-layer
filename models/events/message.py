from typing import List, Optional

from models.events.base import BaseEvent


class ChatMessageCreatedEvent(BaseEvent):
    message_id: str
    content: str
    session_id: str
    user_id: str
    document_ids: Optional[List[str]] = None


class ChatMessageDeletedEvent(BaseEvent):
    message_id: str
    session_id: str
