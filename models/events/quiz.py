from typing import List

from pydantic import Field

from models.events.base import BaseEvent


class QuizRequestedEvent(BaseEvent):
    """Published by Go after creating a quiz row in status 'generating'."""

    quiz_id: str
    user_id: str
    document_ids: List[str] = Field(default_factory=list)
    num_questions: int
    difficulty: str = "medium"
    topic: str = ""
