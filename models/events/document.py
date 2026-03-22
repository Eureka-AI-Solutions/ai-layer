from models.events.base import BaseEvent


class DocumentCreatedEvent(BaseEvent):
    id: str
    name: str
    url: str
    ext: str


class DocumentDeletedEvent(BaseEvent):
    id: str
