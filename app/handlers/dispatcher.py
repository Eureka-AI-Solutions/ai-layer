from app.handlers.base import BaseHandler
from models.events.base import BaseEvent


class EventDispatcher:
    def __init__(self, handlers: list[BaseHandler]):
        self._registry: dict = {}
        for handler in handlers:
            for event_type in handler.handles_events:
                self._registry[event_type] = handler

    async def dispatch(self, event: BaseEvent):
        handler = self._registry.get(event.event_type)
        if handler:
            await handler.handle(event)
        else:
            print(f"No handler registered for: {event.event_type}")

