from abc import ABC


class BaseHandler(ABC):
    handles_events: list = []

    async def handle(self, event) -> None:
        method_name = f"_on_{event.event_type.lower()}"
        method = getattr(self, method_name, None)
        if method:
            await method(event)
        else:
            print(f"No method for event: {event.event_type}")