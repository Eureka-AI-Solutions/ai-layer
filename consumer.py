"""
RabbitMQ consumer for processing chat messages.
"""
import json
import traceback

import aio_pika
from aio_pika import ExchangeType
from aio_pika.abc import AbstractIncomingMessage

import config
from handlers.dispatcher import EventDispatcher
from config import RABBITMQ_EXCHANGE
from models.events.document import DocumentCreatedEvent, DocumentDeletedEvent
from models.events.message import ChatMessageCreatedEvent, ChatMessageDeletedEvent
from models.events.quiz import QuizRequestedEvent
from models.routing_keys import RoutingKeys

EVENT_MODEL_MAP = {
    RoutingKeys.DOCUMENT_CREATED: DocumentCreatedEvent,
    RoutingKeys.DOCUMENT_DELETED: DocumentDeletedEvent,
    RoutingKeys.CHAT_MESSAGE_CREATED: ChatMessageCreatedEvent,
    RoutingKeys.CHAT_MESSAGE_DELETED: ChatMessageDeletedEvent,
    RoutingKeys.QUIZ_REQUESTED: QuizRequestedEvent,
}

class MessageConsumer:
    """Consumes messages from RabbitMQ and processes them through the AI engine."""

    def __init__(self, dispatcher: EventDispatcher):
        self.queue = None
        self.connection = None
        self.channel = None
        self.dispatcher = dispatcher

    async def start(self):
        self.connection = await aio_pika.connect_robust(config.RABBITMQ_URL)
        self.channel = await self.connection.channel()
        await self.channel.set_qos(prefetch_count=4)
        exchange = await self.channel.declare_exchange(
            RABBITMQ_EXCHANGE,
            ExchangeType.TOPIC,
            durable=True,
        )
        self.queue = await self.channel.declare_queue(config.RABBITMQ_QUEUE, auto_delete=False, durable=True)

        for routing_key in RoutingKeys:
            await self.queue.bind(exchange, routing_key.value)

        await self.queue.consume(self.__handle_message)

    async def __handle_message(self, message: AbstractIncomingMessage):
        try:
            decoded_msg = json.loads(message.body.decode("utf-8"))
            event_type = decoded_msg.get("event_type")
            model = EVENT_MODEL_MAP.get(event_type)
            event = model(**decoded_msg) if model else None
        except Exception as e:
            print(f"dropping undecodable message: {e!r}")
            await message.reject(requeue=False)
            return

        await message.ack()
        print("received message", decoded_msg.get("id"))
        if event is None:
            print("unknown event type", event_type)
            return
        try:
            await self.dispatcher.dispatch(event)
        except Exception as e:
            print(f"handler failed for message {decoded_msg.get('id')}: {e!r}")
            traceback.print_exc()

    async def stop(self):
        if self.connection:
            await self.connection.close()
