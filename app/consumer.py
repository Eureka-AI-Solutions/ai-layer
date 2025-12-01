# app/consumer.py
import json
import traceback
from typing import Dict, Any
import aio_pika
from aio_pika.abc import AbstractIncomingMessage

import config
from app.ai.ai import ai_engine
from app.api.service import (
    send_chunk,
    save_complete_message,
    update_chat_title, get_chat_session
)
from app.documents import document_client

TITLE_REGENERATION_FREQUENCY = 15


class MessageConsumer:
    def __init__(self):
        self.connection = None
        self.channel = None

    async def start(self):
        self.connection = await aio_pika.connect_robust(config.RABBITMQ_URL)
        self.channel = await self.connection.channel()

        await self.channel.set_qos(prefetch_count=10)

        exchange = await self.channel.declare_exchange(
            config.RABBITMQ_EXCHANGE,
            aio_pika.ExchangeType.TOPIC,
            durable=True
        )

        queue = await self.channel.declare_queue(
            config.RABBITMQ_QUEUE,
            durable=True
        )

        await queue.bind(exchange, "#")

        print(f"Consumer started, listening on queue: {config.RABBITMQ_QUEUE}")

        # Start consuming messages
        async with queue.iterator() as queue_iter:
            async for message in queue_iter:
                await self._process_message(message)

    async def _process_message(self, message: AbstractIncomingMessage):
        async with message.process():
            try:
                data = json.loads(message.body)
                await self._handle_chat_message(data)

            except json.JSONDecodeError as e:
                print(f"Invalid JSON in message: {e}")

            except Exception as e:
                print(f"Error processing message: {e}")
                traceback.print_exc()

    async def _handle_chat_message(self, data: Dict[str, Any]):
        message_id = data['message_id']
        session_id = data['session_id']
        document_map = data.get('documents_map', {})
        content = data['content']

        print(f"Processing message {message_id} for session {session_id}")

        if document_map:
            print(f"Processing {len(document_map)} document(s)...")
            try:
                await document_client.process_documents(document_map, session_id)
                print(f"Documents processed successfully")
            except Exception as e:
                print(f"Document processing failed: {e}")

        chat_session = await get_chat_session(session_id)
        recent_messages = chat_session.get('messages', [])
        current_title = chat_session.get('title', 'New Chat')

        full_response = ""

        try:
            async for chunk in ai_engine.stream_with_debug(content, session_id):
                full_response += chunk

                await send_chunk({
                    "message_id": message_id,
                    "session_id": session_id,
                    "chunk": chunk,
                    "done": False
                })

            await send_chunk({
                "message_id": message_id,
                "session_id": session_id,
                "chunk": "",
                "done": True
            })

            await save_complete_message({
                "sessionId": session_id,
                "sender": "assistant",
                "content": full_response
            })

            if self._should_update_title(len(recent_messages)):
                await self._update_title(session_id, recent_messages, current_title)

        except Exception as e:
            print(f"Error streaming response: {e}")
            traceback.print_exc()

            await send_chunk({
                "message_id": message_id,
                "session_id": session_id,
                "chunk": "",
                "done": True,
                "error": str(e)
            })

    def _should_update_title(self, message_count: int) -> bool:
        return (message_count + 2) % TITLE_REGENERATION_FREQUENCY == 0

    async def _update_title(self, session_id: str, recent_messages: list, current_title: str):
        try:
            print("Updating title...")
            updated_title = ai_engine.generate_chat_title(recent_messages, current_title)
            await update_chat_title(session_id, updated_title)
            print(f"Title updated: {updated_title}")

        except Exception as e:
            print(f"Title update failed: {e}")

    async def stop(self):
        if self.channel:
            await self.channel.close()
        if self.connection:
            await self.connection.close()


consumer = MessageConsumer()


async def start_consumer():
    await consumer.start()