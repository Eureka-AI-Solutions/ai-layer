import traceback

from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core import VectorStoreIndex
from qdrant_client import AsyncQdrantClient

from clients.api_client import APIClient
from handlers.base import BaseHandler
from services.graph.knowledge_graph import KnowledgeGraph
from models.events.message import ChatMessageCreatedEvent, ChatMessageDeletedEvent
from models.routing_keys import RoutingKeys
from services.agent.agent_executor import AgentExecutor
from services import instrumentation
from services.agent.answer_controls import resolve_answer_style
from services.agent.state import AgentState
from services.agent.trace import build_trace


class ChatMessageHandler(BaseHandler):
    handles_events = [RoutingKeys.CHAT_MESSAGE_CREATED, RoutingKeys.CHAT_MESSAGE_DELETED]

    def __init__(self,
                 index: VectorStoreIndex,
                 vector_store: QdrantVectorStore,
                 qdrant_client: AsyncQdrantClient,
                 knowledge_graph: KnowledgeGraph | None
    ):
        self.api_client = APIClient()
        self.agent = AgentExecutor(
            index=index,
            vector_store=vector_store,
            qdrant_client=qdrant_client,
            knowledge_graph=knowledge_graph,
            api_client=self.api_client
        )

    async def _on_chat_message_created(self, event: ChatMessageCreatedEvent):
        message_id = event.message_id
        session_id = event.session_id
        session_title = event.session_title
        user_id = event.user_id
        chat_session_history = event.history
        states: list[AgentState] = []

        try:
            with instrumentation.request_meter() as meter:
                stream, citations = await self.agent.run_stream(
                    question=event.content,
                    document_ids=event.document_ids or [],
                    user_id=user_id,
                    history=chat_session_history,
                    message_id=message_id,
                    session_id=session_id,
                    socratic=event.socratic_mode,
                    retrieval_focus=event.retrieval_focus,
                    answer_style=resolve_answer_style(event.answer_style, event.socratic_mode),
                    retrieval_settings=event.retrieval_settings,
                    state_out=states,
                )

                if stream is None:
                    await self.api_client.send_error(
                        message_id=message_id,
                        session_id=session_id,
                        error="Failed to process your question. Please try again.",
                    )
                    return

                full_response = ""
                async for chunk in stream:
                    full_response += chunk
                    await self.api_client.send_chunk(
                        message_id=message_id,
                        session_id=session_id,
                        chunk=chunk,
                    )

            # Save complete message to database 
            saved_message_id = await self.api_client.send_complete_message(
                message_id=message_id,
                session_id=session_id,
                content=full_response,
            )

            # Sent even without citations: abstained, conversational and web answers have a trace
            if saved_message_id:
                await self.api_client.send_citations(
                    message_id=saved_message_id,
                    citations=citations or [],
                    trace=self._build_trace(states, meter),
                )

            # Send done signal after message and citations are saved
            await self.api_client.send_chunk(
                message_id=message_id,
                session_id=session_id,
                chunk="",
                done=True,
            )

            # After done, so the title call never delays the first token
            await self._update_title(session_id, session_title, chat_session_history[-5:])

        except Exception as e:
            print(f"[ChatMessageHandler] Error processing message: {e}")
            traceback.print_exc()
            # Notify the client that something went wrong
            await self.api_client.send_error(
                message_id=message_id,
                session_id=session_id,
                error="Something went wrong while generating a response. Please try again.",
            )

    @staticmethod
    def _build_trace(states: list[AgentState], meter) -> dict | None:
        """The trace is a nicety: failing to build it must never fail the answer."""
        if not states:
            return None
        try:
            return build_trace(states[0], meter)
        except Exception as e:
            print(f"[ChatMessageHandler] Trace build failed: {e}")
            return None

    async def _update_title(self, session_id: str, session_title: str, latest_messages):
        """Never fails the answer."""
        try:
            await self.agent.update_chat_title(session_id, session_title, latest_messages)
        except Exception as e:
            print(f"[ChatMessageHandler] Title update failed: {e}")

    async def _on_chat_message_deleted(self, event: ChatMessageDeletedEvent):
        pass
