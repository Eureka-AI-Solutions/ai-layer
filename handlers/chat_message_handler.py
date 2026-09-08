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
from services.agent.answer_controls import resolve_answer_style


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

        try:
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
            )

            if stream is None:
                await self.api_client.send_error(
                    message_id=message_id,
                    session_id=session_id,
                    error="Failed to process your question. Please try again.",
                )
                return
            
            # Update the title or keep the same if messages are relevant
            await self.agent.update_chat_title(session_title, chat_session_history[-5:])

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

            # Save citations before signaling done
            if saved_message_id and citations:
                await self.api_client.send_citations(
                    message_id=saved_message_id,
                    citations=citations,
                )

            # Send done signal after message and citations are saved
            await self.api_client.send_chunk(
                message_id=message_id,
                session_id=session_id,
                chunk="",
                done=True,
            )

        except Exception as e:
            print(f"[ChatMessageHandler] Error processing message: {e}")
            traceback.print_exc()
            # Notify the client that something went wrong
            await self.api_client.send_error(
                message_id=message_id,
                session_id=session_id,
                error="Something went wrong while generating a response. Please try again.",
            )

    async def _on_chat_message_deleted(self, event: ChatMessageDeletedEvent):
        pass
