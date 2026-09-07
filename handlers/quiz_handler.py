import traceback

from llama_index.core import VectorStoreIndex
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient

from clients.api_client import APIClient
from handlers.base import BaseHandler
from models.events.quiz import QuizRequestedEvent
from models.routing_keys import RoutingKeys
from services.generation.summarizer import Summarizer
from services.quiz.generator import QuizGenerator
from services.retrieval.hierarchical_searcher import HierarchicalSearcher
from services.retrieval.searcher import DocumentSearcher


class QuizHandler(BaseHandler):
    handles_events = [RoutingKeys.QUIZ_REQUESTED]

    def __init__(
        self,
        index: VectorStoreIndex,
        vector_store: QdrantVectorStore,
        qdrant_client: AsyncQdrantClient,
        embed_model: OpenAIEmbedding,
        api_client: APIClient | None = None,
    ):
        self.api_client = api_client or APIClient()
        searcher = DocumentSearcher(index=index, vector_store=vector_store, qdrant_client=qdrant_client)
        hierarchical = HierarchicalSearcher(
            qdrant_client=qdrant_client, embed_model=embed_model, searcher=searcher
        )
        summarizer = Summarizer(
            qdrant_client=qdrant_client, hierarchical_searcher=hierarchical, fast_searcher=searcher
        )
        self.generator = QuizGenerator(hierarchical_searcher=hierarchical, summarizer=summarizer)

    async def _on_quiz_requested(self, event: QuizRequestedEvent):
        try:
            questions = await self.generator.generate(
                document_ids=event.document_ids,
                n=event.num_questions,
                difficulty=event.difficulty,
                topic=event.topic,
            )
        except Exception as e:
            print(f"[QuizHandler] generation failed for {event.quiz_id}: {e}")
            traceback.print_exc()
            await self.api_client.post_quiz_questions(
                event.quiz_id, error=str(e) or "Quiz generation failed."
            )
            return

        if not questions:
            await self.api_client.post_quiz_questions(
                event.quiz_id,
                error="Could not generate any valid questions from the selected documents.",
            )
            return

        await self.api_client.post_quiz_questions(event.quiz_id, questions=questions)
