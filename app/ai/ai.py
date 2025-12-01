from langchain_core.messages import HumanMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from psycopg_pool import AsyncConnectionPool

import config
from app.ai.agent import ResponseAgent, retrieve_context, AgentState
from app.ai.grader import grade_documents, route_after_grading


class AiEngine:
    def __init__(self):
        self.pool: AsyncConnectionPool | None = None
        self.memory: AsyncPostgresSaver | None = None
        self.title_model = None

    async def initialize(self):
        self.pool = AsyncConnectionPool(
            conninfo=config.DATABASE_URL,
            max_size=20,
            kwargs={"autocommit": True, "prepare_threshold": 0},
            open=False
        )
        await self.pool.open()

        self.memory = AsyncPostgresSaver(self.pool)
        await self.memory.setup()

        self.title_model = init_chat_model(
            model="llama-3.1-8b-instant",
            model_provider="openai",
            base_url="https://api.groq.com/openai/v1",
            api_key=config.GROQ_API_KEY,
            streaming=False,
            temperature=0.7
        )

    async def shutdown(self):
        await self.pool.close()

    async def stream(self, prompt: str, session_id: str):
        messages = [HumanMessage(content=prompt)]
        initial_state = {"messages": messages}

        config_dict = {"configurable": {"thread_id": session_id}}
        graph = self.generate_graph()

        async for event in graph.astream(
                initial_state,
                config=config_dict,
                stream_mode="messages"
        ):
            message, metadata = event
            if isinstance(message, AIMessage) and hasattr(message, 'content') and message.content:
                yield message.content

    async def stream_with_debug(self, prompt: str, session_id: str):
        """Stream with pretty printed debug output for each node"""
        messages = [HumanMessage(content=prompt)]
        initial_state = {"messages": messages}

        config_dict = {"configurable": {"thread_id": session_id}}
        graph = self.generate_graph()

        async for event in graph.astream(
                initial_state,
                config=config_dict,
                stream_mode="values"
        ):
            # Pretty print the last message in the state
            if "messages" in event and event["messages"]:
                event["messages"][-1].pretty_print()

            # Also yield content if it's an AI message
            last_message = event.get("messages", [])[-1] if event.get("messages") else None
            if isinstance(last_message, AIMessage) and hasattr(last_message, 'content') and last_message.content:
                yield last_message.content

    def generate_graph(self):
        graph = StateGraph(AgentState)
        agent = ResponseAgent()

        graph.add_node("generate_query_or_respond", agent.generate_query_or_respond)
        graph.add_node("tool_node", ToolNode([retrieve_context]))
        graph.add_node("generate_response", agent.generate_response)
        graph.add_node("rewrite_question", agent.rewrite_question)
        graph.add_node("grade_documents", grade_documents)

        graph.add_edge(START, "generate_query_or_respond")

        graph.add_conditional_edges(
            "generate_query_or_respond",
            tools_condition,
            {"tools": "tool_node", END: END}
        )

        graph.add_edge("tool_node", "grade_documents")

        graph.add_conditional_edges(
            "grade_documents",
            route_after_grading,
            {"generate_response": "generate_response", "rewrite_question": "rewrite_question"}
        )

        graph.add_edge("rewrite_question", "generate_query_or_respond")
        graph.add_edge("generate_response", END)
        return graph.compile(checkpointer=self.memory)

    def generate_chat_title(self, recent_messages: list[dict], current_title: str = "New Chat"):
        context = self._title_context(recent_messages[-8:])

        prompt = f"""
                Generate a concise title (max 6 words).
                Only output the title, no quotes.

                Current title: "{current_title}"

                Recent conversation:
                {context}

                New title:
            """

        response = self.title_model.invoke(prompt)
        return response.content

    def _title_context(self, messages: list[dict]) -> str:
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if len(content) > 200:
                content = content[:200] + "..."
            parts.append(f"{role.capitalize()}: {content}")
        return "\n".join(parts)


ai_engine = AiEngine()