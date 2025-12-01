from typing import TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph import MessagesState

from app.ai.helpers import REWRITE_PROMPT, GENERATE_PROMPT, GENERATE_WITHOUT_CONTEXT, SYSTEM_MESSAGE
from app.documents import document_client


@tool(description="Retrieve relevant documents from the vector store.")
def retrieve_context(query: str, cfg: RunnableConfig) -> str:
    session_id = cfg.get("configurable", {}).get("thread_id")
    if session_id is None or document_client is None:
        return query
    try:
        docs = document_client.vector_store.similarity_search(query, k=3, filter={"session_id": session_id})
        if not docs:
            return "No relevant documents found. I don't have information about this in your uploaded files."

        formatted_docs = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get('source', 'Unknown')
            content = doc.page_content.strip()
            formatted_docs.append(f"[Document {i} - {source}]\n{content}")

        result = "\n\n".join(formatted_docs)
        return f"Found {len(docs)} relevant document(s):\n\n{result}"
    except Exception as e:
        print(f"Error retrieving documents: {e}")
        return "Error accessing documents. Please try again."


class AgentState(TypedDict):
    messages: list
    grade: str
    rewrite_count: int


class ResponseAgent:
    def __init__(self):
        self.agent = init_chat_model(model="gpt-4o-mini")
        self.system_msg = SystemMessage(content=SYSTEM_MESSAGE)

    def generate_query_or_respond(self, state: AgentState):
        print("========================= generate_query_or_respond =========================")
        messages = [self.system_msg] + state["messages"]
        response = self.agent.bind_tools([retrieve_context]).invoke(messages)
        return {"messages": [response], "rewrite_count": state.get("rewrite_count", 0)}

    def rewrite_question(self, state: AgentState):
        print("========================= rewrite_question =========================")
        rewrite_count = state["rewrite_count"]
        if rewrite_count >= 2:
            print("Max rewrites reached, proceeding with current context")
            return {"grade": "yes"}

        question = state["messages"][0].content
        prompt = REWRITE_PROMPT.format(question=question)
        response = self.agent.invoke([{"role": "user", "content": prompt}])
        return {
            "messages": [HumanMessage(content=response.content)],
            "rewrite_count": rewrite_count + 1,
            "grade": None
        }

    def generate_response(self, state: AgentState):
        print("========================= generate_response =========================")
        question = state["messages"][0].content

        context = None
        for msg in reversed(state["messages"]):
            if hasattr(msg, "type") and msg.type == "tool":
                context = msg.content
                break

        prompt = GENERATE_PROMPT.format(question=question, context=context)
        if not context or "No relevant documents" in context:
            prompt = GENERATE_WITHOUT_CONTEXT.format(question=question)

        response = self.agent.invoke([{"role": "user", "content": prompt}])
        return {"messages": [response]}
