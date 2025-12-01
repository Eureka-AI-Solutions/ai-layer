from langchain.chat_models import init_chat_model
from langgraph.graph import MessagesState
from pydantic import BaseModel, Field
from typing import Literal

from app.ai.agent import AgentState
from app.ai.helpers import GRADE_PROMPT


class GradeDocuments(BaseModel):
    binary_score: str = Field(
        description="Relevance score: 'yes' if relevant, or 'no' if not relevant"
    )
    reasoning: str = Field(
        description="Brief explanation of the relevant decision"
    )


grader_model = init_chat_model("gpt-4o-mini", temperature=0)


def grade_documents(state: AgentState) -> dict:
    print("========================= grade_documents =========================")
    question = state["messages"][0].content

    context = None
    for msg in reversed(state["messages"]):
        if hasattr(msg, "type") and msg.type == "tool":
            context = msg.content
            break

    if not context:
        return {"grade": "no"}

    prompt = GRADE_PROMPT.format(question=question, context=context)
    response = (
        grader_model
        .with_structured_output(GradeDocuments)
        .invoke([{"role": "user", "content": prompt}])
    )

    return {"grade": response.binary_score}


def route_after_grading(state: AgentState) -> Literal["generate_response", "rewrite_question"]:
    print("========================= route_after_grading =========================")
    grade = state.get("grade", "no")
    rewrite_count = state.get("rewrite_count", 0)

    if rewrite_count >= 2:
        return "generate_response"

    if grade == "yes":
        return "generate_response"
    else:
        return "rewrite_question"
