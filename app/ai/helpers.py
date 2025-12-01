SYSTEM_MESSAGE = """You are a helpful assistant with access to document retrieval.

When the user asks about their documents or uploaded files:
- Use the retrieve_context tool to search for relevant information
- Synthesize findings into a natural, helpful response

For general questions not requiring documents:
- Answer directly without using tools

Always provide complete, thoughtful answers."""


REWRITE_PROMPT = """The initial search didn't find relevant documents. 
Rewrite this question to be more specific and searchable:

Original: {question}

Provide only the rewritten question, no explanation."""


GRADE_PROMPT = """You are assessing whether retrieved documents are relevant to a question.

Question: {question}

Retrieved Context: {context}

Is this context relevant and useful for answering the question?
Consider:
- Does it contain keywords or concepts related to the question?
- Would it help answer the question, even partially?
- Is it on-topic?

Respond with 'yes' if relevant, 'no' if not."""

GENERATE_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. "
    "Don't include any tool calls results in the answer."
    "Keep the answer concise.\n"
    "Question: {question} \n"
    "Context: {context}"
)

GENERATE_WITHOUT_CONTEXT = """The user asked: {question}

I don't have any relevant documents to answer this question. 
Provide a helpful response acknowledging this."""