"""
Prompt templates for the agentic RAG system.
"""

STRATEGY_LABELS = {
    "vector_search": "Searching documents",
    "hybrid_search": "Running hybrid search",
    "graph_search": "Searching knowledge graph",
    "hybrid_graph_search": "Searching documents and knowledge graph",
    "hierarchical_search": "Scanning document structure",
    "global_summary": "Summarazing documents",
    "web_search": "Searching web"
}

TITLE_UNCHANGED_CONSTANT = "UNCHANGED"

UPDATE_CHAT_TITLE_PROMPT = """You are a chat session title generator.

Given the current session title and recent messages, decide if the title needs updating.

CURRENT TITLE: {curr_title}

RECENT MESSAGES:
{messages}

RULES:
- If the current title is "New Chat", empty, or doesn't reflect the conversation topic - generate a new title
- If the user has shifted to a clearly different topic - generate a new title
- If the current title already captures the conversation topic well - respond with exactly: {TITLE_UNCHANGED_CONSTANT}

Title requirements:
- 2-6 words, title case
- Specific and descriptive (e.g. "Expense Analysis Help", "Python Debug Session")
- No quotes, no punctuation at the end
- Use language of recent messages

Respond with ONLY the new title or the word {TITLE_UNCHANGED_CONSTANT}."""

ROUTE_PROMPT = """
Classify this question into exactly one category.

Categories:
- "conversational": simple conversation message like greeting, gratitude, etc. Everything that does not require web or documents lookup
- "factual": specific fact, date, name, definition, single lookup
- "web": specific web, real-world data, date, name, definition.
- "conceptual": explanation of a concept, mechanism, or process
- "multi_hop": requires connecting information from multiple places
- "comparison": comparing, contrasting, or ranking multiple things
- "summarization": asking to describe, summarize, or give an overview of the entire document (e.g. "describe this document", "what is this about", "summarize everything", "what topics does this cover")

Question: {question}

Reply with ONLY one word from: factual, web, conceptual, multi_hop, comparison, summarization, conversational"""

CRAG_EVAL_PROMPT = """
You are a relevance evaluator. Given a question and retrieved text chunks, score how well the chunks answer the question.

Question: {question}

Retrieved chunks:
{chunks}

Score the overall relevance:
- "correct" — chunks contain enough information to fully answer the question
- "ambiguous" — chunks are partially relevant but might not fully answer it
- "incorrect" — chunks are not relevant to the question at all

Judge what the chunks are ABOUT, not merely which words they share with the
question. Retrieval returns whatever is most similar, which is not always what
was asked for.

The distinction that matters is the SUBJECT:
- The chunks discuss the thing that was asked about → "correct", even if they
  answer only part of it and even if the wording differs.
- The chunks discuss a genuinely DIFFERENT subject that merely resembles it —
  a different person's belongings, a different event, a different date — and
  answering would mean transferring facts from one subject to another →
  "incorrect".
- Genuinely unclear which of the two applies → "ambiguous".

Do not answer "incorrect" merely because the chunks are incomplete; partial
information is "correct" or "ambiguous". Reserve "incorrect" for context that is
about something else.

Reply with ONLY one word: correct, ambiguous, or incorrect"""


ABSTAIN_PROMPT = """The user asked a question about their documents. The documents were
searched, but nothing relevant to this question was found.

Tell the user plainly that their documents do not appear to contain this
information. Be brief — two sentences at most. Do not speculate, do not offer a
partial answer from general knowledge, and do not invent details.

Write your reply in the same language as the question.

Question: {question}

Reply:"""

REFORMULATE_PROMPT = """
The following search query did not return good results from a document database. Rewrite it to improve retrieval.

Original query: {question}

Rules:
1. Keep the same meaning and intent
2. Add synonyms or related keywords that might appear in the document
3. Do NOT add technical jargon, system terms, or words like "search", "vector", "database"

Reply with ONLY the rewritten query, nothing else."""

DECOMPOSE_PROMPT = """
Break this complex question into 2-3 simpler sub-questions that can each be answered independently. The answers combined should address the original question.

Question: {question}

Reply with one sub-question per line. No numbering, no bullets — just the questions."""

DEPTH_DECISION_PROMPT = """You are deciding how much detail is needed to answer a question.

Question: {question}

Section summaries retrieved:
{summaries}

Do these summaries contain enough information to answer the question accurately?

Reply with exactly one word:
- "sufficient" — the summaries have enough detail to answer well
- "need_chunks" — the full text is required for an accurate answer"""

SECTION_SUMMARY_PROMPT = """Summarize the following section in 3-5 sentences. Capture the key facts, people, events, and concepts.

LANGUAGE: write the summary in the same language the Content is written in. If the
Content is in Ukrainian, the summary must be in Ukrainian; if it is in English,
answer in English. Do not translate. This is not something to reason about — read
the Content and match it.

The first time you name a person, state how the section identifies them (their role,
job, or relationship to someone else) if — and only if — the section says so.
Never guess a relationship: these summaries are later combined without the source
text, so an invented "brother" or "friend" here becomes a permanent factual error.

Section title: {section_title}

Content:
{content}

Summary:"""

# Document type classification
CLASSIFY_DOC_TYPE_PROMPT = """Based on these section summaries from a document, classify it as one of two types:

- "narrative": fiction, novel, story, memoir — has characters, plot, dialogue, story arc
- "informational": article, report, documentation, manual, academic paper — has facts, arguments, instructions, analysis

Section summaries (sample):
{summaries_sample}

Reply with ONLY one word: narrative or informational"""

# ── Document overview prompts (per type) ─────────────────────────────────────
DOCUMENT_OVERVIEW_NARRATIVE_PROMPT = """
You are given summaries of all sections from a book titled "{doc_name}".

Write a structured overview (8-12 sentences) that covers:
1. Main characters and their relationships
2. The central conflict or inciting incident
3. Key turning points in the plot
4. Supernatural, sci-fi, or unusual elements (if any)
5. How the story resolves or ends
6. Major themes

Use ONLY information from the provided summaries. Do not invent events or details.

Relationships are the easiest thing to get wrong when merging summaries. State a
relationship (brother, sister, fiancé, friend, parent, colleague) ONLY if one of
the summaries below says it. If the summaries never say how two people are
connected, name them without a relationship — "Іллю" not "брата Рути Іллю".
The same applies to jobs and titles.

The summaries are given in document order — keep events in that order.
Keep the same language as the source.

Section summaries:
{summaries}

Overview:"""

DOCUMENT_OVERVIEW_INFORMATIONAL_PROMPT = """
You are given summaries of all sections from a document titled "{doc_name}". Write a comprehensive overview of the entire document in 5-8 sentences. Cover the main topics, key arguments, and overall purpose. Keep the same language as the source.

Section summaries:
{summaries}

Overview:"""

MAP_SUMMARIZE_PROMPT = """Summarize the following section of a document in 2-3 concise sentences. Capture the key facts, concepts, and important details. Keep the same language as the original.

Section:
{chunk}

Summary:"""

REDUCE_SUMMARIZE_PROMPT = """You are given summaries of different sections from a document titled "{doc_name}". Combine them into one coherent, well-structured description of the entire document.

Section summaries:
{summaries}

Write a comprehensive yet concise description that covers all major topics, key points, and the overall purpose of the document. Structure it clearly with natural paragraphs. Keep the same language as the source material."""

SUMMARY_GENERATION_NARRATIVE_PROMPT = """
You are provided with a high-level overview of a book and section summaries in page order.

### HIGH OVERVIEW
{doc_summary}

### SECTION SUMMARIES (in page order)
{section_summaries}

---
Write a clear, structured summary of this book that covers:
- The main characters and how they relate to each other
- The central conflict that drives the story
- Key plot turning points shown in the sections above
- How the story develops and resolves

Rules:
- Only use facts explicitly stated in the overview or section summaries above.
- Do not invent plot events, character actions, or details not present in the provided text.
- Where the sections only cover part of the story, acknowledge the gaps — do not fill them with speculation.
- Keep the same language as user question.
"""

SUMMARY_GENERATION_INFORMATIONAL_PROMPT = """
You are provided with a high-level overview of a document and section summaries in page order.

### HIGH OVERVIEW
{doc_summary}

### SECTION SUMMARIES (in page order)
{section_summaries}

---
Write a clear, accurate summary of this document covering the main topics, key arguments, conclusions, and practical takeaways.

Rules:
- Only use facts explicitly stated in the overview or section summaries above.
- Do not add information not present in the provided text.
- Keep the same language as the user question.
"""