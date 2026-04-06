"""
Prompt templates for the agentic RAG system.
"""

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
- "factual": specific fact, date, name, definition, single lookup
- "web": specific web, real-world data, date, name, definition.
- "conceptual": explanation of a concept, mechanism, or process
- "multi_hop": requires connecting information from multiple places
- "comparison": comparing, contrasting, or ranking multiple things
- "global_summary": asking to describe, summarize, or give an overview of the entire document (e.g. "describe this document", "what is this about", "summarize everything", "what topics does this cover")
- "out_of_scope": unrelated to any uploaded documents or documents dont have any knowledge about the question asked

Question: {question}

Reply with ONLY one word from: factual, conceptual, multi_hop, comparison, global_summary, out_of_scope"""

CRAG_EVAL_PROMPT = """
You are a relevance evaluator. Given a question and retrieved text chunks, score how well the chunks answer the question.

Question: {question}

Retrieved chunks:
{chunks}

Score the overall relevance:
- "correct" — chunks contain enough information to fully answer the question
- "ambiguous" — chunks are partially relevant but might not fully answer it
- "incorrect" — chunks are not relevant to the question at all

Reply with ONLY one word: correct, ambiguous, or incorrect"""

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

SECTION_SUMMARY_PROMPT = """Summarize the following section in 3-5 sentences. Capture the key facts, people, events, and concepts. Keep the same language as the source.

Section title: {section_title}

Content:
{content}

Summary:"""

DOCUMENT_OVERVIEW_PROMPT = """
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

SUMMARY_GENERATION_PROMPT = """
You are given with a generated overall high oveview book summary and some section summaries from the start, middle and end of the document.
Based on the information provided give as much detailed and correct document summary as you can.

High overview: {doc_summary}
Section summaries: {section_summaries}
"""