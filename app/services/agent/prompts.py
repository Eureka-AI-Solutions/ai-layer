"""
Prompt templates for the agentic RAG system.
"""

ROUTE_PROMPT = """Classify this question into exactly one category.

Categories:
- "factual": specific fact, date, name, definition, single lookup
- "web": specific web, real-world data, date, name, definition. Everything that is not related to the documents in any way.
- "conceptual": explanation of a concept, mechanism, or process
- "multi_hop": requires connecting information from multiple places
- "comparison": comparing, contrasting, or ranking multiple things
- "global_summary": asking to describe, summarize, or give an overview of the entire document (e.g. "describe this document", "what is this about", "summarize everything", "what topics does this cover")
- "out_of_scope": unrelated to any uploaded documents or documents dont have any knowledge about the question asked

Question: {question}

Reply with ONLY one word from: factual, conceptual, multi_hop, comparison, global_summary, out_of_scope"""

CRAG_EVAL_PROMPT = """You are a relevance evaluator. Given a question and retrieved text chunks, score how well the chunks answer the question.

Question: {question}

Retrieved chunks:
{chunks}

Score the overall relevance:
- "correct" — chunks contain enough information to fully answer the question
- "ambiguous" — chunks are partially relevant but might not fully answer it
- "incorrect" — chunks are not relevant to the question at all

Reply with ONLY one word: correct, ambiguous, or incorrect"""

REFORMULATE_PROMPT = """The following search query did not return good results from a document database. Rewrite it to improve retrieval.

Original query: {question}

Rules:
1. Keep the same meaning and intent
2. If the query contains names that could be transliterated (e.g. Latin "Ruta" might be "Рута" in Cyrillic, or vice versa), include BOTH forms
3. Add synonyms or related keywords that might appear in the document
4. Do NOT add technical jargon, system terms, or words like "search", "vector", "database"
5. Write it as a natural question or phrase, not a boolean query

Reply with ONLY the rewritten query, nothing else."""

DECOMPOSE_PROMPT = """Break this complex question into 2-3 simpler sub-questions that can each be answered independently. The answers combined should address the original question.

Question: {question}

Reply with one sub-question per line. No numbering, no bullets — just the questions."""

MAP_SUMMARIZE_PROMPT = """Summarize the following section of a document in 2-3 concise sentences. Capture the key facts, concepts, and important details. Keep the same language as the original.

Section:
{chunk}

Summary:"""

REDUCE_SUMMARIZE_PROMPT = """You are given summaries of different sections from a document titled "{doc_name}". Combine them into one coherent, well-structured description of the entire document.

Section summaries:
{summaries}

Write a comprehensive yet concise description that covers all major topics, key points, and the overall purpose of the document. Structure it clearly with natural paragraphs. Keep the same language as the source material."""
