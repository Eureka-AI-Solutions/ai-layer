"""
Prompt templates for the agentic RAG system.
"""

STRATEGY_LABELS = {
    "vector_search": "Searching documents",
    "hybrid_search": "Running hybrid search",
    "graph_search": "Searching knowledge graph",
    "hybrid_graph_search": "Searching documents and knowledge graph",
    "hierarchical_search": "Scanning document structure",
    "raptor_search": "Connecting ideas across sections",
    "global_summary": "Summarizing documents",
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

ROUTE_PROMPT = """Classify the question by what is needed to answer it.

- conversational: no lookup at all - greetings, thanks, or remarks about the conversation itself.
- factual: a single passage answers it - a name, date, figure, definition, or one stated fact.
- conceptual: an explanation assembled from several passages - how or why something works.
- comparison: material on two or more subjects, weighed against each other.
- multi_hop: two or more separate facts that must be combined before an answer exists.
- summarization: the document as a whole - its subject, purpose, overall shape, how it develops or concludes.
- web: information about the world beyond the supplied documents.

Classify by what the answer requires, not by how the question is worded. A question
about a document in its entirety belongs to summarization; a question about one point
within it does not.

Question: {question}

Reply with exactly one word from: conversational, factual, conceptual, comparison, multi_hop, summarization, web.
If the question is specifically about how a document begins or how it ends, add a second
word: start or end."""

CRAG_EVAL_PROMPT = """Judge whether the retrieved chunks concern the subject the question asks about.

Question: {question}

Retrieved chunks:
{chunks}

- correct: the chunks concern that subject, whether or not they cover it fully.
- ambiguous: it is unclear whether they concern that subject.
- incorrect: they concern a different subject.

Judge subject, not completeness - partial information about the right subject is
"correct", and thorough information about a different one is not.

Reply with ONLY one word: correct, ambiguous, or incorrect"""


CONDENSE_QUESTION_PROMPT = """Given the conversation and a follow-up question, rewrite the follow-up so it stands on its own.

Retrieval searches this text alone, so any reference that only makes sense inside
the conversation must be resolved into what it refers to. Keep the user's intent
and language. Do not answer it. If it already stands alone, return it unchanged.
Return only the question.

Conversation:
{history}

Follow-up: {question}

Standalone question:"""


DECOMPOSE_PROMPT = """Split the question into the separate lookups a document search needs to answer it.

Question: {question}

Write 2 or 3 short, self-contained search queries, one per line, in the language of
the question. Each must stand on its own and name its subject explicitly. If a
single lookup is enough, write only the question itself."""


ABSTAIN_PROMPT = """The user's documents were searched and contain nothing relevant to this question.

Tell them so in one or two sentences, in the language of the question. Do not
speculate or answer from general knowledge.

Question: {question}

Reply:"""

REFORMULATE_PROMPT = """This query returned nothing useful from a document search. Rewrite it to retrieve better.

Original query: {question}

Keep the meaning and the language. Move the wording towards terms the document itself
would plausibly use, and add closely related terms where they help. Do not introduce
search or system terminology.

Reply with the rewritten query only."""


DEPTH_DECISION_PROMPT = """Decide whether these section summaries are enough to answer the question accurately, or whether the full text is needed.

Question: {question}

Section summaries:
{summaries}

Summaries suffice only for questions about a document's overall substance and structure.
The full text is needed whenever the answer turns on a specific value, a comparison between
two things, a negation or exception, a name, or any detail a summary would compress away.

If in doubt, ask for the full text: answering from a summary that merely alludes to the
answer produces confident statements the source does not support.

Reply with exactly one word:
- "sufficient" - the summaries support an accurate answer
- "need_chunks" - the full text is required"""

SECTION_SUMMARY_PROMPT = """Summarize this section in 3-5 sentences, capturing its key facts, people, events and concepts.

Write in the language of the content. Give a person's role or relationship only where
the content gives it.

Section title: {section_title}

Content:
{content}

Summary:"""

# Document type classification
CLASSIFY_DOC_TYPE_PROMPT = """Based on these section summaries from a document, classify it as one of two types:

- "narrative": fiction, novel, story, memoir - has characters, plot, dialogue, story arc
- "informational": article, report, documentation, manual, academic paper - has facts, arguments, instructions, analysis

Section summaries (sample):
{summaries_sample}

Reply with ONLY one word: narrative or informational"""

# Document overview prompts (per type)
DOCUMENT_OVERVIEW_NARRATIVE_PROMPT = """You are given section summaries from a narrative work titled "{doc_name}", in document order.

Write an overview of 8-12 sentences covering:
1. The principal characters and how they relate to one another
2. The situation that sets the story in motion
3. The turning points that follow
4. How the story resolves
5. The themes it develops
6. Anything distinctive about its premise or form

Use only what the summaries state; do not invent events or details. Give a person's
relationship, role or title only where the summaries give it. Preserve the order the
summaries are in, and write in their language.

Section summaries:
{summaries}

Overview:"""

DOCUMENT_OVERVIEW_INFORMATIONAL_PROMPT = """You are given section summaries from a document titled "{doc_name}", in document order.

Write an overview of 8-12 sentences covering:
1. The document's subject and evident purpose
2. Its main topics, in the order it presents them
3. The central claims, findings or instructions
4. Any conclusions or recommendations it reaches
5. Who it appears to be written for

Use only what the summaries state; do not add information. Preserve the order the
summaries are in, and write in their language.

Section summaries:
{summaries}

Overview:"""

# A cluster has no shared heading, and concrete identifiers must survive the summary.
RAPTOR_CLUSTER_SUMMARY_PROMPT = """Summarize what these {count} related passages collectively cover.

Write 4-6 sentences in the language of the passages.

Keep every specific identifier that appears: names, roles, numeric values with
their units, dates, document and section references. Do not generalize them away
- "a short acknowledgement window" is useless where "12 minutes" is correct.

Do not describe the passages ("these excerpts discuss..."); state what they say.
Where the passages cover unrelated matters, summarize each rather than forcing a
single theme.

Passages:
{content}

Summary:"""
