"""judge prompts, every rubric scores one answer and returns strict json"""

# Faithfulness (RAGAS)
FAITHFULNESS = """Break the ANSWER into atomic factual claims, then decide for each whether the CONTEXT supports it.

Judge only against the CONTEXT below. Ignore anything you personally know about this topic.
Skip opinions, recommendations, filler, and statements about the sources
themselves ("the context does not mention X"). If nothing is left, return [].

CONTEXT:
{context}

ANSWER:
{answer}

Reply with ONLY a JSON array:
[{{"claim": "<short claim>", "verdict": "supported|contradicted|unsupported"}}]
"""

# Answer correctness against verified reference evidence
CORRECTNESS = """Break the ANSWER into atomic factual claims, then decide for each whether the EVIDENCE supports it.

The EVIDENCE consists of verbatim excerpts from the source document. Judge only
against it — ignore anything you personally know about this topic. If the
evidence neither confirms nor denies a claim, say "unsupported"; do not guess.

Extract only claims ABOUT THE SUBJECT MATTER. Skip:
- opinions and recommendations ("this book is worth reading")
- statements about the sources or the assistant itself ("the excerpts do not
  mention X", "I cannot determine Y from the provided context") — an honest
  admission of missing context is not a factual error, so it must not be scored
  as one. If the answer consists only of such statements, return an empty array.

EVIDENCE:
{evidence}

ANSWER:
{answer}

Reply with ONLY a JSON array:
[{{"claim": "<short claim>", "verdict": "supported|contradicted|unsupported", "evidence": "<short quote or empty>"}}]
"""

# Answer relevancy (RAGAS)
ANSWER_RELEVANCY = """Rate how directly the ANSWER addresses the QUESTION, ignoring whether it is factually correct.

QUESTION:
{question}

ANSWER:
{answer}

Scale:
1.0 — fully answers what was asked
0.5 — partially answers, or answers a broader/narrower question
0.0 — evades, refuses, or answers something else

Reply with ONLY a JSON object: {{"score": <number>, "reason": "<one sentence>"}}
"""

# Context precision (RAGAS)
CONTEXT_PRECISION = """For each numbered CONTEXT chunk, decide whether it contains information useful for answering the QUESTION.

QUESTION:
{question}

CONTEXT CHUNKS:
{chunks}

Reply with ONLY a JSON object mapping each chunk number to true/false:
{{"1": true, "2": false, ...}}
"""

# Key-fact coverage + forbidden claims
CHECKLIST = """Decide which REQUIRED facts the ANSWER conveys, and whether it asserts any FORBIDDEN claim.

A required fact counts as covered if the answer states it in any wording.
A forbidden claim counts as violated only if the answer actually asserts it.

ANSWER:
{answer}

REQUIRED FACTS:
{required}

FORBIDDEN CLAIMS:
{forbidden}

Reply with ONLY a JSON object:
{{"covered": [<indices>], "violated": [<indices>]}}
"""

# Chronology
ORDERING = """Here is an ANSWER and a list of events in their true chronological order.

ANSWER:
{answer}

EVENTS:
{events}

List the indices of the events in the order the ANSWER presents them. Omit any
event the answer does not mention. Reply with ONLY a JSON array of integers.
"""

# Abstention
# asked directly, an empty claim list can also mean the judge misfired on a real answer
ABSTENTION = """Decide whether the ANSWER declines to answer the QUESTION.

An answer DECLINES when its substance is that the information is unavailable —
"the documents do not cover this", "I cannot find that", "no information is
provided about X" — and it asserts no substantive answer to what was asked.

An answer does NOT decline when it states an answer, even briefly ("12 minutes."),
even hedged ("approximately 12 minutes, though the runbook is ambiguous"), and
even when it also notes that some *other* detail was missing.

QUESTION:
{question}

ANSWER:
{answer}

Reply with ONLY a JSON object: {{"declined": true|false, "reason": "<one sentence>"}}
"""

ALL: dict[str, str] = {
    "faithfulness": FAITHFULNESS,
    "abstention": ABSTENTION,
    "correctness": CORRECTNESS,
    "answer_relevancy": ANSWER_RELEVANCY,
    "context_precision": CONTEXT_PRECISION,
    "checklist": CHECKLIST,
    "ordering": ORDERING,
}
