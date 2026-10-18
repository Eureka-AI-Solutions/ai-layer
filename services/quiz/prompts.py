QUIZ_GENERATION_PROMPT = """You are writing a multiple-choice quiz from the material below.

Write exactly {count} question(s) at {difficulty} difficulty, focused on: {topic}.

Rules for every question:
- Exactly 4 options, with exactly one correct.
- Answerable from the material alone - no outside knowledge, no trick wording.
- "correct_index" is the 0-based position of the correct option.
- "explanation" is one or two sentences on why the correct option is right.
- "source_number" is the bracketed number ([1], [2], ...) of the single material block the question draws from.
- Draw from different blocks across the whole document, not one section.
- Write in the language of the material.

Return ONLY a JSON array - no prose, no code fences:
[
  {{"stem": "...", "options": ["...", "...", "...", "..."], "correct_index": 0,
    "explanation": "...", "source_number": 1}}
]

Material (each block is prefixed with its number in brackets):
{material}
"""
