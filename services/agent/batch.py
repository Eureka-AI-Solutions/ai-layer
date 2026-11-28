"""question-list mode: one retrieval and one answer per listed question"""
import asyncio
import re
import time
from typing import AsyncGenerator

from services import instrumentation
from services.agent.state import AgentState

ITEM = re.compile(r"^\s*(?:\d{1,3}[.)]|[-*•])\s+(.+?)\s*$")
CITATION = re.compile(r"\[(\d+)\]")
QUESTION_MARKS = ("?", "？", "؟", "՞", "¿")
MIN_QUESTIONS = 2
MIN_CHARS = 6
CONCURRENCY = 4


def split_questions(text: str) -> list[str]:
    items = [m.group(1) for line in (text or "").splitlines() if (m := ITEM.match(line))]
    items = [q for q in items if len(q) >= MIN_CHARS]
    if len(items) < MIN_QUESTIONS or sum(q.endswith(QUESTION_MARKS) for q in items) * 2 < len(items):
        return []
    return items


def _sub_state(state: AgentState, question: str) -> AgentState:
    return AgentState(
        question=question,
        document_ids=list(state.document_ids),
        settings=state.settings,
        embeddings=state.embeddings,
        retrieval_focus=state.retrieval_focus,
        answer_style=state.answer_style,
        force_strategy=state.force_strategy,
        strategy_pinned_by=state.strategy_pinned_by,
    )


async def run_batch(agent, state: AgentState, questions: list[str]) -> tuple[AsyncGenerator[str, None], list[dict]]:
    state.route = "batch"
    state.strategy = "batch"
    batch_started = time.perf_counter()
    citations: list[dict] = []
    semaphore = asyncio.Semaphore(CONCURRENCY)
    done = 0

    async def one(question: str):
        nonlocal done
        sub = _sub_state(state, question)
        async with semaphore:
            started = time.perf_counter()
            await agent._plan(sub)
            gen_started = time.perf_counter()
            if sub.strategy == "direct_answer" or not sub.nodes:
                sub.abstained = sub.strategy != "direct_answer"
                sub.nodes = []
                text = "".join([c async for c in (
                    agent._stream_abstention(sub) if sub.abstained
                    else agent.generator.generate_stream(question=question, nodes=[], history=[], style=state.answer_style)
                )])
                cits: list[dict] = []
            else:
                cits = agent.generator.build_citations(sub.nodes, agent._top_n(sub))
                text = "".join([c async for c in agent.generator.generate_stream(
                    question=question, nodes=sub.nodes, history=[], style=state.answer_style,
                    temperature=state.settings.temperature if state.settings else None,
                    top_n=agent._top_n(sub), llm=agent._generation_llm(state),
                )])
            instrumentation.record_stage("generate", (time.perf_counter() - gen_started) * 1000)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
        done += 1
        await agent._emit_step(state, f"Answered {done} of {len(questions)}")
        return sub, text, cits, elapsed_ms

    tasks = [asyncio.create_task(one(q)) for q in questions]
    results = await asyncio.gather(*tasks)

    meter = instrumentation.current()
    if meter is not None:
        meter.record_stage("questions", (time.perf_counter() - batch_started) * 1000)

    blocks: list[str] = []
    for i, (question, (sub, text, cits, ms)) in enumerate(zip(questions, results), 1):
        cited = {int(m) for m in CITATION.findall(text)}
        kept = [(n, c) for n, c in enumerate(cits, 1) if n in cited] or list(enumerate(cits, 1))
        offset = len(citations)
        remap = {n: offset + j + 1 for j, (n, _) in enumerate(kept)}
        for j, (_, c) in enumerate(kept):
            citations.append({**c, "position": offset + j, "chunk_index": offset + j})
        text = CITATION.sub(lambda m: f"[{remap[int(m.group(1))]}]" if int(m.group(1)) in remap else "", text)
        last = sub.steps[-1] if sub.steps else {}
        state.batch.append({
            "question": question[:300],
            "route": sub.route,
            "strategy": last.get("strategy", sub.strategy),
            "kept": len(kept),
            "crag": last.get("crag"),
            "abstained": sub.abstained,
            "queries": last.get("queries", []),
            "ms": ms,
        })
        blocks.append(f"**{i}. {question}**\n\n{text.strip()}\n\n")
    for c in citations:
        c["total_chunks"] = len(citations)
    state.citations = citations

    async def stream():
        instrumentation.mark_first_token()
        for block in blocks:
            yield block

    return stream(), citations
