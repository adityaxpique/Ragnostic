"""Deterministic failure attribution: exactly one primary cause per question (see D-002).

Checks run in pipeline order, so the first stage that lost the gold passage is blamed:

1. SPLIT          no chunk in the whole chunk set is relevant to the span (a chunking
                  boundary problem; independent of retrieval)
2. NOT_RETRIEVED  no relevant chunk anywhere in the candidate pool
3. RANKED_OUT     a relevant chunk is in the pool but not in the final top_k
4. TRUNCATED      a relevant chunk is in the top_k but the packer dropped it
5. RETRIEVAL_OK

With a generator, RETRIEVAL_OK is refined into FALSE_ABSTAIN / UNFAITHFUL / CORRECT /
IGNORED_CONTEXT, and unanswerable questions become CORRECT_ABSTAIN / MISSED_ABSTAIN
(N/A without a generator). Multi-hop questions take the worst span's cause.
"""

from __future__ import annotations

from typing import Any

from ragnostic.evaluate.relevance import DEFAULT_MIN_OVERLAP, Loc, is_relevant, loc
from ragnostic.llm.fake import is_abstention
from ragnostic.models import Attribution, Cause, QAItem, Span, Trace

RETRIEVAL_ORDER: tuple[Cause, ...] = (
    "SPLIT",
    "NOT_RETRIEVED",
    "RANKED_OUT",
    "TRUNCATED",
    "RETRIEVAL_OK",
)
SUCCESS: frozenset[str] = frozenset({"RETRIEVAL_OK", "CORRECT", "CORRECT_ABSTAIN", "N/A"})
ALL_CAUSES: tuple[str, ...] = (
    "SPLIT",
    "NOT_RETRIEVED",
    "RANKED_OUT",
    "TRUNCATED",
    "RETRIEVAL_OK",
    "FALSE_ABSTAIN",
    "UNFAITHFUL",
    "IGNORED_CONTEXT",
    "CORRECT",
    "MISSED_ABSTAIN",
    "CORRECT_ABSTAIN",
    "N/A",
)

FIX_HINTS: dict[str, str] = {
    "SPLIT": "Smaller or heading-aware chunks with overlap, so one chunk holds the passage.",
    "NOT_RETRIEVED": "Hybrid/BM25 for keyword-heavy queries, or a better embedder.",
    "RANKED_OUT": "Add a reranker or hybrid retrieval; or raise top_k.",
    "TRUNCATED": "Bigger context budget or tighter chunks.",
    "FALSE_ABSTAIN": "Prompt the model to use partial evidence; check the abstention threshold.",
    "IGNORED_CONTEXT": "Less noisy context (higher precision) or a stronger generator.",
    "UNFAITHFUL": "Stricter grounding instructions; cite-then-answer prompting.",
    "MISSED_ABSTAIN": "Instruct the model to abstain; add an answerability check.",
}


def span_cause(
    span: Span,
    trace: Trace,
    top_k: int,
    chunk_set: list[Loc],
    min_overlap: float = DEFAULT_MIN_OVERLAP,
) -> Cause:
    def any_relevant(chunks: list[Loc]) -> bool:
        return any(is_relevant(c, span, min_overlap) for c in chunks)

    if not any_relevant([c for c in chunk_set if c[0] == span.doc_id]):
        return "SPLIT"
    if not any_relevant([loc(c.chunk_id) for c in trace.candidates]):
        return "NOT_RETRIEVED"
    if not any_relevant([loc(c.chunk_id) for c in trace.reranked[:top_k]]):
        return "RANKED_OUT"
    if not any_relevant([loc(c) for c in trace.packed]):
        return "TRUNCATED"
    return "RETRIEVAL_OK"


def attribute(
    item: QAItem,
    trace: Trace,
    top_k: int,
    chunk_set: list[Loc],
    judge: dict[str, Any] | None = None,
    min_overlap: float = DEFAULT_MIN_OVERLAP,
) -> Attribution:
    """Assign one primary cause. ``judge`` holds generator outcomes when generating."""
    generating = trace.answer is not None
    if not item.answerable:
        if not generating:
            return Attribution(cause="N/A")
        abstained = is_abstention(trace.answer)
        return Attribution(cause="CORRECT_ABSTAIN" if abstained else "MISSED_ABSTAIN")

    causes = [span_cause(s, trace, top_k, chunk_set, min_overlap) for s in item.gold_spans]
    worst = min(causes, key=RETRIEVAL_ORDER.index)
    if worst != "RETRIEVAL_OK" or not generating:
        return Attribution(cause=worst, span_causes=causes)

    judge = judge or {}
    if is_abstention(trace.answer):
        cause: Cause = "FALSE_ABSTAIN"
    elif judge.get("faithful") is False:
        cause = "UNFAITHFUL"
    elif judge.get("correct") is True:
        cause = "CORRECT"
    else:
        cause = "IGNORED_CONTEXT"
    return Attribution(cause=cause, span_causes=causes)
