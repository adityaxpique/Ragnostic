"""Per-question retrieval metrics computed from a Trace and the gold spans.

Ranked metrics (hit@k, recall@k, nDCG@k) look at the *final* list the pipeline would use,
cut to ``min(k, top_k)``: a top-4 pipeline gets no credit for a 5th chunk it never uses.
MRR looks at the whole reranked candidate pool. Context metrics look at what was packed.
"""

from __future__ import annotations

import math

from ragnostic.evaluate.relevance import (
    DEFAULT_MIN_OVERLAP,
    Loc,
    best_relevance,
    covered_chars,
    is_relevant,
    loc,
)
from ragnostic.models import QAItem, Span, Trace

K_VALUES = (1, 3, 5)

# Metric name -> higher is better? Used by stats and the report.
HIGHER_IS_BETTER: dict[str, bool] = {
    **{f"hit@{k}": True for k in K_VALUES},
    **{f"recall@{k}": True for k in K_VALUES},
    "recall@ctx": True,
    "mrr": True,
    "ndcg@5": True,
    "context_precision": True,
    "span_coverage": True,
    "context_tokens": False,
    "latency_ms": False,
    "answer_correct": True,
    "faithful": True,
    "abstained": True,
}


def spans_covered(chunks: list[Loc], spans: list[Span], min_overlap: float) -> int:
    """How many gold spans have at least one relevant chunk among ``chunks``."""
    return sum(1 for s in spans if any(is_relevant(c, s, min_overlap) for c in chunks))


def dcg(gains: list[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(
    ranked: list[Loc], spans: list[Span], k: int, all_chunks: list[Loc] | None = None
) -> float:
    gains = [best_relevance(c, spans) for c in ranked[:k]]
    pool = all_chunks if all_chunks is not None else ranked
    ideal = sorted((best_relevance(c, spans) for c in pool), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def retrieval_metrics(
    item: QAItem,
    trace: Trace,
    top_k: int,
    min_overlap: float = DEFAULT_MIN_OVERLAP,
    candidate_chunks: list[Loc] | None = None,
) -> dict[str, float | None]:
    """All retrieval/context metrics for one question (None where undefined)."""
    out: dict[str, float | None] = {
        "context_tokens": float(trace.context_tokens),
        "latency_ms": float(sum(trace.timings_ms.values())),
    }
    spans = item.gold_spans
    if not item.answerable or not spans:
        for name in HIGHER_IS_BETTER:
            out.setdefault(name, None)
        return out

    final = [loc(c.chunk_id) for c in trace.reranked[:top_k]]
    for k in K_VALUES:
        window = final[: min(k, top_k)]
        covered = spans_covered(window, spans, min_overlap)
        out[f"hit@{k}"] = float(covered > 0)
        out[f"recall@{k}"] = covered / len(spans)

    packed = [loc(c) for c in trace.packed]
    out["recall@ctx"] = spans_covered(packed, spans, min_overlap) / len(spans)

    rr = 0.0
    for c in trace.reranked:
        if any(is_relevant(loc(c.chunk_id), s, min_overlap) for s in spans):
            rr = 1.0 / c.rank
            break
    out["mrr"] = rr

    out["ndcg@5"] = ndcg_at_k(final[: min(5, top_k)], spans, 5, candidate_chunks)

    packed_chars = sum(e - s for _, s, e in packed)
    in_gold = sum(sum(covered_chars([c], s) for s in spans) for c in packed)
    out["context_precision"] = in_gold / packed_chars if packed_chars else 0.0
    gold_chars = sum(s.length for s in spans)
    out["span_coverage"] = sum(covered_chars(packed, s) for s in spans) / gold_chars
    for name in ("answer_correct", "faithful", "abstained"):
        out.setdefault(name, None)
    return out
