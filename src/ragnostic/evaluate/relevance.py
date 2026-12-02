"""Span overlap -> chunk relevance (the key idea).

A chunk's relevance to a gold span is ``overlap_chars / span_length``. The chunk counts as
relevant if that is at least ``min_overlap`` (default 0.5) or if the chunk fully contains
the span. The graded value feeds nDCG.

Chunks are identified by ``doc_id#start-end`` ids, so relevance needs no chunk text.
"""

from __future__ import annotations

from ragnostic.models import Span, parse_chunk_id

DEFAULT_MIN_OVERLAP = 0.5

Loc = tuple[str, int, int]  # (doc_id, start, end)


def loc(chunk_id: str) -> Loc:
    return parse_chunk_id(chunk_id)


def overlap_chars(chunk: Loc, span: Span) -> int:
    doc_id, start, end = chunk
    if doc_id != span.doc_id:
        return 0
    return max(0, min(end, span.end) - max(start, span.start))


def relevance(chunk: Loc, span: Span) -> float:
    return overlap_chars(chunk, span) / span.length


def contains(chunk: Loc, span: Span) -> bool:
    doc_id, start, end = chunk
    return doc_id == span.doc_id and start <= span.start and end >= span.end


def is_relevant(chunk: Loc, span: Span, min_overlap: float = DEFAULT_MIN_OVERLAP) -> bool:
    return contains(chunk, span) or relevance(chunk, span) >= min_overlap - 1e-12


def best_relevance(chunk: Loc, spans: list[Span]) -> float:
    return max((relevance(chunk, s) for s in spans), default=0.0)


def union_length(intervals: list[tuple[int, int]]) -> int:
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s  # type: ignore[operator]
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s  # type: ignore[operator]
    return total


def covered_chars(chunks: list[Loc], span: Span) -> int:
    """Characters of ``span`` covered by the union of ``chunks``."""
    parts = [
        (max(s, span.start), min(e, span.end))
        for d, s, e in chunks
        if d == span.doc_id and min(e, span.end) > max(s, span.start)
    ]
    return union_length(parts)
