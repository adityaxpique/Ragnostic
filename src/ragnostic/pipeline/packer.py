"""Fit the top-k chunks into the context budget, recording what was truncated."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Packed:
    packed: list[str]
    truncated: list[str]
    tokens: int


def pack(top_k: list[str], tokens: dict[str, int], budget: int) -> Packed:
    """Add chunks in rank order until the next one would exceed ``budget``.

    Packing stops at the first chunk that doesn't fit (we don't skip ahead to smaller
    chunks: that would silently reorder the ranking). Everything from that chunk on is
    ``truncated``.
    """
    used = 0
    for i, chunk_id in enumerate(top_k):
        if used + tokens[chunk_id] > budget:
            return Packed(packed=top_k[:i], truncated=top_k[i:], tokens=used)
        used += tokens[chunk_id]
    return Packed(packed=list(top_k), truncated=[], tokens=used)
