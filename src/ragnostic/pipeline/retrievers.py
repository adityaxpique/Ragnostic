"""Dense, BM25 and hybrid (RRF or alpha-weighted) retrieval over a chunk set.

All functions return, per query, a list of ``(chunk_index, score)`` sorted by score
descending with ties broken by chunk index, so results are fully deterministic.
"""

from __future__ import annotations

import numpy as np

from ragnostic.models import RetrieverConfig

Ranked = list[tuple[int, float]]


def top_n(scores: np.ndarray, n: int) -> Ranked:
    """Indices of the n highest scores (stable: lower index wins ties)."""
    order = np.lexsort((np.arange(len(scores)), -scores))[:n]
    return [(int(i), float(scores[i])) for i in order]


def rank_positions(scores: np.ndarray) -> np.ndarray:
    """1-based rank of every item (1 = best)."""
    order = np.lexsort((np.arange(len(scores)), -scores))
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def fuse(cfg: RetrieverConfig, dense: np.ndarray | None, sparse: np.ndarray | None) -> np.ndarray:
    """Combine score vectors for one query according to the retriever config."""
    if cfg.type == "dense":
        assert dense is not None
        return dense
    if cfg.type == "bm25":
        assert sparse is not None
        return sparse
    assert dense is not None and sparse is not None
    if cfg.fusion == "rrf":
        return 1.0 / (cfg.rrf_k + rank_positions(dense)) + 1.0 / (
            cfg.rrf_k + rank_positions(sparse)
        )
    return cfg.alpha * minmax(dense) + (1 - cfg.alpha) * minmax(sparse)
