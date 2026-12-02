"""Rerankers: none, MMR (offline diversity) and cross-encoder (extra)."""

from __future__ import annotations

import numpy as np

from ragnostic.llm.base import LLMUnavailable
from ragnostic.pipeline.retrievers import Ranked


def mmr(query_vec: np.ndarray, cand_vecs: np.ndarray, pool: Ranked, lam: float) -> Ranked:
    """Maximal Marginal Relevance over the candidate pool.

    Picks, at each step, the candidate maximising
    ``lam * sim(query, d) - (1 - lam) * max(sim(d, already_picked))``.
    The returned score is the MMR value at the moment the candidate was picked.
    """
    if not pool:
        return []
    rel = cand_vecs @ query_vec
    sim = cand_vecs @ cand_vecs.T
    remaining = list(range(len(pool)))
    picked: list[int] = []
    out: Ranked = []
    max_sim = np.full(len(pool), -np.inf)
    while remaining:
        best, best_score = remaining[0], -np.inf
        for i in remaining:
            redundancy = max_sim[i] if picked else 0.0
            score = lam * rel[i] - (1 - lam) * redundancy
            if score > best_score + 1e-12:
                best, best_score = i, score
        picked.append(best)
        remaining.remove(best)
        max_sim = np.maximum(max_sim, sim[best])
        out.append((pool[best][0], float(best_score)))
    return out


class CrossEncoderReranker:
    def __init__(self, model: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise LLMUnavailable(
                f"Reranker 'cross_encoder:{model}' needs sentence-transformers. "
                "Install it with: uv sync --extra models"
            ) from exc
        self.model = CrossEncoder(model)

    def rerank(self, query: str, texts: list[str], pool: Ranked) -> Ranked:
        if not pool:
            return []
        scores = self.model.predict([(query, t) for t in texts], show_progress_bar=False)
        order = sorted(range(len(pool)), key=lambda i: (-float(scores[i]), pool[i][0]))
        return [(pool[i][0], float(scores[i])) for i in order]


_CROSS: dict[str, CrossEncoderReranker] = {}


def get_cross_encoder(model: str) -> CrossEncoderReranker:
    if model not in _CROSS:
        _CROSS[model] = CrossEncoderReranker(model)
    return _CROSS[model]
