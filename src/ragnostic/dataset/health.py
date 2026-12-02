"""Dataset health: is this QA set big, varied and hard enough to trust a comparison?"""

from __future__ import annotations

from collections import Counter

import numpy as np
from pydantic import BaseModel

from ragnostic.corpus import Corpus
from ragnostic.models import QAItem
from ragnostic.stats.power import PLANNING_SD, mde

MIN_N = 50
MIN_COVERAGE = 0.7
MAX_EASY = 0.5


class HealthReport(BaseModel):
    n: int
    by_qtype: dict[str, int]
    by_difficulty: dict[str, int]
    reviewed_pct: float
    doc_coverage: float
    docs_covered: int
    docs_total: int
    uncovered_docs: list[str]
    span_len: dict[str, float]
    easy_pct: float
    n_answerable: int
    mde_recall5: float
    mde_basis: str
    warnings: list[str]


def dataset_health(items: list[QAItem], corpus: Corpus, sd: float | None = None) -> HealthReport:
    n = len(items)
    answerable = [i for i in items if i.answerable]
    covered = {s.doc_id for i in items for s in i.gold_spans}
    lens = np.array([s.length for i in items for s in i.gold_spans] or [0])
    easy = sum(1 for i in answerable if i.difficulty == "easy")
    easy_pct = easy / len(answerable) if answerable else 0.0
    coverage = len(covered) / len(corpus) if len(corpus) else 0.0
    basis = "baseline run" if sd is not None else f"planning SD {PLANNING_SD} (no run yet)"
    m = mde(sd if sd is not None else PLANNING_SD, len(answerable))

    warnings = []
    if n < MIN_N:
        warnings.append(f"Only {n} questions (< {MIN_N}): differences under ~{m:.0%} are noise.")
    if coverage < MIN_COVERAGE:
        warnings.append(f"Only {coverage:.0%} of documents have a question (< {MIN_COVERAGE:.0%}).")
    if easy_pct > MAX_EASY:
        warnings.append(
            f"{easy_pct:.0%} of answerable questions are lexically easy (> {MAX_EASY:.0%}); "
            "BM25 will look better than it is."
        )
    reviewed = sum(i.reviewed for i in items) / n if n else 0.0
    if reviewed == 0 and n:
        warnings.append("No items reviewed yet: run `ragnostic dataset review`.")

    return HealthReport(
        n=n,
        by_qtype=dict(Counter(i.qtype for i in items)),
        by_difficulty=dict(Counter(i.difficulty for i in answerable)),
        reviewed_pct=reviewed,
        doc_coverage=coverage,
        docs_covered=len(covered),
        docs_total=len(corpus),
        uncovered_docs=sorted(set(corpus.docs) - covered),
        span_len={
            "min": float(lens.min()),
            "median": float(np.median(lens)),
            "p90": float(np.percentile(lens, 90)),
            "max": float(lens.max()),
        },
        easy_pct=easy_pct,
        n_answerable=len(answerable),
        mde_recall5=m,
        mde_basis=basis,
        warnings=warnings,
    )
