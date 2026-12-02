"""Paired comparison of two runs on the questions they share."""

from __future__ import annotations

import numpy as np

from ragnostic.models import Comparison, RunResult
from ragnostic.stats.bootstrap import paired_bootstrap_ci, paired_permutation_test
from ragnostic.stats.multiple import holm


def paired_values(base: RunResult, cand: RunResult, metric: str) -> tuple[np.ndarray, np.ndarray]:
    a, b = base.per_question(metric), cand.per_question(metric)
    ids = [i for i in a if i in b]
    return np.array([a[i] for i in ids]), np.array([b[i] for i in ids])


def compare_runs(
    base: RunResult,
    cand: RunResult,
    metric: str,
    n_bootstrap: int = 1000,
    n_permutations: int = 5000,
    seed: int = 0,
) -> Comparison:
    a, b = paired_values(base, cand, metric)
    ci = paired_bootstrap_ci(a, b, n_bootstrap, seed)
    p = paired_permutation_test(a, b, n_permutations, seed)
    return Comparison(
        config_hash=cand.config_hash,
        config_name=cand.config.name,
        metric=metric,
        baseline_mean=float(a.mean()) if len(a) else float("nan"),
        candidate_mean=float(b.mean()) if len(b) else float("nan"),
        delta=ci.mean,
        ci_low=ci.low,
        ci_high=ci.high,
        p_value=p,
        p_holm=p,
        n=len(a),
    )


def compare_many(
    base: RunResult,
    candidates: list[RunResult],
    metric: str,
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    n_permutations: int = 5000,
    seed: int = 0,
) -> list[Comparison]:
    """Compare every candidate with the baseline; Holm-adjust across the family."""
    comps = [compare_runs(base, c, metric, n_bootstrap, n_permutations, seed) for c in candidates]
    adjusted = holm([c.p_value for c in comps])
    for comp, p in zip(comps, adjusted, strict=True):
        comp.p_holm = p
        comp.significant = p <= alpha
    return comps
