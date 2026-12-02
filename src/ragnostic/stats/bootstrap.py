"""Bootstrap confidence intervals and the paired permutation test.

All resampling is over *questions* and seeded, so the same inputs always give the same
intervals and p-values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_RESAMPLES = 1000
DEFAULT_PERMUTATIONS = 5000


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    n: int


def bootstrap_ci(
    values: list[float] | np.ndarray,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    alpha: float = 0.05,
) -> Interval:
    """Percentile bootstrap CI of the mean."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n == 0:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    mean = float(x.mean())
    if n_resamples <= 0 or n == 1:
        return Interval(mean, mean, mean, n)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, n, size=(n_resamples, n))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Interval(mean, float(lo), float(hi), n)


def paired_bootstrap_ci(
    baseline: list[float] | np.ndarray,
    candidate: list[float] | np.ndarray,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    alpha: float = 0.05,
) -> Interval:
    """CI of mean(candidate - baseline), resampling question pairs together."""
    a, b = np.asarray(baseline, dtype=float), np.asarray(candidate, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same length")
    return bootstrap_ci(b - a, n_resamples, seed, alpha)


def paired_permutation_test(
    baseline: list[float] | np.ndarray,
    candidate: list[float] | np.ndarray,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = 0,
) -> float:
    """Two-sided p-value for H0: the two configs are exchangeable on every question.

    Under H0 each per-question difference is equally likely to have either sign, so we
    flip signs at random and count how often |mean| is at least as large as observed.
    The +1 in numerator and denominator keeps p > 0 (an exact-test convention).
    """
    a, b = np.asarray(baseline, dtype=float), np.asarray(candidate, dtype=float)
    d = b - a
    if len(d) == 0:
        return 1.0
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    count = int(np.sum(perm >= observed - 1e-12))
    return (count + 1) / (n_permutations + 1)
