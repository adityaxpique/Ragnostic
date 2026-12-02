"""Minimum detectable effect (MDE) for a paired comparison.

For a paired test on n questions with per-question differences of standard deviation
``sd``, the smallest true mean difference detectable with significance ``alpha``
(two-sided) and the given power is approximately

    MDE = (z_{1 - alpha/2} + z_{power}) * sd / sqrt(n)

This is the normal approximation; it's what we need to warn "your dataset is too small
to tell these configs apart".
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

# Without a comparison run, assume the worst-case SD of a per-question difference of a
# [0, 1] metric where about half the questions flip: sqrt(0.5) ~ 0.707 is very
# pessimistic, 0.5 is a common planning value for binary hit/recall metrics.
PLANNING_SD = 0.5


def mde(sd: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    if n <= 1:
        return float("inf")
    z = NormalDist().inv_cdf
    return (z(1 - alpha / 2) + z(power)) * sd / math.sqrt(n)


def baseline_sd(values: list[float] | np.ndarray) -> float:
    """SD of a single run's per-question metric, used as the planning SD of a difference.

    For two configs with independent per-question errors, SD(diff) ~ sqrt(2) * SD(metric);
    for strongly correlated configs it is much smaller. We use sqrt(2) * SD as a
    conservative estimate when only the baseline run is available.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return PLANNING_SD
    return float(math.sqrt(2) * arr.std(ddof=1))


def mde_from_baseline(
    values: list[float] | np.ndarray, alpha: float = 0.05, power: float = 0.8
) -> float:
    return mde(baseline_sd(values), len(values), alpha, power)
