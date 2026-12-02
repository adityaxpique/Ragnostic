"""Holm–Bonferroni step-down adjustment for comparing many configs to one baseline."""

from __future__ import annotations


def holm(pvalues: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the original order.

    Sort p ascending; the i-th smallest (0-based) is multiplied by (m - i); enforce
    monotonicity with a running max; cap at 1. Reject H_i at level alpha iff adjusted
    p_i <= alpha. Controls the family-wise error rate, and is never less powerful than
    plain Bonferroni.
    """
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted
