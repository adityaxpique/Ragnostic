"""Pareto frontier over several objectives."""

from __future__ import annotations

from collections.abc import Sequence


def dominates(a: Sequence[float], b: Sequence[float], maximise: Sequence[bool]) -> bool:
    """True if ``a`` is at least as good as ``b`` everywhere and strictly better somewhere."""
    better_somewhere = False
    for x, y, mx in zip(a, b, maximise, strict=True):
        if (x < y) if mx else (x > y):
            return False
        if (x > y) if mx else (x < y):
            better_somewhere = True
    return better_somewhere


def pareto_front(points: dict[str, Sequence[float]], maximise: Sequence[bool]) -> list[str]:
    """Keys of the non-dominated points, in input order."""
    return [
        k
        for k, p in points.items()
        if not any(dominates(q, p, maximise) for j, q in points.items() if j != k)
    ]
