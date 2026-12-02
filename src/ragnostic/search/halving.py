"""Successive halving: cheap estimates on small question samples, full runs for finalists.

Round 1 evaluates every config on a seeded, qtype-stratified 30% of the questions and
keeps the best third by objective; round 2 uses 60%; the survivors run on 100%.
The subsets are nested (30% ⊂ 60% ⊂ 100%), so a config's later scores refine its earlier
ones instead of starting over. The baseline is always evaluated on 100%.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

from ragnostic.config import Objective
from ragnostic.models import QAItem, RunResult


def stratified_order(items: list[QAItem], seed: int) -> dict[str, list[str]]:
    """A seeded random order of question ids within each qtype."""
    rng = random.Random(seed)
    groups: dict[str, list[str]] = {}
    for item in sorted(items, key=lambda i: i.id):
        groups.setdefault(item.qtype, []).append(item.id)
    for ids in groups.values():
        rng.shuffle(ids)
    return groups


def stratified_subset(items: list[QAItem], fraction: float, seed: int) -> list[str]:
    """The first ``fraction`` of each qtype's seeded order (nested across fractions)."""
    if fraction >= 1.0:
        return [i.id for i in items]
    chosen: set[str] = set()
    for ids in stratified_order(items, seed).values():
        k = max(1, round(fraction * len(ids)))
        chosen.update(ids[:k])
    return [i.id for i in items if i.id in chosen]


def n_keep(n: int, keep: float) -> int:
    return max(1, math.ceil(n * keep))


def objective_key(run: RunResult, obj: Objective, scale: dict[str, float] | None = None) -> tuple:
    """Sort key (bigger is better) implementing the configured objective."""
    agg = run.aggregates
    tokens = agg["context_tokens"].mean if "context_tokens" in agg else 0.0
    tie = getattr(run.cost, obj.tie_break, 0.0)
    # Remaining ties go to the cheaper, simpler config, then the config hash, so the result
    # never depends on timing noise (see D-039). Latency is shown, not used to decide.
    cfg = run.config
    rest = (
        -cfg.context_budget_tokens,
        -cfg.top_k,
        -run.cost.index_size_bytes,
        run.config_hash,
    )
    if obj.type == "weighted":
        score = 0.0
        for name, w in obj.weights.items():
            if name == "context_tokens":
                score -= w * tokens / ((scale or {}).get("context_tokens") or 1.0)
            elif name in agg:
                score += w * agg[name].mean
        return (1, score, -tie, *rest)
    feasible = obj.max_context_tokens is None or tokens <= obj.max_context_tokens
    value = agg[obj.metric].mean if obj.metric in agg else 0.0
    return (int(feasible), value, -tie, *rest)


def objective_score(run: RunResult, obj: Objective, scale: dict[str, float] | None = None) -> float:
    """A single number for logs and charts (infeasible configs are shifted down by 1)."""
    feasible, value = objective_key(run, obj, scale)[:2]
    return value if feasible else value - 1.0


def select(
    runs: dict[str, RunResult], obj: Objective, keep: float
) -> tuple[list[str], dict[str, float]]:
    """Rank config hashes by objective; return the kept ones and every score."""
    scale = {
        "context_tokens": max((r.cost.mean_context_tokens for r in runs.values()), default=1.0)
    }
    ranked = sorted(runs, key=lambda h: objective_key(runs[h], obj, scale), reverse=True)
    scores = {h: objective_score(runs[h], obj, scale) for h in runs}
    return ranked[: n_keep(len(ranked), keep)], scores


def successive_halving(
    config_hashes: list[str],
    evaluate: Callable[[str, list[str], bool], RunResult],
    items: list[QAItem],
    obj: Objective,
    fractions: list[float],
    keep: float,
    seed: int,
    on_round: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, RunResult], list[dict]]:
    """Run the rounds. ``evaluate(hash, qa_ids, final)`` returns a RunResult.

    Returns the final-round runs (keyed by config hash) and a log of every round.
    """
    survivors = list(config_hashes)
    log: list[dict] = []
    final_runs: dict[str, RunResult] = {}
    for r, fraction in enumerate(fractions, 1):
        final = r == len(fractions)
        ids = stratified_subset(items, fraction, seed)
        if on_round:
            on_round(r, len(survivors))
        runs = {h: evaluate(h, ids, final) for h in survivors}
        kept, scores = select(runs, obj, 1.0 if final else keep)
        log.append(
            {
                "round": r,
                "fraction": fraction,
                "n_questions": len(ids),
                "n_configs": len(survivors),
                "kept": kept,
                "scores": scores,
            }
        )
        if final:
            final_runs = runs
        survivors = kept
    return final_runs, log
