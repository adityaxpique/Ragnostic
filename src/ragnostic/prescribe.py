"""Turn a search into a prescription: what to change, what it buys, what it costs, and
how sure we are."""

from __future__ import annotations

from typing import Any

from ragnostic.config import Objective, config_to_yaml
from ragnostic.models import Comparison, PipelineConfig, Prescription, RunResult
from ragnostic.search.halving import objective_key
from ragnostic.stats.compare import compare_runs

DELTA_METRICS = ("recall@5", "hit@5", "mrr", "ndcg@5", "recall@ctx", "context_precision")
FAILURE_CAUSES = ("SPLIT", "NOT_RETRIEVED", "RANKED_OUT", "TRUNCATED")


def flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in data.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_diff(base: RunResult, rec: RunResult) -> dict[str, tuple[Any, Any]]:
    a = flatten(base.config.model_dump(mode="json", by_alias=True, exclude={"name"}))
    b = flatten(rec.config.model_dump(mode="json", by_alias=True, exclude={"name"}))
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def cause_pct(run: RunResult) -> dict[str, float]:
    n = len(run.questions)
    return {c: v / n for c, v in run.cause_counts.items()} if n else {}


def cause_shift(base: RunResult, rec: RunResult) -> dict[str, tuple[float, float]]:
    a, b = cause_pct(base), cause_pct(rec)
    return {c: (a.get(c, 0.0), b.get(c, 0.0)) for c in sorted(set(a) | set(b))}


def flips(base: RunResult, rec: RunResult, metric: str) -> tuple[list[str], list[str]]:
    a, b = base.per_question(metric), rec.per_question(metric)
    fixed = [q for q in a if q in b and b[q] > a[q]]
    broken = [q for q in a if q in b and b[q] < a[q]]
    return fixed, broken


def _pts(x: float) -> str:
    return f"{x * 100:+.1f} pts"


def _p(p: float) -> str:
    return "p<0.001" if p < 0.001 else ("p<0.01" if p < 0.01 else f"p={p:.3f}")


def section_label(cfg: PipelineConfig, section: str) -> str:
    """Human wording for one config section, e.g. `hybrid (alpha 0.3)`."""
    if section == "chunker":
        c = cfg.chunker
        if c.type == "sentence":
            return f"sentence chunks ({c.size} sentences, {c.overlap} overlap)"
        if c.type == "markdown_heading":
            return f"heading chunks (max {c.size} {c.unit})"
        return f"{c.type} chunks {c.size}/{c.overlap} {c.unit}"
    if section == "retriever":
        r = cfg.retriever
        if r.type != "hybrid":
            return r.type
        return "hybrid (RRF)" if r.fusion == "rrf" else f"hybrid (alpha {r.alpha:g})"
    if section == "reranker":
        rr = cfg.reranker
        return {"none": "none", "mmr": f"MMR ({rr.lambda_:g})"}.get(
            rr.type, f"cross-encoder {rr.model}"
        )
    if section == "embedder":
        return cfg.embedder.type if cfg.embedder.type == "hash" else str(cfg.embedder.model)
    if section == "generator":
        return cfg.generator.type
    return str(getattr(cfg, section))


SECTION_NAMES = {
    "context_budget_tokens": "context budget",
    "top_k": "top_k",
}


def describe_change(base: PipelineConfig, rec: PipelineConfig) -> str:
    """`retriever dense → hybrid (alpha 0.3) and context budget 600 → 800`."""
    parts = []
    for section in (
        "chunker",
        "embedder",
        "retriever",
        "reranker",
        "top_k",
        "context_budget_tokens",
        "generator",
    ):
        a, b = section_label(base, section), section_label(rec, section)
        if a != b:
            parts.append(f"{SECTION_NAMES.get(section, section)} {a} → {b}")
    if not parts:
        return "nothing"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def headline(
    comp: Comparison,
    shift: dict[str, tuple[float, float]],
    base: RunResult,
    rec: RunResult,
) -> str:
    worst = max(FAILURE_CAUSES, key=lambda c: shift.get(c, (0.0, 0.0))[0])
    before, after = shift.get(worst, (0.0, 0.0))
    tb, tr = base.cost.mean_context_tokens, rec.cost.mean_context_tokens
    token_change = (tr - tb) / tb if tb else 0.0
    return (
        f"Change {describe_change(base.config, rec.config)}: {comp.metric} {_pts(comp.delta)} "
        f"(95% CI {_pts(comp.ci_low)} to {_pts(comp.ci_high)}, {_p(comp.p_holm)} Holm-adjusted), "
        f"{worst} failures {before:.0%} → {after:.0%}, context tokens {token_change:+.0%}."
    )


def prescribe(
    base: RunResult,
    finalists: list[RunResult],
    comparisons: list[Comparison],
    obj: Objective,
    mde: float | None,
) -> Prescription:
    by_hash = {r.config_hash: r for r in finalists}
    comp_by_hash = {c.config_hash: c for c in comparisons}
    feasible_obj = obj.model_copy(update={"max_context_tokens": obj.max_context_tokens})

    winners = [
        by_hash[c.config_hash]
        for c in comparisons
        if c.significant and c.delta > 0 and objective_key(by_hash[c.config_hash], feasible_obj)[0]
    ]
    mde_txt = f"{mde * 100:.1f} pts" if mde is not None else "unknown"
    if not winners:
        best = max(finalists, key=lambda r: objective_key(r, obj), default=None)
        best_txt = ""
        if best is not None and best.config_hash in comp_by_hash:
            c = comp_by_hash[best.config_hash]
            best_txt = (
                f" The best finalist ({best.config.short_label()}) changed {c.metric} by "
                f"{_pts(c.delta)} (95% CI {_pts(c.ci_low)} to {_pts(c.ci_high)}, "
                f"Holm-adjusted {_p(c.p_holm)})."
            )
        return Prescription(
            recommended_hash=None,
            recommended_name=None,
            significant=False,
            headline="Keep the baseline: no configuration beat it significantly.",
            message=(
                f"No configuration improved {obj.metric} significantly after Holm correction."
                f"{best_txt} With {len(base.per_question(obj.metric))} answerable questions the "
                f"minimum detectable effect is about {mde_txt}; collect more questions to "
                "tell smaller differences apart."
            ),
            mde=mde,
        )

    rec = max(winners, key=lambda r: objective_key(r, obj))
    comp = comp_by_hash[rec.config_hash]
    diff = config_diff(base, rec)
    shift = cause_shift(base, rec)
    # The objective row is exactly the Holm-family comparison; the others are descriptive.
    deltas = [
        comp if m == comp.metric else compare_runs(base, rec, m)
        for m in DELTA_METRICS
        if m in rec.aggregates
    ]
    fixed, broken = flips(base, rec, obj.metric)
    text = headline(comp, shift, base, rec)
    message = (
        f"{rec.config.short_label()} is the best configuration on {obj.metric} among those "
        f"that beat the baseline significantly after Holm correction "
        f"({len(winners)} of {len(finalists)} finalists did)."
    )
    if mde is not None and comp.delta < mde:
        message += (
            f" Caution: the gain ({_pts(comp.delta)}) is below the minimum detectable effect "
            f"({mde_txt}); it is not distinguishable from noise at this dataset size."
        )
    c0, c1 = base.cost, rec.cost
    return Prescription(
        recommended_hash=rec.config_hash,
        recommended_name=rec.config.short_label(),
        significant=True,
        headline=text,
        message=message,
        config_diff=diff,
        metric_deltas=deltas,
        cause_shift=shift,
        cost_deltas={
            "mean_context_tokens": (c0.mean_context_tokens, c1.mean_context_tokens),
            "p95_latency_ms": (c0.p95_latency_ms, c1.p95_latency_ms),
            "index_size_bytes": (float(c0.index_size_bytes), float(c1.index_size_bytes)),
            "index_build_s": (c0.index_build_s, c1.index_build_s),
            "n_chunks": (float(c0.n_chunks), float(c1.n_chunks)),
        },
        fixed=fixed,
        broken=broken,
        recommended_yaml=config_to_yaml(rec.config.model_copy(update={"name": "recommended"})),
        mde=mde,
    )
