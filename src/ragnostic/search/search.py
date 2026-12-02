"""Search orchestration: expand the space, halve, compare with the baseline, prescribe."""

from __future__ import annotations

import random
import time
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from ragnostic.config import SearchSpace, expand_space
from ragnostic.models import HalvingRound, PipelineConfig, RunResult, SearchResult
from ragnostic.prescribe import prescribe
from ragnostic.runner import Runner, new_id, versions
from ragnostic.search.halving import objective_key, successive_halving
from ragnostic.search.pareto import pareto_front
from ragnostic.stats.compare import compare_many
from ragnostic.stats.power import mde_from_baseline

SEARCHES_DIR = Path(".ragnostic") / "searches"
KEEP_TRACES_TOP = 3  # finalists (besides the recommendation) whose traces we store


def pareto_points(runs: list[RunResult], metric: str) -> dict[str, tuple[float, float, float]]:
    return {
        r.config_hash: (
            r.aggregates[metric].mean if metric in r.aggregates else 0.0,
            r.cost.mean_context_tokens,
            r.cost.p95_latency_ms,
        )
        for r in runs
    }


def run_search(
    runner: Runner,
    space: SearchSpace,
    baseline: PipelineConfig,
    budget_configs: int | None = None,
    console: Console | None = None,
    show_progress: bool = True,
) -> SearchResult:
    t0 = time.perf_counter()
    console = console or Console()
    obj = space.objective
    hv = space.halving
    configs = expand_space(space, baseline)
    n_total = len(configs)
    if budget_configs and len(configs) > budget_configs:
        configs = random.Random(hv.seed).sample(configs, budget_configs)
    by_hash = {c.config_hash(): c for c in configs}
    items = runner.engine.qa_items

    progress = Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        disable=not show_progress,
    )
    with progress:
        task = progress.add_task("baseline (100%)", total=1)
        base_run = runner.run(baseline)
        progress.advance(task)

        def on_round(r: int, n: int) -> None:
            nonlocal task
            frac = hv.fractions[r - 1]
            task = progress.add_task(f"round {r} ({frac:.0%} of questions)", total=n)

        def evaluate(h: str, ids: list[str], final: bool) -> RunResult:
            run = runner.run(by_hash[h], ids, keep_traces=final, bootstrap=final)
            progress.advance(task)
            return run

        final_runs, log = successive_halving(
            list(by_hash), evaluate, items, obj, hv.fractions, hv.keep, hv.seed, on_round
        )

    finalists = sorted(final_runs.values(), key=lambda r: objective_key(r, obj), reverse=True)
    comparisons = compare_many(base_run, finalists, obj.metric, seed=hv.seed)
    mde = mde_from_baseline(list(base_run.per_question(obj.metric).values()))
    prescription = prescribe(base_run, finalists, comparisons, obj, mde)

    # Keep traces only where the report needs them (baseline, recommendation, top few).
    keep = {r.config_hash for r in finalists[:KEEP_TRACES_TOP]}
    if prescription.recommended_hash:
        keep.add(prescription.recommended_hash)
    for r in finalists:
        if r.config_hash not in keep:
            r.traces = None

    partial: dict[str, dict[str, float]] = {}
    for entry in log:
        for h, s in entry["scores"].items():
            partial.setdefault(h, {})[f"round{entry['round']}"] = s

    points = pareto_points([base_run, *finalists], obj.metric)
    front = pareto_front(points, maximise=(True, False, False))
    return SearchResult(
        search_id=new_id("search"),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        corpus_hash=runner.engine.corpus.hash,
        dataset_hash=runner.engine.dataset_hash,
        n_questions=len(items),
        objective=obj.model_dump(),
        n_configs_total=n_total,
        baseline=base_run,
        runs=finalists,
        partial_scores=partial,
        configs={h: c for h, c in by_hash.items()},
        rounds=[HalvingRound(**e) for e in log],
        pareto=front,
        comparisons=comparisons,
        prescription=prescription,
        mde=mde,
        elapsed_s=time.perf_counter() - t0,
        versions=versions(),
    )


def save_search(result: SearchResult, root: Path = SEARCHES_DIR) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{result.search_id}.json"
    path.write_text(result.model_dump_json(), encoding="utf-8")
    (root / "latest").write_text(result.search_id, encoding="utf-8")
    return path


def load_search(search_id: str, root: Path = SEARCHES_DIR) -> SearchResult:
    from ragnostic.runner import resolve_id

    return SearchResult.model_validate_json(resolve_id(search_id, root).read_text(encoding="utf-8"))
