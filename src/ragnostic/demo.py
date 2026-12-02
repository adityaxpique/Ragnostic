"""The bundled demo, end to end: health -> baseline diagnosis -> search -> prescription -> report."""

from __future__ import annotations

import os
from pathlib import Path

import typer
from rich.console import Console

from ragnostic.config import load_pipeline_config, load_space
from ragnostic.corpus import load_corpus
from ragnostic.dataset.generate import generate_dataset
from ragnostic.dataset.health import dataset_health
from ragnostic.dataset.io import read_qa, write_qa
from ragnostic.llm import FakeLLM
from ragnostic.pipeline.engine import Engine
from ragnostic.report.console import (
    print_diagnosis,
    print_health,
    print_prescription,
    print_search_summary,
)
from ragnostic.report.html import write_outputs
from ragnostic.runner import Runner, save_run
from ragnostic.search.search import run_search, save_search

DEMO = Path("demo")


def _need(path: Path) -> Path:
    if not path.exists():
        raise typer.BadParameter(f"{path} not found; run the demo from the repository root.")
    return path


def run_demo(mode: str, out: Path, regenerate: bool, console: Console) -> None:
    corpus_dir = _need(DEMO / "corpus")
    qa_path = DEMO / "qa.jsonl"
    baseline_path, space_path = DEMO / "baseline.yaml", DEMO / "space.yaml"
    n_questions: int | None = None

    if mode == "models":
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            console.print(
                "[yellow]sentence-transformers is not installed. Run `uv sync --extra models` "
                "(downloads ~200 MB of models on first use), then retry.[/yellow]"
            )
            raise typer.Exit(1) from None
        space_path = _need(DEMO / "space-models.yaml")
    elif mode == "llm":
        try:
            import anthropic  # noqa: F401
        except ImportError:
            console.print(
                "[yellow]The `anthropic` package is not installed: `uv sync --extra llm`.[/yellow]"
            )
            raise typer.Exit(1) from None
        if not os.environ.get("ANTHROPIC_API_KEY"):
            console.print("[yellow]Set ANTHROPIC_API_KEY to run the Claude demo.[/yellow]")
            raise typer.Exit(1)
        baseline_path, space_path = (
            _need(DEMO / "baseline-llm.yaml"),
            _need(DEMO / "space-llm.yaml"),
        )
        n_questions = 30  # keep it small: <= 30 questions, <= 5 finalists
    elif mode != "offline":
        raise typer.BadParameter("mode must be offline, models or llm")

    corpus = load_corpus(corpus_dir)
    if regenerate or not qa_path.exists():
        console.rule("Generating the demo QA set (offline, deterministic)")
        items, _ = generate_dataset(corpus, FakeLLM(), n=80, seed=7)
        write_qa(qa_path, items)
    items = read_qa(qa_path, corpus)
    if n_questions is not None:
        items = _stratified_head(items, n_questions)
        qa_path = out / "qa-subset.jsonl"
        write_qa(qa_path, items)

    console.rule("1. Dataset health")
    print_health(console, dataset_health(items, corpus))

    runner = Runner(Engine(corpus, items))
    baseline = load_pipeline_config(baseline_path)
    console.rule(f"2. Baseline diagnosis: {baseline.name}")
    base_run = runner.run(baseline)
    base_run.corpus_path, base_run.qa_path = str(corpus_dir), str(qa_path)
    save_run(base_run)
    print_diagnosis(console, base_run)

    console.rule("3. Search")
    result = run_search(runner, load_space(space_path), baseline, console=console)
    result.corpus_path, result.qa_path = str(corpus_dir), str(qa_path)
    result.baseline.corpus_path, result.baseline.qa_path = str(corpus_dir), str(qa_path)
    save_search(result)
    print_search_summary(console, result)

    console.rule("4. Prescription")
    print_prescription(console, result)

    console.rule("5. Report")
    paths = write_outputs(result, out)
    for name, path in paths.items():
        console.print(f"{name:>8}: {path}")
    console.print(f"\nOpen [bold]{paths['report']}[/bold] in a browser.")


def _stratified_head(items: list, n: int) -> list:
    from ragnostic.search.halving import stratified_subset

    keep = set(stratified_subset(items, n / len(items), seed=7))
    return [i for i in items if i.id in keep]
