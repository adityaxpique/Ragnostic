"""Typer CLI entry point."""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from ragnostic import __version__
from ragnostic.corpus import load_corpus
from ragnostic.dataset.io import read_qa, write_qa

app = typer.Typer(
    help="Ragnostic: diagnose why a RAG pipeline fails, prescribe the fix, prove it.",
    no_args_is_help=True,
    add_completion=False,
)
dataset_app = typer.Typer(help="Generate, review and check QA datasets.", no_args_is_help=True)
cache_app = typer.Typer(help="Inspect or clear the stage cache.", no_args_is_help=True)
app.add_typer(dataset_app, name="dataset")
app.add_typer(cache_app, name="cache")

# Windows consoles default to cp1252; we print arrows, ± and the like.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure") and (_stream.encoding or "").lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8", errors="replace")

console = Console()


@app.callback()
def main() -> None:
    """Ragnostic: diagnose why a RAG pipeline fails, prescribe the fix, prove it."""


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


# --------------------------------------------------------------------------- dataset


@dataset_app.command("generate")
def dataset_generate(
    corpus: Path = typer.Option(..., "--corpus", help="Folder of .md/.txt documents."),
    n: int = typer.Option(80, "-n", help="Number of questions to generate."),
    output: Path = typer.Option(Path("qa.jsonl"), "-o", "--output"),
    mix: str = typer.Option("0.6,0.2,0.2", help="single,multi_hop,unanswerable fractions."),
    seed: int = typer.Option(7),
    llm: str = typer.Option("fake", help="fake (offline, deterministic) or anthropic."),
    model: str = typer.Option("", help="Model for --llm anthropic (default claude-haiku-5-5)."),
) -> None:
    """Generate a span-grounded QA set from a corpus."""
    from ragnostic.dataset.generate import generate_dataset
    from ragnostic.llm import get_llm

    fractions = tuple(float(x) for x in mix.split(","))
    if len(fractions) != 3:
        raise typer.BadParameter("--mix needs three comma-separated fractions")
    docs = load_corpus(corpus)
    client = get_llm(llm, model or None)
    items, stats = generate_dataset(docs, client, n, fractions, seed, model)  # type: ignore[arg-type]
    write_qa(output, items)
    table = Table(title=f"Generated {len(items)} items â†’ {output}")
    table.add_column("qtype")
    table.add_column("target", justify="right")
    table.add_column("kept", justify="right")
    for qtype, target in stats.targets.items():
        table.add_row(qtype, str(target), str(stats.kept.get(qtype, 0)))
    console.print(table)
    if stats.dropped:
        drops = ", ".join(f"{k}={v}" for k, v in sorted(stats.dropped.items()) if v)
        console.print(f"Dropped: {drops}")
    console.print(f"LLM calls: {stats.llm_calls}")


@dataset_app.command("health")
def dataset_health_cmd(
    qa: Path = typer.Argument(..., help="QA jsonl file."),
    corpus: Path = typer.Option(..., "--corpus"),
) -> None:
    """Counts, coverage, difficulty and minimum detectable effect for a QA set."""
    from ragnostic.dataset.health import dataset_health
    from ragnostic.report.console import print_health

    docs = load_corpus(corpus)
    print_health(console, dataset_health(read_qa(qa, docs), docs))


@dataset_app.command("review")
def dataset_review(
    qa: Path = typer.Argument(..., help="QA jsonl file (rewritten in place)."),
    corpus: Path = typer.Option(Path("demo/corpus"), "--corpus"),
    all_items: bool = typer.Option(False, "--all", help="Also show already-reviewed items."),
) -> None:
    """Approve / reject / edit generated items. Keys: a r e s q."""
    from ragnostic.dataset.review import review_loop

    docs = load_corpus(corpus)
    items = read_qa(qa, docs)
    kept, counts = review_loop(items, docs, console, only_unreviewed=not all_items)
    write_qa(qa, kept)
    console.print(", ".join(f"{k}: {v}" for k, v in counts.items()) + f" â†’ saved {qa}")


# --------------------------------------------------------------------------- cache


@cache_app.command("stats")
def cache_stats(root: Path = typer.Option(Path(".ragnostic") / "cache", "--root")) -> None:
    """Entries and size per stage."""
    from ragnostic.cache import StageCache

    stats = StageCache(root).stats()
    table = Table(title=f"Cache at {root}")
    table.add_column("stage")
    table.add_column("entries", justify="right")
    table.add_column("size", justify="right")
    for stage, v in stats.items():
        table.add_row(stage, str(v["entries"]), f"{v['bytes'] / 1024:.0f} KiB")
    console.print(table if stats else "Cache is empty.")


@cache_app.command("clear")
def cache_clear(root: Path = typer.Option(Path(".ragnostic") / "cache", "--root")) -> None:
    """Delete every cache entry."""
    from ragnostic.cache import StageCache

    n = StageCache(root).clear()
    console.print(f"Removed {n} cache entries.")


# --------------------------------------------------------------------------- run / diagnose


def _runner(corpus: Path, qa: Path, min_overlap: float = 0.5, cache_dir: Path = Path(".ragnostic")):
    from ragnostic.pipeline.engine import Engine
    from ragnostic.runner import Runner

    docs = load_corpus(corpus)
    items = read_qa(qa, docs)
    return Runner(Engine(docs, items, cache_dir=cache_dir), min_overlap=min_overlap)


@app.command()
def run(
    corpus: Path = typer.Option(..., "--corpus"),
    qa: Path = typer.Option(..., "--qa"),
    config: Path = typer.Option(..., "--config", help="Pipeline config YAML."),
    min_overlap: float = typer.Option(0.5, help="Span overlap needed for a chunk to count."),
) -> None:
    """Evaluate one pipeline config; prints metrics and the failure attribution."""
    from ragnostic.config import load_pipeline_config
    from ragnostic.report.console import print_diagnosis, print_run
    from ragnostic.runner import save_run

    runner = _runner(corpus, qa, min_overlap)
    result = runner.run(load_pipeline_config(config))
    result.corpus_path, result.qa_path = str(corpus), str(qa)
    path = save_run(result)
    print_run(console, result)
    print_diagnosis(console, result)
    console.print(f"Saved run [bold]{result.run_id}[/bold] -> {path}")


@app.command()
def diagnose(
    run_id: str = typer.Argument("latest", help="Run id (prefix ok) or 'latest'."),
    cause: str | None = typer.Option(None, "--cause", help="List questions with this cause."),
    limit: int = typer.Option(10, help="Max questions to list with --cause."),
) -> None:
    """Failure attribution table for a run; --cause lists examples with retrieved chunks."""
    from ragnostic.report.console import print_cause_examples, print_diagnosis
    from ragnostic.runner import load_run

    result = load_run(run_id)
    print_diagnosis(console, result)
    if cause:
        docs = load_corpus(result.corpus_path)
        items = {i.id: i for i in read_qa(result.qa_path, docs)}
        print_cause_examples(console, result, cause.upper(), docs, items, limit)


@app.command()
def compare(
    run_a: str = typer.Argument(..., help="Baseline run id."),
    run_b: str = typer.Argument(..., help="Candidate run id."),
) -> None:
    """Paired comparison of two runs (bootstrap CI of the difference + permutation p)."""
    from ragnostic.report.console import KEY_METRICS, print_comparison
    from ragnostic.runner import load_run
    from ragnostic.stats.compare import compare_runs

    a, b = load_run(run_a), load_run(run_b)
    comps = [compare_runs(a, b, m) for m in KEY_METRICS if m in a.aggregates and m in b.aggregates]
    print_comparison(console, comps, a, b)


# --------------------------------------------------------------------------- search


@app.command()
def search(
    corpus: Path = typer.Option(..., "--corpus"),
    qa: Path = typer.Option(..., "--qa"),
    space: Path = typer.Option(..., "--space", help="Search space YAML."),
    baseline: Path = typer.Option(..., "--baseline", help="Your current pipeline config YAML."),
    budget_configs: int | None = typer.Option(
        None, "--budget-configs", help="Cap on configs evaluated in round 1 (seeded sample)."
    ),
    min_overlap: float = typer.Option(0.5),
) -> None:
    """Successive-halving search from your baseline; prints the prescription."""
    from ragnostic.config import load_pipeline_config, load_space
    from ragnostic.report.console import print_prescription, print_search_summary
    from ragnostic.search.search import run_search, save_search

    runner = _runner(corpus, qa, min_overlap)
    result = run_search(
        runner, load_space(space), load_pipeline_config(baseline), budget_configs, console
    )
    result.corpus_path, result.qa_path = str(corpus), str(qa)
    result.baseline.corpus_path, result.baseline.qa_path = str(corpus), str(qa)
    path = save_search(result)
    print_search_summary(console, result)
    print_prescription(console, result)
    console.print(f"Saved search [bold]{result.search_id}[/bold] -> {path}")


@app.command()
def recommend(search_id: str = typer.Argument("latest")) -> None:
    """Print the prescription of a search (config diff, deltas with CIs, flips, YAML)."""
    from ragnostic.report.console import print_prescription
    from ragnostic.search.search import load_search

    print_prescription(console, load_search(search_id))
