"""Rich console renderings shared by CLI commands."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from ragnostic.corpus import Corpus
from ragnostic.dataset.health import HealthReport
from ragnostic.models import Comparison, QAItem, RunResult, SearchResult


def print_health(console: Console, h: HealthReport) -> None:
    t = Table(title="Dataset health", show_header=False)
    t.add_column("metric", style="bold")
    t.add_column("value")
    t.add_row("questions", f"{h.n} ({h.n_answerable} answerable)")
    t.add_row("by qtype", ", ".join(f"{k} {v}" for k, v in sorted(h.by_qtype.items())))
    t.add_row(
        "by difficulty",
        ", ".join(f"{k} {v}" for k, v in sorted(h.by_difficulty.items()))
        + f" (easy {h.easy_pct:.0%})",
    )
    t.add_row("reviewed", f"{h.reviewed_pct:.0%}")
    t.add_row("doc coverage", f"{h.docs_covered}/{h.docs_total} ({h.doc_coverage:.0%})")
    s = h.span_len
    t.add_row(
        "span length (chars)",
        f"min {s['min']:.0f} Â· median {s['median']:.0f} Â· p90 {s['p90']:.0f} Â· max {s['max']:.0f}",
    )
    t.add_row(
        "MDE recall@5",
        f"Â±{h.mde_recall5 * 100:.1f} pts at Î±=0.05, 80% power ({h.mde_basis})",
    )
    console.print(t)
    if h.uncovered_docs:
        console.print(f"[dim]Docs without questions: {', '.join(h.uncovered_docs)}[/dim]")
    for w in h.warnings:
        console.print(f"[yellow]âš  {w}[/yellow]")
    if not h.warnings:
        console.print("[green]No health warnings.[/green]")


# --------------------------------------------------------------------------- runs

KEY_METRICS = (
    "hit@5",
    "recall@5",
    "recall@ctx",
    "mrr",
    "ndcg@5",
    "context_precision",
    "span_coverage",
    "context_tokens",
    "latency_ms",
    "answer_correct",
    "faithful",
    "abstained",
)


def fmt_metric(name: str, value: float) -> str:
    if name in ("context_tokens", "latency_ms"):
        return f"{value:.1f}" if name == "latency_ms" else f"{value:.0f}"
    return f"{value:.3f}"


def print_run(console: Console, run: RunResult) -> None:
    t = Table(title=f"{run.run_id}: {run.config.short_label()}")
    t.add_column("metric")
    t.add_column("mean", justify="right")
    t.add_column("95% CI", justify="right")
    t.add_column("n", justify="right")
    for name in KEY_METRICS:
        a = run.aggregates.get(name)
        if a is None:
            continue
        t.add_row(
            name,
            fmt_metric(name, a.mean),
            f"[{fmt_metric(name, a.ci_low)}, {fmt_metric(name, a.ci_high)}]",
            str(a.n),
        )
    console.print(t)
    c = run.cost
    console.print(
        f"chunks {c.n_chunks} Â· index {c.index_size_bytes / 1024:.0f} KiB built in "
        f"{c.index_build_s:.2f}s Â· latency mean {c.mean_latency_ms:.1f} ms, "
        f"p95 {c.p95_latency_ms:.1f} ms Â· LLM calls {c.llm_calls}"
    )


def print_diagnosis(console: Console, run: RunResult) -> None:
    from ragnostic.diagnose.attribution import FIX_HINTS, SUCCESS

    total = len(run.questions)
    t = Table(title=f"Failure attribution: {run.run_id} ({run.config.short_label()})")
    t.add_column("cause")
    t.add_column("count", justify="right")
    t.add_column("%", justify="right")
    t.add_column("examples")
    t.add_column("fix hint", style="dim")
    by_cause: dict[str, list[str]] = {}
    for q in run.questions:
        by_cause.setdefault(q.attribution.cause, []).append(q.qa_id)
    for cause, ids in sorted(by_cause.items(), key=lambda kv: -len(kv[1])):
        style = "green" if cause in SUCCESS else "red"
        t.add_row(
            f"[{style}]{cause}[/{style}]",
            str(len(ids)),
            f"{len(ids) / total:.0%}",
            ", ".join(ids[:3]),
            FIX_HINTS.get(cause, ""),
        )
    console.print(t)


def print_cause_examples(
    console: Console,
    run: RunResult,
    cause: str,
    corpus: Corpus,
    items: dict[str, QAItem],
    limit: int = 10,
) -> None:
    from ragnostic.evaluate.relevance import loc

    traces = {t.qa_id: t for t in run.traces or []}
    shown = 0
    for q in run.questions:
        if q.attribution.cause != cause or shown >= limit:
            continue
        shown += 1
        item = items[q.qa_id]
        console.rule(f"{q.qa_id} Â· {cause} Â· {item.qtype}")
        console.print(f"[bold]{item.question}[/bold]")
        for span in item.gold_spans:
            console.print(
                f"[yellow]gold[/yellow] {span.doc_id}[{span.start}:{span.end}]: {span.text[:240]}"
            )
        trace = traces.get(q.qa_id)
        if trace is None:
            console.print("[dim](no trace stored for this run)[/dim]")
            continue
        for chunk_id in trace.top_k[:3]:
            d, s, e = loc(chunk_id)
            text = corpus[d].text[s:e].replace("\n", " ")
            rel = q.relevance.get(chunk_id, 0.0)
            console.print(f"[cyan]got[/cyan] {chunk_id} (overlap {rel:.0%}): {text[:200]}â€¦")
        first = next(
            (c for c in trace.reranked if q.relevance.get(c.chunk_id, 0) >= run.min_overlap),
            None,
        )
        if first is not None:
            console.print(f"[dim]first relevant chunk at rank {first.rank}: {first.chunk_id}[/dim]")
    if shown == 0:
        console.print(f"No questions with cause {cause}.")


def print_comparison(console: Console, comps: list[Comparison], a: RunResult, b: RunResult) -> None:
    t = Table(title=f"{b.run_id} vs {a.run_id} (paired, n shared questions)")
    t.add_column("metric")
    t.add_column("A", justify="right")
    t.add_column("B", justify="right")
    t.add_column("Î” (Bâˆ’A)", justify="right")
    t.add_column("95% CI", justify="right")
    t.add_column("p", justify="right")
    t.add_column("n", justify="right")
    for c in comps:
        sig = "[bold green]" if c.p_value < 0.05 else ""
        end = "[/bold green]" if sig else ""
        t.add_row(
            c.metric,
            fmt_metric(c.metric, c.baseline_mean),
            fmt_metric(c.metric, c.candidate_mean),
            f"{sig}{c.delta:+.3f}{end}",
            f"[{c.ci_low:+.3f}, {c.ci_high:+.3f}]",
            f"{c.p_value:.4f}",
            str(c.n),
        )
    console.print(t)
    causes = sorted(set(a.cause_counts) | set(b.cause_counts))
    na, nb = len(a.questions), len(b.questions)
    shift = ", ".join(
        f"{c} {a.cause_counts.get(c, 0) / na:.0%}->{b.cause_counts.get(c, 0) / nb:.0%}"
        for c in causes
    )
    console.print(f"Cause shift: {shift}")


def print_prescription(console: Console, result: SearchResult) -> None:
    from rich.panel import Panel
    from rich.syntax import Syntax

    p = result.prescription
    if p is None:
        console.print("No prescription in this search.")
        return
    style = "green" if p.significant else "yellow"
    console.print(
        Panel(f"[bold]{p.headline}[/bold]\n\n{p.message}", title="Prescription", border_style=style)
    )
    if not p.significant:
        return
    t = Table(title="Config diff (baseline -> recommended)")
    t.add_column("field")
    t.add_column("baseline")
    t.add_column("recommended")
    for k, (a, b) in p.config_diff.items():
        t.add_row(k, str(a), str(b))
    console.print(t)
    t = Table(title="Metric deltas (paired, recommended - baseline)")
    for col in ("metric", "baseline", "recommended", "Δ", "95% CI", "p", "p (Holm)"):
        t.add_column(col, justify="right" if col != "metric" else "left")
    for c in p.metric_deltas:
        t.add_row(
            c.metric,
            f"{c.baseline_mean:.3f}",
            f"{c.candidate_mean:.3f}",
            f"{c.delta:+.3f}",
            f"[{c.ci_low:+.3f}, {c.ci_high:+.3f}]",
            f"{c.p_value:.4f}",
            f"{c.p_holm:.4f}" if c.metric == result.objective.get("metric") else "-",
        )
    console.print(t)
    shift = ", ".join(f"{k} {a:.0%}→{b:.0%}" for k, (a, b) in p.cause_shift.items())
    console.print(f"[bold]Failure-mode shift:[/bold] {shift}")
    cost = ", ".join(f"{k} {a:,.1f}→{b:,.1f}" for k, (a, b) in p.cost_deltas.items())
    console.print(f"[bold]Cost:[/bold] {cost}")
    console.print(f"[bold]Fixed ({len(p.fixed)}):[/bold] {', '.join(p.fixed) or '-'}")
    console.print(f"[bold]Newly broken ({len(p.broken)}):[/bold] {', '.join(p.broken) or '-'}")
    if p.mde is not None:
        console.print(f"Minimum detectable effect at this n: ±{p.mde * 100:.1f} pts")
    console.print(Syntax(p.recommended_yaml, "yaml", theme="ansi_dark"))


def print_search_summary(console: Console, result: SearchResult) -> None:
    rounds = " → ".join(f"{r.n_configs} configs @ {r.fraction:.0%}" for r in result.rounds)
    console.print(
        f"Search {result.search_id}: {result.n_configs_total} configs in space; {rounds}; "
        f"{result.elapsed_s:.1f}s"
    )
    t = Table(title="Finalists vs baseline")
    metric = result.objective.get("metric", "recall@5")
    for col in ("config", metric, "Δ", "p (Holm)", "ctx tokens", "pareto"):
        t.add_column(col, justify="left" if col == "config" else "right")
    b = result.baseline
    t.add_row(
        f"[bold]baseline: {b.config.short_label()}[/bold]",
        f"{b.aggregates[metric].mean:.3f}",
        "",
        "",
        f"{b.cost.mean_context_tokens:.0f}",
        "★" if b.config_hash in result.pareto else "",
    )
    comps = {c.config_hash: c for c in result.comparisons}
    for r in result.runs[:12]:
        c = comps.get(r.config_hash)
        sig = c is not None and c.significant
        t.add_row(
            r.config.short_label(),
            f"{r.aggregates[metric].mean:.3f}",
            f"{c.delta:+.3f}" if c else "",
            (f"[green]{c.p_holm:.4f}[/green]" if sig else f"{c.p_holm:.4f}") if c else "",
            f"{r.cost.mean_context_tokens:.0f}",
            "★" if r.config_hash in result.pareto else "",
        )
    console.print(t)
