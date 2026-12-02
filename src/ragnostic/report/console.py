"""Rich console renderings shared by CLI commands."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from ragnostic.dataset.health import HealthReport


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
        f"min {s['min']:.0f} · median {s['median']:.0f} · p90 {s['p90']:.0f} · max {s['max']:.0f}",
    )
    t.add_row(
        "MDE recall@5",
        f"±{h.mde_recall5 * 100:.1f} pts at α=0.05, 80% power ({h.mde_basis})",
    )
    console.print(t)
    if h.uncovered_docs:
        console.print(f"[dim]Docs without questions: {', '.join(h.uncovered_docs)}[/dim]")
    for w in h.warnings:
        console.print(f"[yellow]⚠ {w}[/yellow]")
    if not h.warnings:
        console.print("[green]No health warnings.[/green]")
