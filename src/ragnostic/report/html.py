"""Single-file HTML report (inline SVG + a little vanilla JS), results.json, per_question.csv."""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup

from ragnostic import __version__
from ragnostic.corpus import Corpus, load_corpus
from ragnostic.dataset.health import dataset_health
from ragnostic.dataset.io import read_qa
from ragnostic.diagnose.attribution import FIX_HINTS, SUCCESS
from ragnostic.evaluate.relevance import loc
from ragnostic.models import QAItem, RunResult, SearchResult, Span
from ragnostic.report import svg
from ragnostic.stats.power import mde_from_baseline

TEMPLATES = Path(__file__).parent / "templates"

CAUSE_ORDER = [
    "SPLIT",
    "NOT_RETRIEVED",
    "RANKED_OUT",
    "TRUNCATED",
    "FALSE_ABSTAIN",
    "IGNORED_CONTEXT",
    "UNFAITHFUL",
    "MISSED_ABSTAIN",
    "RETRIEVAL_OK",
    "CORRECT",
    "CORRECT_ABSTAIN",
    "N/A",
]
LEADERBOARD_ROWS = 15
CONTEXT_CHARS = 160


# --------------------------------------------------------------------------- text helpers


def highlight(text: str, offset: int, spans: list[Span], doc_id: str) -> str:
    """Escape ``text`` (which starts at ``offset`` in doc ``doc_id``) and <mark> gold overlap."""
    cuts: list[tuple[int, int]] = []
    for s in spans:
        if s.doc_id != doc_id:
            continue
        a, b = max(s.start, offset) - offset, min(s.end, offset + len(text)) - offset
        if b > a:
            cuts.append((a, b))
    out, pos = [], 0
    for a, b in sorted(cuts):
        a = max(a, pos)
        if b <= a:
            continue
        out.append(escape(text[pos:a]))
        out.append(f'<mark class="gold">{escape(text[a:b])}</mark>')
        pos = b
    out.append(escape(text[pos:]))
    return "".join(out)


def gold_with_context(corpus: Corpus, span: Span) -> str:
    doc = corpus[span.doc_id]
    lo = max(0, span.start - CONTEXT_CHARS)
    hi = min(len(doc.text), span.end + CONTEXT_CHARS)
    return (
        ("…" if lo else "")
        + highlight(doc.text[lo:hi], lo, [span], span.doc_id)
        + ("…" if hi < len(doc.text) else "")
    )


def chunk_views(run: RunResult, qa_id: str, corpus: Corpus, item: QAItem, n: int) -> list[dict]:
    trace = next((t for t in run.traces or [] if t.qa_id == qa_id), None)
    if trace is None:
        return []
    q = next(q for q in run.questions if q.qa_id == qa_id)
    packed, truncated = set(trace.packed), set(trace.truncated)
    views = []
    for c in trace.reranked[:n]:
        d, s, e = loc(c.chunk_id)
        status = (
            "packed"
            if c.chunk_id in packed
            else ("truncated" if c.chunk_id in truncated else "not in top-k")
        )
        views.append(
            {
                "id": c.chunk_id,
                "rank": c.rank,
                "status": status,
                "overlap": q.relevance.get(c.chunk_id, 0.0),
                "html": Markup(highlight(corpus[d].text[s:e], s, item.gold_spans, d)),
            }
        )
    first = next(
        (c for c in trace.reranked if q.relevance.get(c.chunk_id, 0) >= run.min_overlap), None
    )
    if first is not None and first.rank > n:
        d, s, e = loc(first.chunk_id)
        views.append(
            {
                "id": first.chunk_id,
                "rank": first.rank,
                "status": "first relevant (below top-k)",
                "overlap": q.relevance.get(first.chunk_id, 0.0),
                "html": Markup(highlight(corpus[d].text[s:e], s, item.gold_spans, d)),
            }
        )
    return views


# --------------------------------------------------------------------------- sections


def _metric(run: RunResult, name: str) -> float | None:
    a = run.aggregates.get(name)
    return a.mean if a else None


def leaderboard(result: SearchResult) -> tuple[list[dict], str]:
    metric = result.objective.get("metric", "recall@5")
    comps = {c.config_hash: c for c in result.comparisons}
    rec = result.prescription.recommended_hash if result.prescription else None
    runs = [result.baseline, *result.runs]
    rows, ci_rows = [], []
    for r in runs[: LEADERBOARD_ROWS + 1]:
        is_base = r is result.baseline
        c = comps.get(r.config_hash)
        agg = r.aggregates.get(metric)
        css = (
            "mark-baseline"
            if is_base
            else ("mark-recommended" if r.config_hash == rec else "series-1")
        )
        sig = bool(c and c.significant)
        rows.append(
            {
                "label": r.config.short_label(),
                "baseline": is_base,
                "recommended": r.config_hash == rec,
                "metric": agg,
                "mrr": _metric(r, "mrr"),
                "ndcg": _metric(r, "ndcg@5"),
                "recall_ctx": _metric(r, "recall@ctx"),
                "tokens": r.cost.mean_context_tokens,
                "p95": r.cost.p95_latency_ms,
                "delta": c.delta if c else None,
                "ci": (c.ci_low, c.ci_high) if c else None,
                "p_holm": c.p_holm if c else None,
                "significant": sig,
                "pareto": r.config_hash in result.pareto,
                "hash": r.config_hash,
            }
        )
        if agg:
            ci_rows.append(
                svg.CIRow(
                    label=("baseline: " if is_base else "") + r.config.short_label(),
                    mean=agg.mean,
                    low=agg.ci_low,
                    high=agg.ci_high,
                    css=css,
                    note="✱" if sig else "",
                )
            )
    return rows, svg.ci_chart(
        ci_rows, f"{metric} (mean, 95% bootstrap CI)  ✱ = significant vs baseline after Holm"
    )


def pareto_chart(result: SearchResult) -> str:
    metric = result.objective.get("metric", "recall@5")
    rec = result.prescription.recommended_hash if result.prescription else None
    pts = []
    for r in [result.baseline, *result.runs]:
        css = "mark-other"
        if r is result.baseline:
            css = "mark-baseline"
        elif r.config_hash == rec:
            css = "mark-recommended"
        agg = r.aggregates.get(metric)
        pts.append(
            svg.Point(
                key=r.config_hash,
                label=r.config.short_label(),
                x=r.cost.mean_context_tokens,
                y=agg.mean if agg else 0.0,
                css=css,
                on_front=r.config_hash in result.pareto,
            )
        )
    return svg.scatter(pts, "mean context tokens per question", metric)


def attribution_rows(result: SearchResult) -> list[tuple[str, RunResult]]:
    rec = result.prescription.recommended_hash if result.prescription else None
    rows: list[tuple[str, RunResult]] = [("baseline", result.baseline)]
    rec_run = next((r for r in result.runs if r.config_hash == rec), None)
    if rec_run is not None:
        rows.append(("recommended", rec_run))
    others = [r for r in result.runs if r.config_hash != rec][:3]
    rows += [(f"#{i + 1} {r.config.short_label()}", r) for i, r in enumerate(others)]
    return rows


def cause_table(rows: list[tuple[str, RunResult]]) -> tuple[list[str], list[dict]]:
    present = [c for c in CAUSE_ORDER if any(r.cause_counts.get(c) for _, r in rows)]
    table = []
    for name, r in rows:
        n = len(r.questions) or 1
        table.append(
            {
                "name": name,
                "label": r.config.short_label(),
                "cells": [
                    (r.cause_counts.get(c, 0), r.cause_counts.get(c, 0) / n) for c in present
                ],
            }
        )
    return present, table


def explorer(
    base: RunResult, rec: RunResult | None, corpus: Corpus, items: dict[str, QAItem]
) -> list[dict]:
    rec_q = {q.qa_id: q for q in rec.questions} if rec else {}
    out = []
    for q in base.questions:
        item = items[q.qa_id]
        r = rec_q.get(q.qa_id)
        b5, r5 = q.metrics.get("recall@5"), (r.metrics.get("recall@5") if r else None)
        flip = ""
        if b5 is not None and r5 is not None:
            flip = "fixed" if r5 > b5 else ("broken" if r5 < b5 else "")
        out.append(
            {
                "id": q.qa_id,
                "qtype": item.qtype,
                "difficulty": item.difficulty,
                "question": item.question,
                "answer": item.reference_answer or "",
                "base_cause": q.attribution.cause,
                "rec_cause": r.attribution.cause if r else "",
                "base_r5": b5,
                "rec_r5": r5,
                "flip": flip,
                "gold": [
                    {
                        "doc": s.doc_id,
                        "range": f"{s.start}–{s.end}",
                        "html": Markup(gold_with_context(corpus, s)),
                    }
                    for s in item.gold_spans
                ],
                "base_chunks": chunk_views(base, q.qa_id, corpus, item, base.config.top_k),
                "rec_chunks": chunk_views(rec, q.qa_id, corpus, item, rec.config.top_k)
                if rec
                else [],
                "base_answer": _answer(base, q.qa_id),
                "rec_answer": _answer(rec, q.qa_id) if rec else None,
            }
        )
    return out


def _answer(run: RunResult, qa_id: str) -> str | None:
    t = next((t for t in run.traces or [] if t.qa_id == qa_id), None)
    return t.answer if t else None


def stacked(rows: list[tuple[str, RunResult]]) -> str:
    return svg.stacked_bars([(name, r.cause_counts) for name, r in rows], CAUSE_ORDER)


# --------------------------------------------------------------------------- render


def _env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES)),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["pct"] = lambda v, d=0: "–" if v is None else f"{v * 100:.{d}f}%"
    env.filters["f3"] = lambda v: "–" if v is None else f"{v:.3f}"
    env.filters["pts"] = lambda v: "–" if v is None else f"{v * 100:+.1f}"
    env.filters["num"] = lambda v, d=0: "–" if v is None else f"{v:,.{d}f}"
    env.filters["pval"] = lambda p: "–" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")
    return env


def _load_inputs(corpus_path: str, qa_path: str) -> tuple[Corpus, dict[str, QAItem], list[QAItem]]:
    corpus = load_corpus(corpus_path)
    items = read_qa(qa_path, corpus)
    return corpus, {i.id: i for i in items}, items


def render_search(result: SearchResult) -> str:
    corpus, items, item_list = _load_inputs(result.corpus_path, result.qa_path)
    metric = result.objective.get("metric", "recall@5")
    base = result.baseline
    sd_values = list(base.per_question(metric).values())
    health = dataset_health(item_list, corpus)
    health.mde_recall5 = mde_from_baseline(sd_values) if sd_values else health.mde_recall5
    health.mde_basis = "baseline run"
    rows, ci_svg = leaderboard(result)
    attr_rows = attribution_rows(result)
    present, ctable = cause_table(attr_rows)
    p = result.prescription
    rec = next((r for r in result.runs if p and r.config_hash == p.recommended_hash), None)
    rounds = [
        (f"Round {r.round} · {r.fraction:.0%} of questions (n={r.n_questions})", float(r.n_configs))
        for r in result.rounds
    ]
    return (
        _env()
        .get_template("report.html.j2")
        .render(
            kind="search",
            title=f"Ragnostic report · {result.search_id}",
            result=result,
            run=base,
            metric=metric,
            objective=result.objective,
            prescription=p,
            rec=rec,
            health=health,
            leaderboard=rows,
            ci_svg=Markup(ci_svg),
            pareto_svg=Markup(pareto_chart(result)),
            stacked_svg=Markup(stacked(attr_rows)),
            cause_cols=present,
            cause_table=ctable,
            rounds_svg=Markup(svg.bars(rounds, fmt="{:.0f} configs")),
            rounds=result.rounds,
            questions=explorer(base, rec, corpus, items),
            causes=CAUSE_ORDER,
            fix_hints=FIX_HINTS,
            success=SUCCESS,
            generated=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            version=__version__,
            versions=result.versions,
            min_overlap=base.min_overlap,
        )
    )


def render_run(run: RunResult) -> str:
    corpus, items, item_list = _load_inputs(run.corpus_path, run.qa_path)
    health = dataset_health(item_list, corpus)
    vals = list(run.per_question("recall@5").values())
    if vals:
        health.mde_recall5, health.mde_basis = mde_from_baseline(vals), "this run"
    rows = [("this run", run)]
    present, ctable = cause_table(rows)
    return (
        _env()
        .get_template("report.html.j2")
        .render(
            kind="run",
            title=f"Ragnostic report · {run.run_id}",
            result=None,
            run=run,
            metric="recall@5",
            objective={},
            prescription=None,
            rec=None,
            health=health,
            stacked_svg=Markup(stacked(rows)),
            cause_cols=present,
            cause_table=ctable,
            questions=explorer(run, None, corpus, items),
            causes=CAUSE_ORDER,
            fix_hints=FIX_HINTS,
            success=SUCCESS,
            generated=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            version=__version__,
            versions=run.versions,
            min_overlap=run.min_overlap,
            key_metrics=[(k, v) for k, v in run.aggregates.items()],
        )
    )


# --------------------------------------------------------------------------- files


def per_question_rows(
    base: RunResult, rec: RunResult | None, items: dict[str, QAItem]
) -> list[dict[str, Any]]:
    rec_q = {q.qa_id: q for q in rec.questions} if rec else {}
    metrics = [
        "hit@5",
        "recall@5",
        "recall@ctx",
        "mrr",
        "ndcg@5",
        "context_precision",
        "span_coverage",
        "context_tokens",
    ]
    rows = []
    for q in base.questions:
        item = items.get(q.qa_id)
        row: dict[str, Any] = {
            "qa_id": q.qa_id,
            "qtype": q.qtype,
            "difficulty": q.difficulty,
            "question": item.question if item else "",
            "baseline_cause": q.attribution.cause,
        }
        for m in metrics:
            row[f"baseline_{m}"] = q.metrics.get(m)
        r = rec_q.get(q.qa_id)
        if rec is not None:
            row["recommended_cause"] = r.attribution.cause if r else ""
            for m in metrics:
                row[f"recommended_{m}"] = r.metrics.get(m) if r else None
        rows.append(row)
    return rows


def write_outputs(result: SearchResult | RunResult, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(result, SearchResult):
        html = render_search(result)
        base = result.baseline
        p = result.prescription
        rec = next((r for r in result.runs if p and r.config_hash == p.recommended_hash), None)
        qa_path = result.qa_path
    else:
        html, base, rec, qa_path = render_run(result), result, None, result.qa_path
    paths = {
        "report": out_dir / "report.html",
        "results": out_dir / "results.json",
        "csv": out_dir / "per_question.csv",
    }
    paths["report"].write_text(html, encoding="utf-8")
    paths["results"].write_text(result.model_dump_json(indent=1), encoding="utf-8")
    items = {i.id: i for i in read_qa(qa_path)}
    rows = per_question_rows(base, rec, items)
    with paths["csv"].open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["qa_id"])
        writer.writeheader()
        writer.writerows(rows)
    return paths
