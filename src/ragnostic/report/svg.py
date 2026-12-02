"""Inline SVG charts generated in Python (no JS libraries; see D-009).

Colours are never hard-coded here: marks carry CSS classes (``series-1``, ``cause-SPLIT``,
``mark-baseline``...) and the report's stylesheet maps them to palette custom properties,
so light and dark themes come from one place. Every mark has a ``<title>`` tooltip.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape

FONT = 12
ROW_H = 26
LABEL_W = 230


def _svg(width: int, height: int, body: list[str], label: str) -> str:
    return (
        f'<svg class="chart" viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="{escape(label)}" preserveAspectRatio="xMinYMin meet">'
        + "".join(body)
        + "</svg>"
    )


def _text(x: float, y: float, s: str, anchor: str = "start", cls: str = "t-secondary") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{cls}" '
        f'font-size="{FONT}">{escape(s)}</text>'
    )


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** len(str(int(raw))) / 10 if raw >= 1 else 10 ** -len(str(int(1 / raw)))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = (lo // step) * step
    ticks, t = [], start
    while t <= hi + 1e-9:
        if t >= lo - 1e-9:
            ticks.append(round(t, 10))
        t += step
    return ticks


# --------------------------------------------------------------------------- CI whiskers


@dataclass
class CIRow:
    label: str
    mean: float
    low: float
    high: float
    css: str = "series-1"  # mark class
    note: str = ""  # appended after the label (e.g. a significance marker)
    tooltip: str = ""


def ci_chart(rows: list[CIRow], x_label: str, x_max: float = 1.0, width: int = 1000) -> str:
    """Horizontal dot-and-whisker chart: one row per config, 95% CI as a line."""
    plot_w = width - LABEL_W - 70
    height = 34 + ROW_H * len(rows) + 30
    x0 = LABEL_W

    def sx(v: float) -> float:
        return x0 + max(0.0, min(v, x_max)) / x_max * plot_w

    body = []
    for t in _nice_ticks(0, x_max):
        body.append(
            f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="20" y2="{height - 30}" class="grid"/>'
        )
        body.append(_text(sx(t), height - 12, f"{t:g}", "middle"))
    body.append(_text(x0 + plot_w / 2, 12, x_label, "middle", "t-primary"))
    for i, r in enumerate(rows):
        y = 34 + i * ROW_H
        label = r.label + (f"  {r.note}" if r.note else "")
        body.append(_text(x0 - 10, y + 4, label, "end", "t-primary"))
        tip = escape(r.tooltip or f"{r.label}: {r.mean:.3f} (95% CI {r.low:.3f}–{r.high:.3f})")
        body.append(
            f'<g class="hover {r.css}"><title>{tip}</title>'
            f'<rect x="{x0}" y="{y - ROW_H / 2:.1f}" width="{plot_w}" height="{ROW_H}" class="hit"/>'
            f'<line x1="{sx(r.low):.1f}" x2="{sx(r.high):.1f}" y1="{y}" y2="{y}" class="whisker"/>'
            f'<line x1="{sx(r.low):.1f}" x2="{sx(r.low):.1f}" y1="{y - 5}" y2="{y + 5}" class="whisker"/>'
            f'<line x1="{sx(r.high):.1f}" x2="{sx(r.high):.1f}" y1="{y - 5}" y2="{y + 5}" class="whisker"/>'
            f'<circle cx="{sx(r.mean):.1f}" cy="{y}" r="5" class="dot"/></g>'
        )
        body.append(_text(width - 4, y + 4, f"{r.mean:.3f}", "end"))
    return _svg(width, height, body, x_label)


# --------------------------------------------------------------------------- stacked bars


def stacked_bars(
    rows: list[tuple[str, dict[str, int]]],
    order: list[str],
    width: int = 1000,
) -> str:
    """100% stacked horizontal bars of cause shares, one row per config."""
    plot_w = width - LABEL_W - 20
    height = 16 + ROW_H * len(rows) + 10
    body = []
    for i, (label, counts) in enumerate(rows):
        y = 16 + i * ROW_H
        total = sum(counts.values()) or 1
        body.append(_text(LABEL_W - 10, y + 12, label, "end", "t-primary"))
        x = float(LABEL_W)
        for cause in order:
            n = counts.get(cause, 0)
            if not n:
                continue
            w = n / total * plot_w
            css = "cause-" + cause.replace("/", "")
            tip = escape(f"{label} · {cause}: {n} ({n / total:.0%})")
            body.append(
                f'<g class="hover"><title>{tip}</title>'
                f'<rect x="{x:.1f}" y="{y}" width="{max(w - 2, 0.5):.1f}" height="{ROW_H - 8}" '
                f'class="{css}" rx="2"/></g>'
            )
            if w > 34:
                body.append(_text(x + w / 2 - 1, y + 13, f"{n / total:.0%}", "middle", "on-" + css))
            x += w
    return _svg(width, height, body, "Failure attribution by configuration")


# --------------------------------------------------------------------------- scatter


@dataclass
class Point:
    key: str
    label: str
    x: float
    y: float
    css: str = "mark-other"
    on_front: bool = False


def scatter(
    points: list[Point],
    x_label: str,
    y_label: str,
    width: int = 1000,
    height: int = 460,
    y_range: tuple[float, float] | None = None,
) -> str:
    """Scatter with the Pareto frontier drawn as a step line through frontier points."""
    left, right, top, bottom = 60, 20, 20, 46
    pw, ph = width - left - right, height - top - bottom
    xs = [p.x for p in points] or [0.0, 1.0]
    ys = [p.y for p in points] or [0.0, 1.0]
    x_lo, x_hi = 0.0, max(xs) * 1.08 or 1.0
    y_lo, y_hi = y_range or (max(0.0, min(ys) - 0.05), min(1.0, max(ys) + 0.03))
    if y_hi - y_lo < 1e-9:
        y_lo, y_hi = y_lo - 0.05, y_hi + 0.05

    def sx(v: float) -> float:
        return left + (v - x_lo) / (x_hi - x_lo) * pw

    def sy(v: float) -> float:
        return top + (1 - (v - y_lo) / (y_hi - y_lo)) * ph

    body = []
    for t in _nice_ticks(x_lo, x_hi):
        body.append(
            f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{top}" y2="{top + ph}" class="grid"/>'
        )
        body.append(_text(sx(t), top + ph + 16, f"{t:g}", "middle"))
    for t in _nice_ticks(y_lo, y_hi):
        body.append(
            f'<line x1="{left}" x2="{left + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" class="grid"/>'
        )
        body.append(_text(left - 6, sy(t) + 4, f"{t:.2f}", "end"))
    body.append(_text(left + pw / 2, height - 8, x_label, "middle", "t-primary"))
    body.append(
        f'<text transform="translate(14,{top + ph / 2:.0f}) rotate(-90)" text-anchor="middle" '
        f'class="t-primary" font-size="{FONT}">{escape(y_label)}</text>'
    )
    # The step line is the 2-D frontier of what's plotted (y up, x down); dots keep the
    # full multi-objective frontier flag passed in by the caller.
    from ragnostic.search.pareto import pareto_front

    keys2d = set(pareto_front({p.key: (p.y, p.x) for p in points}, (True, False)))
    front = sorted((p for p in points if p.key in keys2d), key=lambda p: p.x)
    if len(front) > 1:
        path = [f"M{sx(front[0].x):.1f},{sy(front[0].y):.1f}"]
        for a, b in zip(front, front[1:], strict=False):
            path.append(f"L{sx(b.x):.1f},{sy(a.y):.1f}L{sx(b.x):.1f},{sy(b.y):.1f}")
        body.append(f'<path d="{"".join(path)}" class="frontier"/>')
    # draw ordinary points first, highlighted ones last (on top)
    for p in sorted(points, key=lambda p: p.css != "mark-other"):
        r = 7 if p.css != "mark-other" else 5
        tip = escape(f"{p.label}\n{y_label}: {p.y:.3f}\n{x_label}: {p.x:.0f}")
        body.append(
            f'<g class="hover"><title>{tip}</title>'
            f'<circle cx="{sx(p.x):.1f}" cy="{sy(p.y):.1f}" r="12" class="hit"/>'
            f'<circle cx="{sx(p.x):.1f}" cy="{sy(p.y):.1f}" r="{r}" class="{p.css}'
            f'{" on-front" if p.on_front else ""}"/></g>'
        )
    for p in points:
        if p.css in ("mark-baseline", "mark-recommended"):
            name = "baseline" if p.css == "mark-baseline" else "recommended"
            body.append(_text(sx(p.x) + 10, sy(p.y) - 9, name, "start", "t-primary"))
    return _svg(width, height, body, f"{y_label} vs {x_label}")


# --------------------------------------------------------------------------- simple bars


def bars(values: list[tuple[str, float]], width: int = 1000, fmt: str = "{:g}") -> str:
    """Plain horizontal bars (used for the halving log)."""
    plot_w = width - LABEL_W - 60
    height = 10 + ROW_H * len(values)
    vmax = max((v for _, v in values), default=1) or 1
    body = []
    for i, (label, v) in enumerate(values):
        y = 6 + i * ROW_H
        w = v / vmax * plot_w
        body.append(_text(LABEL_W - 10, y + 13, label, "end", "t-primary"))
        body.append(
            f'<g class="hover"><title>{escape(label)}: {fmt.format(v)}</title>'
            f'<rect x="{LABEL_W}" y="{y}" width="{max(w, 1):.1f}" height="{ROW_H - 8}" rx="3" '
            f'class="series-1-fill"/></g>'
        )
        body.append(_text(LABEL_W + w + 6, y + 13, fmt.format(v)))
    return _svg(width, height, body, "Halving rounds")
