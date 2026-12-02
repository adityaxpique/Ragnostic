"""Rich terminal review: approve / reject / edit / skip / quit.

The loop takes ``read_key`` and ``prompt`` callables so it can be driven by tests.
"""

from __future__ import annotations

from collections.abc import Callable

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from ragnostic.corpus import Corpus
from ragnostic.models import QAItem

CONTEXT_CHARS = 250


def read_single_key() -> str:
    """Read one key press without Enter where the platform allows it."""
    try:
        import msvcrt  # Windows

        return msvcrt.getwch().lower()
    except ImportError:
        import sys
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            return sys.stdin.read(1).lower()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def render_item(item: QAItem, corpus: Corpus, index: int, total: int) -> Panel:
    body = Text()
    body.append(f"[{item.qtype} · {item.difficulty}] ", style="bold cyan")
    body.append(item.question + "\n\n", style="bold")
    if not item.gold_spans:
        body.append("(unanswerable: no gold span)\n", style="italic yellow")
    for span in item.gold_spans:
        doc = corpus[span.doc_id]
        lo = max(0, span.start - CONTEXT_CHARS)
        hi = min(len(doc.text), span.end + CONTEXT_CHARS)
        body.append(f"{span.doc_id} [{span.start}:{span.end}]\n", style="dim")
        body.append("…" + doc.text[lo : span.start], style="dim")
        body.append(doc.text[span.start : span.end], style="black on yellow")
        body.append(doc.text[span.end : hi] + "…\n\n", style="dim")
    body.append("Reference answer: ", style="bold")
    body.append(item.reference_answer or "—")
    status = "reviewed" if item.reviewed else "not reviewed"
    return Panel(
        body,
        title=f"{item.id} ({index + 1}/{total}, {status})",
        subtitle="[a]pprove  [r]eject  [e]dit  [s]kip  [q]uit & save",
    )


def review_loop(
    items: list[QAItem],
    corpus: Corpus,
    console: Console | None = None,
    read_key: Callable[[], str] = read_single_key,
    prompt: Callable[[str, str], str] | None = None,
    only_unreviewed: bool = True,
) -> tuple[list[QAItem], dict[str, int]]:
    """Returns the kept items (rejected ones removed) and counts of each action."""
    console = console or Console()
    prompt = prompt or (lambda label, default: console.input(f"{label} [{default}]: ") or default)
    counts = {"approved": 0, "rejected": 0, "edited": 0, "skipped": 0}
    rejected: set[str] = set()
    queue = [i for i in items if not (only_unreviewed and i.reviewed)]
    for idx, item in enumerate(queue):
        console.print(render_item(item, corpus, idx, len(queue)))
        key = ""
        while key not in {"a", "r", "e", "s", "q"}:
            key = read_key()
        if key == "q":
            break
        if key == "a":
            item.reviewed = True
            counts["approved"] += 1
        elif key == "r":
            rejected.add(item.id)
            counts["rejected"] += 1
        elif key == "e":
            item.question = prompt("Question", item.question)
            if item.answerable:
                item.reference_answer = prompt("Reference answer", item.reference_answer or "")
            item.reviewed = True
            item.source = "human" if item.source == "generated" else item.source
            counts["edited"] += 1
        else:
            counts["skipped"] += 1
    return [i for i in items if i.id not in rejected], counts
