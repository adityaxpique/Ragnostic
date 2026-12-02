"""Small text utilities shared by chunkers, dataset generation and judges."""

from __future__ import annotations

import re
from collections import Counter

from ragnostic.tokenize import content_words

# A sentence ends at . ! or ? followed by whitespace, or at a newline (list items,
# headings and table rows are treated as sentences of their own).
_BOUNDARY = re.compile(r"(?<=[.!?])[ \t]+|\n+")
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "approx.", "No.", "vs.", "Mr.", "Ms.", "Dr.", "St.")


def sentence_spans(text: str, offset: int = 0) -> list[tuple[int, int]]:
    """Return (start, end) offsets of sentences in ``text``, shifted by ``offset``.

    Leading/trailing whitespace is trimmed from every sentence, so
    ``text[s - offset:e - offset]`` is always a clean sentence.
    """
    spans: list[tuple[int, int]] = []
    pos = 0
    pending_start: int | None = None
    for m in _BOUNDARY.finditer(text):
        seg_start = pos if pending_start is None else pending_start
        piece = text[seg_start : m.start()]
        # Don't split after a common abbreviation ("e.g. a pallet").
        if m.group(0)[0] != "\n" and piece.rstrip().endswith(_ABBREVIATIONS):
            pending_start = seg_start
            pos = m.end()
            continue
        pending_start = None
        _append_trimmed(spans, text, seg_start, m.start(), offset)
        pos = m.end()
    start = pos if pending_start is None else pending_start
    _append_trimmed(spans, text, start, len(text), offset)
    return spans


def _append_trimmed(
    spans: list[tuple[int, int]], text: str, start: int, end: int, offset: int
) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        spans.append((start + offset, end + offset))


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token F1 over content words."""
    pred, ref = content_words(prediction), content_words(reference)
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(content_words(a)), set(content_words(b))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def _normalise_with_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs to one space; return the text and a map to original offsets."""
    out: list[str] = []
    index: list[int] = []
    in_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if not in_space:
                out.append(" ")
                index.append(i)
            in_space = True
        else:
            out.append(ch)
            index.append(i)
            in_space = False
    return "".join(out), index


def find_quote(doc_text: str, quote: str) -> tuple[int, int] | None:
    """Locate ``quote`` in ``doc_text`` ignoring whitespace differences.

    Returns original-text offsets ``(start, end)`` such that ``doc_text[start:end]`` is
    the matched passage (with the document's own whitespace), or None if not found.
    """
    quote_norm = " ".join(quote.split())
    if not quote_norm:
        return None
    exact = doc_text.find(quote_norm)
    if exact >= 0:
        return exact, exact + len(quote_norm)
    norm, index = _normalise_with_map(doc_text)
    pos = norm.find(quote_norm)
    if pos < 0:
        return None
    start = index[pos]
    end = index[pos + len(quote_norm) - 1] + 1
    return start, end
