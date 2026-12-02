"""Chunkers. Every chunk records exact offsets: ``doc.text[chunk.start:chunk.end] == chunk.text``.

Internally all chunkers work on *ranges* ``(start, end)`` into the document text and only
slice the text at the very end, which is what keeps the offset invariant easy to hold.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from ragnostic.corpus import Corpus
from ragnostic.models import Chunk, ChunkerConfig, Doc, make_chunk_id
from ragnostic.text import sentence_spans
from ragnostic.tokenize import TOKEN_RE, count_tokens

Range = tuple[int, int]
LengthFn = Callable[[str], int]

SEPARATORS = ("\n\n", "\n", ". ", " ")
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)


def _length_fn(unit: str) -> LengthFn:
    return len if unit == "chars" else count_tokens


def _trim(text: str, start: int, end: int) -> Range | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if end > start else None


def _to_chunks(doc: Doc, ranges: Iterable[Range], header: str = "") -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: set[Range] = set()
    for start, end in ranges:
        trimmed = _trim(doc.text, start, end)
        if trimmed is None or trimmed in seen:
            continue
        seen.add(trimmed)
        s, e = trimmed
        text = doc.text[s:e]
        chunks.append(
            Chunk(
                chunk_id=make_chunk_id(doc.doc_id, s, e),
                doc_id=doc.doc_id,
                start=s,
                end=e,
                text=text,
                tokens=count_tokens(text),
                header=header,
            )
        )
    return chunks


# --------------------------------------------------------------------------- fixed_chars


def fixed_char_ranges(text: str, size: int, overlap: int) -> list[Range]:
    step = size - overlap
    ranges = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        ranges.append((start, end))
        if end == len(text):
            break
        start += step
    return ranges


# --------------------------------------------------------------------------- recursive


def _split_on(text: str, start: int, end: int, sep: str) -> list[Range]:
    """Split [start, end) after each occurrence of ``sep`` (the separator stays attached)."""
    pieces = []
    pos = start
    while True:
        idx = text.find(sep, pos, end)
        if idx < 0:
            break
        cut = idx + len(sep)
        pieces.append((pos, cut))
        pos = cut
    if pos < end:
        pieces.append((pos, end))
    return pieces


def _hard_split(text: str, start: int, end: int, size: int, unit: str) -> list[Range]:
    if unit == "chars":
        return [(s, min(s + size, end)) for s in range(start, end, size)]
    # Token unit: cut after every `size` tokens.
    cuts = [m.end() + start for m in TOKEN_RE.finditer(text[start:end])]
    ranges, prev = [], start
    for i in range(size - 1, len(cuts), size):
        ranges.append((prev, cuts[i]))
        prev = cuts[i]
    if prev < end:
        ranges.append((prev, end))
    return ranges


def _atomic_pieces(
    text: str, start: int, end: int, size: int, unit: str, seps: tuple[str, ...]
) -> list[Range]:
    """Recursively split [start, end) into contiguous pieces no longer than ``size``."""
    length = _length_fn(unit)
    if length(text[start:end]) <= size:
        return [(start, end)]
    if not seps:
        return _hard_split(text, start, end, size, unit)
    pieces: list[Range] = []
    for s, e in _split_on(text, start, end, seps[0]):
        if length(text[s:e]) <= size:
            pieces.append((s, e))
        else:
            pieces.extend(_atomic_pieces(text, s, e, size, unit, seps[1:]))
    return pieces


def _merge(text: str, pieces: list[Range], size: int, overlap: int, unit: str) -> list[Range]:
    """Greedily merge contiguous pieces into chunks of at most ``size``, carrying overlap.

    Like LangChain's splitter: when a chunk is emitted, the next chunk starts with as many
    trailing pieces of the previous chunk as fit in ``overlap``.
    """
    length = _length_fn(unit)
    sizes = [length(text[s:e]) for s, e in pieces]
    ranges: list[Range] = []
    window: list[int] = []  # indices into pieces
    total = 0
    for i, n in enumerate(sizes):
        if window and total + n > size:
            ranges.append((pieces[window[0]][0], pieces[window[-1]][1]))
            # Drop pieces from the front until the remainder fits the overlap and the new piece.
            while window and (total > overlap or total + n > size):
                total -= sizes[window.pop(0)]
        window.append(i)
        total += n
    if window:
        ranges.append((pieces[window[0]][0], pieces[window[-1]][1]))
    return ranges


def recursive_ranges(
    text: str, size: int, overlap: int, unit: str = "chars", start: int = 0, end: int | None = None
) -> list[Range]:
    end = len(text) if end is None else end
    pieces = _atomic_pieces(text, start, end, size, unit, SEPARATORS)
    return _merge(text, pieces, size, overlap, unit)


# --------------------------------------------------------------------------- sentence


def sentence_ranges(text: str, n_sentences: int, overlap_sentences: int) -> list[Range]:
    sents = sentence_spans(text)
    if not sents:
        return []
    step = max(1, n_sentences - overlap_sentences)
    ranges = []
    for i in range(0, len(sents), step):
        group = sents[i : i + n_sentences]
        ranges.append((group[0][0], group[-1][1]))
        if i + n_sentences >= len(sents):
            break
    return ranges


# --------------------------------------------------------------------------- markdown_heading


def markdown_sections(text: str) -> list[tuple[Range, str]]:
    """Split on headings. Returns ((start, end), heading_path) per section.

    A section runs from its heading line to the next heading of any level. Sections that
    contain only a heading are merged into the following section.
    """
    headings = list(_HEADING.finditer(text))
    sections: list[tuple[Range, str]] = []
    if not headings or headings[0].start() > 0:
        first_end = headings[0].start() if headings else len(text)
        sections.append(((0, first_end), ""))
    stack: list[tuple[int, str]] = []
    pending_start: int | None = None
    for i, m in enumerate(headings):
        level, title = len(m.group(1)), m.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        sec_end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        body = text[m.end() : sec_end]
        sec_start = m.start() if pending_start is None else pending_start
        if not body.strip() and i + 1 < len(headings):
            pending_start = sec_start  # heading-only section: fold into the next one
            continue
        pending_start = None
        sections.append(((sec_start, sec_end), " > ".join(t for _, t in stack)))
    return sections


def markdown_chunks(doc: Doc, max_size: int, overlap: int, unit: str) -> list[Chunk]:
    length = _length_fn(unit)
    chunks: list[Chunk] = []
    for (s, e), path in markdown_sections(doc.text):
        if length(doc.text[s:e]) <= max_size:
            ranges = [(s, e)]
        else:
            ranges = recursive_ranges(doc.text, max_size, overlap, unit, s, e)
        chunks.extend(_to_chunks(doc, ranges, header=path))
    return chunks


# --------------------------------------------------------------------------- dispatcher


def chunk_doc(doc: Doc, cfg: ChunkerConfig) -> list[Chunk]:
    if cfg.type == "fixed_chars":
        if cfg.unit != "chars":
            raise ValueError("fixed_chars only supports unit=chars")
        return _to_chunks(doc, fixed_char_ranges(doc.text, cfg.size, cfg.overlap))
    if cfg.type == "recursive":
        return _to_chunks(doc, recursive_ranges(doc.text, cfg.size, cfg.overlap, cfg.unit))
    if cfg.type == "sentence":
        return _to_chunks(doc, sentence_ranges(doc.text, cfg.size, cfg.overlap))
    if cfg.type == "markdown_heading":
        return markdown_chunks(doc, cfg.size, cfg.overlap, cfg.unit)
    raise ValueError(f"unknown chunker {cfg.type!r}")


def chunk_corpus(corpus: Corpus, cfg: ChunkerConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in corpus:
        chunks.extend(chunk_doc(doc, cfg))
    return chunks
