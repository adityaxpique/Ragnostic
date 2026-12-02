"""Property-style offset invariants for every chunker over every demo document."""

from pathlib import Path

import pytest

from ragnostic.corpus import docs_from_texts, load_corpus
from ragnostic.models import ChunkerConfig, parse_chunk_id
from ragnostic.pipeline.chunkers import chunk_corpus, chunk_doc, markdown_sections

DEMO = Path(__file__).resolve().parents[1] / "demo" / "corpus"

CONFIGS = [
    ChunkerConfig(type="fixed_chars", size=300, overlap=50),
    ChunkerConfig(type="fixed_chars", size=1000, overlap=0),
    ChunkerConfig(type="recursive", size=400, overlap=80),
    ChunkerConfig(type="recursive", size=700, overlap=200),
    ChunkerConfig(type="recursive", size=1000, overlap=150),
    ChunkerConfig(type="recursive", size=120, overlap=20, unit="tokens"),
    ChunkerConfig(type="recursive", size=60, overlap=0),  # forces hard splits
    ChunkerConfig(type="sentence", size=5, overlap=1),
    ChunkerConfig(type="sentence", size=1, overlap=0),
    ChunkerConfig(type="markdown_heading", size=600),
    ChunkerConfig(type="markdown_heading", size=200, overlap=40),
]


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(DEMO)


def test_demo_corpus_size(corpus) -> None:
    assert 20 <= len(corpus) <= 30


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"{c.type}-{c.size}-{c.overlap}-{c.unit}")
def test_offsets_exact_for_every_chunk(corpus, cfg: ChunkerConfig) -> None:
    chunks = chunk_corpus(corpus, cfg)
    assert chunks
    for ch in chunks:
        doc = corpus[ch.doc_id]
        assert doc.text[ch.start : ch.end] == ch.text
        assert ch.text == ch.text.strip() and ch.text
        assert parse_chunk_id(ch.chunk_id) == (ch.doc_id, ch.start, ch.end)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"{c.type}-{c.size}-{c.overlap}-{c.unit}")
def test_chunks_cover_all_non_whitespace(corpus, cfg: ChunkerConfig) -> None:
    for doc in corpus:
        covered = bytearray(len(doc.text))
        for ch in chunk_doc(doc, cfg):
            covered[ch.start : ch.end] = b"\x01" * (ch.end - ch.start)
        missing = [i for i, c in enumerate(doc.text) if not c.isspace() and not covered[i]]
        assert not missing, f"{doc.doc_id}: {len(missing)} chars not covered"


@pytest.mark.parametrize("size,overlap", [(400, 80), (700, 200), (1000, 150)])
def test_recursive_respects_size(corpus, size: int, overlap: int) -> None:
    cfg = ChunkerConfig(type="recursive", size=size, overlap=overlap)
    for ch in chunk_corpus(corpus, cfg):
        assert len(ch.text) <= size


def test_recursive_overlap_present() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = chunk_doc(
        docs_from_texts({"d": text})["d"], ChunkerConfig(type="recursive", size=200, overlap=60)
    )
    assert len(chunks) > 3
    assert any(b.start < a.end for a, b in zip(chunks, chunks[1:], strict=False))


def test_markdown_heading_paths() -> None:
    text = "# Top\n\nintro\n\n## A\n\nbody a\n\n### A1\n\nbody a1\n\n## B\n\nbody b\n"
    sections = markdown_sections(text)
    assert [p for _, p in sections] == ["Top", "Top > A", "Top > A > A1", "Top > B"]
    chunks = chunk_doc(
        docs_from_texts({"d": text})["d"], ChunkerConfig(type="markdown_heading", size=600)
    )
    assert chunks[1].header == "Top > A"
    assert chunks[1].text.startswith("## A")


def test_heading_only_section_is_merged() -> None:
    text = "# Title\n## Sub\n\nContent here.\n"
    sections = markdown_sections(text)
    assert len(sections) == 1 and sections[0][1] == "Title > Sub"
