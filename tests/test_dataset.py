from pathlib import Path

import pytest
from rich.console import Console

from ragnostic.corpus import docs_from_texts, load_corpus
from ragnostic.dataset.filters import dedupe, difficulty
from ragnostic.dataset.generate import generate_dataset
from ragnostic.dataset.health import dataset_health
from ragnostic.dataset.io import dataset_hash, read_qa, write_qa
from ragnostic.dataset.review import review_loop
from ragnostic.llm import FakeLLM
from ragnostic.models import QAItem, Span

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(ROOT / "demo" / "corpus")


@pytest.fixture(scope="module")
def generated(corpus):
    return generate_dataset(corpus, FakeLLM(), n=40, seed=3)


def test_generation_valid_and_deterministic(corpus, generated) -> None:
    items, stats = generated
    again, _ = generate_dataset(corpus, FakeLLM(), n=40, seed=3)
    assert dataset_hash(items) == dataset_hash(again)
    assert len(items) >= 36
    for item in items:
        for span in item.gold_spans:
            span.verify(corpus.docs)
        if item.qtype == "unanswerable":
            assert not item.gold_spans and item.reference_answer is None
        elif item.qtype == "multi_hop":
            assert len(item.gold_spans) == 2
            assert item.gold_spans[0].doc_id != item.gold_spans[1].doc_id
        else:
            assert len(item.gold_spans) == 1
    assert stats.kept["unanswerable"] >= 6


def test_committed_demo_qa_is_valid(corpus) -> None:
    items = read_qa(ROOT / "demo" / "qa.jsonl", corpus)
    assert 70 <= len(items) <= 90
    assert {i.qtype for i in items} == {"single", "multi_hop", "unanswerable"}


def test_jsonl_roundtrip(tmp_path, generated, corpus) -> None:
    items, _ = generated
    write_qa(tmp_path / "qa.jsonl", items)
    assert dataset_hash(read_qa(tmp_path / "qa.jsonl", corpus)) == dataset_hash(items)


def test_read_qa_rejects_bad_span(tmp_path) -> None:
    corpus = docs_from_texts({"d": "hello world"})
    bad = QAItem(id="x", question="?", gold_spans=[Span(doc_id="d", start=0, end=5, text="world")])
    write_qa(tmp_path / "bad.jsonl", [bad])
    with pytest.raises(ValueError):
        read_qa(tmp_path / "bad.jsonl", corpus)


def test_dedupe_and_difficulty() -> None:
    a = QAItem(id="a", question="What is the refund approval limit for managers?")
    b = QAItem(id="b", question="What is the refund approval limit for managers")
    c = QAItem(id="c", question="How long is parental leave?")
    kept, dropped = dedupe([a, b, c])
    assert [i.id for i in kept] == ["a", "c"] and dropped == 1
    assert difficulty("refund approval limit", "The refund approval limit is 500.") == "easy"
    assert difficulty("reimbursement sign-off", "The refund approval limit is 500.") == "hard"


def test_health_warnings(corpus, generated) -> None:
    items, _ = generated
    h = dataset_health(items[:20], corpus)
    assert any("Only 20 questions" in w for w in h.warnings)
    assert h.mde_recall5 > dataset_health(items, corpus).mde_recall5  # MDE shrinks with n


def test_review_loop_scripted(corpus, generated) -> None:
    items = [i.model_copy(deep=True) for i in generated[0][:4]]
    keys = iter(["a", "r", "e", "q"])
    answers = iter(["Edited question?", "Edited answer"])
    kept, counts = review_loop(
        items,
        corpus,
        console=Console(file=open(__import__("os").devnull, "w")),  # noqa: SIM115
        read_key=lambda: next(keys),
        prompt=lambda label, default: (
            next(answers) if "Question" in label or items[2].answerable else default
        ),
    )
    assert counts == {"approved": 1, "rejected": 1, "edited": 1, "skipped": 0}
    assert len(kept) == 3
    assert kept[0].reviewed and kept[1].question == "Edited question?"
