import pytest

from ragnostic.evaluate.metrics import ndcg_at_k, retrieval_metrics
from ragnostic.evaluate.relevance import covered_chars, is_relevant, relevance, union_length
from ragnostic.models import Candidate, QAItem, Span, Trace

TEXT = "x" * 1000


def span(start: int, end: int, doc: str = "d") -> Span:
    return Span(doc_id=doc, start=start, end=end, text=TEXT[start:end])


def trace(ranked: list[str], top_k: int, packed: int | None = None) -> Trace:
    cands = [Candidate(chunk_id=c, score=1.0 / (i + 1), rank=i + 1) for i, c in enumerate(ranked)]
    top = ranked[:top_k]
    p = top if packed is None else top[:packed]
    return Trace(
        qa_id="q",
        candidates=cands,
        reranked=cands,
        top_k=top,
        packed=p,
        truncated=top[len(p) :],
        context_tokens=10 * len(p),
        timings_ms={"retrieve": 1.0, "rerank": 0.5},
    )


def test_relevance_overlap_fraction_and_containment() -> None:
    s = span(100, 200)
    assert relevance(("d", 150, 400), s) == 0.5
    assert is_relevant(("d", 150, 400), s)
    assert not is_relevant(("d", 160, 400), s)
    assert is_relevant(("d", 0, 1000), s)  # contains
    assert relevance(("other", 100, 200), s) == 0.0


def test_union_and_covered_chars() -> None:
    assert union_length([(0, 10), (5, 20), (30, 40)]) == 30
    assert covered_chars([("d", 90, 130), ("d", 120, 160)], span(100, 200)) == 60


def test_single_span_metrics() -> None:
    item = QAItem(id="q", question="?", gold_spans=[span(100, 200)], reference_answer="a")
    # the relevant chunk is at rank 3
    t = trace(["d#500-600", "d#600-700", "d#90-210", "d#0-50"], top_k=4)
    m = retrieval_metrics(item, t, top_k=4)
    assert m["hit@1"] == 0 and m["hit@3"] == 1 and m["hit@5"] == 1
    assert m["recall@3"] == 1.0
    assert m["mrr"] == pytest.approx(1 / 3)
    assert m["span_coverage"] == 1.0
    total = 100 + 100 + 120 + 50
    assert m["context_precision"] == pytest.approx(100 / total)
    assert m["context_tokens"] == 40 and m["latency_ms"] == 1.5


def test_top_k_caps_recall_at_5() -> None:
    item = QAItem(id="q", question="?", gold_spans=[span(100, 200)], reference_answer="a")
    t = trace(["a#0-1", "b#0-1", "c#0-1", "e#0-1", "d#100-200"], top_k=4)
    m = retrieval_metrics(item, t, top_k=4)
    assert m["recall@5"] == 0.0  # rank 5 is outside the pipeline's top-4
    assert m["mrr"] == pytest.approx(0.2)


def test_multi_hop_recall_needs_every_span() -> None:
    item = QAItem(
        id="q",
        question="?",
        gold_spans=[span(100, 200), span(10, 50, "e")],
        reference_answer="a",
        qtype="multi_hop",
    )
    t = trace(["d#100-200", "x#0-5"], top_k=2)
    m = retrieval_metrics(item, t, top_k=2)
    assert m["hit@5"] == 1.0 and m["recall@5"] == 0.5
    t2 = trace(["d#100-200", "e#0-60"], top_k=2)
    assert retrieval_metrics(item, t2, top_k=2)["recall@5"] == 1.0


def test_truncation_affects_context_metrics_only() -> None:
    item = QAItem(id="q", question="?", gold_spans=[span(100, 200)], reference_answer="a")
    t = trace(["d#500-600", "d#100-200"], top_k=2, packed=1)
    m = retrieval_metrics(item, t, top_k=2)
    assert m["recall@5"] == 1.0 and m["recall@ctx"] == 0.0 and m["span_coverage"] == 0.0


def test_ndcg_graded() -> None:
    s = [span(100, 200)]
    perfect = ndcg_at_k([("d", 100, 200), ("d", 150, 250)], s, 5)
    assert perfect == pytest.approx(1.0)
    swapped = ndcg_at_k([("d", 150, 250), ("d", 100, 200)], s, 5)
    assert 0 < swapped < 1


def test_unanswerable_has_no_retrieval_metrics() -> None:
    item = QAItem(id="q", question="?", qtype="unanswerable")
    m = retrieval_metrics(item, trace(["d#0-10"], 1), 1)
    assert m["recall@5"] is None and m["context_tokens"] == 10
