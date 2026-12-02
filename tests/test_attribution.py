from ragnostic.diagnose.attribution import attribute
from ragnostic.models import Candidate, QAItem, Span, Trace

TEXT = "y" * 2000
SPAN = Span(doc_id="d", start=100, end=200, text=TEXT[100:200])
ITEM = QAItem(id="q", question="?", gold_spans=[SPAN], reference_answer="ref")
GOOD = "d#80-260"  # fully contains the span
CHUNKS = [("d", 0, 80), ("d", 80, 260), ("d", 260, 500), ("e", 0, 100)]
THREE_WAY = [("d", 0, 130), ("d", 130, 170), ("d", 170, 500)]  # 30% / 40% / 30% of the span
IDK = "I don" + "'" + "t know."


def tr(pool: list[str], top_k: int, packed: int | None = None, answer: str | None = None) -> Trace:
    c = [Candidate(chunk_id=x, score=0.0, rank=i + 1) for i, x in enumerate(pool)]
    top = pool[:top_k]
    p = top if packed is None else top[:packed]
    return Trace(
        qa_id="q",
        candidates=c,
        reranked=c,
        top_k=top,
        packed=p,
        truncated=top[len(p) :],
        context_tokens=0,
        answer=answer,
    )


def cause(t: Trace, chunks=CHUNKS, judge=None, item=ITEM, top_k=2) -> str:  # noqa: ANN001
    return attribute(item, t, top_k, chunks, judge).cause


def test_split() -> None:
    assert cause(tr(["d#130-170"], 2), THREE_WAY) == "SPLIT"
    # 45% / 55% split: the second chunk reaches min_overlap, so it is not SPLIT
    assert cause(tr(["d#145-500"], 2), [("d", 0, 145), ("d", 145, 500)]) == "RETRIEVAL_OK"


def test_not_retrieved() -> None:
    assert cause(tr(["e#0-100", "d#0-80"], 2)) == "NOT_RETRIEVED"


def test_ranked_out() -> None:
    assert cause(tr(["e#0-100", "d#0-80", GOOD], 2)) == "RANKED_OUT"


def test_truncated() -> None:
    assert cause(tr(["e#0-100", GOOD], 2, packed=1)) == "TRUNCATED"


def test_retrieval_ok() -> None:
    assert cause(tr([GOOD, "e#0-100"], 2)) == "RETRIEVAL_OK"


def test_precedence_split_beats_everything() -> None:
    # Nothing relevant was retrieved either, but chunking made it impossible: SPLIT.
    assert cause(tr(["e#0-100"], 1, packed=0), THREE_WAY) == "SPLIT"


def test_precedence_not_retrieved_beats_truncated() -> None:
    assert cause(tr(["e#0-100", "d#0-80"], 2, packed=0)) == "NOT_RETRIEVED"


def test_multi_hop_takes_worst_span() -> None:
    other = Span(doc_id="e", start=0, end=50, text=TEXT[0:50])
    item = ITEM.model_copy(update={"gold_spans": [SPAN, other], "qtype": "multi_hop"})
    a = attribute(item, tr([GOOD, "x#0-1", "e#0-100"], 2), 2, CHUNKS)
    assert a.cause == "RANKED_OUT" and a.span_causes == ["RETRIEVAL_OK", "RANKED_OUT"]


def test_generation_refinements() -> None:
    assert cause(tr([GOOD], 1, answer=IDK), judge={}, top_k=1) == "FALSE_ABSTAIN"
    t = tr([GOOD], 1, answer="An answer.")
    assert cause(t, judge={"correct": True, "faithful": True}, top_k=1) == "CORRECT"
    assert cause(t, judge={"correct": False, "faithful": True}, top_k=1) == "IGNORED_CONTEXT"
    assert cause(t, judge={"correct": True, "faithful": False}, top_k=1) == "UNFAITHFUL"
    # a retrieval failure still wins over the generation outcome
    t = tr(["e#0-100"], 1, answer="An answer.")
    assert cause(t, judge={"correct": True, "faithful": True}, top_k=1) == "NOT_RETRIEVED"


def test_unanswerable() -> None:
    item = QAItem(id="u", question="?", qtype="unanswerable")
    assert cause(tr(["e#0-100"], 1), item=item) == "N/A"
    assert cause(tr(["e#0-100"], 1, answer=IDK), item=item) == "CORRECT_ABSTAIN"
    assert cause(tr(["e#0-100"], 1, answer="It is 5 days."), item=item) == "MISSED_ABSTAIN"
