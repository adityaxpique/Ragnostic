import json

import pytest

from ragnostic.corpus import docs_from_texts, load_corpus, slugify
from ragnostic.llm import FakeLLM, LLMRequest, complete_json
from ragnostic.llm.cache import CachedLLM
from ragnostic.models import PipelineConfig, QAItem, Span, SpanError, make_chunk_id, parse_chunk_id
from ragnostic.text import find_quote, sentence_spans, token_f1
from ragnostic.tokenize import count_tokens


def test_count_tokens_words_and_punctuation() -> None:
    assert count_tokens("Hello, world!") == 4
    assert count_tokens("") == 0


def test_span_verify_ok_and_mismatch() -> None:
    corpus = docs_from_texts({"a": "The refund limit is $500 per order."})
    good = Span(doc_id="a", start=4, end=16, text="refund limit")
    good.verify(corpus.docs)
    bad = Span(doc_id="a", start=0, end=12, text="refund limit")
    with pytest.raises(SpanError):
        bad.verify(corpus.docs)


def test_span_text_length_must_match() -> None:
    with pytest.raises(ValueError):
        Span(doc_id="a", start=0, end=5, text="abc")


def test_find_quote_whitespace_normalised() -> None:
    doc = "Refunds over $500\n   require   approval\nfrom a manager."
    start, end = find_quote(doc, "Refunds over $500 require approval from a manager.")
    assert doc[start:end].split() == [
        "Refunds",
        "over",
        "$500",
        "require",
        "approval",
        "from",
        "a",
        "manager.",
    ]
    assert find_quote(doc, "not in here") is None


def test_sentence_spans_offsets_are_exact() -> None:
    text = "# Title\n\nFirst sentence. Second one, e.g. with an abbreviation! Third?\n- item"
    spans = sentence_spans(text)
    pieces = [text[s:e] for s, e in spans]
    assert pieces == [
        "# Title",
        "First sentence.",
        "Second one, e.g. with an abbreviation!",
        "Third?",
        "- item",
    ]


def test_token_f1() -> None:
    assert token_f1("refund limit 500", "the refund limit is 500") == 1.0
    assert token_f1("pallet", "refund") == 0.0


def test_corpus_loader_crlf_and_ids(tmp_path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "Refund Policy.md").write_bytes(b"line one\r\nline two\r\n")
    corpus = load_corpus(tmp_path)
    assert list(corpus.docs) == ["sub-refund-policy"]
    assert corpus["sub-refund-policy"].text == "line one\nline two\n"
    assert slugify("A/B C.txt") == "a-b-c"
    assert len(corpus.hash) == 16


def test_config_hash_ignores_name_and_irrelevant_knobs() -> None:
    a = PipelineConfig(name="x", retriever={"type": "dense", "alpha": 0.9})
    b = PipelineConfig(name="y", retriever={"type": "dense"})
    assert a.config_hash() == b.config_hash()
    c = PipelineConfig(retriever={"type": "hybrid", "fusion": "alpha", "alpha": 0.3})
    assert c.config_hash() != a.config_hash()
    assert PipelineConfig(embedder="st:foo").embedder.model == "foo"
    assert PipelineConfig(reranker={"type": "mmr", "lambda": 0.7}).reranker.lambda_ == 0.7


def test_chunk_id_roundtrip() -> None:
    assert parse_chunk_id(make_chunk_id("hr-leave-policy", 10, 50)) == ("hr-leave-policy", 10, 50)


def test_qaitem_answerable() -> None:
    assert not QAItem(id="q", question="?", qtype="unanswerable").answerable


def test_fake_llm_is_deterministic_and_grounded() -> None:
    passage = (
        "Refunds over $500 require approval from a regional manager. "
        "Customers must submit claims within 30 days of delivery."
    )
    req = LLMRequest(
        task="qa_single", system="", prompt="", payload={"passage": passage, "seed": 3}
    )
    out1 = complete_json(FakeLLM(), req)
    out2 = complete_json(FakeLLM(), req)
    assert out1 == out2
    assert out1["supporting_quote"] in passage
    assert out1["question"].endswith("?")


def test_fake_answer_abstains_without_overlap() -> None:
    req = LLMRequest(
        task="answer",
        system="",
        prompt="",
        payload={
            "question": "What is the policy on pet insurance?",
            "context": ["Pallets are blue."],
        },
    )
    assert FakeLLM().complete(req) == "I don't know."


def test_cached_llm_hits(tmp_path) -> None:
    llm = CachedLLM(FakeLLM(), tmp_path / "c.sqlite")
    req = LLMRequest(
        task="qa_unanswerable", system="s", prompt="p", payload={"topic": "x", "seed": 1}
    )
    a = llm.complete(req)
    b = llm.complete(req)
    assert a == b and llm.calls == 1 and llm.hits == 1
    assert "question" in json.loads(a)
