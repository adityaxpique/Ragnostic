import math

import numpy as np
import pytest

from ragnostic.cache import StageCache
from ragnostic.corpus import docs_from_texts
from ragnostic.models import PipelineConfig, QAItem, RetrieverConfig
from ragnostic.pipeline.bm25 import BM25
from ragnostic.pipeline.embedders import HashEmbedder
from ragnostic.pipeline.engine import Engine
from ragnostic.pipeline.packer import pack
from ragnostic.pipeline.rerankers import mmr
from ragnostic.pipeline.retrievers import fuse, rank_positions, top_n

TEXTS = {
    "refunds": "# Refunds\n\nRefunds over EUR 500 need team lead approval.\n\nClaims are paid in 14 days.",
    "leave": "# Leave\n\nEmployees get 26 days of annual leave.\n\nSick leave needs a certificate from day 4.",
    "fleet": "# Fleet\n\nTractor units are serviced every 60,000 km.\n\nTyres older than 8 years are replaced.",
}
QA = [
    QAItem(id="q1", question="Who approves refunds over EUR 500?"),
    QAItem(id="q2", question="How many days of annual leave do employees get?"),
    QAItem(id="q3", question="When are tyres replaced?"),
]


def test_bm25_known_example() -> None:
    bm = BM25().fit([["a", "b"], ["a", "c", "c"], ["d"]])
    scores = bm.scores(["c"])
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    norm = 1.5 * (1 - 0.75 + 0.75 * 3 / 2)
    assert scores[1] == pytest.approx(idf * 2 * 2.5 / (2 + norm))
    assert scores[0] == 0 and scores[2] == 0
    # round-trips through JSON
    assert np.allclose(BM25.from_dict(bm.to_dict()).scores(["c", "a"]), bm.scores(["c", "a"]))


def test_hash_embedder_deterministic_and_normalised() -> None:
    e = HashEmbedder(256)
    a = e.embed(["refund approval", "refunds approved", "pallet wrap"])
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.allclose(
        a, HashEmbedder(256).embed(["refund approval", "refunds approved", "pallet wrap"])
    )
    assert a[0] @ a[1] > a[0] @ a[2]  # char n-grams give fuzzy matching


def test_top_n_and_ranks_are_stable() -> None:
    s = np.array([0.5, 0.9, 0.5, 0.1])
    assert [i for i, _ in top_n(s, 3)] == [1, 0, 2]
    assert rank_positions(s).tolist() == [2, 1, 3, 4]


def test_rrf_and_alpha_fusion() -> None:
    dense = np.array([0.9, 0.1, 0.5])
    sparse = np.array([0.0, 5.0, 1.0])
    rrf = fuse(RetrieverConfig(type="hybrid", fusion="rrf"), dense, sparse)
    assert rrf[2] == pytest.approx(2 / 62)
    alpha = fuse(RetrieverConfig(type="hybrid", fusion="alpha", alpha=1.0), dense, sparse)
    assert np.argmax(alpha) == 0


def test_mmr_demotes_duplicates() -> None:
    q = np.array([1.0, 0.0])
    v = np.array([[1.0, 0.0], [0.99, 0.141], [0.6, 0.8]])
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    pool = [(10, 0.0), (11, 0.0), (12, 0.0)]
    order = [i for i, _ in mmr(q, v, pool, lam=0.3)]
    assert order[0] == 10 and order[1] == 12  # near-duplicate of the first is pushed down
    assert [i for i, _ in mmr(q, v, pool, lam=1.0)] == [10, 11, 12]


def test_packer_truncates_in_order() -> None:
    p = pack(["a", "b", "c"], {"a": 50, "b": 60, "c": 5}, budget=100)
    assert p.packed == ["a"] and p.truncated == ["b", "c"] and p.tokens == 50
    assert pack(["a"], {"a": 10}, 10).truncated == []


def _engine(tmp_path) -> Engine:
    return Engine(docs_from_texts(TEXTS), QA, StageCache(tmp_path / "cache"))


def test_engine_produces_traces(tmp_path) -> None:
    cfg = PipelineConfig(chunker={"type": "recursive", "size": 80, "overlap": 0}, top_k=2)
    out = _engine(tmp_path).run(cfg)
    assert [t.qa_id for t in out.traces] == ["q1", "q2", "q3"]
    for t in out.traces:
        assert len(t.top_k) == 2
        assert t.packed + t.truncated == t.top_k
        assert [c.rank for c in t.candidates] == list(range(1, len(t.candidates) + 1))
    assert out.index_size_bytes > 0


def test_engine_bm25_finds_keyword_match(tmp_path) -> None:
    cfg = PipelineConfig(
        chunker={"type": "markdown_heading", "size": 300}, retriever="bm25", top_k=1
    )
    cfg = PipelineConfig(
        chunker={"type": "markdown_heading", "size": 300}, retriever={"type": "bm25"}, top_k=1
    )
    out = _engine(tmp_path).run(cfg, ["q3"])
    assert out.traces[0].top_k[0].startswith("fleet#")


def test_changing_only_reranker_reuses_upstream_cache(tmp_path) -> None:
    base = PipelineConfig(
        chunker={"type": "recursive", "size": 80, "overlap": 10},
        retriever={"type": "hybrid", "fusion": "rrf"},
    )
    eng = _engine(tmp_path)
    eng.run(base)
    assert eng.cache.misses["chunk"] == 1 and eng.cache.misses["embed"] == 1
    # New process-equivalent: fresh engine, same disk cache.
    eng2 = _engine(tmp_path)
    eng2.run(
        base.model_copy(
            update={"reranker": base.reranker.model_validate({"type": "mmr", "lambda": 0.5})}
        )
    )
    assert eng2.cache.misses["chunk"] == 0
    assert eng2.cache.misses["embed"] == 0
    assert eng2.cache.misses["index"] == 0
    assert eng2.cache.misses["retrieve"] == 0
    assert eng2.cache.misses["rerank"] == 1
    assert eng2.cache.hits["chunk"] >= 1 and eng2.cache.hits["index"] >= 1


def test_fake_generator_answers(tmp_path) -> None:
    cfg = PipelineConfig(chunker={"type": "markdown_heading", "size": 300}, generator="fake")
    out = _engine(tmp_path).run(cfg, ["q2"])
    assert "26 days" in (out.traces[0].answer or "")
    assert out.llm_calls == 1
