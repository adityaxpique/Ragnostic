"""Runs the stage DAG with caching and produces one Trace per question.

    chunk -> embed (if dense/hybrid/mmr) ─┐
          -> index (if bm25/hybrid)  ─────┴-> retrieve -> rerank -> pack -> [generate]

Retrieval and reranking are computed for *all* questions of the dataset and cached;
a run on a subset (successive halving) just slices them. Packing is a cheap pure
function of the reranked list, so it isn't persisted. Generation relies on the LLM
response cache.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ragnostic.cache import StageCache, read_json, read_jsonl, stage_key, write_json, write_jsonl
from ragnostic.corpus import Corpus
from ragnostic.dataset.io import dataset_hash
from ragnostic.llm import get_llm
from ragnostic.llm.base import LLMClient
from ragnostic.models import Candidate, Chunk, PipelineConfig, QAItem, Trace
from ragnostic.pipeline.bm25 import BM25, bm25_tokens
from ragnostic.pipeline.chunkers import chunk_corpus
from ragnostic.pipeline.embedders import get_embedder
from ragnostic.pipeline.generator import generate_answer
from ragnostic.pipeline.packer import pack
from ragnostic.pipeline.rerankers import get_cross_encoder, mmr
from ragnostic.pipeline.retrievers import fuse, top_n

BM25_PARAMS = {"k1": 1.5, "b": 0.75}


@dataclass
class ChunkSet:
    key: str
    chunks: list[Chunk]
    build_s: float
    by_id: dict[str, Chunk] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.by_id = {c.chunk_id: c for c in self.chunks}


@dataclass
class Vectors:
    key: str
    matrix: np.ndarray
    build_s: float


@dataclass
class Index:
    key: str
    bm25: BM25
    build_s: float
    size_bytes: int


@dataclass
class Ranking:
    """Per-question ranked chunk indices + scores + time taken (ms)."""

    key: str
    idx: list[list[int]]
    scores: list[list[float]]
    ms: list[float]


@dataclass
class EngineOutput:
    traces: list[Trace]
    chunk_set: ChunkSet
    index_build_s: float
    index_size_bytes: int
    llm_calls: int


def _embed_text(chunk: Chunk) -> str:
    return f"{chunk.header}\n{chunk.text}" if chunk.header else chunk.text


class Engine:
    def __init__(
        self,
        corpus: Corpus,
        qa_items: list[QAItem],
        cache: StageCache | None = None,
        cache_dir: str | Path = ".ragnostic",
    ) -> None:
        self.corpus = corpus
        self.qa_items = qa_items
        self.qa_pos = {q.id: i for i, q in enumerate(qa_items)}
        self.cache = cache or StageCache(Path(cache_dir) / "cache")
        self.cache_dir = Path(cache_dir)
        self.dataset_hash = dataset_hash(qa_items)
        self._qvecs: dict[str, np.ndarray] = {}
        self._llms: dict[str, LLMClient] = {}

    # ------------------------------------------------------------------ stages

    def chunk_stage(self, cfg: PipelineConfig) -> ChunkSet:
        key = stage_key(self.corpus.hash, "chunk", cfg.chunker.model_dump(mode="json"))

        def compute() -> ChunkSet:
            t0 = time.perf_counter()
            chunks = chunk_corpus(self.corpus, cfg.chunker)
            return ChunkSet(key, chunks, time.perf_counter() - t0)

        def save(v: ChunkSet, p: Path) -> None:
            write_jsonl(p / "chunks.jsonl", [c.model_dump() for c in v.chunks])
            write_json(p / "meta.json", {"build_s": v.build_s})

        def load(p: Path) -> ChunkSet:
            chunks = [Chunk.model_validate(r) for r in read_jsonl(p / "chunks.jsonl")]
            return ChunkSet(key, chunks, read_json(p / "meta.json")["build_s"])

        return self.cache.get_or_compute("chunk", key, compute, save, load)

    def embed_stage(self, cfg: PipelineConfig, cs: ChunkSet) -> Vectors:
        key = stage_key(cs.key, "embed", cfg.embedder.model_dump(mode="json"))

        def compute() -> Vectors:
            t0 = time.perf_counter()
            m = get_embedder(cfg.embedder).embed([_embed_text(c) for c in cs.chunks])
            return Vectors(key, m, time.perf_counter() - t0)

        def save(v: Vectors, p: Path) -> None:
            np.save(p / "embeddings.npy", v.matrix)
            write_json(p / "ids.json", [c.chunk_id for c in cs.chunks])
            write_json(p / "meta.json", {"build_s": v.build_s})

        def load(p: Path) -> Vectors:
            return Vectors(
                key, np.load(p / "embeddings.npy"), read_json(p / "meta.json")["build_s"]
            )

        return self.cache.get_or_compute("embed", key, compute, save, load)

    def index_stage(self, cs: ChunkSet) -> Index:
        key = stage_key(cs.key, "index", {"type": "bm25", **BM25_PARAMS})

        def compute() -> Index:
            t0 = time.perf_counter()
            bm = BM25(**BM25_PARAMS).fit([bm25_tokens(_embed_text(c)) for c in cs.chunks])
            build = time.perf_counter() - t0
            return Index(key, bm, build, _json_size(bm.to_dict()))

        def save(v: Index, p: Path) -> None:
            write_json(p / "bm25.json", v.bm25.to_dict())
            write_json(p / "meta.json", {"build_s": v.build_s, "size": v.size_bytes})

        def load(p: Path) -> Index:
            meta = read_json(p / "meta.json")
            bm = BM25.from_dict(read_json(p / "bm25.json"))
            return Index(key, bm, meta["build_s"], meta["size"])

        return self.cache.get_or_compute("index", key, compute, save, load)

    def query_vectors(self, cfg: PipelineConfig) -> np.ndarray:
        k = f"{cfg.embedder.model_dump_json()}|{self.dataset_hash}"
        if k not in self._qvecs:
            emb = get_embedder(cfg.embedder)
            self._qvecs[k] = emb.embed([q.question for q in self.qa_items])
        return self._qvecs[k]

    def retrieve_stage(
        self, cfg: PipelineConfig, cs: ChunkSet, vecs: Vectors | None, index: Index | None
    ) -> Ranking:
        r = cfg.retriever
        upstream = "|".join(x.key for x in (vecs, index) if x is not None)
        key = stage_key(
            upstream, "retrieve", {**r.model_dump(mode="json"), "dataset": self.dataset_hash}
        )

        def compute() -> Ranking:
            emb = get_embedder(cfg.embedder) if vecs is not None else None
            idx_all, sc_all, ms_all = [], [], []
            for q in self.qa_items:
                t0 = time.perf_counter()
                dense = sparse = None
                if emb is not None and vecs is not None:
                    dense = vecs.matrix @ emb.embed([q.question])[0]
                if index is not None:
                    sparse = index.bm25.scores(bm25_tokens(q.question))
                ranked = top_n(fuse(r, dense, sparse), r.candidate_pool)
                ms_all.append((time.perf_counter() - t0) * 1000)
                idx_all.append([i for i, _ in ranked])
                sc_all.append([s for _, s in ranked])
            return Ranking(key, idx_all, sc_all, ms_all)

        return self.cache.get_or_compute(
            "retrieve", key, compute, _save_ranking, _load_ranking(key)
        )

    def rerank_stage(
        self, cfg: PipelineConfig, cs: ChunkSet, ranking: Ranking, vecs: Vectors | None
    ) -> Ranking:
        rr = cfg.reranker
        if rr.type == "none":
            return Ranking(ranking.key, ranking.idx, ranking.scores, [0.0] * len(ranking.idx))
        key = stage_key(ranking.key, "rerank", rr.model_dump(mode="json", by_alias=True))

        def compute() -> Ranking:
            idx_all, sc_all, ms_all = [], [], []
            qv = self.query_vectors(cfg) if rr.type == "mmr" else None
            for qi, q in enumerate(self.qa_items):
                pool = list(zip(ranking.idx[qi], ranking.scores[qi], strict=True))
                t0 = time.perf_counter()
                if rr.type == "mmr":
                    assert vecs is not None and qv is not None
                    cand = vecs.matrix[[i for i, _ in pool]]
                    out = mmr(qv[qi], cand, pool, rr.lambda_)
                else:
                    ce = get_cross_encoder(rr.model or "")
                    out = ce.rerank(q.question, [cs.chunks[i].text for i, _ in pool], pool)
                ms_all.append((time.perf_counter() - t0) * 1000)
                idx_all.append([i for i, _ in out])
                sc_all.append([s for _, s in out])
            return Ranking(key, idx_all, sc_all, ms_all)

        return self.cache.get_or_compute("rerank", key, compute, _save_ranking, _load_ranking(key))

    def _llm(self, cfg: PipelineConfig) -> LLMClient:
        kind = cfg.generator.type
        if kind not in self._llms:
            self._llms[kind] = get_llm(kind, cfg.generator.model, self.cache_dir)
        return self._llms[kind]

    # ------------------------------------------------------------------ run

    def needs_vectors(self, cfg: PipelineConfig) -> bool:
        return cfg.retriever.type in ("dense", "hybrid") or cfg.reranker.type == "mmr"

    def run(self, cfg: PipelineConfig, qa_ids: list[str] | None = None) -> EngineOutput:
        cs = self.chunk_stage(cfg)
        vecs = self.embed_stage(cfg, cs) if self.needs_vectors(cfg) else None
        retr_vecs = vecs if cfg.retriever.type in ("dense", "hybrid") else None
        index = self.index_stage(cs) if cfg.retriever.type in ("bm25", "hybrid") else None
        ranking = self.retrieve_stage(cfg, cs, retr_vecs, index)
        reranked = self.rerank_stage(cfg, cs, ranking, vecs)

        tokens = {c.chunk_id: c.tokens for c in cs.chunks}
        ids = qa_ids if qa_ids is not None else [q.id for q in self.qa_items]
        llm = self._llm(cfg) if cfg.generator.type != "none" else None
        calls_before = llm.calls if llm else 0
        traces = []
        for qa_id in ids:
            qi = self.qa_pos[qa_id]
            cands = _candidates(cs, ranking.idx[qi], ranking.scores[qi])
            rer = _candidates(cs, reranked.idx[qi], reranked.scores[qi])
            top = [c.chunk_id for c in rer[: cfg.top_k]]
            t0 = time.perf_counter()
            packed = pack(top, tokens, cfg.context_budget_tokens)
            pack_ms = (time.perf_counter() - t0) * 1000
            timings = {"retrieve": ranking.ms[qi], "rerank": reranked.ms[qi], "pack": pack_ms}
            answer = None
            if llm is not None:
                t1 = time.perf_counter()
                context = [cs.by_id[c].text for c in packed.packed]
                answer = generate_answer(
                    llm, self.qa_items[qi].question, context, cfg.generator.model or ""
                )
                timings["generate"] = (time.perf_counter() - t1) * 1000
            traces.append(
                Trace(
                    qa_id=qa_id,
                    candidates=cands,
                    reranked=rer,
                    top_k=top,
                    packed=packed.packed,
                    truncated=packed.truncated,
                    context_tokens=packed.tokens,
                    timings_ms=timings,
                    answer=answer,
                )
            )
        build_s = cs.build_s + (vecs.build_s if vecs else 0) + (index.build_s if index else 0)
        size = (int(vecs.matrix.nbytes) if vecs else 0) + (index.size_bytes if index else 0)
        calls = (llm.calls - calls_before) if llm else 0
        return EngineOutput(traces, cs, build_s, size, calls)


def _candidates(cs: ChunkSet, idx: list[int], scores: list[float]) -> list[Candidate]:
    return [
        Candidate.model_construct(chunk_id=cs.chunks[i].chunk_id, score=s, rank=r + 1)
        for r, (i, s) in enumerate(zip(idx, scores, strict=True))
    ]


def _json_size(value: Any) -> int:
    import json

    return len(json.dumps(value, separators=(",", ":")))


def _save_ranking(v: Ranking, p: Path) -> None:
    write_jsonl(
        p / "ranking.jsonl",
        [{"idx": i, "scores": s, "ms": m} for i, s, m in zip(v.idx, v.scores, v.ms, strict=True)],
    )


def _load_ranking(key: str):  # noqa: ANN202 - returns a loader closure
    def load(p: Path) -> Ranking:
        rows = read_jsonl(p / "ranking.jsonl")
        return Ranking(
            key, [r["idx"] for r in rows], [r["scores"] for r in rows], [r["ms"] for r in rows]
        )

    return load
