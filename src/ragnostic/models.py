"""All Pydantic data models shared across stages."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

QType = Literal["single", "multi_hop", "unanswerable"]
Difficulty = Literal["easy", "medium", "hard"]
Source = Literal["generated", "human", "public"]


class SpanError(ValueError):
    """A gold span does not match the document text it points into."""


# --------------------------------------------------------------------------- corpus / data


class Doc(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    path: str
    text: str
    sha256: str


class Span(BaseModel):
    """A character range in a document. Invariant: ``doc.text[start:end] == text``."""

    doc_id: str
    start: int = Field(ge=0)
    end: int
    text: str

    @model_validator(mode="after")
    def _check_range(self) -> Span:
        if self.end <= self.start:
            raise ValueError(f"span end ({self.end}) must be > start ({self.start})")
        if len(self.text) != self.end - self.start:
            raise ValueError("span text length does not match end - start")
        return self

    @property
    def length(self) -> int:
        return self.end - self.start

    def verify(self, docs: Mapping[str, Doc]) -> None:
        doc = docs.get(self.doc_id)
        if doc is None:
            raise SpanError(f"unknown doc_id {self.doc_id!r}")
        if doc.text[self.start : self.end] != self.text:
            raise SpanError(
                f"span {self.doc_id}[{self.start}:{self.end}] does not match document text"
            )


class QAItem(BaseModel):
    id: str
    question: str
    gold_spans: list[Span] = Field(default_factory=list)
    reference_answer: str | None = None
    qtype: QType = "single"
    difficulty: Difficulty = "medium"
    source: Source = "generated"
    reviewed: bool = False
    meta: dict[str, Any] = Field(default_factory=dict)

    @property
    def answerable(self) -> bool:
        return self.qtype != "unanswerable"


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    start: int
    end: int
    text: str
    tokens: int
    header: str = ""  # heading path, used for embedding only (never changes offsets)


def make_chunk_id(doc_id: str, start: int, end: int) -> str:
    """Chunk ids encode their offsets, so any chunk can be located from its id alone."""
    return f"{doc_id}#{start}-{end}"


def parse_chunk_id(chunk_id: str) -> tuple[str, int, int]:
    doc_id, _, rng = chunk_id.rpartition("#")
    start, end = rng.split("-")
    return doc_id, int(start), int(end)


# --------------------------------------------------------------------------- configuration


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ChunkerConfig(_Cfg):
    type: Literal["fixed_chars", "recursive", "sentence", "markdown_heading"] = "recursive"
    # chars (or tokens) per chunk; for `sentence` it is the number of sentences per chunk.
    size: int = Field(700, gt=0)
    # chars (or tokens) of overlap; for `sentence` it is the number of overlapping sentences.
    overlap: int = Field(0, ge=0)
    unit: Literal["chars", "tokens"] = "chars"

    @model_validator(mode="after")
    def _check(self) -> ChunkerConfig:
        if self.overlap >= self.size:
            raise ValueError("chunker overlap must be smaller than size")
        return self


class EmbedderConfig(_Cfg):
    type: Literal["hash", "st"] = "hash"
    model: str | None = None
    dim: int = 1024

    @model_validator(mode="before")
    @classmethod
    def _from_string(cls, value: Any) -> Any:
        # Accept the shorthands "hash" and "st:<model>".
        if isinstance(value, str):
            if value.startswith("st:"):
                return {"type": "st", "model": value[3:]}
            return {"type": value}
        return value

    @model_validator(mode="after")
    def _normalise(self) -> EmbedderConfig:
        if self.type == "st" and not self.model:
            self.model = "sentence-transformers/all-MiniLM-L6-v2"
        if self.type == "hash":
            self.model = None
        if self.type == "st":
            self.dim = 0  # `dim` only applies to the hash embedder; st models fix their own
        return self


class RetrieverConfig(_Cfg):
    type: Literal["dense", "bm25", "hybrid"] = "dense"
    fusion: Literal["rrf", "alpha"] = "rrf"
    alpha: float = Field(0.5, ge=0.0, le=1.0)  # weight on the dense score in alpha fusion
    candidate_pool: int = Field(50, gt=0)
    rrf_k: int = 60

    @model_validator(mode="before")
    @classmethod
    def _from_string(cls, value: Any) -> Any:
        # Accept "dense", "bm25", "hybrid" (RRF) and "hybrid-alpha:0.3".
        if isinstance(value, str):
            if value.startswith("hybrid-alpha"):
                alpha = float(value.split(":", 1)[1]) if ":" in value else 0.5
                return {"type": "hybrid", "fusion": "alpha", "alpha": alpha}
            if value == "hybrid-rrf":
                return {"type": "hybrid", "fusion": "rrf"}
            return {"type": value}
        return value

    @model_validator(mode="after")
    def _normalise(self) -> RetrieverConfig:
        # Irrelevant knobs are reset so that equivalent configs hash identically.
        if self.type != "hybrid":
            self.fusion, self.alpha = "rrf", 0.5
        if self.fusion == "rrf":
            self.alpha = 0.5
        return self


class RerankerConfig(_Cfg):
    type: Literal["none", "mmr", "cross_encoder"] = "none"
    model: str | None = None
    lambda_: float = Field(0.5, alias="lambda", ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _from_string(cls, value: Any) -> Any:
        if isinstance(value, str):
            if value.startswith("cross_encoder:"):
                return {"type": "cross_encoder", "model": value.split(":", 1)[1]}
            return {"type": value}
        return value

    @model_validator(mode="after")
    def _normalise(self) -> RerankerConfig:
        if self.type != "mmr":
            self.lambda_ = 0.5
        if self.type == "cross_encoder" and not self.model:
            self.model = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        if self.type != "cross_encoder":
            self.model = None
        return self


class GeneratorConfig(_Cfg):
    type: Literal["none", "anthropic", "fake"] = "none"
    model: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _from_string(cls, value: Any) -> Any:
        return {"type": value} if isinstance(value, str) else value

    @model_validator(mode="after")
    def _normalise(self) -> GeneratorConfig:
        if self.type == "anthropic" and not self.model:
            self.model = "claude-haiku-5-5"
        if self.type != "anthropic":
            self.model = None
        return self


class PipelineConfig(_Cfg):
    name: str = "baseline"
    chunker: ChunkerConfig = Field(default_factory=ChunkerConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    retriever: RetrieverConfig = Field(default_factory=RetrieverConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    top_k: int = Field(6, gt=0)
    context_budget_tokens: int = Field(1500, gt=0)
    generator: GeneratorConfig = Field(default_factory=GeneratorConfig)

    @model_validator(mode="after")
    def _check(self) -> PipelineConfig:
        if self.retriever.candidate_pool < self.top_k:
            self.retriever.candidate_pool = self.top_k
        return self

    def identity(self) -> dict[str, Any]:
        """Everything that affects results (i.e. all fields except the name)."""
        return self.model_dump(mode="json", by_alias=True, exclude={"name"})

    def config_hash(self) -> str:
        blob = json.dumps(self.identity(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def short_label(self) -> str:
        """Compact human-readable label, e.g. `rec700/200 dense k6 b1500`."""
        c = self.chunker
        abbrev = {"fixed_chars": "fix", "recursive": "rec", "sentence": "sent"}
        if c.type == "markdown_heading":
            chunk = f"md{c.size}"
        elif c.type == "sentence":
            chunk = f"sent{c.size}/{c.overlap}"
        else:
            unit = "t" if c.unit == "tokens" else ""
            chunk = f"{abbrev[c.type]}{c.size}/{c.overlap}{unit}"
        r = self.retriever
        if r.type == "hybrid":
            ret = "hyb-rrf" if r.fusion == "rrf" else f"hyb-a{r.alpha:g}"
        else:
            ret = r.type
        emb = "" if self.embedder.type == "hash" else f" {self.embedder.model.split('/')[-1]}"
        rr = self.reranker
        rer = "" if rr.type == "none" else (f" mmr{rr.lambda_:g}" if rr.type == "mmr" else " xenc")
        gen = "" if self.generator.type == "none" else f" gen:{self.generator.type}"
        return f"{chunk} {ret}{emb}{rer} k{self.top_k} b{self.context_budget_tokens}{gen}"


# --------------------------------------------------------------------------- traces & results


class Candidate(BaseModel):
    chunk_id: str
    score: float
    rank: int


class Trace(BaseModel):
    """Everything that happened for one question under one config."""

    qa_id: str
    candidates: list[Candidate]  # candidate pool before rerank
    reranked: list[Candidate]  # candidate pool after rerank
    top_k: list[str]  # chunk ids in the final top-k
    packed: list[str]  # chunk ids that fit in the context budget
    truncated: list[str]  # in top-k, but did not fit
    context_tokens: int
    timings_ms: dict[str, float] = Field(default_factory=dict)
    answer: str | None = None


Cause = Literal[
    "SPLIT",
    "NOT_RETRIEVED",
    "RANKED_OUT",
    "TRUNCATED",
    "RETRIEVAL_OK",
    "CORRECT",
    "IGNORED_CONTEXT",
    "UNFAITHFUL",
    "FALSE_ABSTAIN",
    "CORRECT_ABSTAIN",
    "MISSED_ABSTAIN",
    "N/A",
]


class Attribution(BaseModel):
    cause: Cause
    span_causes: list[Cause] = Field(default_factory=list)
    detail: str = ""


class QuestionResult(BaseModel):
    qa_id: str
    qtype: QType
    difficulty: Difficulty = "medium"
    metrics: dict[str, float | None] = Field(default_factory=dict)
    relevance: dict[str, float] = Field(default_factory=dict)  # chunk_id -> best overlap
    attribution: Attribution
    judge: dict[str, Any] = Field(default_factory=dict)


class Aggregate(BaseModel):
    mean: float
    ci_low: float
    ci_high: float
    n: int


class Cost(BaseModel):
    index_build_s: float = 0.0
    index_size_bytes: int = 0
    n_chunks: int = 0
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_context_tokens: float = 0.0
    llm_calls: int = 0


class RunResult(BaseModel):
    run_id: str
    created_at: str
    config: PipelineConfig
    config_hash: str
    dataset_hash: str
    corpus_hash: str
    fraction: float = 1.0
    qa_ids: list[str]
    questions: list[QuestionResult]
    aggregates: dict[str, Aggregate] = Field(default_factory=dict)
    cause_counts: dict[str, int] = Field(default_factory=dict)
    cost: Cost = Field(default_factory=Cost)
    traces: list[Trace] | None = None
    versions: dict[str, str] = Field(default_factory=dict)
    corpus_path: str = ""
    qa_path: str = ""
    min_overlap: float = 0.5

    @field_validator("fraction")
    @classmethod
    def _frac(cls, v: float) -> float:
        if not 0 < v <= 1:
            raise ValueError("fraction must be in (0, 1]")
        return v

    def per_question(self, metric: str) -> dict[str, float]:
        """qa_id -> metric value for questions where the metric is defined."""
        return {
            q.qa_id: float(q.metrics[metric])
            for q in self.questions
            if q.metrics.get(metric) is not None
        }


class Comparison(BaseModel):
    config_hash: str
    config_name: str
    metric: str
    baseline_mean: float
    candidate_mean: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    p_holm: float = 1.0
    significant: bool = False
    n: int = 0


class HalvingRound(BaseModel):
    round: int
    fraction: float
    n_questions: int
    n_configs: int
    kept: list[str]  # config hashes promoted to the next round
    scores: dict[str, float]  # config hash -> objective score this round


class Prescription(BaseModel):
    recommended_hash: str | None
    recommended_name: str | None
    significant: bool
    headline: str
    message: str
    config_diff: dict[str, tuple[Any, Any]] = Field(default_factory=dict)
    metric_deltas: list[Comparison] = Field(default_factory=list)
    cause_shift: dict[str, tuple[float, float]] = Field(default_factory=dict)
    cost_deltas: dict[str, tuple[float, float]] = Field(default_factory=dict)
    fixed: list[str] = Field(default_factory=list)
    broken: list[str] = Field(default_factory=list)
    recommended_yaml: str = ""
    mde: float | None = None


class SearchResult(BaseModel):
    search_id: str
    created_at: str
    corpus_hash: str
    dataset_hash: str
    n_questions: int
    objective: dict[str, Any]
    n_configs_total: int
    baseline: RunResult
    runs: list[RunResult]  # fully evaluated finalists (traces kept)
    partial_scores: dict[str, dict[str, float]] = Field(default_factory=dict)
    configs: dict[str, PipelineConfig] = Field(default_factory=dict)  # hash -> config
    rounds: list[HalvingRound] = Field(default_factory=list)
    pareto: list[str] = Field(default_factory=list)  # config hashes on the frontier
    comparisons: list[Comparison] = Field(default_factory=list)
    prescription: Prescription | None = None
    mde: float | None = None
    elapsed_s: float = 0.0
    corpus_path: str = ""
    qa_path: str = ""
    versions: dict[str, str] = Field(default_factory=dict)
