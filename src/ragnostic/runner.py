"""Run one config end to end: engine -> metrics -> judge -> attribution -> aggregates."""

from __future__ import annotations

import platform
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ragnostic import __version__
from ragnostic.diagnose.attribution import ALL_CAUSES, attribute
from ragnostic.evaluate.judge import judge_correct, judge_faithful
from ragnostic.evaluate.metrics import HIGHER_IS_BETTER, retrieval_metrics
from ragnostic.evaluate.relevance import DEFAULT_MIN_OVERLAP, loc
from ragnostic.llm import get_llm
from ragnostic.llm.anthropic_client import DEFAULT_JUDGE_MODEL
from ragnostic.llm.base import LLMClient
from ragnostic.llm.fake import is_abstention
from ragnostic.models import Aggregate, Cost, PipelineConfig, QuestionResult, RunResult
from ragnostic.pipeline.engine import Engine, EngineOutput
from ragnostic.stats.bootstrap import bootstrap_ci

RUNS_DIR = Path(".ragnostic") / "runs"


def new_id(prefix: str, config_hash: str = "") -> str:
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    tail = config_hash[:6] if config_hash else uuid.uuid4().hex[:6]
    return f"{prefix}-{ts}-{tail}"


def versions() -> dict[str, str]:
    return {
        "ragnostic": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


class Runner:
    """Holds an Engine plus judge settings; evaluates configs on (subsets of) questions."""

    def __init__(
        self,
        engine: Engine,
        min_overlap: float = DEFAULT_MIN_OVERLAP,
        n_bootstrap: int = 1000,
        seed: int = 0,
        judge_model: str = DEFAULT_JUDGE_MODEL,
    ) -> None:
        self.engine = engine
        self.min_overlap = min_overlap
        self.n_bootstrap = n_bootstrap
        self.seed = seed
        self.judge_model = judge_model
        self.items = {q.id: q for q in engine.qa_items}
        self._judges: dict[str, LLMClient] = {}

    def _judge_llm(self, cfg: PipelineConfig) -> LLMClient:
        kind = cfg.generator.type
        if kind not in self._judges:
            model = self.judge_model if kind == "anthropic" else None
            self._judges[kind] = get_llm(kind, model, self.engine.cache_dir)
        return self._judges[kind]

    def evaluate(self, cfg: PipelineConfig, out: EngineOutput) -> list[QuestionResult]:
        chunk_set = [loc(c.chunk_id) for c in out.chunk_set.chunks]
        judge_llm = self._judge_llm(cfg) if cfg.generator.type != "none" else None
        judge_model = self.judge_model if cfg.generator.type == "anthropic" else ""
        results = []
        for trace in out.traces:
            item = self.items[trace.qa_id]
            metrics = retrieval_metrics(item, trace, cfg.top_k, self.min_overlap, chunk_set)
            judge: dict = {}
            if trace.answer is not None and judge_llm is not None:
                abstained = is_abstention(trace.answer)
                metrics["abstained"] = float(abstained)
                if item.answerable:
                    context = [out.chunk_set.by_id[c].text for c in trace.packed]
                    judge.update(
                        judge_correct(
                            judge_llm,
                            item.question,
                            item.reference_answer or "",
                            trace.answer,
                            judge_model,
                        )
                    )
                    faith = judge_faithful(judge_llm, trace.answer, context, judge_model)
                    judge["faithful"] = faith["faithful"]
                    judge["unsupported"] = faith["unsupported"]
                    metrics["answer_correct"] = (
                        None if judge["correct"] is None else float(judge["correct"])
                    )
                    metrics["faithful"] = (
                        None if faith["faithful"] is None else float(faith["faithful"])
                    )
            attribution = attribute(item, trace, cfg.top_k, chunk_set, judge, self.min_overlap)
            relevant = {
                c.chunk_id: round(max((_rel(c.chunk_id, s) for s in item.gold_spans), default=0), 4)
                for c in trace.reranked
            }
            results.append(
                QuestionResult(
                    qa_id=item.id,
                    qtype=item.qtype,
                    difficulty=item.difficulty,
                    metrics=metrics,
                    relevance={k: v for k, v in relevant.items() if v > 0},
                    attribution=attribution,
                    judge=judge,
                )
            )
        return results

    def run(
        self,
        cfg: PipelineConfig,
        qa_ids: list[str] | None = None,
        keep_traces: bool = True,
        bootstrap: bool = True,
    ) -> RunResult:
        ids = qa_ids if qa_ids is not None else [q.id for q in self.engine.qa_items]
        out = self.engine.run(cfg, ids)
        questions = self.evaluate(cfg, out)
        n_boot = self.n_bootstrap if bootstrap else 0
        aggregates = aggregate(questions, n_boot, self.seed)
        causes = Counter(q.attribution.cause for q in questions)
        lat = np.array([q.metrics["latency_ms"] or 0.0 for q in questions] or [0.0])
        tok = np.array([q.metrics["context_tokens"] or 0.0 for q in questions] or [0.0])
        judge_calls = 0
        if cfg.generator.type != "none":
            judge_calls = 2 * sum(1 for q in questions if q.judge)
        cost = Cost(
            index_build_s=round(out.index_build_s, 4),
            index_size_bytes=out.index_size_bytes,
            n_chunks=len(out.chunk_set.chunks),
            mean_latency_ms=float(lat.mean()),
            p95_latency_ms=float(np.percentile(lat, 95)),
            mean_context_tokens=float(tok.mean()),
            llm_calls=out.llm_calls + judge_calls,
        )
        h = cfg.config_hash()
        return RunResult(
            run_id=new_id("run", h),
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            config=cfg,
            config_hash=h,
            dataset_hash=self.engine.dataset_hash,
            corpus_hash=self.engine.corpus.hash,
            fraction=len(ids) / len(self.engine.qa_items),
            qa_ids=ids,
            questions=questions,
            aggregates=aggregates,
            cause_counts={c: causes.get(c, 0) for c in ALL_CAUSES if causes.get(c, 0)},
            cost=cost,
            traces=out.traces if keep_traces else None,
            versions=versions(),
            min_overlap=self.min_overlap,
        )


def _rel(chunk_id: str, span) -> float:  # noqa: ANN001
    from ragnostic.evaluate.relevance import relevance

    return relevance(loc(chunk_id), span)


def aggregate(questions: list[QuestionResult], n_bootstrap: int, seed: int) -> dict[str, Aggregate]:
    out = {}
    for name in HIGHER_IS_BETTER:
        values = [q.metrics[name] for q in questions if q.metrics.get(name) is not None]
        if not values:
            continue
        ci = bootstrap_ci(values, n_bootstrap, seed)  # type: ignore[arg-type]
        out[name] = Aggregate(mean=ci.mean, ci_low=ci.low, ci_high=ci.high, n=ci.n)
    return out


# --------------------------------------------------------------------------- persistence


def save_run(run: RunResult, root: Path = RUNS_DIR) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{run.run_id}.json"
    path.write_text(run.model_dump_json(), encoding="utf-8")
    (root / "latest").write_text(run.run_id, encoding="utf-8")
    return path


def resolve_id(run_id: str, root: Path) -> Path:
    if run_id == "latest" and (root / "latest").exists():
        run_id = (root / "latest").read_text(encoding="utf-8").strip()
    path = root / f"{run_id}.json"
    if path.exists():
        return path
    matches = sorted(root.glob(f"{run_id}*.json"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"no unique result {run_id!r} under {root}")


def load_run(run_id: str, root: Path = RUNS_DIR) -> RunResult:
    return RunResult.model_validate_json(resolve_id(run_id, root).read_text(encoding="utf-8"))
