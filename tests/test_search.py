from pathlib import Path

from ragnostic.config import (
    Objective,
    SearchSpace,
    expand_space,
    load_pipeline_config,
    load_space,
    section_alternatives,
)
from ragnostic.models import Aggregate, Cost, PipelineConfig, QAItem, RunResult
from ragnostic.prescribe import describe_change
from ragnostic.search.halving import n_keep, select, stratified_subset, successive_halving
from ragnostic.search.pareto import dominates, pareto_front

ROOT = Path(__file__).resolve().parents[1]


def test_section_alternatives_expand_leaves() -> None:
    alts = section_alternatives([{"type": "recursive", "size": [400, 700]}, "bm25"])
    assert alts == [{"type": "recursive", "size": 400}, {"type": "recursive", "size": 700}, "bm25"]


def test_expand_space_counts_dedupes_and_excludes() -> None:
    base = PipelineConfig()
    space = SearchSpace(
        sections={
            "retriever": [
                "dense",
                "bm25",
                {"type": "hybrid", "fusion": "alpha", "alpha": [0.3, 0.7]},
            ],
            "reranker": ["none", {"type": "mmr", "lambda": 0.5}],
            "top_k": [4, 6],
        },
        exclude=[{"reranker.type": "mmr", "top_k": 4}],
    )
    configs = expand_space(space, base)
    assert len(configs) == 4 * 2 * 2 - 4  # minus mmr with top_k 4
    assert len({c.config_hash() for c in configs}) == len(configs)
    assert not any(c.reranker.type == "mmr" and c.top_k == 4 for c in configs)


def test_invalid_combinations_are_skipped() -> None:
    space = SearchSpace(
        sections={"chunker": {"type": "recursive", "size": [100, 400], "overlap": 200}}
    )
    assert [c.chunker.size for c in expand_space(space, PipelineConfig())] == [400]


def test_demo_space_size() -> None:
    space = load_space(ROOT / "demo" / "space.yaml")
    configs = expand_space(space, load_pipeline_config(ROOT / "demo" / "baseline.yaml"))
    assert 100 <= len(configs) <= 320


def _items(n_single: int = 20, n_multi: int = 10) -> list[QAItem]:
    items = [QAItem(id=f"s{i:02d}", question="?") for i in range(n_single)]
    items += [QAItem(id=f"m{i:02d}", question="?", qtype="multi_hop") for i in range(n_multi)]
    return items


def test_stratified_subsets_are_nested_and_stratified() -> None:
    items = _items()
    s30 = stratified_subset(items, 0.3, seed=1)
    s60 = stratified_subset(items, 0.6, seed=1)
    assert set(s30) < set(s60)
    assert sum(i.startswith("s") for i in s30) == 6 and sum(i.startswith("m") for i in s30) == 3
    assert stratified_subset(items, 1.0, seed=1) == [i.id for i in items]
    assert stratified_subset(items, 0.3, seed=1) == s30  # deterministic


def _run(h: str, score: float, tokens: float = 100.0, n: int = 10) -> RunResult:
    agg = {
        "recall@5": Aggregate(mean=score, ci_low=score, ci_high=score, n=n),
        "context_tokens": Aggregate(mean=tokens, ci_low=tokens, ci_high=tokens, n=n),
    }
    return RunResult(
        run_id=h,
        created_at="",
        config=PipelineConfig(name=h),
        config_hash=h,
        dataset_hash="",
        corpus_hash="",
        qa_ids=[],
        questions=[],
        aggregates=agg,
        cost=Cost(mean_context_tokens=tokens, p95_latency_ms=1.0),
    )


def test_select_respects_constraint_and_keep_fraction() -> None:
    obj = Objective(max_context_tokens=500)
    runs = {
        "a": _run("a", 0.9, tokens=900),
        "b": _run("b", 0.7),
        "c": _run("c", 0.8),
        "d": _run("d", 0.1),
    }
    kept, scores = select(runs, obj, keep=0.5)
    assert kept == ["c", "b"]  # 'a' scores highest but breaks the token constraint
    assert scores["a"] < scores["d"] + 1  # infeasible configs are shifted down by one
    assert n_keep(10, 1 / 3) == 4 and n_keep(1, 1 / 3) == 1


def test_successive_halving_rounds() -> None:
    items = _items(30, 0)
    quality = {f"c{i}": i / 10 for i in range(9)}
    calls: list[tuple[str, int, bool]] = []

    def evaluate(h: str, ids: list[str], final: bool) -> RunResult:
        calls.append((h, len(ids), final))
        return _run(h, quality[h])

    final, log = successive_halving(
        list(quality), evaluate, items, Objective(), [0.3, 0.6, 1.0], 1 / 3, seed=0
    )
    assert [e["n_configs"] for e in log] == [9, 3, 1]
    assert [e["n_questions"] for e in log] == [9, 18, 30]
    assert list(final) == ["c8"]
    assert all(final_flag for h, n, final_flag in calls if n == 30)
    assert sum(1 for _, n, _ in calls if n == 30) == 1


def test_baseline_always_runs_on_all_questions(tmp_path) -> None:
    from ragnostic.cache import StageCache
    from ragnostic.corpus import load_corpus
    from ragnostic.dataset.io import read_qa
    from ragnostic.pipeline.engine import Engine
    from ragnostic.runner import Runner
    from ragnostic.search.search import run_search

    corpus = load_corpus(ROOT / "demo" / "corpus")
    items = read_qa(ROOT / "demo" / "qa.jsonl", corpus)
    runner = Runner(Engine(corpus, items, StageCache(tmp_path / "c")), n_bootstrap=100)
    space = SearchSpace(sections={"retriever": ["dense", "bm25", "hybrid"], "top_k": [4, 6]})
    base = load_pipeline_config(ROOT / "demo" / "baseline.yaml")
    result = run_search(runner, space, base, show_progress=False)
    assert result.baseline.fraction == 1.0 and len(result.baseline.qa_ids) == len(items)
    assert result.rounds[0].n_configs == 6
    assert all(r.fraction == 1.0 for r in result.runs)
    assert result.pareto


def test_pareto_front() -> None:
    pts = {"a": (0.9, 500, 1.0), "b": (0.8, 300, 1.0), "c": (0.7, 400, 1.0), "d": (0.9, 600, 2.0)}
    front = pareto_front(pts, maximise=(True, False, False))
    assert front == ["a", "b"]
    assert dominates((1, 1), (1, 2), (True, False)) and not dominates((1, 1), (1, 1), (True, False))


def test_describe_change() -> None:
    a = PipelineConfig()
    b = PipelineConfig(retriever={"type": "hybrid", "fusion": "alpha", "alpha": 0.3}, top_k=8)
    assert describe_change(a, b) == "retriever dense → hybrid (alpha 0.3) and top_k 6 → 8"
