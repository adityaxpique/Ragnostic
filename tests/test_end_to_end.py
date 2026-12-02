"""End-to-end offline: generate (fake) -> run baseline -> search -> recommend -> report."""

import json
from pathlib import Path

from typer.testing import CliRunner

from ragnostic.cli import app
from ragnostic.diagnose.attribution import SUCCESS
from ragnostic.runner import load_run
from ragnostic.search.search import load_search

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"


def invoke(*args: str) -> str:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, result.output + repr(result.exception)
    return result.output


def test_offline_pipeline_end_to_end(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = str(DEMO / "corpus")
    qa = str(tmp_path / "qa.jsonl")

    invoke("dataset", "generate", "--corpus", corpus, "-n", "80", "-o", qa)
    assert "health" in invoke("dataset", "health", qa, "--corpus", corpus).lower()

    invoke("run", "--corpus", corpus, "--qa", qa, "--config", str(DEMO / "baseline.yaml"))
    base = load_run("latest", tmp_path / ".ragnostic" / "runs")
    failures = {c for c, n in base.cause_counts.items() if n and c not in SUCCESS}
    assert len(failures) > 1, f"baseline should fail in more than one way: {base.cause_counts}"
    assert "RANKED_OUT" in invoke("diagnose", "latest", "--cause", "RANKED_OUT", "--limit", "1")

    invoke(
        "search",
        "--corpus",
        corpus,
        "--qa",
        qa,
        "--space",
        str(DEMO / "space.yaml"),
        "--baseline",
        str(DEMO / "baseline.yaml"),
        "--budget-configs",
        "60",
    )
    search = load_search("latest", tmp_path / ".ragnostic" / "searches")
    assert search.prescription is not None
    assert search.prescription.significant, search.prescription.message
    best = max(r.aggregates["recall@5"].mean for r in search.runs)
    assert best > search.baseline.aggregates["recall@5"].mean

    assert "Prescription" in invoke("recommend", "latest")

    out = tmp_path / "report"
    invoke("report", search.search_id, "--out", str(out))
    html = (out / "report.html").read_text(encoding="utf-8")
    assert (
        "<svg" in html
        and "Per-question explorer" in html
        and "http://" not in html.replace("http://www.w3.org", "")
    )
    assert json.loads((out / "results.json").read_text(encoding="utf-8"))["search_id"]
    assert (out / "per_question.csv").read_text(encoding="utf-8").startswith("qa_id,")

    run_out = tmp_path / "run-report"
    invoke("report", base.run_id, "--out", str(run_out))
    assert (run_out / "report.html").exists()


def test_init_scaffolds(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    invoke("init")
    assert (tmp_path / "baseline.yaml").exists() and (tmp_path / "space.yaml").exists()
    from ragnostic.config import expand_space, load_pipeline_config, load_space

    base = load_pipeline_config(tmp_path / "baseline.yaml")
    assert expand_space(load_space(tmp_path / "space.yaml"), base)


def test_cache_commands(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert "empty" in invoke("cache", "stats")
    assert "Removed 0" in invoke("cache", "clear")
