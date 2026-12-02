"""Optional extras: they work when installed and fail with a clear message when not.

Nothing here needs network or an API key. The real-model test is opt-in
(RAGNOSTIC_TEST_MODELS=1) because it downloads weights.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragnostic.llm.anthropic_client import AnthropicLLM
from ragnostic.llm.base import LLMRequest, LLMUnavailable
from ragnostic.models import EmbedderConfig

ROOT = Path(__file__).resolve().parents[1]
HAS_ST = importlib.util.find_spec("sentence_transformers") is not None
HAS_ANTHROPIC = importlib.util.find_spec("anthropic") is not None


@pytest.mark.skipif(HAS_ST, reason="sentence-transformers is installed")
def test_missing_models_extra_is_a_clear_error() -> None:
    from ragnostic.pipeline.embedders import SentenceTransformerEmbedder
    from ragnostic.pipeline.rerankers import CrossEncoderReranker

    with pytest.raises(LLMUnavailable, match="uv sync --extra models"):
        SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    with pytest.raises(LLMUnavailable, match="uv sync --extra models"):
        CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")


@pytest.mark.skipif(HAS_ANTHROPIC, reason="anthropic is installed")
def test_missing_llm_extra_is_a_clear_error() -> None:
    from ragnostic.llm import get_llm

    with pytest.raises(LLMUnavailable, match="uv sync --extra llm"):
        get_llm("anthropic")


@pytest.mark.skipif(HAS_ST, reason="sentence-transformers is installed")
def test_cli_reports_missing_extra_without_traceback(tmp_path, monkeypatch, capsys) -> None:
    from ragnostic.cli import entrypoint

    cfg = tmp_path / "st.yaml"
    cfg.write_text("embedder: st:BAAI/bge-small-en-v1.5\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ragnostic",
            "run",
            "--corpus",
            str(ROOT / "demo" / "corpus"),
            "--qa",
            str(ROOT / "demo" / "qa.jsonl"),
            "--config",
            str(cfg),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        entrypoint()
    assert exc.value.code == 1
    assert "uv sync --extra models" in capsys.readouterr().out


class _StubMessages:
    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.text, self.stop_reason = text, stop_reason
        self.calls: list[dict] = []

    def create(self, **kwargs):  # noqa: ANN003, ANN201
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=self.text),
            ],
        )


def test_anthropic_client_request_shape_with_stub() -> None:
    stub = _StubMessages(json.dumps({"correct": True, "evidence": "", "reason": "ok"}))
    llm = AnthropicLLM(model="claude-haiku-5-5", client=SimpleNamespace(messages=stub))
    schema = {"type": "object", "properties": {"correct": {"type": "boolean"}}}
    out = llm.complete(
        LLMRequest(
            task="judge_correct",
            system="sys",
            prompt="p",
            json_schema=schema,
            model="claude-sonnet-5-5",
        )
    )
    assert json.loads(out)["correct"] is True
    call = stub.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert call["output_config"]["format"] == {"type": "json_schema", "schema": schema}
    assert "temperature" not in call  # sampling params are rejected by current models
    assert call["messages"] == [{"role": "user", "content": "p"}]
    assert llm.calls == 1


def test_anthropic_client_refusal_raises() -> None:
    stub = _StubMessages("", stop_reason="refusal")
    llm = AnthropicLLM(client=SimpleNamespace(messages=stub))
    with pytest.raises(RuntimeError, match="declined"):
        llm.complete(LLMRequest(task="answer", system="s", prompt="p"))


def test_judges_with_stubbed_claude_verify_evidence() -> None:
    from ragnostic.evaluate.judge import judge_correct, judge_faithful

    made_up = json.dumps({"correct": True, "evidence": "not in the answer", "reason": ""})
    llm = AnthropicLLM(client=SimpleNamespace(messages=_StubMessages(made_up)))
    assert judge_correct(llm, "q", "ref", "the answer")["correct"] is None  # inconclusive

    ok = json.dumps({"faithful": True, "unsupported": [], "evidence": ["pallets are blue"]})
    llm = AnthropicLLM(client=SimpleNamespace(messages=_StubMessages(ok)))
    assert judge_faithful(llm, "Pallets are blue.", ["Our pallets are blue."])["faithful"] is True


@pytest.mark.skipif(
    not (HAS_ST and os.environ.get("RAGNOSTIC_TEST_MODELS")),
    reason="needs the [models] extra and RAGNOSTIC_TEST_MODELS=1 (downloads weights)",
)
def test_real_embedder_and_cross_encoder(tmp_path) -> None:
    from ragnostic.cache import StageCache
    from ragnostic.corpus import load_corpus
    from ragnostic.dataset.io import read_qa
    from ragnostic.models import PipelineConfig
    from ragnostic.pipeline.engine import Engine
    from ragnostic.runner import Runner

    corpus = load_corpus(ROOT / "demo" / "corpus")
    items = read_qa(ROOT / "demo" / "qa.jsonl", corpus)[:10]
    cfg = PipelineConfig(
        embedder=EmbedderConfig.model_validate("st:sentence-transformers/all-MiniLM-L6-v2"),
        reranker="cross_encoder:cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    run = Runner(Engine(corpus, items, StageCache(tmp_path))).run(cfg)
    assert run.aggregates["recall@5"].mean > 0
