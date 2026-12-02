import ast

import pytest

from ragnostic.export import to_langchain, to_llamaindex
from ragnostic.models import PipelineConfig

CONFIGS = [
    PipelineConfig(),
    PipelineConfig(retriever={"type": "hybrid", "fusion": "alpha", "alpha": 0.3}, top_k=8),
    PipelineConfig(chunker={"type": "markdown_heading", "size": 600}, retriever="bm25"),
    PipelineConfig(
        chunker={"type": "sentence", "size": 5, "overlap": 1},
        reranker={"type": "mmr", "lambda": 0.5},
    ),
    PipelineConfig(
        embedder="st:BAAI/bge-small-en-v1.5",
        reranker="cross_encoder:cross-encoder/ms-marco-MiniLM-L-6-v2",
    ),
]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.short_label())
def test_snippets_are_valid_python(cfg: PipelineConfig) -> None:
    for render in (to_langchain, to_llamaindex):
        code = render(cfg)
        ast.parse(code)
        assert cfg.config_hash() in code


def test_alpha_weights_in_langchain() -> None:
    code = to_langchain(
        PipelineConfig(retriever={"type": "hybrid", "fusion": "alpha", "alpha": 0.3})
    )
    assert "weights=[0.3, 0.7]" in code and "min-max" in code
