"""LLM backends: deterministic fake (offline) and Claude (optional extra)."""

from __future__ import annotations

from pathlib import Path

from ragnostic.llm.base import LLMClient, LLMRequest, LLMUnavailable, complete_json
from ragnostic.llm.fake import FakeLLM

__all__ = ["LLMClient", "LLMRequest", "LLMUnavailable", "FakeLLM", "complete_json", "get_llm"]


def get_llm(kind: str, model: str | None = None, cache_dir: str | Path = ".ragnostic") -> LLMClient:
    """Return an LLM client. ``kind`` is ``fake`` or ``anthropic``."""
    if kind == "fake":
        return FakeLLM()
    if kind == "anthropic":
        from ragnostic.llm.anthropic_client import DEFAULT_MODEL, AnthropicLLM
        from ragnostic.llm.cache import CachedLLM

        return CachedLLM(AnthropicLLM(model or DEFAULT_MODEL), Path(cache_dir) / "llm_cache.sqlite")
    raise LLMUnavailable(f"unknown LLM kind {kind!r} (expected 'fake' or 'anthropic')")
