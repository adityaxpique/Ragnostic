"""Claude client behind the LLMClient protocol (needs the `[llm]` extra)."""

from __future__ import annotations

from typing import Any

from ragnostic.llm.base import LLMRequest, LLMUnavailable

DEFAULT_MODEL = "claude-haiku-5-5"  # generation and answering
DEFAULT_JUDGE_MODEL = "claude-sonnet-5-5"  # judging


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, model: str = DEFAULT_MODEL, client: Any | None = None) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on the extra
                raise LLMUnavailable(
                    "This config needs Claude, but the `anthropic` package is not installed. "
                    "Install it with: uv sync --extra llm"
                ) from exc
            client = anthropic.Anthropic()
        self._client = client
        self.model = model
        self.calls = 0

    def complete(self, request: LLMRequest) -> str:
        kwargs: dict[str, Any] = {
            "model": request.model or self.model,
            "max_tokens": request.max_tokens,
            "system": request.system,
            "messages": [{"role": "user", "content": request.prompt}],
            # Short, well-specified tasks: low effort keeps them fast and cheap.
            "output_config": {"effort": "low"},
        }
        if request.json_schema is not None:
            kwargs["output_config"]["format"] = {
                "type": "json_schema",
                "schema": request.json_schema,
            }
        response = self._client.messages.create(**kwargs)
        self.calls += 1
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined the {request.task!r} request")
        return "".join(b.text for b in response.content if b.type == "text")
