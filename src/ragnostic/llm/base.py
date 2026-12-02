"""LLM protocol shared by the real Anthropic client and the deterministic fake.

Every call is an :class:`LLMRequest` with a ``task`` name. The real client only uses
``system``/``prompt``; the fake uses ``task`` and the structured ``payload`` to compute
a deterministic heuristic answer. That way offline mode exercises exactly the same
calling code (parsing, span grounding, filters) as the real thing.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class LLMUnavailable(RuntimeError):
    """Raised when a configuration needs an LLM backend that isn't installed/configured."""


class LLMRequest(BaseModel):
    task: str
    system: str
    prompt: str
    payload: dict[str, Any] = Field(default_factory=dict)
    model: str = ""
    max_tokens: int = 1024
    json_schema: dict[str, Any] | None = None


@runtime_checkable
class LLMClient(Protocol):
    name: str
    calls: int

    def complete(self, request: LLMRequest) -> str: ...


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating code fences or prose around it."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_OBJECT.search(text)
        if not match:
            raise ValueError(f"no JSON object in LLM output: {text[:200]!r}") from None
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def complete_json(client: LLMClient, request: LLMRequest) -> dict[str, Any]:
    return parse_json(client.complete(request))
