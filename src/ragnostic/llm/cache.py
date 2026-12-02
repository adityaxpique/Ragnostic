"""SQLite response cache for real LLM calls (keyed on everything that affects output)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from ragnostic.llm.base import LLMClient, LLMRequest


class CachedLLM:
    def __init__(self, inner: LLMClient, path: str | Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.calls = 0  # real (uncached) calls
        self.hits = 0
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.execute("CREATE TABLE IF NOT EXISTS llm (key TEXT PRIMARY KEY, value TEXT)")

    @staticmethod
    def key(name: str, request: LLMRequest) -> str:
        blob = json.dumps(
            {
                "client": name,
                "model": request.model,
                "system": request.system,
                "prompt": request.prompt,
                "schema": request.json_schema,
                "max_tokens": request.max_tokens,
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    def complete(self, request: LLMRequest) -> str:
        k = self.key(self.name, request)
        row = self._db.execute("SELECT value FROM llm WHERE key = ?", (k,)).fetchone()
        if row is not None:
            self.hits += 1
            return row[0]
        value = self.inner.complete(request)
        self.calls += 1
        self._db.execute("INSERT OR REPLACE INTO llm VALUES (?, ?)", (k, value))
        self._db.commit()
        return value
