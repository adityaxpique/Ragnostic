"""Content-addressed stage cache under ``.ragnostic/cache/``.

Each stage's key is ``sha256(upstream key + stage params + CODE_VERSION)``; the first key
includes the corpus hash. Entries are directories holding plain files (JSON, JSONL, .npy),
so they are easy to inspect. A small in-memory layer avoids re-reading files within a
process (a search re-uses the same chunk sets hundreds of times).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from ragnostic import CODE_VERSION

T = TypeVar("T")

DEFAULT_ROOT = Path(".ragnostic") / "cache"


def stage_key(upstream: str, stage: str, params: Any) -> str:
    blob = json.dumps(
        {"upstream": upstream, "stage": stage, "params": params, "code": CODE_VERSION},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


class StageCache:
    def __init__(self, root: str | Path = DEFAULT_ROOT, persist: bool = True) -> None:
        self.root = Path(root)
        self.persist = persist
        self.hits: Counter[str] = Counter()
        self.misses: Counter[str] = Counter()
        self._memory: dict[tuple[str, str], Any] = {}

    def entry_dir(self, stage: str, key: str) -> Path:
        return self.root / stage / key[:2] / key

    def get_or_compute(
        self,
        stage: str,
        key: str,
        compute: Callable[[], T],
        save: Callable[[T, Path], None],
        load: Callable[[Path], T],
    ) -> T:
        """Return the cached value for (stage, key), computing and storing it on a miss."""
        mem_key = (stage, key)
        if mem_key in self._memory:
            self.hits[stage] += 1
            return self._memory[mem_key]
        path = self.entry_dir(stage, key)
        done = path / ".complete"
        if self.persist and done.exists():
            value = load(path)
            self.hits[stage] += 1
        else:
            value = compute()
            self.misses[stage] += 1
            if self.persist:
                # Write the files, then the `.complete` marker last: an interrupted write
                # leaves no marker and is simply recomputed. (No directory rename: Windows
                # refuses renames while an indexer or antivirus holds a handle.)
                if path.exists():
                    shutil.rmtree(path, ignore_errors=True)
                path.mkdir(parents=True, exist_ok=True)
                save(value, path)
                done.write_text("ok")
        self._memory[mem_key] = value
        return value

    def reset_counters(self) -> None:
        self.hits.clear()
        self.misses.clear()

    def forget_memory(self) -> None:
        self._memory.clear()

    def stats(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        if not self.root.exists():
            return out
        for stage_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            entries = [p for p in stage_dir.glob("*/*") if p.is_dir()]
            size = sum(f.stat().st_size for e in entries for f in e.rglob("*") if f.is_file())
            out[stage_dir.name] = {"entries": len(entries), "bytes": size}
        return out

    def clear(self) -> int:
        n = sum(v["entries"] for v in self.stats().values())
        if self.root.exists():
            shutil.rmtree(self.root)
        self._memory.clear()
        return n


# ---------------------------------------------------------------------- small IO helpers


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
