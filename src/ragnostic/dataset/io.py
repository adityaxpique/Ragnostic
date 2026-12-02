"""Read and write QA datasets as JSONL; validate spans against the corpus on load."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from ragnostic.corpus import Corpus
from ragnostic.models import QAItem, SpanError


def read_qa(path: str | Path, corpus: Corpus | None = None) -> list[QAItem]:
    items: list[QAItem] = []
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            item = QAItem.model_validate_json(line)
            if corpus is not None:
                for span in item.gold_spans:
                    try:
                        span.verify(corpus.docs)
                    except SpanError as exc:
                        raise SpanError(f"{path}:{lineno} ({item.id}): {exc}") from exc
            items.append(item)
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate QA ids")
    return items


def write_qa(path: str | Path, items: Iterable[QAItem]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for item in items:
            f.write(item.model_dump_json(exclude_defaults=False) + "\n")


def dataset_hash(items: Iterable[QAItem]) -> str:
    """Hash of everything that affects scoring (not review flags or metadata)."""
    h = hashlib.sha256()
    for item in items:
        blob = {
            "id": item.id,
            "q": item.question,
            "t": item.qtype,
            "s": [(s.doc_id, s.start, s.end) for s in item.gold_spans],
            "a": item.reference_answer,
        }
        h.update(json.dumps(blob, sort_keys=True).encode())
    return h.hexdigest()[:16]
