"""Load a folder of markdown / text documents with stable ids and content hashes."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from ragnostic.models import Doc

SUFFIXES = (".md", ".markdown", ".txt")


def slugify(path: str) -> str:
    """`policies/Refund Policy.md` -> `policies-refund-policy`."""
    stem = re.sub(r"\.(md|markdown|txt)$", "", path, flags=re.IGNORECASE)
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    return slug or "doc"


def normalise_newlines(text: str) -> str:
    """Offsets are defined on LF text so they survive git's CRLF conversion on Windows."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Corpus:
    docs: Mapping[str, Doc]
    root: str

    @property
    def hash(self) -> str:
        h = hashlib.sha256()
        for doc_id in sorted(self.docs):
            h.update(f"{doc_id}:{self.docs[doc_id].sha256}\n".encode())
        return h.hexdigest()[:16]

    def __iter__(self) -> Iterator[Doc]:
        return iter(self.docs[k] for k in sorted(self.docs))

    def __len__(self) -> int:
        return len(self.docs)

    def __getitem__(self, doc_id: str) -> Doc:
        return self.docs[doc_id]


def load_corpus(root: str | Path) -> Corpus:
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {root_path}")
    docs: dict[str, Doc] = {}
    for path in sorted(root_path.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUFFIXES:
            continue
        rel = path.relative_to(root_path).as_posix()
        text = normalise_newlines(path.read_text(encoding="utf-8"))
        doc_id = slugify(rel)
        if doc_id in docs:
            raise ValueError(f"two files map to the same doc_id {doc_id!r}")
        docs[doc_id] = Doc(doc_id=doc_id, path=rel, text=text, sha256=sha256_text(text))
    if not docs:
        raise ValueError(f"no .md/.txt documents found under {root_path}")
    return Corpus(docs=docs, root=str(root_path))


def docs_from_texts(texts: Mapping[str, str]) -> Corpus:
    """Build an in-memory corpus (handy for tests)."""
    docs = {
        k: Doc(doc_id=k, path=f"{k}.md", text=normalise_newlines(v), sha256=sha256_text(v))
        for k, v in texts.items()
    }
    return Corpus(docs=docs, root="<memory>")
