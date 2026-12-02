"""Text embedders: a deterministic offline hash embedder and sentence-transformers (extra)."""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from typing import Protocol

import numpy as np

from ragnostic.llm.base import LLMUnavailable
from ragnostic.models import EmbedderConfig

_WS = re.compile(r"\s+")
_WORD = re.compile(r"\w+")


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Signed hashing trick over character 3-5-grams plus word unigrams (see D-005).

    Each feature is hashed with CRC32: the low bits pick a dimension, one high bit picks
    the sign (so collisions cancel out on average instead of piling up). Counts are
    sublinearly scaled (1 + ln tf) and the vector is L2-normalised.
    """

    def __init__(self, dim: int = 1024, ngram_range: tuple[int, int] = (3, 5)) -> None:
        self.dim = dim
        self.ngram_range = ngram_range
        self._memo: dict[str, tuple[int, float]] = {}

    def _slot(self, feature: str) -> tuple[int, float]:
        slot = self._memo.get(feature)
        if slot is None:
            h = zlib.crc32(feature.encode("utf-8"))
            slot = (h % self.dim, 1.0 if (h >> 31) & 1 else -1.0)
            self._memo[feature] = slot
        return slot

    def _features(self, text: str) -> Counter[str]:
        norm = " " + _WS.sub(" ", text.lower()).strip() + " "
        feats: Counter[str] = Counter()
        lo, hi = self.ngram_range
        for n in range(lo, hi + 1):
            for i in range(len(norm) - n + 1):
                feats["c:" + norm[i : i + n]] += 1
        for w in _WORD.findall(norm):
            feats["w:" + w] += 2  # words count double: they carry more meaning than n-grams
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat, tf in self._features(text).items():
                idx, sign = self._slot(feat)
                out[row, idx] += sign * (1.0 + math.log(tf))
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class SentenceTransformerEmbedder:
    def __init__(self, model: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise LLMUnavailable(
                f"Embedder 'st:{model}' needs sentence-transformers. "
                "Install it with: uv sync --extra models"
            ) from exc
        self.model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


_EMBEDDERS: dict[str, Embedder] = {}


def get_embedder(cfg: EmbedderConfig) -> Embedder:
    key = f"{cfg.type}:{cfg.model}:{cfg.dim}"
    if key not in _EMBEDDERS:
        if cfg.type == "hash":
            _EMBEDDERS[key] = HashEmbedder(cfg.dim)
        elif cfg.type == "st":
            _EMBEDDERS[key] = SentenceTransformerEmbedder(cfg.model or "")
        else:
            raise ValueError(f"unknown embedder {cfg.type!r}")
    return _EMBEDDERS[key]
