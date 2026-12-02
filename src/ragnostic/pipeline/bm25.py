"""Okapi BM25 (k1=1.5, b=0.75), written out in full so it can be explained line by line.

score(q, d) = sum over query terms t of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
with the non-negative idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5)).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from ragnostic.tokenize import STOPWORDS, words


def bm25_tokens(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOPWORDS]


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n_docs = 0
        self.avgdl = 0.0
        self.doc_len = np.zeros(0)
        self.idf: dict[str, float] = {}
        # term -> (doc indices, term frequencies)
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, docs: list[list[str]]) -> BM25:
        self.n_docs = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if len(docs) else 0.0
        postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                postings.setdefault(term, []).append((i, tf))
        self.postings = {
            t: (np.array([i for i, _ in p]), np.array([tf for _, tf in p], dtype=np.float64))
            for t, p in postings.items()
        }
        self.idf = {
            t: math.log(1 + (self.n_docs - len(p[0]) + 0.5) / (len(p[0]) + 0.5))
            for t, p in self.postings.items()
        }
        return self

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(self.n_docs)
        if self.n_docs == 0:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / (self.avgdl or 1.0))
        for term in query:  # repeated query terms count repeatedly, as in Okapi BM25
            if term not in self.postings:
                continue
            idx, tf = self.postings[term]
            out[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[idx])
        return out

    # -- serialisation (cached as JSON) ---------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "doc_len": self.doc_len.tolist(),
            "postings": {t: [i.tolist(), tf.tolist()] for t, (i, tf) in self.postings.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BM25:
        bm = cls(d["k1"], d["b"])
        bm.doc_len = np.array(d["doc_len"], dtype=np.float64)
        bm.n_docs = len(bm.doc_len)
        bm.avgdl = float(bm.doc_len.mean()) if bm.n_docs else 0.0
        bm.postings = {
            t: (np.array(i, dtype=np.int64), np.array(tf, dtype=np.float64))
            for t, (i, tf) in d["postings"].items()
        }
        bm.idf = {
            t: math.log(1 + (bm.n_docs - len(p[0]) + 0.5) / (len(p[0]) + 0.5))
            for t, p in bm.postings.items()
        }
        return bm
