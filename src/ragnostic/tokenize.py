"""Approximate token counting and word tokenisation.

The token counter is deliberately simple (see D-008): one token per word-run or per
punctuation character. It needs no download and is deterministic, which is all we need
to compare context sizes between configurations.
"""

from __future__ import annotations

import re

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
WORD_RE = re.compile(r"\w+")

STOPWORDS: frozenset[str] = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "over",
        "per",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "up",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "within",
        "would",
        "you",
        "your",
        "i",
        "me",
        "my",
        "he",
        "she",
        "his",
        "her",
        "about",
        "after",
        "before",
        "all",
        "any",
        "also",
        "each",
        "other",
        "more",
        "most",
        "only",
        "own",
        "same",
        "some",
        "very",
        "just",
    ]
)


def count_tokens(text: str) -> int:
    """Approximate token count: word runs plus individual punctuation characters."""
    return len(TOKEN_RE.findall(text))


def words(text: str) -> list[str]:
    """Lower-cased word tokens (used by BM25 and overlap measures)."""
    return [w.lower() for w in WORD_RE.findall(text)]


def content_words(text: str) -> list[str]:
    """Lower-cased word tokens with stopwords and single characters removed."""
    return [w for w in words(text) if w not in STOPWORDS and len(w) > 1]
