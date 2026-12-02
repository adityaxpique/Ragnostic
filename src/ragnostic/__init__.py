"""Ragnostic: diagnose why a RAG pipeline fails, prescribe the fix, prove it."""

__version__ = "0.1.0"

# Bumped whenever a stage's output for the same inputs could change. It is part of
# every cache key, so old cache entries are never reused across behaviour changes.
CODE_VERSION = "2026.12.1"
