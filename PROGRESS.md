# Progress

## Milestones

- [x] M0 Scaffold
- [x] M1 Models, corpus loader, tokeniser, LLM layer (fake + Anthropic + SQLite cache)

## Blocked

(nothing)

## Log

- M0: uv project, ruff, pytest, Typer CLI skeleton, Makefile (delegates to `ragnostic demo`), DECISIONS seeded.
- M1: Pydantic models (spans validated, chunk ids encode offsets), corpus loader (LF-normalised), regex tokeniser, text utils (sentence spans, token F1, whitespace-tolerant quote finder), LLM protocol with deterministic FakeLLM, Anthropic client and SQLite cache.
