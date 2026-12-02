# Progress

## Milestones

- [x] M0 Scaffold
- [x] M1 Models, corpus loader, tokeniser, LLM layer (fake + Anthropic + SQLite cache)
- [x] M2 Demo corpus (26 docs) + chunkers with offset invariants
- [x] M3 Hash embedder, BM25, retrievers, MMR, packer, fake generator, engine + cache

## Blocked

(nothing)

## Log

- M0: uv project, ruff, pytest, Typer CLI skeleton, Makefile (delegates to `ragnostic demo`), DECISIONS seeded.
- M1: Pydantic models (spans validated, chunk ids encode offsets), corpus loader (LF-normalised), regex tokeniser, text utils (sentence spans, token F1, whitespace-tolerant quote finder), LLM protocol with deterministic FakeLLM, Anthropic client and SQLite cache.
- M2: 26-doc Northwind handbook (46k chars; tables, numbered procedures, regional variants). Four chunkers, range-based so offsets are exact; 29 property tests over all docs.
- M3: content-addressed StageCache (disk + memory), HashEmbedder (CRC32 signed hashing), own BM25, dense/bm25/hybrid (RRF, alpha) retrieval, MMR, packer, fake/Claude generator, Engine. Cache test: changing only the reranker -> 0 chunk/embed/index/retrieve misses.
