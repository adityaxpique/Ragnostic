# Progress

## Milestones

- [x] M0 Scaffold
- [x] M1 Models, corpus loader, tokeniser, LLM layer (fake + Anthropic + SQLite cache)
- [x] M2 Demo corpus (26 docs) + chunkers with offset invariants
- [x] M3 Hash embedder, BM25, retrievers, MMR, packer, fake generator, engine + cache
- [x] M4 Dataset generation (fake) + filters + span verification + health + review UI; demo/qa.jsonl
- [x] M5 Relevance + metrics + judge (fake)
- [x] M6 Attribution + `diagnose`
- [x] M7 Stats (bootstrap, paired tests, Holm, MDE)
- [x] M8 Search (halving + Pareto)
- [x] M9 Prescribe + HTML report (inline SVG, per-question explorer) + JSON/CSV

## Blocked

(nothing)

## Log

- M0: uv project, ruff, pytest, Typer CLI skeleton, Makefile (delegates to `ragnostic demo`), DECISIONS seeded.
- M1: Pydantic models (spans validated, chunk ids encode offsets), corpus loader (LF-normalised), regex tokeniser, text utils (sentence spans, token F1, whitespace-tolerant quote finder), LLM protocol with deterministic FakeLLM, Anthropic client and SQLite cache.
- M2: 26-doc Northwind handbook (46k chars; tables, numbered procedures, regional variants). Four chunkers, range-based so offsets are exact; 29 property tests over all docs.
- M3: content-addressed StageCache (disk + memory), HashEmbedder (CRC32 signed hashing), own BM25, dense/bm25/hybrid (RRF, alpha) retrieval, MMR, packer, fake/Claude generator, Engine. Cache test: changing only the reranker -> 0 chunk/embed/index/retrieve misses.
- M4: span-grounded generation (single / multi-hop via BM25 partner passages / unanswerable with top-20 + yes/no verification), answerability filter via judge, Jaccard dedupe, lexical-overlap difficulty, health (coverage, span lengths, MDE), Rich review loop. demo/qa.jsonl: 80 items (48/16/16), 26/26 docs covered, 17% easy.
- M5: span-overlap relevance (graded; contains-or->=min_overlap), hit/recall@{1,3,5} on the final top-k, recall@ctx, MRR, graded nDCG@5, context precision, span coverage, tokens, latency; judges with evidence-substring verification.
- M6: ordered attribution (SPLIT > NOT_RETRIEVED > RANKED_OUT > TRUNCATED > OK, generation refinements, abstention causes), Runner, `run` / `diagnose [--cause]` / `compare`. Baseline diagnosis on the demo: RETRIEVAL_OK 39, RANKED_OUT 18, NOT_RETRIEVED 4, TRUNCATED 3, N/A 16 (unanswerable, no generator); recall@5 0.688 [0.586, 0.789].
- M7: seeded percentile bootstrap, paired bootstrap of differences, sign-flip permutation test, Holm, MDE (normal approximation). 86 tests passing.
- M8: space expansion (list leaves, alternatives, exclude rules, dedupe by hash), nested stratified subsets, successive halving (290 -> 97 -> 33 configs at 30/60/100%), constrained or weighted objective, Pareto on (recall@5, tokens, p95 latency), Holm across finalists, prescription. Demo search: ~29s offline. Prescription: retriever dense -> hybrid (alpha 0.3) and context budget 600 -> 800: recall@5 +25.8 pts (95% CI +14.8 to +37.5, Holm p<0.01), RANKED_OUT 22% -> 5%, context tokens +18%.
- M9: single-file report (prescription box, health + MDE, CI-whisker leaderboard, Pareto scatter, failure stacked bars, halving log, filterable per-question explorer with gold-overlap highlighting, methodology) in light and dark themes; results.json + per_question.csv; `report`, `init`, `demo` commands. `ragnostic demo offline` runs everything in ~13 s. End-to-end CLI test added (99 tests).
