# Progress

## Morning summary

**Status: M0–M11 done, plus one stretch item (LangChain/LlamaIndex export). 111 tests pass offline with no network, no key and no extras (1 opt-in real-model test skipped); ruff clean. Everything is pushed to `origin/main`.**

### How to run the demo

```bash
uv sync
make demo-offline                      # or: uv run ragnostic demo offline   (no make on Windows)
# -> reports/demo/report.html, results.json, per_question.csv   (~15 s)
```

### Headline demo prescription (offline: hash embedder + BM25 + MMR)

Baseline = Cenra-like config (recursive 700/200, dense only, top-6, no reranker, 600-token budget): **recall@5 0.69 (95% CI 0.59–0.79)**; failures RANKED_OUT 22%, NOT_RETRIEVED 5%, TRUNCATED 4%.

> Change retriever dense → hybrid (alpha 0.3) and context budget 600 → 800: **recall@5 +25.8 pts (95% CI +14.8 to +37.5, p<0.01 Holm-adjusted), RANKED_OUT failures 22% → 5%, context tokens +18%.** 23 questions fixed, 2 newly broken. MDE at n=64 answerable: ±20.9 pts.

With real models (`make demo-models`, verified on this machine; this run predates the deterministic tie-break in D-039, so a rerun may pick a different config among exact ties, with the same recall@5):

> Change chunker recursive 700/200 → heading chunks (max 600), embedder hash → BAAI/bge-small-en-v1.5, retriever dense → hybrid (RRF) and context budget 600 → 800: **recall@5 +27.3 pts (95% CI +17.2 to +39.1, p<0.01 Holm-adjusted), RANKED_OUT 22% → 2%, context tokens −35%.**

### What works

- Full CLI: `init`, `dataset generate|review|health`, `run`, `diagnose [--cause]`, `compare`, `search [--budget-configs]`, `recommend`, `report [--open]`, `export --format langchain|llamaindex`, `cache stats|clear`, `demo offline|models|llm`.
- Span-level gold labels validated on load; four offset-exact chunkers; content-addressed stage cache (reranker-only changes reuse chunk/embed/index/retrieve, tested).
- Deterministic attribution with a test per cause and for precedence; bootstrap CIs, paired permutation tests, Holm, MDE (all unit-tested against known cases).
- Successive halving 290 → 97 → 33 configs; Pareto frontier; prescription with config diff, deltas + CIs, failure-mode shift, cost deltas, fixed/broken ids, paste-ready YAML.
- Single-file offline HTML report (inline SVG, light + dark, filterable per-question explorer), checked visually via headless Edge screenshots.
- `[models]` extra verified live (sentence-transformers embedders + cross-encoder). `[llm]` (Claude) is wired and tested with a stubbed client.

### What doesn't / caveats

- **`demo llm` was not run against the real API**: no `ANTHROPIC_API_KEY` on this machine. Request shape, structured outputs, refusal handling and evidence verification are covered by stub tests; the first real run should be watched.
- `demo models` takes ~12 min on this CPU laptop once weights are downloaded (the cross-encoder dominates); the first run took 27 min including downloads and a 50-candidate rerank pool, since cut to 20.
- The offline question writer is template-based; its questions read stiltedly (by design: deterministic and valid, not pretty). `dataset generate --llm anthropic` produces natural ones.
- SPLIT never fires on the demo baseline (demo spans are short relative to 700-char chunks); it is exercised by tests and shows up with small chunks.
- p-values for the selected winner are optimistic because halving screens on the same questions (documented in the report and D-030).

### Top 3 next steps

1. Run `make demo-llm` with a key and review generation-level causes (IGNORED_CONTEXT, FALSE_ABSTAIN) on real answers; then regenerate `demo/qa.jsonl` with Claude and spot-review it with `dataset review`.
2. Add a held-out confirmation split to `search` so the recommended config's p-value is computed on questions the screening rounds never saw.
3. BEIR loader + SciFact sanity check, and `import-pledge` (needs Pledge's results format).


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
- [x] M10 Optional extras (sentence-transformers, cross-encoder, Claude), skipped cleanly when unavailable
- [x] M11 README
- [x] Stretch: LangChain / LlamaIndex snippet export
- [ ] Stretch: BEIR loader, import-pledge, Bayesian search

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
- M10: lazy imports with actionable errors + CLI entrypoint that prints them without a traceback; demo/space-models.yaml, demo/baseline-llm.yaml, demo/space-llm.yaml; stub-client tests for the Claude path. Models demo verified live (first run 27 min with a 50-candidate cross-encoder pool and model downloads; pool reduced to 20).
- M11: README with pitch, quickstart, demo results, span diagram, taxonomy + fix hints, statistics/MDE, BYO pipeline, comparisons, Pledge, roadmap.
- Stretch: `ragnostic export` for LangChain / LlamaIndex with explicit approximation comments.
