# Decisions

Every non-trivial design decision, in the order it was made. Format: context, options, decision, why, and when to revisit.

---

## D-001: Span-level gold labels instead of chunk ids
- Milestone: M0 (from the brief)
- Context: A QA set must stay valid while we compare chunkers. Chunk ids change whenever chunk size, overlap or strategy changes.
- Options considered: (a) gold = chunk ids from one reference chunking; (b) gold = document ids; (c) gold = character spans `(doc_id, start, end)`.
- Decision: (c). Every gold answer is a character span into the original document text, with `doc.text[start:end] == span.text` checked on load.
- Why: Spans are independent of chunking, so one dataset can score any number of chunkers fairly. Doc-level gold is too coarse (a 5,000-char doc "hit" says nothing about whether the answer was in the retrieved chunk). Trade-off: relevance becomes a graded overlap computation instead of set membership, and we need a threshold (`min_overlap`).
- Revisit if: the corpus has heavy preprocessing (PDF → text) where offsets into raw text aren't stable; then anchor spans to the parsed text and version the parser.

## D-002: Deterministic, ordered failure attribution
- Milestone: M0 (from the brief)
- Context: For each failed question we want exactly one primary cause so that cause distributions sum to 100% and can be compared across configs.
- Options considered: (a) multi-label causes; (b) LLM-judged causes; (c) a fixed precedence order of deterministic checks.
- Decision: (c) SPLIT → NOT_RETRIEVED → RANKED_OUT → TRUNCATED → RETRIEVAL_OK, refined by generation outcomes.
- Why: The order follows the pipeline: if no chunk can ever be relevant (SPLIT), retrieval is irrelevant; if nothing relevant was in the pool, ranking is irrelevant; and so on. It's reproducible, cheap, and explainable. Trade-off: a question that is both SPLIT and would have been ranked out only reports SPLIT. Per-span causes are recorded for multi-hop to keep the detail.
- Revisit if: users want "contributing causes" in addition to the primary one.

## D-003: Write our own BM25
- Milestone: M0 (from the brief)
- Context: We need a lexical retriever that works offline.
- Options considered: `rank_bm25`, `bm25s`, Elasticsearch/OpenSearch, our own.
- Decision: Own Okapi BM25 (k1=1.5, b=0.75), ~60 lines, numpy-vectorised scoring over a sparse posting dict.
- Why: Deterministic, no dependency, trivially cacheable as JSON stats, and easy to explain. Corpus sizes here are small (hundreds to low thousands of chunks).
- Revisit if: corpora grow past ~100k chunks; switch to `bm25s` (sparse matrix) behind the same interface.

## D-004: numpy brute-force cosine search instead of FAISS / a vector database
- Milestone: M0 (from the brief)
- Context: Dense retrieval needs nearest-neighbour search.
- Options considered: FAISS, hnswlib, Chroma/Qdrant, brute force with numpy.
- Decision: Brute force: L2-normalised embeddings, one matrix multiply per batch of questions.
- Why: Exact results (approximate NN would add its own recall error and confound the diagnosis), no install friction on Windows/macOS, and at ~1k chunks × 80 questions it's a few milliseconds. Trade-off: O(N) per query, does not scale to millions.
- Revisit if: a user corpus exceeds ~200k chunks; then add an optional FAISS-flat index (still exact).

## D-005: Hash embedder as the offline default
- Milestone: M0 (from the brief)
- Context: The core must run with no model downloads, but dense retrieval should behave differently from BM25 so hybrid search is meaningful.
- Options considered: TF-IDF + SVD (LSA), random projections of BM25 vectors, hashed n-gram features.
- Decision: Signed hashing trick over character 3–5-grams plus word unigrams into 1024 dims, L2-normalised.
- Why: Deterministic, no fitting step (so it's independent of corpus statistics and cacheable per chunk), and char n-grams give fuzzy/morphological matching that BM25 lacks ("refunds" ~ "refund"). Trade-off: it has no semantics; synonyms don't match. That's acceptable because the point offline is to exercise the machinery and show that different retrievers fail differently.
- Revisit if: never for offline mode; real users should use `st:<model>`.

## D-006: Successive halving instead of a full grid
- Milestone: M0 (from the brief)
- Context: The demo space is 100–200 configs; full evaluation of each on every question wastes time on obviously bad configs.
- Options considered: full grid, random search, Bayesian optimisation (Optuna), successive halving.
- Decision: Successive halving: 30% of questions → keep top ⅓ → 60% → keep top ⅓ → 100%. Baseline always 100%.
- Why: Simple, parallel-friendly, no surrogate model to explain, and works well because retrieval metrics are cheap to estimate on a subset. Trade-off: a config that is only good on a minority question type can be dropped early; the stratified subsample (by qtype) reduces that risk.
- Revisit if: spaces get large (>1,000 configs) or contain continuous parameters → Bayesian search.

## D-007: Paired permutation test + Holm–Bonferroni
- Milestone: M0 (from the brief)
- Context: We compare many configs to one baseline on the same questions.
- Options considered: unpaired t-tests, paired t-test, Wilcoxon signed-rank, paired permutation test; Bonferroni, Holm, Benjamini–Hochberg.
- Decision: Paired permutation test (random sign flips of per-question differences, 5,000 permutations) for p-values; paired bootstrap for CIs; Holm–Bonferroni across all configs vs baseline.
- Why: Per-question metrics are bounded and often binary (hit@k), so normality assumptions are poor; the permutation test is exact in spirit and assumption-light. Pairing removes between-question variance, which dominates. Holm controls family-wise error and is uniformly more powerful than Bonferroni. Trade-off: FWER control is conservative with 100+ comparisons; only finalists (fully evaluated configs) are compared, which keeps the family small.
- Revisit if: users want FDR control for exploratory work (BH).

## D-008: Approximate regex tokeniser
- Milestone: M0 (from the brief)
- Context: Context budgets and costs are measured in tokens.
- Options considered: tiktoken, a HF tokenizer, a regex approximation.
- Decision: `len(re.findall(r"\w+|[^\w\s]", text))`.
- Why: No download, deterministic, fast. It overestimates slightly vs BPE for punctuation-heavy text and underestimates for long rare words; for relative comparisons between configs that's fine. Documented as an approximation in the report.
- Revisit if: absolute cost numbers matter; plug a real tokenizer behind the same function.

## D-009: Inline SVG charts generated in Python
- Milestone: M0 (from the brief)
- Context: The report must be one file and open offline.
- Options considered: matplotlib PNGs (base64), Plotly/Vega with CDN, inline SVG.
- Decision: Hand-written SVG helpers (bar, stacked bar, scatter, CI whiskers).
- Why: Zero dependencies, crisp at any zoom, tiny files, and fully offline. Trade-off: no interactivity beyond `<title>` tooltips; we write a little more code.
- Revisit if: charts become complex enough to justify a dependency.

## D-010: Repository layout: project at repo root, `main` branch
- Milestone: M0
- Context: The brief shows a `ragnostic/` folder containing `pyproject.toml`; the git repo already exists at the project folder and was on an unborn `master` branch.
- Options considered: nest the project in `ragnostic/`; put it at the repo root.
- Decision: Repo root is the project root. Switched the unborn branch to `main` (no history rewritten—there were no commits) because the brief says to push `main`.
- Why: A nested folder adds a pointless `cd` to every instruction.
- Revisit if: the repo becomes a monorepo.

## D-011: `make` targets delegate to a `ragnostic demo` command
- Milestone: M0
- Context: The dev machine is Windows without `make`; the brief wants `make demo-offline` etc.
- Options considered: Python scripts in `scripts/`; shell scripts; a CLI subcommand.
- Decision: `ragnostic demo offline|models|llm` implements the demo; the Makefile is a thin wrapper.
- Why: Works identically with or without `make`, and the demo logic is testable Python.
- Revisit if: never.

## D-012: Offsets are defined on LF-normalised text
- Milestone: M1
- Context: Gold spans are character offsets. Git on Windows can check files out with CRLF line endings, which would shift every offset after the first line.
- Options considered: store offsets into raw bytes; forbid CRLF; normalise on load.
- Decision: The loader converts `\r\n`/`\r` to `\n` before hashing and indexing, and `.gitattributes` forces LF for the repo.
- Why: Belt and braces. A dataset labelled on macOS must validate on Windows and vice versa. Trade-off: offsets don't index the raw file bytes on a CRLF checkout, only the loaded text.
- Revisit if: we ingest binary formats where "text" is a parser output (then version the parser instead).

## D-013: Chunk ids encode offsets (`doc_id#start-end`)
- Milestone: M1
- Context: Traces, reports and the per-question explorer need to show what a retrieved chunk contained, for any config, long after the run.
- Options considered: opaque ids + a stored chunk table per run; offset-encoding ids.
- Decision: `chunk_id = f"{doc_id}#{start}-{end}"`.
- Why: Any chunk can be reconstructed from the corpus and its id, so relevance can be computed and displayed without loading the chunk cache. Ids are naturally unique within one chunking. Trade-off: ids are longer; two chunkers producing the same range share an id (which is correct—they are the same text).
- Revisit if: chunk text ever stops being a pure substring of the doc (e.g. header prefixes inside chunk text; we keep headers in a separate field for exactly this reason).

## D-014: One LLM protocol with task-tagged requests; the fake dispatches on the task
- Milestone: M1
- Context: Offline mode needs an LLM stand-in for dataset generation, answering and judging, and it must exercise the same code paths as Claude.
- Options considered: separate "fake generator"/"fake judge" classes outside the LLM layer; a fake that pattern-matches prompts; task-tagged requests with structured payloads.
- Decision: `LLMRequest(task, system, prompt, payload)`. Claude reads the prompt; the `FakeLLM` reads `task` + `payload` and runs a deterministic heuristic.
- Why: Grounding, filtering, JSON parsing and caching code is identical in both modes, so offline tests cover the real logic. Trade-off: the payload duplicates information already in the prompt.
- Revisit if: prompts and payloads drift apart (a test could render both).

## D-015: Claude calls use structured outputs and low effort; no temperature
- Milestone: M1
- Context: The brief asks for temperature-0 structured judging. Current Claude models reject sampling parameters (`temperature` returns 400 on recent API versions) and Haiku/Sonnet 5.5 run adaptive thinking.
- Decision: Send `output_config.format` (JSON schema) for structured tasks and `output_config.effort = "low"` for these short tasks; no temperature. Determinism comes from the SQLite response cache instead.
- Why: Schema-constrained output removes parse failures; caching makes reruns reproducible and free.
- Revisit if: judge agreement studies show low effort hurts judging quality (then raise effort for the judge only).

## D-016: Baseline context budget of 600 tokens
- Milestone: M3
- Context: The brief fixes the Cenra-like baseline (recursive 700/200, dense, top-6, no reranker) but not its context budget. On the demo corpus a 700-char chunk is ~106 approximate tokens, so six chunks are ~640 tokens.
- Options considered: 800, 1500 (the values in the search space), 600.
- Decision: 600 tokens.
- Why: A support bot with a small model or a long system prompt routinely packs ~600 tokens of retrieved context. It means the baseline sometimes truncates its 5th/6th chunk, so TRUNCATED shows up as a real failure mode in the demo, which is the kind of thing Ragnostic exists to surface. Trade-off: this choice is ours, not Cenra's; it is labelled as such in the README.
- Revisit if: the real Cenra budget is known; put it in `demo/baseline.yaml`.

## D-017: Heading paths are indexed by BM25 as well as embedded
- Milestone: M3
- Context: `markdown_heading` stores the heading path in a separate `header` field (offsets unchanged). The brief says it is used for embedding.
- Decision: The same `header + text` is used for both the embedding and the BM25 index.
- Why: Headings carry the topic words users search with ("Parental leave"). Using them in only one retriever would make hybrid comparisons lopsided. Relevance/offsets still use the chunk text only.
- Revisit if: header text causes false positives for short sections.

## D-018: What is cached where
- Milestone: M3
- Context: The brief asks for a cache key per stage.
- Decision: chunk, embed, index (BM25) and retrieve/rerank (rankings for *all* dataset questions) are persisted under `.ragnostic/cache/<stage>/<key>/`. Packing isn't persisted (a pure, microsecond-cheap function of the reranked list). Generation isn't stage-cached; real LLM calls go through the SQLite response cache and the fake is instant.
- Why: Rankings for all questions are tiny, and computing them once means successive-halving subsets (30%, 60%, 100%) all hit the same cache entry. Trade-off: the first run of a config pays for all questions even when only 30% are evaluated, which is cheap at this scale.
- Revisit if: datasets reach tens of thousands of questions; then cache rankings per question shard.

## D-019: Retrieval latency is measured per question and cached with the ranking
- Milestone: M3
- Context: p95 latency is a tie-breaker and a Pareto axis, but cached results would otherwise report ~0 ms.
- Decision: Each question is retrieved individually (query embedding + scoring + top-n) and its wall time stored alongside the ranking. Cache hits return the latency measured when the entry was computed.
- Why: Latency then reflects the configuration, not whether it happened to be cached. Trade-off: timings carry machine noise from the first computation; they are indicative, which the report says.
- Revisit if: latency becomes a primary objective; then benchmark separately with repeated runs.

## D-020: How the offline (fake) question writer creates realistic difficulty
- Milestone: M4
- Context: A first version copied 3-5 words from the gold sentence into a template; 68% of items were "easy" and BM25 would win every comparison trivially, which would make the demo story dishonest.
- Options considered: more templates; a synonym table only; mixing in section-heading topic words and morphological variants.
- Decision: The question phrase uses 2-4 salient words from the evidence, each possibly paraphrased via a synonym table (`refund` → `reimbursement`) or inflected (`reconciled` → `reconcile`), and 70% of the time a topic word from the section heading that the sentence doesn't contain.
- Why: This mirrors how people actually ask ("parental leave for birth parents?"), and it creates *different* failure profiles per retriever: inflections hurt BM25 but not char-n-gram dense; heading words help heading-aware chunks. Result: 17% easy, 61% medium, 22% hard. Trade-off: fake questions are still visibly templated; the README says so, and `--llm anthropic` produces natural ones.
- Revisit if: the demo is regenerated with Claude (then drop the heuristics from the story).

## D-021: Generation passages are ~900-char windows that may cross headings
- Milestone: M4
- Context: Heading sections in the demo handbook average ~300 chars, which caps gold spans at one or two short sentences, so SPLIT failures could never occur.
- Decision: Passages are recursive 900-char windows over the whole document, each tagged with the heading of the section it starts in; the fake writer grounds 40% of single questions on 2-4 consecutive sentences.
- Why: Real questions are sometimes answered by a multi-sentence passage; those are exactly the items that chunk boundaries break. Trade-off: a span can now cross a heading boundary.
- Revisit if: span-length distribution in health looks unrealistic for a real corpus.

## D-022: Answerability check = answer from the quote alone, then the judge compares with the reference
- Milestone: M4
- Context: The brief asks for "a second LLM call must answer correctly from the quote alone".
- Decision: Call 1 answers using only the quote; call 2 is the same correctness judge used in evaluation (token-F1 ≥ 0.5 offline). Items failing are dropped and counted.
- Why: Reusing the evaluation judge means "answerable" means the same thing at generation and at scoring time.
- Revisit if: the judge proves too strict for long multi-sentence references.

## D-023: Unanswerable verification
- Milestone: M4
- Context: The brief asks for (a) no BM25 top-20 chunk judged as answering, and (b) an LLM yes/no check.
- Decision: (a) one call that sees the question and all top-20 passages together; (b) separate yes/no calls on each of the top-3 passages alone. Either "yes" drops the item. Topics come from a list of plausible-but-absent subjects (e.g. "customs for the UK" next to a Norway-only customs doc).
- Why: A combined check can miss a passage buried in a long list; per-passage checks on the strongest candidates catch that cheaply.
- Revisit if: generation costs matter (b is 3 extra calls per item).

## D-024: Health MDE uses a planning SD until a baseline run exists
- Milestone: M4
- Context: `dataset health` should show the MDE for recall@5 before anything has been run.
- Decision: Use a planning SD of 0.5 for the per-question difference; once a baseline run exists, the report uses √2 × the baseline's per-question SD.
- Why: 0.5 is a standard planning value for binary-ish metrics; showing a (conservative) number early is more useful than none. Trade-off: it overstates the MDE when configs are highly correlated, which is the safe direction.
- Revisit if: users want power analysis from pilot pairs (then use observed SD of differences).

## D-025: Ranked metrics use the pipeline's final top-k, cut at k
- Milestone: M5
- Context: recall@5 is the default objective, but configs have top_k in {4, 6, 8}. Computing recall@5 on the reranked pool would give a top-4 pipeline credit for a 5th chunk it never passes on, and would make top_k irrelevant to the objective.
- Options considered: recall@k over the reranked pool (classic IR); over `min(k, top_k)` of the final list; only over the packed context.
- Decision: hit@k / recall@k / nDCG@k use the first `min(k, top_k)` chunks of the final list. MRR uses the whole reranked pool. `recall@ctx` and `span_coverage` measure what survived packing.
- Why: The metric reflects what the pipeline actually uses; truncation shows up separately (recall@ctx, TRUNCATED). Trade-off: recall@5 is not comparable with published IR recall@5 numbers.
- Revisit if: users want pure ranking-quality comparisons (add `pool_recall@k`).

## D-026: SPLIT = no chunk in the chunk set is relevant
- Milestone: M6
- Context: The brief defines SPLIT as "the span is spread over ≥2 chunks and no single chunk reaches min_overlap".
- Decision: Implemented as "no chunk in the whole chunk set is relevant to the span" (relevant = contains it or overlaps ≥ min_overlap). If no chunk can be relevant, the span is necessarily spread over ≥2 chunks (or lost to whitespace trimming).
- Why: It is the exact condition under which no retriever could ever succeed, which is what makes it the first check. Trade-off: none in practice.
- Revisit if: chunkers start dropping text (then distinguish SPLIT from DROPPED).

## D-027: p-values use a sign-flip permutation test with the +1 correction
- Milestone: M7
- Decision: p = (#{|mean(sign·d)| ≥ |mean(d)|} + 1) / (B + 1), B = 5,000 random sign vectors, seeded.
- Why: The +1 keeps p > 0 and makes the Monte Carlo test valid (never anti-conservative). Identical runs give p = 1 exactly, a constant shift gives p ≈ 1/(B+1).
- Revisit if: n is tiny (< 15); then enumerate all 2^n sign patterns exactly.

## D-028: Halving subsets are nested and stratified by question type
- Milestone: M8
- Context: Successive halving evaluates on 30%, 60% then 100% of questions.
- Decision: One seeded random order per qtype; each round takes the first `fraction` of every group. So 30% ⊂ 60% ⊂ 100%, and each subset keeps the single/multi-hop/unanswerable mix.
- Why: Nesting means later rounds refine earlier estimates instead of drawing fresh noise; stratifying stops a round from accidentally containing no multi-hop questions. Trade-off: a config that is great on questions outside the first 30% can still be dropped early (inherent to halving).
- Revisit if: round-1 subsets get smaller than ~20 questions (use a bigger first fraction).

## D-029: The objective is a sort key, not a single scalar
- Milestone: M8
- Decision: Constrained objective = (feasible, metric, −tie_break) compared lexicographically; infeasible configs (mean context tokens over `max_context_tokens`) rank below all feasible ones. Weighted objective = Σ wᵢ·metricᵢ − w·tokens/max_tokens_in_round. For logs and charts, a scalar `score` (metric, minus 1 when infeasible) is reported.
- Why: Lexicographic keys implement "maximise X subject to Y, tie-break on Z" exactly, without inventing penalty weights.
- Revisit if: users want multi-objective optimisation without a constraint (use the Pareto set directly).

## D-030: Significance family = finalists only; recommendation = best significant feasible finalist
- Milestone: M8
- Context: Holm across all ~290 configs would be very conservative, and most were only seen on 30% of questions.
- Decision: Only fully evaluated finalists (≈⅑ of the space) are compared with the baseline, and Holm runs over that family. The recommendation is the best finalist on the objective among those with Holm-adjusted p ≤ 0.05, a positive delta, and a feasible token budget. If none qualify, Ragnostic says so and cites the MDE.
- Why: Halving already acts as a (data-dependent) screen; testing everything would mostly test noise. Trade-off: the screening step reuses 60% of the questions that the final test also uses, so p-values are somewhat optimistic for the *selected* config (a winner's-curse effect). The report's limitations section says so; a held-out confirmation split is on the roadmap.
- Revisit if: datasets are large enough to hold out a confirmation set (e.g. ≥ 300 questions).

## D-031: Prescription headline describes changes by section, the diff table by field
- Milestone: M8
- Decision: Headline: "retriever dense → hybrid (alpha 0.3) and context budget 600 → 800"; the config-diff table lists every changed leaf (`retriever.fusion rrf → alpha`, ...). The headline's CI/p is exactly the Holm-family comparison (same seed), so the numbers match the table.
- Why: People read the headline; tools and reviewers read the diff.
- Revisit if: never.

## D-032: Stage cache writes in place with a completion marker
- Milestone: M8
- Context: The first version wrote to `<key>.tmp/` then renamed it. On Windows the rename intermittently failed with "Access is denied" (an indexer or antivirus holding a handle) mid-search.
- Decision: Write files into the final directory, then `.complete` last; an entry without the marker is treated as missing and recomputed.
- Why: Same crash safety, no renames.
- Revisit if: concurrent searches share one cache (then add a lock file).

## D-033: Report styling: palette as CSS custom properties, fixed hue per failure cause
- Milestone: M9
- Context: The report has charts in two themes and must open offline.
- Decision: SVG marks carry classes (`cause-RANKED_OUT`, `mark-baseline`); one `<style>` block maps them to light/dark palette values via custom properties and `prefers-color-scheme`. Each failure cause has a fixed hue everywhere (legend, bars, shift table); successes are neutral grey so failures stand out. Every chart has a legend, `<title>` hover tooltips, and a table view next to it.
- Why: Colour follows the entity, never the rank, so "orange = RANKED_OUT" holds across charts; colour is never the only carrier of meaning.
- Revisit if: more than 8 failure causes are ever shown at once (fold rare ones into "other").

## D-034: The Pareto chart's step line is the 2-D frontier; dots mark the 3-D frontier
- Milestone: M9
- Context: The frontier is defined on (recall@5, context tokens, p95 latency). Drawing a step line through 3-D frontier points on a 2-D plot zig-zags and looks wrong (a point can be on the 3-D frontier only because it is fast).
- Decision: Blue dots = 3-D frontier membership; the dashed line = frontier of the two plotted axes.
- Why: Each visual element means one thing that can be read off the chart.

## D-035: Traces are stored only for the baseline, the recommendation and the top-3 finalists
- Milestone: M9
- Context: Full traces (50 candidates × 80 questions) for 33 finalists made search JSON ~20 MB.
- Decision: Strip traces from other finalists after the prescription is chosen. Per-question metrics and causes are kept for all finalists.
- Why: The explorer needs baseline vs recommended chunks; stacked bars need only cause counts. results.json is ~7 MB for the demo.
- Revisit if: users want to explore any finalist (add `--keep-traces all`).

## D-036: Missing extras fail with one actionable line, not a traceback
- Milestone: M10
- Context: The core must work without `[models]` or `[llm]`; configs may still ask for `st:` embedders, cross-encoders or Claude.
- Decision: Optional packages are imported lazily inside the component that needs them and raise `LLMUnavailable("... install it with: uv sync --extra models")`. The console-script entry point (`ragnostic.cli:entrypoint`) catches that error and exits 1 with the message.
- Why: A user who copies a config from the README gets told exactly what to install. Tests cover both the missing-extra path and (with a stub client) the Claude request shape, so nothing needs network.
- Revisit if: more extras appear (then add a `ragnostic doctor` command that lists what's available).

## D-037: The LLM demo is deliberately tiny
- Milestone: M10
- Decision: `demo llm` uses a stratified 30-question subset, 4 retriever configs, halving 50% → 100% keeping half (≤ 2 finalists), Haiku 5.5 for answers and Sonnet 5.5 for judging, with every response cached in SQLite.
- Why: The brief caps it at ≤ 30 questions and ≤ 5 finalists; reruns are free thanks to the cache.
- Revisit if: someone wants a full generation study (raise n; the MDE will tell them how far).

## D-038: Framework export emits starting-point snippets with explicit approximations
- Milestone: stretch
- Decision: `ragnostic export SEARCH_ID --format langchain|llamaindex` prints code that recreates the recommended config, with comments wherever the framework has no exact equivalent (LangChain's EnsembleRetriever does weighted RRF, not min-max alpha fusion; LlamaIndex splitters count tokens, not characters; the hash embedder is replaced with a real model).
- Why: The prescription is only useful if it's easy to apply; pretending the mapping is exact would be misleading. Snippets are tested to parse, not to run (no framework dependencies).
- Revisit if: either framework's APIs change; pin versions in the comments then.

## D-039: Ties are broken deterministically, not on measured latency
- Milestone: post-M11 (found while re-running the demo)
- Context: The brief's default objective tie-breaks on p95 latency. On the demo, several finalists tie *exactly* on recall@5 (they retrieve the same chunks), and their p95 latencies differ by fractions of a millisecond of machine noise. Re-running the same search recommended `top_k 6 → 8` or `budget 600 → 1500` on some runs and not others.
- Options considered: keep latency (irreproducible); round latency (still flips at boundaries); deterministic cost ordering.
- Decision: Sort key = (feasible, metric, −tie_break [default: mean context tokens], −context budget, −top_k, −index size, config hash). Latency is still measured, reported in the cost table and used on the Pareto frontier, but never decides the recommendation.
- Why: The same inputs must give the same prescription on any machine; and among equally good configs the cheaper, simpler one is the right recommendation anyway. Verified: three warm-cache runs and one cold-cache run give the identical prescription.
- Revisit if: latency is measured robustly (repeated, warm, percentile over many runs), e.g. for real embedders where differences are tens of milliseconds and meaningful.
