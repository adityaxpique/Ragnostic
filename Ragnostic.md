# Build brief: **Ragnostic** — diagnose why a RAG pipeline fails, prescribe the fix, prove it

> RAG + diagnostic, and works with any pipeline. The CLI is `ragnostic` (alias `rgn`).

You are building this project from scratch, **unattended, overnight**. Nobody will answer questions. Read this whole file first, then work through the milestones in order. Where this brief is silent, make a reasonable choice, log it in `DECISIONS.md` (format in §11) and keep going.

---

## 1. What we're building and why

Tools like AutoRAG already grid-search RAG configurations and print a leaderboard. A leaderboard tells you *which* configuration scored highest. It doesn't tell you *why* your current pipeline gets questions wrong, whether the winning margin is real or noise, or what the fix costs.

**Ragnostic answers four questions about a RAG pipeline:**
1. **Why does it fail?** For every question, give a deterministic cause: the gold passage was never retrieved, ranked out, truncated, or split across chunks (and, with generation on, ignored by the model or made up).
2. **What should change?** Search a configuration space efficiently, starting from *your current* config as the baseline.
3. **Is the improvement real?** Bootstrap confidence intervals, paired significance tests, and a warning when the dataset is too small to tell.
4. **What does it cost?** Context tokens, latency and index size alongside quality, shown as a trade-off (Pareto) frontier.

The output is a **prescription**: "change X and Y: recall@5 +14.2 pts (95% CI +9.1 to +19.0, p<0.01), RANKED_OUT failures 31% → 8%, context tokens +12%."

Design principles:
- **Diagnosis over leaderboards.** Every number links back to the questions behind it.
- **Gold answers are labelled as character spans, not chunks,** so changing the chunking never invalidates the labels.
- **Local-first.** The whole core runs with no API key and no model downloads (hash embedder + BM25). Real embedding models, rerankers and Claude are optional extras.
- **Honest statistics.** Never present a difference without its uncertainty.

Headline demo: a bundled corpus and question set, with a **baseline config that mirrors a real open-source support bot (Cenra)**: recursive chunks of 700 characters with 200 overlap, dense retrieval only, top-6, no reranker. Ragnostic diagnoses its failures, finds a better config and proves the gain.

---

## 2. Tech stack (fixed — don't relitigate)

- Python 3.12, **uv**, `ruff`, `pytest`
- **Typer** CLI, **Rich** console, **Pydantic v2** models, `pyyaml`
- **numpy** for vectors and statistics. Brute-force cosine search; no FAISS or vector database (log why in DECISIONS).
- **BM25: write it ourselves** (~60 lines, Okapi BM25 with k1=1.5, b=0.75). It's deterministic, has no dependency, and is easy to explain in an interview.
- **Jinja2** single-file HTML report. Charts are **inline SVG generated in Python** (no JS libraries, no CDN, opens offline).
- Token counting: a simple regex word/punctuation tokeniser (`len(re.findall(r"\w+|[^\w\s]", text))`), documented as an approximation. No tiktoken (it needs a download).
- Optional extras in `pyproject.toml`:
  - `[models]`: `sentence-transformers` (embedders `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`; cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`)
  - `[llm]`: `anthropic` (default `claude-haiku-5-5` for question generation and answering, `claude-sonnet-5-5` for judging; configurable)
- Everything must work **without either extra installed**. Import them lazily and give a clear message if a config asks for something that isn't installed.

---

## 3. Architecture

```
 corpus/ (md, txt) ──┐
                     ├──▶ 1. DATASET ──▶ qa.jsonl (gold = char spans) ──▶ review UI + health report
 (LLM or Fake) ──────┘
                                              │
 pipeline.yaml (baseline) ──┐                 ▼
 space.yaml (search space) ─┴──▶ 2. PIPELINE ENGINE (stage DAG with content-hash cache)
                                   parse → chunk → embed → index → retrieve → rerank → pack context → [generate]
                                              │ per-question traces
                                              ▼
                                 3. EVALUATE  ── span-overlap relevance, metrics per question
                                              │
                                              ▼
                                 4. DIAGNOSE  ── failure attribution per question (deterministic)
                                              │
                                              ▼
                                 5. SEARCH    ── successive halving across configs, Pareto frontier
                                              │
                                              ▼
                                 6. STATS     ── bootstrap CIs, paired tests vs baseline, Holm, MDE
                                              │
                                              ▼
                                 7. PRESCRIBE + REPORT ── config diff, deltas with CIs, failure shifts
                                                          report.html / results.json / per-question CSV
```

### Package layout

```
ragnostic/
  pyproject.toml   README.md   DECISIONS.md   PROGRESS.md   Makefile
  src/ragnostic/
    cli.py
    models.py               # all Pydantic models (§4)
    config.py               # PipelineConfig, SearchSpace, expansion into concrete configs
    corpus.py               # load docs, stable doc_ids, content hash
    tokenize.py             # approximate token counter
    cache.py                # content-addressed stage cache under .ragnostic/cache/
    pipeline/
      chunkers.py           # fixed_chars, recursive, sentence, markdown_heading — every chunk keeps doc_id, start, end
      embedders.py          # HashEmbedder (default, offline), SentenceTransformerEmbedder (extra)
      bm25.py
      retrievers.py         # dense, bm25, hybrid (RRF and weighted-alpha)
      rerankers.py          # none, cross_encoder (extra), mmr
      packer.py             # fit top-k into context_budget_tokens; record what was truncated
      generator.py          # none | anthropic | fake — answer from packed context
      engine.py             # runs the stage DAG with caching; produces Trace per question
    dataset/
      generate.py           # LLM/Fake question generation with span grounding
      filters.py            # answerability, dedupe, lexical-overlap difficulty, unanswerable verification
      review.py             # Rich terminal review: approve / reject / edit
      health.py             # dataset health metrics
      io.py                 # jsonl read/write, BEIR-format loader (stretch)
    evaluate/
      relevance.py          # span overlap → chunk relevance (graded)
      metrics.py            # hit@k, recall@k, MRR, nDCG@k, context precision, span coverage, tokens, latency
      judge.py              # answer correctness and faithfulness (LLM, or the Fake heuristic)
    diagnose/attribution.py
    search/
      halving.py            # successive halving
      pareto.py
    stats/
      bootstrap.py          # CIs, paired bootstrap, permutation test
      multiple.py           # Holm–Bonferroni
      power.py              # minimum detectable effect for given n
    prescribe.py
    report/
      html.py
      svg.py                # bar, stacked bar, scatter (Pareto), CI whisker charts
      templates/report.html.j2
    llm/
      base.py   anthropic_client.py   fake.py   cache.py   # same pattern as before: protocol + real + deterministic fake + SQLite cache
  demo/
    corpus/                 # 20–30 markdown docs, fictional "Northwind Logistics" internal handbook (write them yourself, varied lengths and structure, headings, tables, policies with numbers)
    qa.jsonl                # ~80 items, generated offline then committed (include multi-hop and unanswerable)
    baseline.yaml           # Cenra-like config (§1)
    space.yaml              # search space for the demo
  tests/
```

---

## 4. Core data models (`models.py`)

- **Doc**: `doc_id` (slug of the path), `path`, `text`, `sha256`.
- **Span**: `doc_id`, `start`, `end` (character offsets into `Doc.text`), plus `text` stored for readability. **Invariant: `doc.text[start:end] == span.text`**. Validate on load.
- **QAItem**: `id`, `question`, `gold_spans: list[Span]` (empty for unanswerable), `reference_answer` (None for unanswerable), `qtype` (`single | multi_hop | unanswerable`), `difficulty` (`easy | medium | hard`, from lexical overlap), `source` (`generated | human | public`), `reviewed` (bool).
- **Chunk**: `chunk_id`, `doc_id`, `start`, `end`, `text`, `tokens`.
- **PipelineConfig**: `name`, `chunker {type, size, overlap, unit: chars|tokens}`, `embedder {type, model}`, `retriever {type: dense|bm25|hybrid, fusion: rrf|alpha, alpha, candidate_pool}`, `reranker {type: none|cross_encoder|mmr, model, lambda}`, `top_k`, `context_budget_tokens`, `generator {type: none|anthropic|fake, model}`. Use `config_hash()` for identity.
- **SearchSpace**: the same fields, but any leaf can be a list of values. Expands to the cartesian product, minus `exclude` rules (e.g. a cross_encoder model only when reranker = cross_encoder).
- **Trace** (per question per config): candidate list (chunk_id, score, rank) before rerank, after rerank, packed context chunk ids, truncated chunk ids, timings per stage, context tokens, answer (if generating).
- **QuestionResult**: `qa_id`, metric values, `relevance` per retrieved chunk, `attribution` (§5.4), judge outputs.
- **RunResult**: `run_id`, config, dataset hash, corpus hash, per-question results, aggregates with CIs, cost (index build time, index size bytes, mean and p95 latency, mean context tokens, LLM calls).
- **SearchResult**: `search_id`, baseline run, all evaluated runs, halving rounds log, Pareto set, comparisons vs baseline (delta, CI, p, Holm-adjusted p), prescription.

---

## 5. Stages in detail

### 5.1 Dataset

**Generation** (`ragnostic dataset generate --corpus demo/corpus -n 80 -o qa.jsonl`):
- Sample passages across docs (stratified by doc, so every doc is covered).
- `single`: the LLM gets a passage and returns `{question, answer, supporting_quote}`. **Find `supporting_quote` in the source doc as an exact substring** (after whitespace normalisation, mapped back to original offsets). If it isn't found, drop the item and count the drop.
- `multi_hop`: two passages from *different* docs that share an entity or topic (found via BM25 similarity). The question must need both; two gold spans.
- `unanswerable`: a plausible question on an adjacent topic. Verify it by (a) checking that the BM25 top 20 contains no chunk the LLM judges as answering it, and (b) an LLM yes/no check. Drop it if either fails.
- **Filters**: answerability (a second LLM call must answer correctly *from the quote alone*), near-duplicate removal (token Jaccard > 0.8), and a **difficulty** tag from question↔quote token overlap (high overlap = easy, because BM25 will find it trivially; flag it in health).
- Target mix (configurable): 60% single, 20% multi_hop, 20% unanswerable.

**FakeLLM generation (offline)**: deterministic, template-based. Pick a sentence containing a number or a capitalised term, make a question by templating around it ("According to the handbook, what is the {noun phrase} for {context}?" or similar heuristics), and use the sentence as the gold span. For unanswerable questions, use templates about topics not in the corpus (verified by BM25 score below a threshold). Quality can be modest; it must be **valid** (spans verify) and **deterministic**.

**Review** (`ragnostic dataset review qa.jsonl`): Rich UI showing question, gold span(s) with surrounding context highlighted, and reference answer. Keys: `a` approve, `r` reject, `e` edit question or answer, `s` skip, `q` save and quit. Sets `reviewed=true`.

**Health** (`ragnostic dataset health qa.jsonl`): counts by qtype and difficulty, % reviewed, doc coverage (docs with ≥1 question), span length distribution, % easy (lexical-overlap) items, and the **minimum detectable effect** for recall@5 at this n (see 5.6). Warn if n < 50, coverage < 70%, or easy items > 50%.

### 5.2 Pipeline engine and cache

- Stages: `chunk → embed → index → retrieve → rerank → pack → generate`. Each stage's **cache key = sha256(upstream key + stage params + code version string)**, and the first key includes the corpus hash.
- Store: chunks as `chunks.jsonl`, embeddings as `embeddings.npy` plus an ids file, BM25 stats as JSON, retrieval results per question as JSONL. Changing only the reranker must reuse chunk, embed and index from cache. **Write a test that asserts this** (count cache hits and misses).
- `ragnostic cache stats` and `ragnostic cache clear`.

**Chunkers** (all must record exact `start` and `end` offsets into the doc; test that `doc.text[start:end] == chunk.text` for every chunk of every chunker):
- `fixed_chars(size, overlap)`
- `recursive(size, overlap)`: split on `\n\n`, then `\n`, then `. `, then spaces (LangChain-style), keeping offsets
- `sentence(max_size, overlap_sentences)`
- `markdown_heading(max_size)`: split on headings; sub-split long sections recursively; prefix each chunk with its heading path in a separate `header` field used for embedding (*not* changing offsets)

**Embedders**:
- `hash` (default, offline): hashed character 3–5 grams plus word unigrams into a 1024-dim vector (signed hashing trick), L2-normalised. Deterministic and fast. It's crude but behaves meaningfully differently from BM25.
- `st:<model>` via the `[models]` extra

**Retrievers**: `dense`, `bm25`, `hybrid` (RRF with k=60, or `alpha` fusion of min-max-normalised scores). `candidate_pool` (default 50) is retrieved before reranking.

**Rerankers**: `none`, `mmr(lambda)` (offline diversity rerank), `cross_encoder:<model>` (extra).

**Packer**: take the reranked list in order and add chunks until `context_budget_tokens` would be exceeded. Record `truncated` (in the top_k but didn't fit).

**Generator** (optional): answer from the packed context with an instruction to say "I don't know" if the context lacks the answer. `fake` generator: extractive, returns the highest-overlap sentence with the question from the context, or "I don't know" if the best overlap is below a threshold.

### 5.3 Evaluate

**Relevance** (the key idea): a chunk's relevance to a gold span = `overlap_chars / span_length`. A chunk is relevant if relevance ≥ `min_overlap` (default 0.5) **or** the chunk fully contains the span. Keep the graded value for nDCG.

Per question (answerable only, unless noted):
- `hit@k`: any relevant chunk in the final top-k
- `recall@k`: fraction of gold spans covered by the union of top-k chunks (multi-hop needs every span)
- `MRR`: reciprocal rank of the first relevant chunk (candidate pool, after rerank)
- `nDCG@k`: graded by overlap
- `context_precision`: fraction of packed context characters that lie inside any gold span (shows how much noise is padding the context)
- `span_coverage_in_context`: fraction of gold-span characters actually in the packed context (after truncation)
- cost: `context_tokens`, per-stage latency, plus index build time and size per run
- With a generator: `answer_correct` (judge vs reference), `faithful` (judge: every claim supported by context), and for unanswerable questions `abstained`

**Judge**: LLM with structured output, temperature 0, evidence quotes verified as substrings (otherwise inconclusive). Fake judge offline: token-F1 against the reference ≥ 0.5 counts as correct; faithfulness = answer sentences found in the context.

### 5.4 Diagnose — failure attribution (deterministic, the core feature)

For each answerable question, assign exactly **one primary cause**, checked in this order:

1. `SPLIT`: the gold span is spread over ≥2 chunks and **no single chunk** reaches `min_overlap` (a chunking boundary problem; checked against the chunk set, independent of retrieval)
2. `NOT_RETRIEVED`: no relevant chunk anywhere in the candidate pool
3. `RANKED_OUT`: a relevant chunk is in the pool but not in the final top_k (after rerank)
4. `TRUNCATED`: a relevant chunk is in top_k but dropped by the packer
5. `RETRIEVAL_OK`

Multi-hop: the cause applies to the *worst* span (record per-span causes too).

With a generator, refine `RETRIEVAL_OK` into `CORRECT`, `IGNORED_CONTEXT` (gold in context, answer wrong) or `UNFAITHFUL` (answer makes unsupported claims, whether or not it's correct).
Unanswerable questions: `CORRECT_ABSTAIN` or `MISSED_ABSTAIN` (answered anyway); with no generator, mark them `N/A`.
Answerable questions where the model said "I don't know" despite gold in context: `FALSE_ABSTAIN`.

`ragnostic diagnose RUN_ID` prints a Rich table of cause → count → % → three example question ids, and `--cause RANKED_OUT` lists them with the gold span vs what was retrieved instead.

### 5.5 Search

- `ragnostic search --corpus demo/corpus --qa demo/qa.jsonl --space demo/space.yaml --baseline demo/baseline.yaml`
- **Successive halving**: round 1 evaluates all configs on a seeded stratified 30% of questions; keep the top ⅓ by objective; round 2 uses 60%; finalists run on 100%. The baseline always runs on 100%. Log every round.
- **Objective** (configurable in space.yaml): default "maximise recall@5 subject to mean context_tokens ≤ budget", tie-break on p95 latency. Also support weighted: `w1*recall@5 + w2*MRR - w3*norm(context_tokens)`.
- **Pareto frontier** on (recall@k ↑, mean context tokens ↓, p95 latency ↓) across all fully evaluated configs.
- Respect the cache: the search should spend most of its time in the cheap stages.

### 5.6 Stats

- **Bootstrap 95% CI** for every aggregate (1,000 resamples by default, seeded, resampling questions)
- **Paired comparisons vs baseline** (same questions): paired bootstrap CI of the difference, plus a **paired permutation test** (5,000 permutations) for the p-value
- **Holm–Bonferroni** adjustment across all configs compared to the baseline
- **Minimum detectable effect**: from the baseline's per-question variance, estimate the smallest recall@5 difference detectable at α=0.05 and 80% power for the current n. Show it in the report and the health output. If a winning delta < MDE, label it "not distinguishable from noise at this dataset size".
- Unit-test the stats against hand-computed or analytically known cases (e.g. identical runs give delta 0 with CI containing 0 and p≈1; a big constant shift gives p≈0).

### 5.7 Prescribe and report

`ragnostic recommend SEARCH_ID` (also included in the report):
- Pick the recommended config: the best on the objective among those whose improvement over baseline is **significant after Holm**. If none is, say so plainly and recommend collecting more questions (citing the MDE).
- Output: a **config diff** (baseline → recommended, only changed fields), metric deltas with CIs and adjusted p, **failure-mode shift** (cause distribution baseline → recommended, e.g. RANKED_OUT 31% → 8%), cost deltas, and the questions that **flipped** (fixed / newly broken), with ids.
- Also print the recommended config as YAML, ready to paste.

`report.html` (single file, inline SVG, offline):
1. Header: corpus and dataset hashes, n, date, versions
2. **Prescription box** (the headline)
3. Dataset health panel (including MDE)
4. Leaderboard: configs × key metrics with CI whiskers; baseline highlighted; significance markers
5. **Pareto scatter**: recall@5 vs context tokens, frontier highlighted
6. **Failure attribution**: stacked bars, baseline vs recommended vs top 3
7. Halving rounds log (how many configs at each round)
8. **Per-question explorer**: a filterable table (vanilla JS only, inline, no libraries). Per question: cause in baseline vs recommended, and an expandable view of the gold span vs the retrieved chunks with overlaps highlighted
9. Methodology and limitations section (span-overlap threshold, approximate tokeniser, judge caveats, synthetic data caveats)

Also write `results.json` and `per_question.csv`.

---

## 6. CLI surface

```
ragnostic init                                   # scaffold baseline.yaml + space.yaml in cwd
ragnostic dataset generate --corpus DIR -n 80 -o qa.jsonl [--mix 0.6,0.2,0.2 --seed 7]
ragnostic dataset review   qa.jsonl
ragnostic dataset health   qa.jsonl --corpus DIR
ragnostic run       --corpus DIR --qa qa.jsonl --config pipeline.yaml
ragnostic diagnose  RUN_ID [--cause RANKED_OUT]
ragnostic compare   RUN_A RUN_B
ragnostic search    --corpus DIR --qa qa.jsonl --space space.yaml --baseline baseline.yaml [--budget-configs 40]
ragnostic recommend SEARCH_ID
ragnostic report    RUN_ID|SEARCH_ID [--open]
ragnostic cache stats|clear
```

Makefile: `make test`, `make lint`, `make demo-offline` (everything with hash embedder + BM25 + MMR + fake generator; no key, no downloads), `make demo-models` (adds sentence-transformers embedders and a cross-encoder if the extra is installed), `make demo-llm` (adds Claude generation and judging if `ANTHROPIC_API_KEY` is set; keep it small).

### Demo `space.yaml` (offline version)

- chunker: recursive {400/80, 700/200, 1000/150}, markdown_heading {600}, sentence {5 sentences/1}
- retriever: dense, bm25, hybrid-rrf, hybrid-alpha {0.3, 0.7}
- reranker: none, mmr {0.5}
- top_k: {4, 6, 8}; context_budget_tokens: {800, 1500}

Expect roughly 100–200 configs before halving. If that's too slow offline, trim the space and log it.

---

## 7. Offline mode and tests

All tests must pass with **no API key, no network and no optional extras**.
- Chunker offset invariants for every chunker (property-style over all demo docs)
- Span validation and quote-to-offset mapping with whitespace normalisation
- Relevance and overlap maths, including multi-hop recall
- Each metric on hand-built tiny traces
- Attribution: a hand-built case for **each** cause, plus precedence order
- Cache: changing only the reranker produces zero chunk/embed/index misses
- BM25 against a tiny known example
- Stats: bootstrap determinism with seed, permutation test sanity, Holm on a known vector, MDE shrinks as n grows
- Halving: the keep/drop logic and the baseline-always-full rule
- End-to-end offline: generate (fake) → run baseline → search → recommend → report on the demo corpus. Assert the report exists, the baseline shows failures in more than one cause category, and some config beats the baseline (if none does, adjust the demo corpus or baseline so the story holds, and log it)

---

## 8. Milestones (in order; commit and push after each)

| # | Milestone | Done when |
|---|---|---|
| M0 | Scaffold: uv, ruff, pytest, Typer, Makefile, README stub, DECISIONS.md, PROGRESS.md, .gitignore (`.ragnostic/`, `.env`) | `uv run ragnostic --help` works |
| M1 | Models, corpus loader, tokeniser, LLM layer (Fake + Anthropic + cache) | unit tests pass |
| M2 | Demo corpus (20–30 docs) + chunkers with offset invariants | invariant tests pass on every doc |
| M3 | Hash embedder, BM25, retrievers, MMR, packer, fake generator, engine + cache | single-config run produces traces; cache test passes |
| M4 | Dataset generation (fake) + filters + span verification + health + review UI; commit `demo/qa.jsonl` | ~80 valid items; health output shown |
| M5 | Relevance + metrics + judge (fake) | metric tests pass |
| M6 | Attribution + `diagnose` | each cause has a test; baseline diagnosis printed |
| M7 | Stats (bootstrap, paired tests, Holm, MDE) | stats tests pass |
| M8 | Search (halving + Pareto) | demo search completes offline in reasonable time |
| M9 | Prescribe + HTML report (inline SVG, per-question explorer) + JSON/CSV | `make demo-offline` produces the full report |
| M10 | Optional extras wired in (sentence-transformers, cross-encoder, Claude), each skipped cleanly when unavailable | `make demo-models` / `make demo-llm` work when their dependencies exist |
| M11 | README polish (§10) | a stranger can run the demo in 5 minutes |

**Stretch (only after M0–M11 are green):** a BEIR-format loader plus a small public set (e.g. SciFact) as a sanity check (needs network; skip cleanly if unavailable); a `ragnostic import-pledge results.json` command that turns Pledge's grounding failures into unlabelled QA items queued for review; LangChain/LlamaIndex snippet export for the recommended config; Optuna-style Bayesian search as an alternative to halving.

If you're stuck on something for ~30 minutes, write it under "Blocked" in `PROGRESS.md`, take the simplest workaround and move on.

---

## 9. Performance guardrails

- The offline demo search should finish in **under ~10 minutes** on a laptop. Vectorise similarity with numpy, and compute BM25 and embeddings once per chunk set (the cache does this).
- Use `--budget-configs` to cap how many configs are evaluated in round 1 (random seeded sample if the space is bigger).
- Show a Rich progress bar for searches.

---

## 10. README must include

1. The pitch, using the four questions in §1
2. 5-minute quickstart (`make demo-offline`) and a text summary of the demo prescription
3. **Why span-level gold labels** (with a tiny diagram of a span vs chunk boundaries)
4. The failure taxonomy table with a one-line fix hint per cause (e.g. SPLIT → smaller or heading-aware chunks with overlap; RANKED_OUT → reranker or hybrid retrieval; TRUNCATED → bigger budget or tighter chunks; NOT_RETRIEVED → hybrid/BM25 for keyword-heavy queries, or a better embedder)
5. How the statistics work, and why the MDE matters
6. Bringing your own pipeline: write your current settings as `baseline.yaml`
7. **"How is this different from AutoRAG / Ragas / BEIR?"**: AutoRAG optimises and ranks; Ragas scores; BEIR benchmarks retrievers on public data. Ragnostic attributes failures per question on *your* corpus, labels gold answers as spans so chunking comparisons are fair, and reports statistical confidence before recommending a change.
8. Companion project: works alongside **Pledge** (behavioural contract tests for support agents). Pledge finds *what* breaks; Ragnostic finds *why*.
9. Roadmap (the stretch items)

---

## 11. `DECISIONS.md` format (the owner uses this for interview prep)

Log every non-trivial decision when you make it:

```
## D-012: Span-level gold labels instead of chunk ids
- Milestone: M4
- Context:
- Options considered:
- Decision:
- Why (including trade-offs accepted):
- Revisit if:
```

Seed it with decisions from this brief: span labels; deterministic attribution order; own BM25; numpy brute force over a vector database; hash embedder as the offline default; successive halving over a grid; paired permutation test + Holm; approximate tokeniser; inline SVG over chart libraries.

---

## 12. Guardrails for working overnight

- **Never block on a question.** Decide, log it, continue.
- Develop and test in **offline mode**. Only `make demo-models` downloads models and only `make demo-llm` calls Claude (keep it small: ≤ 30 questions, ≤ 5 finalist configs).
- Never commit secrets or `.env`. Don't commit model weights or `.ragnostic/cache/`.
- **Git:** a remote named `origin` is already configured. After each milestone: `ruff`, `pytest`, update `PROGRESS.md` and `DECISIONS.md`, commit, then `git push origin main`. If a push fails, keep committing locally, note it in `PROGRESS.md`, and carry on. Never force-push or rewrite history.
- **Commit messages contain no AI attribution:** no `Co-Authored-By` trailer, no "Generated with Claude Code" line. Use plain conventional messages (`feat: span-overlap relevance`). Don't change the git `user.name` / `user.email` config.
- Prefer boring, readable code; type-hint everything; keep functions small enough to explain in an interview.
- At the end, write a **"Morning summary"** at the top of `PROGRESS.md`: what works, what doesn't, how to run the demo, the headline demo prescription, and the top 3 next steps.
