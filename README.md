# Ragnostic

**Diagnose why a RAG pipeline fails, prescribe the fix, prove it.**

RAG + diagnostic, and it works with any pipeline. The CLI is `ragnostic` (alias `rgn`).

Tools like AutoRAG grid-search RAG configurations and print a leaderboard. A leaderboard tells you *which* configuration scored highest. It doesn't tell you why your current pipeline gets questions wrong, whether the winning margin is real or noise, or what the fix costs. Ragnostic answers four questions about a RAG pipeline:

1. **Why does it fail?** Every question gets one deterministic cause: the gold passage was split across chunks, never retrieved, ranked out of the top-k, or truncated by the context budget (and, with generation on, ignored by the model or made up).
2. **What should change?** It searches a configuration space efficiently (successive halving), starting from *your current config* as the baseline.
3. **Is the improvement real?** Bootstrap confidence intervals, paired permutation tests with Holm correction, and a warning when the dataset is too small to tell.
4. **What does it cost?** Context tokens, latency and index size next to quality, as a Pareto frontier.

The output is a prescription:

> Change retriever dense → hybrid (alpha 0.3) and context budget 600 → 800: recall@5 +25.8 pts (95% CI +14.8 to +37.5 pts, p<0.01 Holm-adjusted), RANKED_OUT failures 22% → 5%, context tokens +18%.

The core runs **locally with no API key and no model downloads** (hash embedder + BM25). Real embedding models, a cross-encoder reranker and Claude are optional extras.

---

## 5-minute quickstart

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv installs it if missing).

```bash
git clone https://github.com/adityaxpique/Ragnostic.git
cd Ragnostic
uv sync
make demo-offline            # or, without make (e.g. Windows): uv run ragnostic demo offline
```

That runs the whole loop on the bundled demo in about 15 seconds:

1. **Dataset health** for `demo/qa.jsonl` (80 questions over a 26-document fictional handbook for "Northwind Logistics").
2. **Baseline diagnosis** of `demo/baseline.yaml`, a config that mirrors the retrieval setup of an open-source support bot (Cenra): recursive 700-char chunks with 200 overlap, dense retrieval only, top-6, no reranker.
3. **Search** over `demo/space.yaml` (290 configs → 97 → 33 finalists by successive halving).
4. **Prescription**, printed and paste-ready as YAML.
5. **Report**: `reports/demo/report.html` (one file, opens offline), plus `results.json` and `per_question.csv`.

### What the demo finds

The baseline gets **recall@5 = 0.69 (95% CI 0.59–0.79)**. Its 64 answerable questions break down as:

| cause | baseline | recommended |
|---|---|---|
| RETRIEVAL_OK | 39 (49%) | 60 (75%) |
| RANKED_OUT | 18 (22%) | 4 (5%) |
| NOT_RETRIEVED | 4 (5%) | 0 |
| TRUNCATED | 3 (4%) | 0 |
| N/A (16 unanswerable questions, no generator) | 16 (20%) | 16 (20%) |

The dominant failure is RANKED_OUT: the right chunk is in the candidate pool but the offline dense retriever ranks it below the top 6. The recommendation fixes it with hybrid retrieval weighted towards BM25, and a slightly larger context budget removes the truncations. 23 questions are fixed, 2 newly broken (both listed by id in the report). The minimum detectable effect at this dataset size is about ±21 pts, and the gain is above it.

One honest caveat that the report also states: many finalists are within a couple of points of each other. With 64 answerable questions Ragnostic can tell you "hybrid/BM25 beats dense-only by a lot", not "alpha 0.3 beats alpha 0.7".

---

## Why span-level gold labels

Most RAG eval sets label the *chunk* that answers a question. Change the chunk size and every label is wrong, so you can't compare chunkers fairly. Ragnostic labels answers as **character spans** in the source document, `(doc_id, start, end)`, and checks `doc.text[start:end] == span.text` on load.

```
document:  ...Refunds over EUR 500 need team lead approval. Claims are paid within 14 days...
gold span:    [=========== span 1520–1567 ===========]

chunking A (700/200):  |-------- chunk 7 --------|            -> chunk 7 contains the span: relevant
chunking B (sentence): |--- c41 ---|--- c42 ---|               -> c41 covers 62% of it: relevant (>= 50%)
chunking C (60 chars): |-c90-|-c91-|-c92-|                     -> no chunk covers >= 50%: SPLIT
```

A chunk is relevant to a span when it covers at least `min_overlap` (default 50%) of the span's characters, or contains it entirely. The graded overlap feeds nDCG. Because spans don't depend on chunking, one dataset scores every chunker.

---

## Failure taxonomy

Each answerable question gets exactly **one primary cause**, checked in pipeline order, so the first stage that lost the gold passage is blamed. Multi-hop questions take their worst span's cause (per-span causes are kept too).

| cause | meaning | fix hint |
|---|---|---|
| `SPLIT` | No chunk in the whole chunk set is relevant: the span is cut across chunk boundaries. Independent of retrieval. | Smaller or heading-aware chunks with overlap. |
| `NOT_RETRIEVED` | No relevant chunk anywhere in the candidate pool. | Hybrid/BM25 for keyword-heavy queries, or a better embedder. |
| `RANKED_OUT` | A relevant chunk is in the pool but not in the final top-k. | A reranker or hybrid retrieval; or a larger top_k. |
| `TRUNCATED` | A relevant chunk is in the top-k but didn't fit the context budget. | Bigger budget or tighter chunks. |
| `RETRIEVAL_OK` | The gold passage reached the context. | |

With a generator, `RETRIEVAL_OK` is refined into `CORRECT`, `IGNORED_CONTEXT` (gold in context, wrong answer), `UNFAITHFUL` (unsupported claims, correct or not) and `FALSE_ABSTAIN` ("I don't know" with the answer in context). Unanswerable questions become `CORRECT_ABSTAIN` or `MISSED_ABSTAIN` (`N/A` without a generator).

```bash
uv run ragnostic diagnose latest                      # cause -> count -> % -> example ids
uv run ragnostic diagnose latest --cause RANKED_OUT   # gold span vs what was retrieved instead
```

---

## How the statistics work (and why the MDE matters)

- **Every mean has a 95% CI**: percentile bootstrap, 1,000 resamples of questions, seeded.
- **Comparisons are paired**: every config is evaluated on the same questions as the baseline, so Ragnostic resamples per-question *differences*. That removes the question-to-question variance that dominates unpaired comparisons. The CI of the difference comes from a paired bootstrap; the p-value from a **paired sign-flip permutation test** (5,000 permutations), which makes no normality assumption about 0/1 metrics.
- **Holm–Bonferroni** adjusts the p-values across all finalists compared to the baseline. A config is only recommended if it is significantly better *after* correction.
- **Minimum detectable effect (MDE)**: from the baseline's per-question variance, the smallest recall@5 difference detectable at α = 0.05 with 80% power for your n (`(z₀.₉₇₅ + z₀.₈) · SD / √n`). It appears in `dataset health`, the prescription and the report. If a winning delta is smaller than the MDE, Ragnostic labels it "not distinguishable from noise at this dataset size". If nothing is significant, it says so and tells you to collect more questions instead of recommending a change.
- **Limitation, stated in the report**: successive halving screens configs on 30% and 60% of the same questions used for the final test, so the winner's gain is somewhat optimistic. Confirm big changes on fresh questions.

---

## Bring your own pipeline

```bash
uv run ragnostic init                 # writes baseline.yaml and space.yaml to edit
```

1. **Write your current settings as `baseline.yaml`.** Everything is measured relative to it.

   ```yaml
   name: my-bot
   chunker: {type: recursive, size: 700, overlap: 200, unit: chars}  # fixed_chars | recursive | sentence | markdown_heading
   embedder: {type: hash}             # or {type: st, model: BAAI/bge-small-en-v1.5}
   retriever: {type: dense, candidate_pool: 50}    # dense | bm25 | hybrid (fusion: rrf | alpha)
   reranker: {type: none}             # none | mmr | cross_encoder
   top_k: 6
   context_budget_tokens: 1500
   generator: {type: none}            # none | fake | anthropic
   ```

2. **Build a QA set from your docs** (`.md` / `.txt`), review it, and check its health:

   ```bash
   uv run ragnostic dataset generate --corpus docs/ -n 80 -o qa.jsonl                    # offline templates
   uv run --extra llm ragnostic dataset generate --corpus docs/ -n 80 -o qa.jsonl --llm anthropic
   uv run ragnostic dataset review qa.jsonl --corpus docs/      # a approve, r reject, e edit, s skip, q quit
   uv run ragnostic dataset health qa.jsonl --corpus docs/
   ```

   Generation grounds every answer in an exact quote (whitespace-normalised) and drops items whose quote can't be found, that can't be answered from the quote alone, or that duplicate another question. Unanswerable questions are verified against the BM25 top 20. The mix is 60% single, 20% multi-hop, 20% unanswerable (`--mix`).

3. **Run, search, recommend, report:**

   ```bash
   uv run ragnostic run --corpus docs/ --qa qa.jsonl --config baseline.yaml
   uv run ragnostic search --corpus docs/ --qa qa.jsonl --space space.yaml --baseline baseline.yaml
   uv run ragnostic recommend latest
   uv run ragnostic report latest --open
   uv run ragnostic compare RUN_A RUN_B
   ```

In `space.yaml` any leaf can be a list (cartesian product), a section can be a list of alternatives, `exclude` drops partial configs, and the objective is either "maximise recall@5 subject to mean context tokens ≤ budget" (ties broken deterministically on mean context tokens, then the smaller budget, top_k and index) or a weighted sum. `--budget-configs N` caps round 1 with a seeded sample.

Everything is cached by content hash under `.ragnostic/cache/` (chunk → embed → index → retrieve → rerank), so changing only the reranker reuses chunks, embeddings and indexes. `ragnostic cache stats` / `ragnostic cache clear`.

### Optional extras

| command | needs | what it adds |
|---|---|---|
| `make demo-offline` | nothing | hash embedder, BM25, hybrid, MMR |
| `make demo-models` | `uv sync --extra models` (downloads weights) | `all-MiniLM-L6-v2` and `bge-small-en-v1.5` embedders, `ms-marco-MiniLM-L-6-v2` cross-encoder |
| `make demo-llm` | `uv sync --extra llm` + `ANTHROPIC_API_KEY` | Claude answers (`claude-haiku-5-5`) and judging (`claude-sonnet-5-5`) on 30 questions; responses cached in SQLite |

If a config asks for an extra that isn't installed, Ragnostic stops with a one-line message telling you what to install.

---

## How is this different from AutoRAG / Ragas / BEIR?

- **AutoRAG optimises and ranks.** It tells you which config scored highest.
- **Ragas scores.** It gives you metrics for a pipeline.
- **BEIR benchmarks retrievers** on public datasets.
- **Ragnostic attributes failures per question on *your* corpus**, labels gold answers as spans so chunking comparisons are fair, and reports statistical confidence (CIs, paired tests, Holm, MDE) before it recommends changing anything. Every number links back to the questions behind it.

## Companion project: Pledge

Ragnostic works alongside **Pledge** (behavioural contract tests for support agents). Pledge finds *what* breaks; Ragnostic finds *why*.

---

## Development

```bash
make test        # uv run pytest   (no network, no API key, no extras needed)
make lint        # uv run ruff check / ruff format --check
```

Design decisions, with the options considered and trade-offs, are logged in [DECISIONS.md](DECISIONS.md). Progress notes are in [PROGRESS.md](PROGRESS.md).

```
src/ragnostic/
  cli.py  models.py  config.py  corpus.py  tokenize.py  text.py  cache.py  runner.py  prescribe.py  demo.py
  pipeline/   chunkers, embedders, bm25 (own Okapi BM25), retrievers, rerankers, packer, generator, engine
  dataset/    generate, filters, review, health, io
  evaluate/   relevance (span overlap), metrics, judge
  diagnose/   attribution
  search/     halving, pareto, search
  stats/      bootstrap, multiple (Holm), power (MDE), compare
  report/     html, svg, console, templates/report.html.j2
  llm/        base (protocol), fake (deterministic), anthropic_client, cache (SQLite)
```

## Roadmap

- BEIR-format loader and a small public set (e.g. SciFact) as a sanity check.
- `ragnostic import-pledge results.json`: turn Pledge's grounding failures into unlabelled QA items queued for review.
- Export the recommended config as a LangChain / LlamaIndex snippet.
- Bayesian (Optuna-style) search as an alternative to successive halving.
- A held-out confirmation split so the winner's p-value isn't affected by the screening rounds.

## Limitations

- The token counter is a regex approximation (`\w+|[^\w\s]`), fine for comparing configs, not for billing.
- The offline hash embedder has no semantics, and the offline question writer is template-based (its questions read stiltedly). Use the extras for realistic numbers.
- Latency is measured once when a stage is computed and cached afterwards; treat it as indicative.
