# Issue Fix Finder — Design

**Status:** draft for review · 2026-12-01 · working title

## Intent

A portfolio project for **AI/ML engineering roles**. It must make two CV gaps load-bearing,
not decorative: **non-trivial SQL** and **RAG**. It must read as a credible product with a
clear user, not a "chat with your data" toy.

## Product

- **User:** an AI/ML engineer stuck on an error from a library in the Python ML stack.
- **Moment:** they paste an error message or stack trace.
- **They get:** the past GitHub threads where that error appeared and was resolved (links),
  a synthesized "what fixed it" answer with citations (stage 2), and context computed in
  SQL: how often it occurs, in which projects, since when, whether it still happens (stage 4).
- **Corpus:** one focused ecosystem (the 30 repos in `focus_repos`, below), bootstrapped
  from the Hugging Face snapshot already in `raw_issues`, later kept current from the GitHub API.

## Goals

- Retrieval quality that is **measured**: a frozen eval set, keyword vs vector vs hybrid.
- Answers grounded in real threads, with citations a reader can click (stage 2).
- SQL doing real work: jsonb event parsing, ordered aggregates, window functions,
  rank fusion, resolution detection.
- One engine for snapshot and live data: sources differ only in their loader.

## Non-goals (for now)

All of GitHub · retrieving individual comments as chunks · fine-tuning models ·
user accounts · choosing where to host the demo (decided before stage 4).

## Anti-goals (failure even if it works)

A generic chat UI over the database · answers without citations · an LLM writing the core
SQL · metrics nobody can reproduce.

## Constraints

- PostgreSQL 16.16 + pgvector 0.8.7 in Docker (existing `docker-compose.yml`); Python 3.13;
  psycopg 3.3.9; pyarrow 26.0.1. Connection settings come from libpq `PG*` variables in `.env`.
- No GPU; 8 CPU cores; 31 GB RAM; ~9 GB free disk.
- Queries are embedded locally at search time, so the embedding model must be open-weights
  (rules out API embedding models).
- **Learning:** the user writes the core SQL (table definitions, the transform, rank fusion)
  in the learn-by-doing style; scaffolding and tests are written for them.

## Verified facts (recon, 2026-11-30 and 2026-12-01)

- Snapshot `issue_id` **is** the GitHub API issue `id` (kubernetes#15743 → 111728852 in both),
  so it is the shared key across sources.
- `created_at` can differ by about 1 s between sources (event time vs API field).
- Only the API has `state_reason` (`completed` / `not_planned`), `labels`, `closed_at`,
  and per-comment `author_association` (`OWNER`, `MEMBER`, `NONE`, …).
- ML slice of the snapshot: 4,473 issues; 4,469 have an `opened` event; ~991 contain a
  Python exception line; 752 of those are closed.
- Snapshot quirks the transform must handle: two datetime formats
  (`2015-10-15 23:37:39+00:00`, `2014-01-17T19:53:15Z`); 342 `opened` events not first in
  the array; titles only on `opened`/`reopened`; repo-name case variants (`Microsoft/vscode`).
- New dependencies resolve on Python 3.13: fastembed 0.9.1 (onnxruntime 1.32.0),
  pgvector 0.5.1, pytest 9.2.0.

## Approaches considered

| Decision | Chosen | Rejected, and why |
|---|---|---|
| Product | **Fix finder** for errors in an ecosystem | Maintainer triage: needs deep per-repo history, the snapshot holds ~2.4% of each repo (kept as a later feature). Text-to-SQL analyst: drifts to "chat with data", and the LLM writes the SQL. |
| Corpus | **Focused ecosystem, kept live** | Broad + frozen: stays a proof of concept (42% of issues from tiny repos, data ends 2022-03). |
| Order | **Engine first on the snapshot slice** | Ingestion first: weeks of plumbing before learning whether retrieval works; a moving corpus makes tuning comparisons meaningless. |
| Embedding runtime | **fastembed (ONNX)** — *Claude's call* | sentence-transformers + torch: ~1 GB+ install on a nearly full disk; same model either way. |

## Architecture

```
raw_issues ──(db/transform_issues.sql)──▶ issues ──(engine.embed)──▶ issue_embeddings
 (snapshot)                                │  search_tsv (GIN)           embedding vector(384) (HNSW)
                                           └──────────┬──────────────────────┘
                                    search_issues(q, q_vec, k, mode)   ← SQL function: keyword + vector + RRF
                                                      │
                          engine.search.search() ─ scripts/search.py (CLI) ─ scripts/eval_retrieval.py
```

Later stages add `issue_comments`, a GitHub API loader writing to the same tables
(`source = 'github_api'`), the RAG generator, and a FastAPI service with a web UI.

## Decisions

**`focus_repos(repo text PRIMARY KEY)`**, lowercase, 30 rows:
pytorch/pytorch, tensorflow/tensorflow, pandas-dev/pandas, numpy/numpy,
scikit-learn/scikit-learn, huggingface/transformers, huggingface/datasets, keras-team/keras,
matplotlib/matplotlib, jupyter/notebook, jupyterlab/jupyterlab, ray-project/ray,
mlflow/mlflow, pytorch/vision, dask/dask, scipy/scipy, streamlit/streamlit, explosion/spacy,
pytorchlightning/pytorch-lightning, google/jax, microsoft/onnxruntime, ultralytics/yolov5,
facebookresearch/detectron2, tensorflow/models, apache/airflow, open-mmlab/mmdetection,
nvidia/apex, python/mypy, pypa/pip, conda/conda.

**`issues`** (one row per real issue, any source):
`issue_id bigint PK` · `repo text` (lowercase) · `number integer` · `title text` ·
`body text` (opening post, HTML comments removed, never NULL) · `state text`
(`open`|`closed`) · `state_reason text NULL` · `created_at timestamptz` ·
`closed_at timestamptz NULL` · `updated_at timestamptz` · `comment_count integer` ·
`labels text[] DEFAULT '{}'` · `source text` (`stack`|`github_api`) ·
`search_tsv tsvector` generated: title weighted A, body weighted B, `'english'` config.

**Snapshot transform rules** (`db/transform_issues.sql`):
exclude pull requests · keep only focus repos (case-insensitive match) · require an `opened`
event · order events by their parsed datetime, not array position · title = first non-null
title · body = the `opened` event's text with `<!-- … -->` removed and surrounding
whitespace trimmed · `created_at` = the `opened` time · state = the last of
opened/closed/reopened · `closed_at` = that close's time when closed, else NULL ·
`comment_count` = events of type `comment` · `updated_at` = latest event time ·
`labels` empty, `state_reason` NULL, `source = 'stack'`.
Re-runnable as an upsert: `INSERT … ON CONFLICT (issue_id) DO UPDATE … WHERE
issues.source = 'stack'`, so API rows (fresher) are never overwritten and rows that depend
on an issue (its embedding) survive re-runs. *Claude's call:* a delete-then-insert would
cascade-delete every embedding on each re-run. If the cleaning rules change, re-embed with
`TRUNCATE issue_embeddings` followed by the embedding job.

**Retrieval unit:** one vector per issue from `title + "\n\n" + body`; the model truncates at 512 tokens.

**Embedding model:** `BAAI/bge-small-en-v1.5` via fastembed, 384 dimensions,
unit-normalized; queries get the prefix
`Represent this sentence for searching relevant passages: `.

**Keyword query:** OR of the query's lexemes (`plainto_tsquery`, with `&` turned into `|`),
ranked by `ts_rank_cd`. AND semantics on a pasted error matches almost nothing.

**Fusion:** Reciprocal Rank Fusion, constant 60, top 50 candidates from each list; ties broken by `issue_id`.

**Evaluation (frozen):** `eval/queries.jsonl`, at most 200 queries built from closed issues
whose body contains a Python exception line. Query = that line with user-specific parts
removed (quoted strings, paths, hex, numbers), simulating a different user hitting the same
error. Relevant = every issue whose masked line is identical. Lines shorter than 25
characters after masking, and groups larger than 20 issues, are dropped as too generic.
Seed 42. Metrics: Recall@10 and MRR@10 for keyword, vector and hybrid.
*Known limitation:* the query text appears in the target issue, which favours keyword
search. A harder set (LLM-paraphrased queries, API duplicate links) comes in a later stage.

## Retrieval v1.1 (scoped 2026-12-02)

**Why.** Show a retrieval pipeline built the way a production team would build one. Every
change starts from a measured v1 failure, is tuned on data the final numbers never see, and
ships only if its gain is bigger than the noise. Retrieval holds most of the project's
decisions and most of its possible gains, so this stage has no time limit (the user's call).

**v1 failures it targets** (frozen set, n=200; hybrid recall@10 0.564, MRR@10 0.417):
1. Keyword ranking favours long issues: `ts_rank_cd` runs without normalization. The median
   body of the keyword #1 hit is 6,648 chars, against 2,746 for right answers.
2. Documents are cut at 512 tokens. Vector search finds the answer in the top 10 for 61% of
   pairs whose error line is inside that window, and for 31% when it is past it.
3. In a pasted trace longer than 512 tokens, the final exception line is never embedded.
4. A real 10k-char traceback paste takes 2.4–5.2 s, almost all of it in the keyword ranking,
   and every mode pays that cost. One-line queries take about 90 ms at p95.
5. At n=200, recall@10 has error bars of about ±0.07, which hides small changes.

**Self-retrieval is accepted, not fixed** (the user's call). The query text appears in the
target issue, which mirrors the product's main use: a user pastes the error line a library
threw. A harder query set stays a later-stage item.

**Goals:**
- a dev/test split;
- error bars on every number, and paired comparisons between runs;
- latency reported with every run;
- fixes for failures 1–4, each run as its own measured experiment.

**Non-goals:** a bigger embedding model (bge-base and bge-large are also capped at 512
tokens and slower on CPU) · fine-tuning · a reranker · tuning the RRF constant or the
candidate depth · chunking (below) · a traceback query set.

**Anti-goals:** keeping a change whose gain is within the noise · editing
`eval/queries.jsonl` · using a test-set result to make a decision.

**Approaches considered**

| Decision | Chosen | Rejected, and why |
|---|---|---|
| Eval (the user's call) | **Dev/test split.** Dev = the 251 eligible groups the frozen set did not sample. Test = the frozen 200. | Tune and report on the same 200: tuning on the reported set inflates its numbers. Merge everything into 451: error bars a third narrower, but nothing held out. |
| Truncation, *Claude's call* | **Error-first passage:** title, then the issue's exception lines, then the body. | Chunk the body into several vectors per issue: needs a new table, new SQL and several vectors per issue. The eval defines relevance by the error line, so it cannot show what chunking would add beyond error-first. Revisit when a description-style query set exists. |

**Decisions**
- **Dev set** `eval/dev.jsonl`: every eligible group (same rules as the frozen set) whose
  masked line is not in `eval/queries.jsonl`, sorted by masked line, with qids 1..n. Today
  that is 251 groups. The build aborts if any frozen query no longer matches its group exactly.
- **Test-set discipline:** the test set is run twice, for the v1 baseline (which must
  reproduce `eval/results.json` exactly) and for the final v1.1. Every run is committed
  under `eval/runs/`, so anyone can count how often the test set was looked at.
  *Claude's call:* this is stricter than "run test when a change is kept", because a test
  result seen mid-stage can steer the next experiment.
- **Error bars:** 95% percentile bootstrap over queries, 10,000 resamples, seed 0. Paired
  comparisons resample the per-query differences between two runs on the same set.
- **Keep rule** (hybrid mode, dev set, against the current champion run): keep a change when
  recall@10 or MRR@10 has a paired-difference CI entirely above 0, neither metric's CI is
  entirely below 0, and hybrid p95 latency is ≤ 300 ms. Otherwise revert it, and commit the
  run anyway as the record. The query extractor is the exception: it leaves every eval query
  unchanged, so unit tests and latency judge it.
- **Latency budget:** hybrid p95 ≤ 300 ms over the dev queries, and ≤ 1 s for a real
  10k-char traceback paste through `search()`.
- **Query text** `search_text(paste)` (option B, the user's call): input of at most 1,800
  characters is searched exactly as typed, as in v1. That is less than 512 tokens: the
  tokenizer gives about 1,950 chars of prose or about 1,860 of traceback per 512 tokens.
  So a short description keeps the context around an error line. Longer input is reduced
  to its Python exception lines (the eval's line shape): distinct, in order of first
  appearance, keeping the last 3, each cut to 1,000 characters, joined by newlines. With
  none, it uses the last 1,800 characters. Keyword search and vector search both use it.
  For every eval query (all are 694 chars or shorter) it returns the query unchanged.
  Rejected: reducing every input (option A), which drops "M1 Mac", "worked on 4.29" and
  similar context from a short description that has an error on its own line; and cutting
  out only the stack frames, which needs more code for a gain nothing here measures.
  Retrieval quality for descriptions and mixed inputs is unmeasured.
- **Keyword normalization:** `search_issues` gets a fifth parameter, `kw_norm integer`,
  passed to `ts_rank_cd` as its normalization bitmask. It is swept on dev over 0, 1, 2, 4,
  8 and 16. The value with the best hybrid MRR@10 becomes the default if it passes the keep
  rule. It is not re-swept after the passage change (*Claude's call*: one interaction left
  unmeasured, noted in the results).
- **Error-first passage:** `issue_text(title, body)` = title, then the body's exception
  lines (same extractor), then the body. The text changes for the 829 issues that have an
  exception line. It needs a full re-embed (about 12 min), with the v1 vectors kept in a
  backup table until the keep decision.

**Order:** eval tooling and baselines → query extractor → keyword normalization →
error-first passage → final test-set report.

**Results** (2026-12-07; run files in `eval/runs/`).

Experiments, dev set (251 queries), hybrid mode, paired Δ against the champion at the time:

| experiment | against | ΔRecall@10 [95% CI] | ΔMRR@10 [95% CI] | hybrid p95 | decision |
|---|---|---|---|---|---|
| query extractor | v1 | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 107 ms | kept (judged by unit tests and latency) |
| kw_norm 0 | v1 | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 118 ms | wiring check |
| kw_norm 1 | v1 | +0.006 [−0.012, 0.024] | +0.024 [0.006, 0.044] | 107 ms | swept |
| kw_norm 2 | v1 | −0.076 [−0.122, −0.033] | −0.163 [−0.212, −0.114] | 122 ms | swept |
| **kw_norm 4** | v1 | **+0.141 [0.098, 0.186]** | **+0.125 [0.096, 0.157]** | 128 ms | **kept, now the default** |
| kw_norm 8 | v1 | −0.029 [−0.069, 0.011] | −0.107 [−0.148, −0.066] | 137 ms | swept |
| kw_norm 16 | v1 | −0.010 [−0.028, 0.007] | +0.019 [0.001, 0.038] | 129 ms | swept |
| **error-first passages** | kwnorm-4 | **+0.162 [0.119, 0.205]** | **+0.198 [0.155, 0.241]** | 136 ms | **kept** |
| keyword word cap (50 rarest) | errfirst | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 127 ms | kept (judged by paste latency; changes no eval query) |

Final test set (the frozen 200 queries, second and last run), v1.1 against v1:

| mode | Recall@10 v1 → v1.1 | Δ [95% CI] | MRR@10 v1 → v1.1 | Δ [95% CI] |
|---|---|---|---|---|
| keyword | 0.399 → 0.769 | +0.369 [0.305, 0.436] | 0.170 → 0.409 | +0.239 [0.199, 0.281] |
| vector | 0.505 → 0.907 | +0.402 [0.337, 0.466] | 0.389 → 0.756 | +0.367 [0.314, 0.423] |
| **hybrid** | **0.564 → 0.928** | +0.364 [0.300, 0.428] | **0.417 → 0.767** | +0.349 [0.295, 0.406] |

Hybrid p95 on the test set: 95 ms → 90 ms. A real 10k-char traceback paste: 4.7 s in v1 → 0.2 s
after the query extractor. The final review found that this did not hold in general: keyword cost
grows with the number of distinct query words (about 100 words ≈ 1 s on 4,469 issues), and the
extractor caps characters, not words. So the keyword query now keeps only the query's 50 rarest
words (`query_terms`, with per-word issue counts precomputed in the `lexeme_stats` materialized
view). 50 is the most distinct words any eval query has, so no eval query changes: dev run
`wordcap` against `errfirst` gives Δ 0.000 in every mode, hybrid p95 127 ms. Real tracebacks
from the corpus through `search()` (40 per row, one warm run), before → after the cap:

| paste | median | p95 | max | over 1 s |
|---|---|---|---|---|
| 1,000–1,800 chars, searched as typed (option B, as in v1) | 0.91 → 0.38 s | 1.41 → 0.47 s | 1.65 → 0.55 s | 13 → 0 of 40 |
| over 1,800 chars, cut to 10k | 0.05 → 0.06 s | 1.22 → 0.33 s | 2.39 → 0.62 s | 4 → 0 of 40 |

Rarity is a blunt signal: a line number such as `12` counts as rare though it means nothing.
It only decides which words go when a query has more than 50.

What the numbers do and don't show:
- **Why it works.** `kw_norm` 4 is a proximity flag, not a length flag: it divides by the mean
  distance between matches, so issues that hold the error line intact win. It shrinks the length
  bias only partly (median body of the keyword #1 hit 7,642 → 4,556 chars, right answers 2,391).
  Error-first passages help long issues (vector recall 0.527 → 0.908 when a relevant issue is
  over 1,800 chars) and also short ones the model already read whole (0.793 → 0.975). That second
  gain is emphasis, not truncation: the error line now leads the passage.
- **Eval bias.** Both kept changes reward an issue that contains the query's exact line, which
  is how this eval defines a right answer (self-retrieval, accepted above, not fixed). Real pastes will likely
  gain less. Description-style and mixed queries are unmeasured, and the error-first emphasis
  could hurt them.
- **Ceiling.** Test hybrid recall@10 is 0.928, so this eval has little room left to tell future
  changes apart. The next retrieval change needs a harder eval first (leave-one-out tracebacks,
  descriptions).
- **Hybrid vs vector.** In v1, hybrid beat vector alone on recall (test +0.059 [0.021, 0.098]).
  In v1.1 the paired difference is no longer significant: test recall +0.021 [−0.006, 0.051],
  MRR +0.010 [−0.036, 0.055]; dev is the same. On this eval the keyword half no longer adds a
  measurable gain over vector alone. Fusion was a non-goal for this stage.
- **Unmeasured interaction:** `kw_norm` was not re-swept after the passage change.

## Eval: query styles (scoped 2026-12-09)

**Why.** Before anything more is built on retrieval (answers, then the product), measure how it
does on what users actually paste. Every eval query today is one masked error line. Users also
paste a whole traceback, or describe the problem in words, and both are unmeasured (v1.1
Results, "Eval bias"). This stage measures them. It changes no retrieval code.

**Where the queries come from: two issues, same error.** Some corpus issues share their error
line with another issue: these are the eval's groups. Issue A's own text becomes the query, once
per style. The other closed issues in A's group are the right answers, and A is removed from the
results before scoring. A was written by someone other than the authors of the answers, so a
match is not self-retrieval. Recon (2026-12-09): 57 groups have an issue A plus at least one
other closed issue, and 25 of those groups are in the test set. They hold 147 candidate
traceback queries and 149 description queries.

**Goals:**
- recall@10 and MRR@10 for each style and mode (keyword, vector, hybrid), with 95% CIs and latency;
- each style's paired difference from the `line` style on the same source issues;
- a held-out split that follows the existing dev/test split.

**Non-goals:** improving retrieval for any style · LLM-written queries · queries taken from issues
outside the 30 repos · a "whole body" style · changing the keep rule (it is still judged on
`eval/dev.jsonl`).

**Anti-goals:** scoring a query whose own issue can be returned · tuning on `styles-test.jsonl` ·
comparing these numbers with `dev.jsonl` numbers as if they measured the same thing (the queries
are unmasked, A is excluded, and A is removed from the answers).

**Approaches considered**

| Decision | Chosen | Rejected, and why |
|---|---|---|
| Query source (the user's call) | **Two issues, same error** (leave-one-out inside the 30 repos). The text is real, and every style comes from the same issues with the same answers, so the styles compare directly. | LLM-written descriptions of today's 451 groups: about 8× more groups, but synthetic. The LLM may reuse the issue's own words, the LLM choice would have to be made now, and it can't produce an honest traceback. Revisit if a style needs tuning. Issues from other repos as query text: out, because the product covers ML repos only. Duplicate links: 55 "duplicate of #N" comments exist, and none of their targets is in the corpus. |
| Excluding A, *Claude's call* | **A filter in Python:** fetch k+1 results, drop A, keep k. | An `exclude` parameter on `search_issues`. It is exact, because A would also stop taking a candidate slot inside RRF, but that inaccuracy is far below these error bars. |
| Error bars, *Claude's call* | **Resample groups.** | Resample queries: queries from one group share their answers and rise and fall together, so this would fake precision. |

**Decisions**
- **Groups and answers.** The groups are the entries of `eval/dev.jsonl` and `eval/queries.jsonl`.
  An entry's key is its masked line, and its answers are its `relevant` list. A source issue A is
  any corpus issue, open or closed, whose first error line masks to a group's key. "First error
  line" uses the same Postgres pattern as `scripts/build_eval_set.py`. A's answers are the
  group's `relevant` minus A. If nothing is left, A is skipped. The build aborts if an entry's
  `relevant` no longer equals the closed issues whose first error line masks to its key, because
  that means the corpus changed. This is the same check `dev_queries` makes.
- **Split.** A group's queries go to `eval/styles-dev.jsonl` if its key is in `dev.jsonl`, and to
  `eval/styles-test.jsonl` if its key is in `queries.jsonl`.
- **Styles.** Each style is built from A's opening post and kept as A wrote it, without masking:
  A really is a different user from the answers' authors.
  - `line`: A's first error line, the one that put A in the group.
  - `traceback`: a traceback block runs from the start of the line that holds its header through
    the exception line that closes it (`engine.errors.ERROR_LINE`). The header is
    `Traceback (most recent call last):`, or the same words without the colon, as IPython and Colab
    print them. An exception line that opens a nested traceback, like TensorFlow's
    `ImportError: Traceback (most recent call last):`, does not close the block. The query is A's
    first block that holds an exception line masking to A's group. There is none when no block does.
    *Claude's call:* a chained traceback is cut at the link that holds the group's error, though real
    chained pastes are longer. *Revised after the final review (2026-12-09):* the first version
    looked only for the header with its colon, so it missed notebook tracebacks. It also took A's
    first block, even when that block belonged to another error.
  - `description`: the body with fenced code blocks, traceback blocks (as defined for `traceback`)
    and exception lines removed, and whitespace collapsed. It is kept only if at least 200
    characters remain. Error text mentioned inside a sentence stays, as a user might type it.
- **Queries go through `search()`** as a user's paste does, so `search_text` cuts a query over
  1,800 characters down to its exception lines.
- **File format:** one JSON object per line, `{"qid", "group", "style", "source", "query", "relevant"}`.
  `group` is the masked line and `source` is A's `issue_id`. qids run 1..n in the order (group, source, style).
- **Build.** `scripts/build_eval_set.py --styles` writes both files. Like `queries.jsonl`,
  `styles-test.jsonl` is frozen once committed, and the script refuses to overwrite it.
- **Scoring.** `evaluate()` drops a query's `source` from its results before scoring: it fetches
  k+1, drops the source, and keeps k. Sets without `source` behave as before, so `dev.jsonl`
  must reproduce `dev-wordcap` exactly.
- **Report**, for each style and mode:
  - recall@10 and MRR@10, as the mean over groups of each group's mean, each with a 95% bootstrap
    CI over groups (10,000 resamples, seed 0);
  - p50 and p95 latency, reported but not gated;
  - each style's paired difference from `line`. Every A has a `line` query, so the difference is
    taken per source issue, averaged per group, and bootstrapped over groups.

  Runs are written to `eval/runs/styles-dev-{name}.json` and `eval/runs/styles-test-{name}.json`.
- **Test-set discipline.** `styles-test.jsonl` is run once in this stage, as the v1.1 baseline for
  these styles. Its next run is the final report of a later retrieval stage. *Revised (the user's
  call, 2026-12-09):* the traceback fix above changed both files after the test set's first run,
  so it was rebuilt and run a second time. It fixed the measurement, not retrieval, and both runs
  are committed. `styles-{dev,test}-v1.1.json` belong to the first files (commit 189413a), and
  `styles-{dev,test}-v1.1-sets2.json` belong to the rebuilt ones.
- **Learn-by-doing.** This stage has no core SQL, so there is no `TODO(human)`. *Claude's call.*

**Order:** extractors → builder and the two files → scoring and report → dev run and write-up →
one test run. Results are added to this section, as in v1.1.

**Limits known in advance:**
- About 32 dev groups and 25 test groups give CIs of roughly ±0.15. That is enough to show a large
  gap between styles, and too coarse to judge small tuning changes.
- A right answer is still an issue with the same error line. A description query that finds an
  issue with the same symptoms but a different error line counts as a miss.

**Results** (2026-12-09; run files `eval/runs/styles-dev-v1.1.json` and `eval/runs/styles-test-v1.1.json`).

The dev set has 32 groups: 98 line queries, 67 traceback queries (from 27 groups) and 72
description queries (from 30 groups). Scores are group-level means, with 95% CIs over groups:

| style | mode | Recall@10 [95% CI] | MRR@10 [95% CI] | p95 ms |
|---|---|---|---|---|
| line | keyword | 0.552 [0.407, 0.698] | 0.336 [0.224, 0.457] | 134 |
| line | vector | 0.719 [0.583, 0.842] | 0.590 [0.465, 0.710] | 112 |
| line | **hybrid** | **0.713 [0.575, 0.840]** | **0.611 [0.483, 0.736]** | 100 |
| traceback | keyword | 0.254 [0.112, 0.414] | 0.114 [0.043, 0.205] | 515 |
| traceback | vector | 0.543 [0.382, 0.699] | 0.433 [0.291, 0.578] | 510 |
| traceback | **hybrid** | **0.513 [0.343, 0.685]** | **0.347 [0.217, 0.492]** | 562 |
| description | keyword | 0.089 [0.006, 0.189] | 0.024 [0.003, 0.053] | 494 |
| description | vector | 0.167 [0.034, 0.300] | 0.131 [0.033, 0.249] | 520 |
| description | **hybrid** | **0.159 [0.045, 0.286]** | **0.089 [0.015, 0.187]** | 525 |

Difference from the `line` query of the same source issue, averaged per group:

| style | mode | ΔRecall@10 [95% CI] | ΔMRR@10 [95% CI] |
|---|---|---|---|
| traceback | keyword | −0.244 [−0.414, −0.080] | −0.232 [−0.361, −0.111] |
| traceback | vector | −0.117 [−0.214, −0.037] | −0.080 [−0.163, −0.005] |
| traceback | hybrid | −0.131 [−0.234, −0.043] | −0.245 [−0.367, −0.135] |
| description | keyword | −0.421 [−0.577, −0.269] | −0.271 [−0.387, −0.165] |
| description | vector | −0.549 [−0.701, −0.397] | −0.440 [−0.568, −0.316] |
| description | hybrid | −0.539 [−0.687, −0.389] | −0.498 [−0.629, −0.367] |

Hybrid minus vector (per-query differences averaged per group, CIs over groups): line R −0.006 [−0.060, 0.047], MRR +0.021 [−0.043, 0.081];
traceback R −0.030 [−0.113, 0.054], MRR −0.086 [−0.207, 0.030]; description R −0.008
[−0.108, 0.089], MRR −0.043 [−0.110, 0.006].

What the numbers do and don't show:
- **A single error line was the easy case.** With its own issue excluded, a raw error line finds
  another issue with the same error at hybrid Recall@10 0.713. On `dev.jsonl` the figure is 0.942,
  where the answer is usually the issue the line came from. The two sets have different queries
  and groups, so this is not a paired comparison. Still, it suggests how much of the old number
  came from issues finding themselves.
- **A traceback does worse than its own error line,** with significant drops in every mode
  (hybrid MRR −0.245). 56 of the 67 tracebacks are 1,800 characters or shorter, so `search_text`
  searches them as typed, frames included. A likely cause is that the frames add words the
  answers don't share: paths, user names, file names. Keyword search scores lowest on tracebacks
  (Recall@10 0.254 dev, 0.232 test). That fits, because its 50 rarest words would be exactly such
  tokens. But its drop from the line is not significantly larger than vector's (dev −0.127
  [−0.319, 0.063], test −0.013 [−0.169, 0.167]), so the cause stays unmeasured. Tracebacks over 1,800 characters get cut to their exception lines, and the two sets
  disagree on them. On dev they do no better than shorter ones (hybrid Recall@10 0.284 vs 0.516,
  11 queries in 8 groups). On test they do much better (0.888 vs 0.208, 12 queries in 8 groups).
  Both subsets are too small to settle it, but on test this points at searching a short traceback
  as typed as the weak step.
- **Descriptions mostly fail:** hybrid Recall@10 0.159, which is −0.539 against the line. The
  engine finds issues through their error text, and prose without that text rarely reaches the
  same error group. The second known limit applies here: an issue with the same symptom under a
  different error line counts as a miss, and this eval can't say how often that happens.
- **Unfenced code in descriptions** (24 of 72 dev queries and 25 of 71 test queries; the build
  keeps it, because only fenced code is removed). Its effect is inconclusive. On dev, those queries
  score lower than prose only (hybrid Recall@10 0.051 in 10 groups vs 0.174 in 25). On test they
  score higher (0.200 in 10 groups vs 0.061 in 22). Pure prose does no better than the description
  numbers above, and on test it does worse.
- **Hybrid vs vector:** no style shows a significant difference, so the keyword half adds nothing
  measurable for any input style (open finding 2 of v1.1). On tracebacks, hybrid's MRR leans
  below vector's.
- **Latency:** traceback and description queries take about 0.5 s at p95 in every mode, against
  0.10–0.13 s for lines. That is within the 1 s paste budget. The 300 ms p95 budget was set for
  line queries. The three modes cost about the same, because every mode embeds the query
  (`engine/search.py`) and `search_issues` builds both candidate lists before it filters by mode
  (`db/004`). The keyword list's cost grows with the query's distinct words.
- **Precision:** with 27–32 groups the CIs are about ±0.15, as expected. The gaps between styles
  are larger than that, so the order line > traceback > description holds. Smaller differences
  within one style don't show.
- **Limits found in the final review** (counted on both sets):
  - **Notebook tracebacks are missed.** IPython and Colab print the header without its colon
    (`ModuleNotFoundError    Traceback (most recent call last)`), and the extractors look for the
    colon. 27 of 182 sources (dev 14 of 98, test 13 of 84) have only such tracebacks. They get no
    traceback query, and their frames stay in their description. So the traceback numbers describe
    standard Python tracebacks only, and the description numbers include some frames. These 27 are
    exactly the gap between recon's 147 traceback candidates and the 120 built. A TensorFlow DLL
    error that nests a traceback inside its own message (`ImportError: Traceback (most recent call
    last):`) leaks its inner frames into 4 test descriptions.
  - **5 of 120 traceback queries end at a different error than their group's line** (dev qids 60,
    152 and 222; test qids 30 and 185). Their body holds two errors, and the first traceback belongs
    to the other one, so these queries are scored against the wrong answers.
  - **A body the snapshot truncated can start inside a code fence.** That flips the fence pairing,
    so code stays and prose goes. Seen once (test source 1141528699).

How the extra numbers were computed: the subsets and the hybrid-minus-vector figures come from
the run files through `group_scores`. For hybrid minus vector, `against` is the vector run of the
same style. "Long" means over `FIT_CHARS` (1,800) characters. "Code signs" means a match of
`\bimport \w|\bdef \w+\(|\w+ = \w+\(|File "`. In the run files, the headline numbers live
under `groups`. The `recall@10` and `mrr@10` beside them come from `evaluate()`: they are
query-weighted, with CIs over queries, and they are not the ones reported here.

**Held-out test set** (the frozen `styles-test.jsonl`, its one run in this stage): 25 groups, with
84 line queries, 53 traceback queries (21 groups) and 71 description queries (25 groups).

| style | mode | Recall@10 [95% CI] | MRR@10 [95% CI] | Δ vs line: Recall@10 | Δ vs line: MRR@10 | p95 ms |
|---|---|---|---|---|---|---|
| line | keyword | 0.528 [0.357, 0.700] | 0.233 [0.130, 0.356] | | | 79 |
| line | vector | 0.674 [0.522, 0.817] | 0.539 [0.399, 0.679] | | | 76 |
| line | **hybrid** | **0.717 [0.578, 0.847]** | **0.568 [0.429, 0.706]** | | | 71 |
| traceback | keyword | 0.232 [0.094, 0.400] | 0.139 [0.053, 0.240] | −0.374 [−0.551, −0.201] | −0.154 [−0.264, −0.070] | 584 |
| traceback | vector | 0.333 [0.204, 0.474] | 0.327 [0.191, 0.475] | −0.361 [−0.559, −0.166] | −0.235 [−0.426, −0.052] | 552 |
| traceback | **hybrid** | **0.374 [0.229, 0.524]** | **0.286 [0.150, 0.438]** | −0.378 [−0.577, −0.173] | −0.326 [−0.487, −0.173] | 526 |
| description | keyword | 0.060 [0.014, 0.118] | 0.038 [0.004, 0.094] | −0.511 [−0.684, −0.340] | −0.201 [−0.303, −0.113] | 503 |
| description | vector | 0.057 [0.013, 0.114] | 0.044 [0.004, 0.098] | −0.644 [−0.785, −0.493] | −0.535 [−0.674, −0.399] | 481 |
| description | **hybrid** | **0.080 [0.013, 0.179]** | **0.072 [0.004, 0.160]** | −0.666 [−0.802, −0.520] | −0.534 [−0.671, −0.398] | 486 |

Hybrid minus vector on test (per-query differences averaged per group): line R +0.043 [−0.078, 0.174], MRR +0.029
[−0.091, 0.153]; traceback R +0.041 [−0.005, 0.101], MRR −0.041 [−0.125, 0.044]; description
R +0.023 [0.000, 0.067], MRR +0.028 [−0.006, 0.074].

**Dev and test agree** on the main findings:
- a line scores about 0.72 Recall@10 in hybrid mode on both;
- the order line > traceback > description holds on both;
- every Δ against the line is significantly below 0 on both;
- hybrid and vector are not significantly apart on either.

**They differ in size:** on test, tracebacks (Recall@10 0.374 vs 0.513) and descriptions (0.080 vs
0.159) fall further below the line. Their CIs overlap, as expected with about 25 groups per set.
The two small subsets above (long tracebacks, descriptions with code) point in opposite directions
on the two sets, so no conclusion rests on them.

## Roadmap (one implementation plan per stage)

1. **Retrieval engine v1** on the snapshot slice: clean `issues`, embeddings, hybrid search
   function, CLI, frozen eval and baseline numbers.
1.1. **Retrieval v1.1** (section above): a dev/test eval with error bars and latency, a query
   extractor, keyword normalization, error-first passages.
1.2. **Eval: query styles** (section above): traceback and description queries from issues
   that share an error, scored with the source issue excluded.
2. **RAG answers:** `issue_comments` (snapshot events + API comments), SQL that finds the
   comment that resolved an issue (e.g. last maintainer comment before close), prompt with
   cited threads, LLM generation, checks that citations are valid, LLM-as-judge for grounding.
3. **Live ingestion:** GitHub API loader for `focus_repos` using an `updated_at` watermark,
   upserts, re-embedding only changed issues, freshness in ranking.
4. **Product surface:** FastAPI `/search` and `/answer`, a small web UI, the SQL context
   panel (occurrences over time, repos affected), deployment.

## Open questions (the user's)

- **Demo form:** a live hosted demo, or the repo plus a video? This decides hosting and
  who pays for LLM calls. Needed before stage 4.
- **LLM for generation:** Claude API assumed. Needed before stage 2.

## Left to the builder

Internal helper names, test fixture layout, CLI output formatting, batch sizes.
