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
  *Superseded by the reranker round (roadmap 1.3, the user's call, 2026-12-09):* input with
  exception lines is now searched by them, at any length.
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

**Results** (2026-12-09; run files `eval/runs/styles-dev-v1.1-sets2.json` and
`eval/runs/styles-test-v1.1-sets2.json`, on the rebuilt query files; see "Revision" below).

The dev set has 32 groups: 98 line queries, 78 traceback queries (from 29 groups) and 71
description queries (from 30 groups). Scores are group-level means, with 95% CIs over groups:

| style | mode | Recall@10 [95% CI] | MRR@10 [95% CI] | p95 ms |
|---|---|---|---|---|
| line | keyword | 0.552 [0.407, 0.698] | 0.336 [0.224, 0.457] | 103 |
| line | vector | 0.719 [0.583, 0.842] | 0.590 [0.465, 0.710] | 99 |
| line | **hybrid** | **0.713 [0.575, 0.840]** | **0.611 [0.483, 0.736]** | 92 |
| traceback | keyword | 0.291 [0.145, 0.448] | 0.130 [0.056, 0.220] | 567 |
| traceback | vector | 0.570 [0.423, 0.710] | 0.481 [0.340, 0.621] | 540 |
| traceback | **hybrid** | **0.533 [0.371, 0.693]** | **0.416 [0.279, 0.560]** | 522 |
| description | keyword | 0.089 [0.006, 0.189] | 0.024 [0.003, 0.053] | 493 |
| description | vector | 0.167 [0.034, 0.300] | 0.130 [0.031, 0.248] | 503 |
| description | **hybrid** | **0.159 [0.047, 0.287]** | **0.089 [0.015, 0.187]** | 489 |

Difference from the `line` query of the same source issue, averaged per group:

| style | mode | ΔRecall@10 [95% CI] | ΔMRR@10 [95% CI] |
|---|---|---|---|
| traceback | keyword | −0.239 [−0.400, −0.083] | −0.220 [−0.336, −0.112] |
| traceback | vector | −0.127 [−0.205, −0.058] | −0.085 [−0.177, 0.004] |
| traceback | hybrid | −0.134 [−0.232, −0.050] | −0.199 [−0.289, −0.115] |
| description | keyword | −0.420 [−0.577, −0.268] | −0.273 [−0.389, −0.166] |
| description | vector | −0.550 [−0.702, −0.398] | −0.445 [−0.575, −0.321] |
| description | hybrid | −0.539 [−0.687, −0.388] | −0.495 [−0.627, −0.365] |

Hybrid minus vector (per-query differences averaged per group, CIs over groups): line R −0.006
[−0.060, 0.047], MRR +0.021 [−0.043, 0.081]; traceback R −0.037 [−0.134, 0.051], MRR −0.065
[−0.192, 0.053]; description R −0.007 [−0.107, 0.093], MRR −0.041 [−0.108, 0.008].

**Held-out test set** (the rebuilt `styles-test.jsonl`; its second run, see "Revision"): 25 groups,
with 84 line queries, 65 traceback queries (24 groups) and 69 description queries (25 groups).

| style | mode | Recall@10 [95% CI] | MRR@10 [95% CI] | Δ vs line: Recall@10 | Δ vs line: MRR@10 | p95 ms |
|---|---|---|---|---|---|---|
| line | keyword | 0.528 [0.357, 0.700] | 0.233 [0.130, 0.356] | | | 69 |
| line | vector | 0.674 [0.522, 0.817] | 0.539 [0.399, 0.679] | | | 63 |
| line | **hybrid** | **0.717 [0.578, 0.847]** | **0.568 [0.429, 0.706]** | | | 64 |
| traceback | keyword | 0.215 [0.090, 0.360] | 0.121 [0.051, 0.201] | −0.294 [−0.452, −0.150] | −0.131 [−0.232, −0.051] | 526 |
| traceback | vector | 0.394 [0.255, 0.536] | 0.362 [0.226, 0.510] | −0.265 [−0.435, −0.109] | −0.179 [−0.317, −0.051] | 508 |
| traceback | **hybrid** | **0.429 [0.283, 0.580]** | **0.316 [0.181, 0.462]** | −0.282 [−0.445, −0.122] | −0.239 [−0.386, −0.102] | 560 |
| description | keyword | 0.052 [0.012, 0.105] | 0.019 [0.004, 0.039] | −0.518 [−0.689, −0.346] | −0.219 [−0.334, −0.122] | 491 |
| description | vector | 0.050 [0.010, 0.103] | 0.034 [0.004, 0.081] | −0.652 [−0.792, −0.502] | −0.545 [−0.685, −0.406] | 485 |
| description | **hybrid** | **0.076 [0.012, 0.172]** | **0.061 [0.004, 0.132]** | −0.691 [−0.826, −0.545] | −0.549 [−0.681, −0.417] | 494 |

Hybrid minus vector on test (per-query differences averaged per group): line R +0.043 [−0.078,
0.174], MRR +0.029 [−0.091, 0.153]; traceback R +0.035 [−0.002, 0.086], MRR −0.046 [−0.119,
0.026]; description R +0.026 [0.000, 0.071], MRR +0.026 [−0.006, 0.069].

What the numbers do and don't show:
- **A single error line was the easy case.** With its own issue excluded, a raw error line finds
  another issue with the same error at hybrid Recall@10 0.713 on dev and 0.717 on test. On
  `dev.jsonl` the figure is 0.942, where the answer is usually the issue the line came from. The
  sets have different queries and groups, so this is not a paired comparison. Still, it suggests
  how much of the old number came from issues finding themselves.
- **A traceback does worse than its own error line,** significantly on both sets in every mode, on
  recall and on MRR. The one exception is vector MRR on dev, whose CI just crosses 0. Hybrid Recall@10 drops by 0.134 on dev
  and 0.282 on test. Most tracebacks (67 of 78 on dev, 51 of 65 on test) are 1,800 characters or
  shorter, so `search_text` searches them as typed, frames included. A likely cause is that the
  frames add words the answers don't share: paths, user names, file names. Keyword search scores
  lowest on tracebacks (Recall@10 0.291 on dev, 0.215 on test). That fits, because its 50 rarest
  words would be exactly such tokens. But its drop from the line is not significantly larger than
  vector's (dev −0.112 [−0.299, 0.071], test −0.029 [−0.159, 0.115]), so the cause stays
  unmeasured.
- **Long tracebacks** (over 1,800 characters, cut to their exception lines) are where the sets
  disagree. On dev they score below the shorter ones (hybrid Recall@10 0.338 vs 0.530, 11 queries
  in 9 groups). On test they score far above them (0.901 vs 0.276, 14 queries in 9 groups). Both
  subsets are too small to settle it, but on test this points at searching a short traceback as
  typed as the weak step.
- **Descriptions mostly fail:** hybrid Recall@10 0.159 on dev and 0.076 on test, 0.54–0.69 below
  the line. The engine finds issues through their error text, and prose without that text rarely
  reaches the same error group. The second known limit applies here: an issue with the same symptom
  under a different error line counts as a miss, and this eval can't say how often that happens.
- **Unfenced code in descriptions** (21 of 71 dev queries and 21 of 69 test queries; the build
  keeps it, because only fenced code is removed). Its effect is inconclusive. On dev, those queries
  score lower than prose only (hybrid Recall@10 0.050 in 10 groups vs 0.174 in 25). On test they
  score higher (0.174 in 10 groups vs 0.078 in 22).
- **Hybrid vs vector:** no style shows a significant difference on either set, so the keyword half
  adds nothing measurable for any input style (open finding 2 of v1.1).
- **Latency:** traceback and description queries take about 0.5 s at p95 in every mode, against
  about 0.1 s for lines. That is within the 1 s paste budget. The 300 ms p95 budget was set for
  line queries. The three modes cost about the same, because every mode embeds the query
  (`engine/search.py`) and `search_issues` builds both candidate lists before it filters by mode
  (`db/004`). The keyword list's cost grows with the query's distinct words.
- **Dev and test agree** on the main findings:
  - a line scores about 0.72 Recall@10 in hybrid mode on both;
  - the order line > traceback > description holds on both;
  - every Δ against the line is below 0 on both, significantly in all but one case;
  - hybrid and vector are not significantly apart on either.

  **They differ in size:** on test, tracebacks and descriptions fall further below the line. Their
  CIs overlap, as expected with about 25–30 groups per set.
- **Precision:** with 24–32 groups the CIs are about ±0.15. The gaps between styles are larger than
  that, so the order line > traceback > description holds. Smaller differences within one style
  don't show.
- **Remaining limits:**
  - 4 sources hold a traceback that belongs to another error than their group's, so they get no
    traceback query.
  - A body the snapshot truncated can start inside a code fence. That flips the fence pairing, so
    code stays and prose goes. Seen once (test source 1141528699).
  - Partial frames pasted without a header stay in descriptions.

**Revision (2026-12-09).** The final review found two problems in the first query files.
- Notebook tracebacks were missed. IPython and Colab print the header without its colon, so 27 of
  182 sources (dev 14, test 13) got no traceback query, and their frames could stay in their
  description.
- 5 of 120 traceback queries ended at a different error than their group's.

The user chose to fix the extractor and rebuild both files (the `traceback` rule above), so the test
set ran a second time. That fixed the measurement, not retrieval. The rebuild added 33 notebook and
nested tracebacks and left no traceback without its group's error.

The first runs (`styles-{dev,test}-v1.1.json`, files as of commit 189413a) gave hybrid Recall@10:
- tracebacks: 0.513 on dev and 0.374 on test (now 0.533 and 0.429);
- descriptions: 0.159 on dev (unchanged) and 0.080 on test (now 0.076).

No conclusion changed.

How the extra numbers were computed: the subsets and the hybrid-minus-vector figures come from the
run files through `group_scores`. For hybrid minus vector, `against` is the vector run of the same
style. "Long" means over `FIT_CHARS` (1,800) characters. "Code signs" means a match of
`\bimport \w|\bdef \w+\(|\w+ = \w+\(|File "`. In the run files, the headline numbers live under
`groups`. The `recall@10` and `mrr@10` beside them come from `evaluate()`: they are query-weighted,
with CIs over queries, and they are not the ones reported here.

## Reranker (scoped 2026-12-09)

**Why.** Lines and tracebacks are the inputs the product is for. The query-styles eval showed that
hybrid search finds their answers but ranks them badly. On `styles-dev`, its ~90 candidates hold a
right answer for 0.922 of the line groups, but its top 10 hold one for only 0.713. Tracebacks do worse
(0.533), because their frames mislead both the search and the ranking. A cross-encoder reads the
query and each candidate together, and it re-sorts the list. Descriptions stay out of scope: their
candidates rarely hold an answer at all (ceiling 0.315). That is a query-side problem, and it waits
for the LLM in stage 2.

**How the recipe was chosen: a sweep on the dev sets** (2026-12-09). It was a throwaway script;
every configuration is in `eval/reranker-sweep.md`.

*The user's call:* pick on quality alone and ignore latency. The product will either call a hosted
API or run on a machine sized for it, not on this laptop.

The sweep re-sorted the hybrid list of every `styles-dev` query, with the source dropped, along
these choices:
- **model:** four fastembed cross-encoders;
- **depth:** 10, 20, 50 or 100;
- **order:** the reranker's order alone, or blended with the hybrid order by RRF;
- **for tracebacks:** two candidate lists (searched as typed, or by the exception lines), crossed
  with three reranker queries (as typed, the exception lines, or the last 600 characters).

The finalists also ran on `dev.jsonl`. What it found (group-level Recall@10):
- **Winner:** MiniLM-L-6 at depth 100, using its order alone, with the exception lines as both the
  search text and the reranker's query. Line goes 0.713 → 0.880 and traceback 0.533 → 0.874, both
  with CIs above 0. On `dev.jsonl` it goes 0.942 → 0.983.
- **Larger models buy nothing.** MiniLM-L-12 and bge-reranker-base tie on recall and score lower on
  MRR, at about 2× and 5.5× the cost.
- **The reranker's query decides everything.** Given the whole traceback, it drops tracebacks to
  0.131, with a CI below 0. The last 600 characters fail too (0.368). The frames pull it toward
  issues that share stack frames instead of the error.
- **Search alone helps.** Searching by the exception lines, with no reranker, already lifts
  tracebacks to 0.667.
- **Descriptions get worse the deeper they are reranked:** −0.07 at depth 100, with a CI that spans 0.

**Goals:**
- any input with exception lines is searched by those lines;
- a `rerank` mode in which MiniLM-L-6 re-sorts the whole hybrid list by the input's exception lines;
- each change judged by its own committed dev runs, then one final test report;
- paired comparisons between runs on the styles sets.

**Non-goals:** improving descriptions (stage 2) · a hosted rerank API (a deployment choice for stage
4) · speed work (int8 models, shorter passages) · fine-tuning the reranker · changes to
`search_issues` or other SQL · re-tuning `kw_norm` or the RRF constant · a mixed-input query style.

**Anti-goals:** letting the reranker read stack frames · reranking input that has no exception line ·
deciding anything from a test-set result · crediting the reranker with the gain from the search-text
change.

**Approaches considered**

| Decision | Chosen | Rejected, and why |
|---|---|---|
| Where reranking runs, *Claude's call* | **In Python, after the SQL.** `search_issues` stays the candidate finder, and `engine/rerank.py` re-sorts its list. | Inside Postgres: that needs an extension (pgml, plpython) the project doesn't use. A hosted rerank API (Cohere, Jina, Voyage): it's a model the sweep never tested, it sends users' errors to a third party, and it needs keys. That's a stage-4 deployment choice, and switching later touches one module. |
| Model (sweep) | **MiniLM-L-6** (`Xenova/ms-marco-MiniLM-L-6-v2`, 0.08 GB, in the installed fastembed). | MiniLM-L-12, jina-tiny, bge-reranker-base: the same recall or lower MRR, at equal or higher cost. |
| Depth (sweep) | **The whole hybrid list**: the keyword top 50 plus the vector top 50, about 90 issues. | 10, 20, 50: lower recall. Depth 10 can't change Recall@10 at all. |
| Order (sweep) | **The reranker's order alone.** | Blending with the hybrid order by RRF: about 0.05 lower on lines and tracebacks. |
| What the search and the reranker read (sweep; the user's call) | **The input's exception lines**, whenever it has any. | The traceback as typed (0.131 after reranking). Its last 600 characters (0.368). |
| Input without exception lines (the user's call) | **The hybrid order, unchanged.** | Reranking it: descriptions fall as depth grows. Blending by RRF: flat, and more code for no measured gain. |
| Latency (the user's call) | **Reported, not gated**, in this round. | The v1.1 budgets (300 ms p95, 1 s per paste). Reranking ~90 passages takes about 9 s per search on this laptop. |
| Learn-by-doing (the user's call) | **No `TODO(human)`.** Claude writes all of it. | |

**Decisions**
- **Search text.** This revises v1.1's option B; the user's call.
  - `search_text(text)` returns the input's exception lines whenever it has any, at any length.
    They come from the same extractor: distinct lines, the last 3, each cut to 1,000 characters,
    joined by newlines.
  - Input with none is kept as typed up to 1,800 characters; longer input keeps its last 1,800.
  - Keyword search and vector search both use it.
  - **What it changes on the eval sets:** 118 of the 143 traceback queries. The other 25 were
    already over 1,800 characters and already cut. It changes no line or description query.
  - **Two masked lines** across `dev.jsonl` and `queries.jsonl` are not exception lines by the
    Python pattern: `_mysql_exceptions.OperationalError: (, '')` and
    `subprocess.CalledProcessError: Command`. Their text stays the same.
- **The reranker's query** is the input's exception lines, joined by newlines. This is the same
  text `search_text` gives such input, but it is defined on its own, so change 2 does not depend on
  change 1 being kept.
- **The `rerank` mode** is `search(conn, query, k, mode="rerank")`.
  - **Input with exception lines:**
    1. Call `search_issues` in hybrid mode with k = 100, which returns its whole list.
    2. Fetch the candidates' title and body in one more query.
    3. Build each passage with `issue_text(title, body)`, the same error-first passage that is
       embedded.
    4. Score each (reranker query, passage) pair with MiniLM-L-6. The model cuts each pair at 512
       tokens.
    5. Sort by score, highest first; ties keep the hybrid order.
    6. Return the top k. `Hit.score` holds the reranker's score, and `kw_rank` and `vec_rank` keep
       their values.
  - **Input without exception lines:** exactly hybrid mode. That covers all 140 description
    queries, and the two masked lines above, which the sweep did rerank.
  - **The model** loads once per process from `~/.cache/fastembed`, the way bge-small does in
    `engine/embed.py`. `scripts/eval_retrieval.py` loads it before timing anything.
  - **The CLI:** `scripts/search.py` gains the mode, which becomes its default if it is kept.
- **Leaving the source out stays exact.** `evaluate()` fetches k+1 results and drops the source after
  reranking. Each pair is scored on its own, so the other candidates come out in the order the
  sweep gave them (it dropped the source before reranking).
- **Eval modes.** `rerank` joins keyword, vector and hybrid in both the `dev.jsonl` runs and the
  styles runs. *Claude's call:* the record shows every mode side by side. A run then takes about
  30–40 minutes per set on this laptop.
- **Comparing runs on the styles sets.**
  - `--against NAME` now works for `styles-dev` and `styles-test`. For each style and mode in both
    runs, it takes the difference per query (same qid), averages it per group, and bootstraps over
    groups (10,000 resamples, seed 0).
  - Every styles run also reports `rerank` minus `hybrid` per style, within the run, computed the
    same way. Every `dev.jsonl` run reports it per query, with `paired_delta`.
- **Keep rule for this round** (v1.1's rule, extended to the styles sets). A change is kept when,
  against the champion, all of these hold:
  - on `styles-dev`, recall@10 or MRR@10 has a paired CI entirely above 0 in at least one style;
  - on `styles-dev`, no style has either metric's CI entirely below 0;
  - on `dev.jsonl`, neither metric's CI is entirely below 0.

  Latency is reported, not gated. Each change is judged like this:
  - **change 1 (search text):** hybrid mode, against `styles-dev-v1.1-sets2` and `dev-source-filter`;
  - **change 2 (`rerank`):** `rerank` against `hybrid` within its own run.

  A change that fails is reverted, and its run is still committed.
- **Wiring checks.** The sweep already measured both changes, so the runs must agree with it.
  - **Change 1**, hybrid mode on `styles-dev`: line 0.713, traceback 0.667 (MRR 0.615), description
    0.159. `dev.jsonl` must not move: Δ 0.000.
  - **Change 2**, `rerank` mode on `styles-dev`: line 0.880 (MRR 0.799), traceback 0.874 (MRR
    0.804), description 0.159. `dev.jsonl`: 0.983 (MRR 0.908).
  - Small gaps can come from the two masked lines above and from float noise in batching. A larger
    gap means the build differs from the sweep, and it is investigated before the keep decision.
- **Run names:**
  - dev runs: `dev-searchtext`, `styles-dev-searchtext`, `dev-rerank`, `styles-dev-rerank`;
  - final: `test-v1.3` against `test-v1.1`, and `styles-test-v1.3` against `styles-test-v1.1-sets2`.
- **Test-set discipline.** Both test sets run once, after both keep decisions. It is the third run
  for each.

**Order:**
1. styles `--against`;
2. change 1 (search text) and its dev runs;
3. change 2 (the `rerank` mode) and its dev runs;
4. the final test report.

Results are added to this section, as in v1.1.

**Limits known in advance:**
- **The dev numbers are optimistic.** The recipe is the best of about 190 configurations on
  `styles-dev`. The test run gives the honest number.
- **The eval favours exception lines.** A right answer is an issue with the same exception line, so
  matching on exception lines wins partly by construction. What the frames would tell a person
  choosing among same-error issues (which library raised it, for example) is unmeasured.
- **Mixed input loses its prose.** In input that mixes an error line with prose ("worked on 4.29"),
  the prose is now dropped from both the search and the reranking. No eval style covers this; it is
  why v1.1's option B kept the prose.
- **Speed:** about 9 s per search in `rerank` mode on this laptop (i7-8665U, CPU only). Hybrid mode
  is unchanged.
- **Precision:** with about 30 groups per style, CIs are about ±0.15.

**Results** (2026-12-10; run files in `eval/runs/`). Dev sets, paired Δ against the champion at the time;
styles rows are group-level (per source issue, averaged per group, CIs over groups).

| change | set | mode | style | against | ΔRecall@10 [95% CI] | ΔMRR@10 [95% CI] | p95 ms | decision |
|---|---|---|---|---|---|---|---|---|
| search text | styles-dev | hybrid | line | v1.1-sets2 | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 78 | **kept** |
| search text | styles-dev | hybrid | traceback | v1.1-sets2 | **+0.134 [0.050, 0.232]** | **+0.199 [0.115, 0.289]** | 96 | **kept** |
| search text | styles-dev | hybrid | description | v1.1-sets2 | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 454 | **kept** |
| search text | dev.jsonl | hybrid | – | source-filter | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 125 | **kept** |
| `rerank` | styles-dev | rerank | line | hybrid, same run | **+0.167 [0.090, 0.257]** | **+0.188 [0.081, 0.295]** | 12,200 | **kept, now the CLI default** |
| `rerank` | styles-dev | rerank | traceback | hybrid, same run | **+0.207 [0.109, 0.319]** | **+0.189 [0.060, 0.318]** | 11,992 | **kept** |
| `rerank` | styles-dev | rerank | description | hybrid, same run | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 585 | **kept** |
| `rerank` | dev.jsonl | rerank | – | hybrid, same run | **+0.041 [0.021, 0.063]** | **+0.097 [0.063, 0.132]** | 13,004 | **kept** |

- **Search text:** traceback hybrid goes 0.533 → 0.667 (MRR 0.416 → 0.615), exactly the sweep's numbers.
  Keyword gains the most (+0.239), since frame words no longer compete with the error's. On
  `styles-dev`, every traceback is now searched by exactly the same text as its line: Δ against the
  line style is 0.000 in every mode. Traceback p95 falls from 522 ms to 96 ms, because the query is one line instead of a paste.
- **`rerank`:** line 0.713 → 0.880 (MRR 0.611 → 0.799), traceback 0.667 → 0.874 (MRR 0.615 → 0.804),
  `dev.jsonl` 0.942 → 0.983 (MRR 0.810 → 0.907): the sweep's numbers, within 0.001. Descriptions
  keep the hybrid order, so they don't move. Against `searchtext`, the three older modes show
  +0.000 on both sets. The cost is about 9–10 s per search (p50) on this laptop, and p95 is 12–13 s.

**Held-out test sets** (2026-12-10; the third and last run of each this stage; run files
`eval/runs/test-v1.3.json` and `eval/runs/styles-test-v1.3.json`, against `test-v1.1` and
`styles-test-v1.1-sets2`).

*Headline:* today's product (`hybrid` in v1.1) against the new one (`rerank` in v1.3), paired per
query; styles rows averaged per group, CIs over groups.

| set | style | Recall@10 v1.1 → v1.3 | Δ [95% CI] | MRR@10 v1.1 → v1.3 | Δ [95% CI] |
|---|---|---|---|---|---|
| `queries.jsonl` (200 masked lines) | – | 0.928 → **0.976** | +0.048 [0.022, 0.076] | 0.767 → **0.895** | +0.128 [0.082, 0.176] |
| `styles-test` | line | 0.717 → **0.864** | +0.148 [0.074, 0.228] | 0.568 → **0.713** | +0.146 [0.011, 0.277] |
| `styles-test` | traceback | 0.429 → **0.817** | +0.387 [0.249, 0.532] | 0.316 → **0.714** | +0.398 [0.248, 0.553] |
| `styles-test` | description | 0.076 → 0.076 | +0.000 [0.000, 0.000] | 0.061 → 0.061 | +0.000 [0.000, 0.000] |

How computed: once, from the run files with a short `python -c`:
`paired_delta(base["hybrid"]["per_query"], new["rerank"]["per_query"], m)` for `queries.jsonl`, and
`style_delta(new[s]["rerank"]["per_query"], base[s]["hybrid"]["per_query"], queries)` per style.

*Each change on its own* (so neither gets the other's credit):

| change | set | style | ΔRecall@10 [95% CI] | ΔMRR@10 [95% CI] |
|---|---|---|---|---|
| search text (`hybrid` v1.3 vs v1.1) | `styles-test` | traceback | +0.282 [0.122, 0.445] | +0.238 [0.101, 0.385] |
| search text | `styles-test` | line, description | +0.000 | +0.000 |
| search text | `queries.jsonl` | – | +0.000 | +0.000 |
| `rerank` minus `hybrid`, v1.3 | `styles-test` | line | +0.148 [0.074, 0.228] | +0.146 [0.011, 0.277] |
| `rerank` minus `hybrid`, v1.3 | `styles-test` | traceback | +0.105 [0.044, 0.180] | +0.160 [0.016, 0.303] |
| `rerank` minus `hybrid`, v1.3 | `queries.jsonl` | – | +0.048 [0.022, 0.076] | +0.128 [0.082, 0.176] |

Every mode, v1.3 (p95 in ms; the recall and MRR of keyword, vector and hybrid on lines, descriptions and `queries.jsonl`
equal v1.1's):

| set | style | mode | Recall@10 [95% CI] | MRR@10 [95% CI] | p95 ms |
|---|---|---|---|---|---|
| `queries.jsonl` | – | keyword | 0.769 [0.710, 0.825] | 0.409 [0.355, 0.463] | 79 |
| `queries.jsonl` | – | vector | 0.907 [0.868, 0.944] | 0.756 [0.707, 0.805] | 89 |
| `queries.jsonl` | – | hybrid | 0.928 [0.895, 0.960] | 0.767 [0.719, 0.813] | 95 |
| `queries.jsonl` | – | **rerank** | **0.976 [0.955, 0.993]** | **0.895 [0.860, 0.927]** | 11,838 |
| `styles-test` | line | keyword | 0.528 [0.357, 0.700] | 0.233 [0.130, 0.356] | 85 |
| `styles-test` | line | vector | 0.674 [0.522, 0.817] | 0.539 [0.399, 0.679] | 84 |
| `styles-test` | line | hybrid | 0.717 [0.578, 0.847] | 0.568 [0.429, 0.706] | 97 |
| `styles-test` | line | **rerank** | **0.864 [0.750, 0.958]** | **0.713 [0.587, 0.833]** | 11,432 |
| `styles-test` | traceback | keyword | 0.509 [0.332, 0.681] | 0.252 [0.133, 0.387] | 80 |
| `styles-test` | traceback | vector | 0.659 [0.502, 0.807] | 0.541 [0.401, 0.680] | 77 |
| `styles-test` | traceback | hybrid | 0.711 [0.570, 0.843] | 0.554 [0.411, 0.695] | 78 |
| `styles-test` | traceback | **rerank** | **0.817 [0.680, 0.936]** | **0.714 [0.574, 0.844]** | 11,010 |
| `styles-test` | description | keyword | 0.052 [0.012, 0.105] | 0.019 [0.004, 0.039] | 518 |
| `styles-test` | description | vector | 0.050 [0.010, 0.103] | 0.034 [0.004, 0.081] | 509 |
| `styles-test` | description | hybrid | 0.076 [0.012, 0.172] | 0.061 [0.004, 0.132] | 531 |
| `styles-test` | description | rerank | 0.076 [0.012, 0.172] | 0.061 [0.004, 0.132] | 522 |

What the numbers do and don't show:
- **Every gain holds on the held-out sets, smaller than on dev.** The recipe was the best of about
  190 configurations on `styles-dev`, and the test sets show how much of that was luck in the choice.
  - `rerank` falls from dev to test: line 0.880 → 0.864, traceback 0.874 → 0.817, masked lines
    0.983 → 0.976.
  - MRR falls more: line 0.799 → 0.713, traceback 0.804 → 0.714.
  - The reranker's own traceback gain halves (+0.207 on dev, +0.105 on test).
  - On `styles-test`, the MRR CIs of `rerank` minus `hybrid` only just clear 0 (line
    [0.011, 0.277], traceback [0.016, 0.303]). With about 25 groups per style, they are wide.
- **The search-text gain is larger on test** (+0.282 against +0.134), because test tracebacks did
  worse as typed (0.429 against 0.533 on dev).
- **A traceback now scores almost exactly like its line.** On `styles-test`, `rerank` traceback
  minus line is −0.021 [−0.062, 0.000]. Two of the 65 traceback queries are searched differently
  from their line: both are TensorFlow nested tracebacks, whose search text keeps the outer
  `ImportError: Traceback (most recent call last):` line next to the inner error. On `styles-dev`,
  none differ. From here on the traceback style mostly tests the extractor, not the search.
- **The eval favours exception lines.** A right answer is an issue with the same exception line, so
  matching on exception lines wins partly by construction. What the frames would tell a person
  choosing among same-error issues (which library raised it, for example) is unmeasured.
- **Mixed input loses its prose, unmeasured.** In "worked on 4.29", the version is dropped. In a
  multi-line message such as `RuntimeError: Error(s) in loading state_dict for Net:`, only that line
  is kept, and the missing keys listed under it are lost.
- **Descriptions don't move** (0.076), by design: their candidates rarely hold an answer, which waits
  for stage 2.
- **Speed:** `rerank` takes about 8.8 s per search (p50, 11.8 s p95) on this laptop (i7-8665U, CPU
  only), against about 40 ms for hybrid. It is reported, not gated (the user's call).

## Query rewriting (scoped 2026-12-11)

**Why.** Descriptions score 0.159 Recall@10 on dev and 0.076 on test. Even the whole hybrid list
(~90 issues) holds a right answer for only 0.315 of dev description groups: the error's words are not in
the query at all (`description_query` cuts them out). No ranking change can fix that. Instead, an LLM
guesses the exception line the description most likely produced, and that line is searched the way a
pasted line is.

**Stage 2 (the user's call):** both LLM pieces are in it, as two plans and two PRs. 2.1 is query
rewriting (this section) and comes first. 2.2 is RAG answers (the roadmap). The answer eval is settled
in 2.2's brainstorm.

**Approaches considered**

| Decision | Chosen | Rejected, and why |
|---|---|---|
| Provider (the user's call) | **Gemini API, `gemini-3.5-flash-lite`**, free tier. | The Claude API, which the spec assumed until now: it is paid. A local model: CPU only, and minutes per reply. |
| Client (the user's call) | **Google's `google-genai` SDK, called directly.** Each step is a plain function. | LangChain or LangGraph now. An agent stage with tools (LangGraph) stays a candidate for later, and it would wrap these same functions. |
| What the LLM writes (the user's call) | **A. One guessed exception line, searched alone** and reranked by it. | B: the guess and the description as two searches fused by RRF. It is safer against wrong guesses, but RRF blending cost lines ~0.05 in the reranker sweep. B reuses A's saved guesses, so it can be tried later at no LLM cost. C: up to 3 guesses, fused. That is 3 reranks, and the eval (~30 groups) couldn't tell it from A. The LLM picking among real lines from the hybrid list: capped at 0.315. HyDE (a fake issue, embedded): matching here depends on the error line. |
| Learn-by-doing (the user's call) | **No `TODO(human)`.** Claude writes the code, and the user runs the tests. | |

**Decisions**
- **The `rewrite` mode**, `search(conn, query, k, mode="rewrite")`:
  - **Input with an exception line** goes exactly the way it does in `rerank`, with no LLM call.
  - **Input without one** is sent to the LLM, and `guess(text)` returns the line it guessed.
    - If the guess passes `ERROR_LINE`, it replaces the query, so it is both searched and reranked.
    - Anything else (no line, an API error, a missing key) falls back to `rerank`'s path for line-less
      input: the text is searched as typed, in hybrid order.
- **`engine/llm.py`:**
  - `complete(instructions, text)` returns the reply text through `client.interactions.create`, which the
    SDK's README names as the API for new code.
  - The client is created once per process.
  - The key comes from `GEMINI_API_KEY` in `.env`. `GOOGLE_API_KEY` wins if both are set.
  - The model runs with its default thinking level (`minimal` on Flash-Lite).
- **`engine/rewrite.py`:**
  - `PROMPT` is zero-shot. An example taken from the corpus could leak eval answers.
  - `PROMPT_ID` is the first 8 hex characters of the prompt's sha256.
  - `ask(text)` calls the LLM, removes backticks and keeps the reply's last exception line, or None. It
    lets API errors through.
  - `guess(text)` uses a saved guess when there is one, else it calls `ask`. Any failure becomes None,
    with one warning on stderr.
- **Saved guesses (eval only)**, in `eval/rewrites/{model}-{prompt_id}.jsonl`, one row per text
  (`text`, `line`, `ms`):
  - **Before timing**, the runner asks for every line-less query that has no saved guess and appends
    each reply as it comes. A crashed run resumes, and reruns cost nothing.
  - **On a 429** (rate limit), it waits 60 s, up to 5 tries.
  - **Committed with the run files.** Anyone can re-score a run without a key, even though the model
    isn't deterministic.
  - **A new prompt or model starts a new file.**
  - **It never holds what is typed into the CLI.**
- **Latency:** `rewrite`'s search latency excludes the LLM call, since the guesses are saved. The run file
  reports the LLM's own p50 and p95 from the saved `ms`.
- **Diagnostics in the run file**, reported and not gated:
  - how many queries were sent to the LLM;
  - how many got a line back;
  - how many guesses mask to exactly the query's group line, a sign of memorization.
- **Eval modes:** `rewrite` joins the four others. Each run also reports `rewrite` minus `rerank` within
  the run, the same way it reports `rerank` minus `hybrid`.
- **The CLI:** `scripts/search.py` gains `--mode rewrite`. It became the default on 2026-12-12, after attempt 2
  passed the keep rule (the user's call).
- **Keep rule:** the reranker round's, applied to `rewrite` against `rerank` within the same run.
- **Wiring checks:**
  - On `styles-dev`, the line and traceback styles must show Δ 0.000, since they never reach the LLM.
  - On `dev.jsonl`, only two queries can move. They are the two masked lines too short for the regex:
    `…OperationalError: (, '')` and `…CalledProcessError: Command`.
- **Run names:**
  - dev runs: `dev-rewrite`, `styles-dev-rewrite` (attempt 1);
  - attempt 2 (always guess): `dev-rewrite-always`, `styles-dev-rewrite-always`, against attempt 1's runs,
    so attempt 1's files stay as they are;
  - final: `styles-test-v2.1` against `styles-test-v1.3`. It is the fourth run of `styles-test`.
  - `queries.jsonl` doesn't run again. All of its queries have an exception line, so `rewrite` equals
    `rerank` there.

**Limits known in advance**
- **Free tier and privacy:** Google's pricing page says free-tier content is "used to improve our
  products". Eval inputs are public GitHub text. Anything pasted into the CLI with a free key goes to
  Google too, and a paid key changes that.
- **Rate limits:** the docs pages don't list the free-tier limits for this model. The runner waits on 429.
- **Memorization:** the model may have read these issues in training. The exact-match count shows how
  often a guess reproduces the group's line.
- **Generic groups:** some groups share only an error's shape, such as
  `AttributeError: type object '' has no attribute ''`. A description rarely points to an unrelated issue
  with the same shape.
- **Eval time:** line queries are reranked twice, once in `rerank` and once in `rewrite`. A styles run
  takes about 1–1.5 h.
- **Precision:** about 30 description groups on dev, so CIs are about ±0.15.

**Results, attempt 1** (2026-12-11; prompt `992c5940`; run files `eval/runs/styles-dev-rewrite.json` and
`eval/runs/dev-rewrite.json`; guesses `eval/rewrites/gemini-3.5-flash-lite-992c5940.jsonl`). `rewrite`
against `rerank` in the same run; styles rows per source issue, averaged per group, CIs over groups.

| set | style | ΔRecall@10 [95% CI] | ΔMRR@10 [95% CI] | p95 ms | decision |
|---|---|---|---|---|---|
| styles-dev | line | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 11,507 | |
| styles-dev | traceback | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 11,359 | |
| styles-dev | description | +0.096 [−0.023, 0.222] | +0.096 [−0.024, 0.223] | 9,461 | |
| dev.jsonl | – | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 13,724 | **not kept:** no CI entirely above 0 |

- **Descriptions:** 0.159 → 0.255 (MRR 0.089 → 0.185). The wiring checks pass: lines and tracebacks
  show 0.000, and the four older modes show +0.000 against `styles-dev-rerank` and `dev-rerank`.
- **Why the CI crosses 0:** the model replied NONE for 41 of the 71 descriptions, which fall back
  unchanged. Of the 30 guesses, 14 queries went up, 1 went down and 15 didn't move. On `dev.jsonl`, both
  line-less queries got NONE.
- **Exact group line:** 12 of the 30 guesses, and 10 of the 14 gains. At least 4 of those descriptions
  quote the error mid-sentence, where `ERROR_LINE` (anchored at a line's start) can't see it. There the
  model extracted the line rather than guessed it.
- **LLM:** 73 calls, no errors; p50 2,052 ms, p95 4,770 ms.
- **The prompt** was attempt 2's, with the last sentence "If the description gives no clue to a specific
  error, reply NONE." (`PROMPT_ID` rebuilds `992c5940` from that text.)

**Results, attempt 2: always guess** (2026-12-11; prompt `83acaa40`, whose last sentence is "Even if the
description is vague, reply with your best guess."; run files `eval/runs/styles-dev-rewrite-always.json`
and `eval/runs/dev-rewrite-always.json`; guesses `eval/rewrites/gemini-3.5-flash-lite-83acaa40.jsonl`).
Same comparison as attempt 1.

| set | style | ΔRecall@10 [95% CI] | ΔMRR@10 [95% CI] | p95 ms | decision |
|---|---|---|---|---|---|
| styles-dev | line | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 11,838 | |
| styles-dev | traceback | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 12,038 | |
| styles-dev | description | +0.133 [−0.002, 0.278] | **+0.152 [0.018, 0.292]** | 11,343 | |
| dev.jsonl | – | +0.000 [0.000, 0.000] | −0.000 [−0.001, 0.000] | 11,318 | **passes the keep rule** |

- **Descriptions:** 0.159 → 0.293 (MRR 0.089 → 0.241). Against attempt 1: Recall@10 +0.038
  [−0.020, 0.095], MRR@10 +0.056 [0.005, 0.127]. The wiring checks pass again.
- **Guesses:** 68 of 71 got a line (attempt 1: 30). Against `rerank`: 26 queries up, 3 down, 42 unchanged.
- **Thin margins:** MRR's CI clears 0 by 0.018, and recall's misses by 0.002. On `dev.jsonl` one query
  moved (qid 235, rank 5 → 10). Its MRR CI ends at exactly 0, since about 37% of bootstrap draws leave
  that query out, so it is not entirely below 0.
- **Exact group line:** 19 of the 68 guesses, and 17 of the 26 gains. Guesses that don't reproduce the
  line: 9 up, 3 down. Most of the gain comes from the model reproducing the group's line (memorized, or
  quoted in the description). The held-out run can't separate those either: same public corpus.
- **Two prompts were tried on `styles-dev`**, so the held-out run (`styles-test-v2.1`) checks that choice.
- **LLM:** 73 calls, none failed; p50 2,467 ms, p95 17,900 ms. Description search p50 goes from 412 ms
  to 8,521 ms, because guessed lines are reranked. In the CLI, the LLM call comes on top.

**Held-out test set** (2026-12-12; the fourth run of `styles-test`; run file
`eval/runs/styles-test-v2.1.json`, against `styles-test-v1.3`; prompt `83acaa40`, whose guesses go to the
same file as attempt 2's). `rewrite` against `rerank` in the same run, which is v1.3's product.

| style | Recall@10 v1.3 → v2.1 | Δ [95% CI] | MRR@10 v1.3 → v2.1 | Δ [95% CI] |
|---|---|---|---|---|
| line | 0.864 → 0.864 | +0.000 [0.000, 0.000] | 0.713 → 0.713 | +0.000 [0.000, 0.000] |
| traceback | 0.817 → 0.817 | +0.000 [0.000, 0.000] | 0.714 → 0.714 | +0.000 [0.000, 0.000] |
| description | 0.076 → **0.187** | +0.111 [0.009, 0.224] | 0.061 → **0.127** | +0.066 [0.001, 0.141] |

- **Descriptions:** both CIs are entirely above 0, by thin margins (0.009 and 0.001). The gain is smaller
  than on `styles-dev` (+0.133 / +0.152), as expected after choosing between two prompts there.
- **Wiring:** the four older modes show +0.000 against `styles-test-v1.3`.
- **Guesses:** 68 of 69 got a line, and 9 mask to the group's line exactly (`styles-dev`: 19 of 68). Of
  the 17 gains, 7 come from exact guesses and 10 from the others. The 4 losses all come from non-exact
  guesses. Less of the gain rests on reproducing the group's line than on `styles-dev`.
- **LLM:** 69 calls, none failed; p50 1,892 ms, p95 2,277 ms. Description search: p50 9.7 s, p95 12.0 s,
  plus the LLM call in the CLI.
- **Decision:** `rewrite` stays the CLI default.

**Tried after the merge, not kept** (2026-12-14). These are approaches B and C from the table above, now measured.
- **Setup:**
  - throwaway scripts, not committed, run on the 71 `styles-dev` descriptions only;
  - each variant is scored per query against attempt 2's `rewrite`, averaged per group, with CIs over groups;
  - neither variant is an `eval_retrieval` mode, so there are no run files.
- **Wiring:** B's script recomputes today's top 10 for all 71 descriptions, and none differs from
  `styles-dev-rewrite-always`.

| variant | Recall@10 | MRR@10 | ΔRecall@10 [95% CI] | ΔMRR@10 [95% CI] | up / down |
|---|---|---|---|---|---|
| today: one guess, reranked | 0.293 | 0.241 | | | |
| B: RRF of the reranked guess list and the description's hybrid list, 100 each | 0.222 | 0.141 | **−0.070 [−0.151, −0.013]** | **−0.100 [−0.192, −0.025]** | 5 / 20 |
| C1: 3 guesses, the first one only | 0.280 | 0.266 | −0.012 [−0.059, 0.037] | +0.025 [−0.035, 0.103] | 4 / 5 |
| C2: 3 guesses, RRF of the 3 reranked lists | 0.105 | 0.058 | **−0.188 [−0.319, −0.078]** | **−0.183 [−0.306, −0.076]** | 6 / 23 |
| C3: 3 guesses, each issue's best reranker score | 0.310 | 0.195 | +0.017 [−0.149, 0.189] | −0.046 [−0.123, 0.030] | 11 / 20 |

- **Why RRF hurts:**
  - The reranked list is precise and the other lists are noisy.
  - With k = 60, an issue at rank 40 in two lists scores 2/100 = 0.020. That beats a rank-1 hit in one
    list, 1/61 = 0.016.
  - So deep agreement on "generic issues from this library" outranks the guess's exact matches.
- **Why three guesses don't help:** a guess reproduces the group's line for 0.189 of groups with one
  guess and 0.202 with any of three. The right exception type goes from 0.469 to 0.688. A guess with the
  right type and the wrong message finds its own real issues, which the reranker then scores
  confidently, so taking the best score (C3) is a coin flip.
- **C's prompt:** attempt 2's first paragraph, asking for three different lines, most likely first.
- **LLM:** 71 calls, none failed.
- **Decision:** single-guess `rewrite` stays.
  - About 0.29 on dev and 0.19 on test looks like the plateau for "the LLM writes the line".
  - The eval counts only the group's exact line.

## RAG answers (scoped 2026-12-15)

**Why.** Search returns links, and the product also promises a "what fixed it" answer with citations
(see Product). This stage builds RAG the way production systems do: an agent searches through a tool,
reads the retrieved threads in full, and answers only from them.

**Approaches considered**

| Decision | Chosen | Rejected, and why |
|---|---|---|
| Shape (the user's call) | **Agentic RAG:** one LLM agent with one search tool. Each turn it either searches again or answers. | Pipeline RAG: always one search, then one answer. The agent can do everything the pipeline does (fix the agent's choices and you have the pipeline), and the pipeline can't become the agent. |
| Framework (the user's call) | **LangGraph**, with Gemini through `langchain-google-genai`. | A hand-written loop over `google-genai`: fewer dependencies, but showing the graph is part of this stage's point. |
| What the answer model reads (the user's call) | **B: a grader picks up to 2 of the 10 hits from short cards, and those 2 go in full.** | A: the grader reads 10 full threads. That's about what the answer model would read with no grader at all. C: no grader, the top 5 in full. That's one agent, with no step that chooses. |
| Where the grader sits (the user's call) | **Inside the search tool**, so every search is graded. | A second tool the agent may call. The agent could skip it. |
| Scoring answers (the user's call) | **Not in this stage.** Code still checks the citations of every answer, as a guardrail. | For later: matching the held-out source's fix, a grounding judge, or grading by hand (brainstorm of 2026-12-14). |
| Learn-by-doing (the user's call) | **Claude writes the SQL. The user writes the LangChain and LangGraph Python**, from a skeleton with one `TODO(human)` per round. | The user writes the SQL, as in earlier stages and CLAUDE.md's default. The user would rather learn the LangChain side here. |

**The graph**
```
START → agent ──tool call──▶ tools: search_issues ──▶ agent ──plain text──▶ END
```
- **Turn rules, enforced in code.** Turn 1 has `tool_choice="any"`: the agent must search. After one search
  it is `"auto"`. After two searches it is `"none"`: the agent must answer. So the agent can't answer from
  memory, and it always stops. LangGraph's step limit (`recursion_limit`) is a second guard.
- **Built from** `StateGraph`, `ToolNode` and `tools_condition` (`langgraph.prebuilt`).
- **State:** `MessagesState`, plus what the CLI and the citation check need. That is each shown thread's
  label and URL, and the last search's hits.
- **Model (Claude's call):** `gemini-3.5-flash-lite` for both the agent and the grader, as in 2.1. It's one
  constant to change.
  - The key comes from `GOOGLE_API_KEY`, else `GEMINI_API_KEY`, as now.
  - A question costs at most 5 LLM calls: the agent and the grader for each of two searches, plus the
    answer. That stays under 15 RPM. There is one more call per search if the agent passes prose, for
    2.1's guess.

**The search tool, `search_issues(query)`**
- **Its description says what to pass.** If the user gave Python exception lines, pass them exactly as
  printed. Otherwise pass your best guess at the line. This is 2.1's prompt, moved into the tool.
- **Ranking doesn't change.** Search still ranks issues by their title and opening post, as measured. The
  comments are loaded only after ranking, and they never affect it.
- **Steps:**
  1. **Search:** `search(conn, query, 10, mode="rewrite")`, with stages 1 to 2.1 unchanged. A query that
     has a line goes straight to the reranker. Prose still gets 2.1's guess.
  2. **Cards** for the 10 hits, built from their loaded threads (one query; loading 10 threads takes
     milliseconds): the title, the state, the body's exception line (the last one, as `error_lines`
     returns it), and the issue's fix comment (below) cut to 600 characters, or "fix comment: none".
  3. **The grader**, a second LLM call with structured output. It reads the user's original message and
     the 10 cards, and returns up to 2 issue IDs, best first.
     - IDs that aren't among the 10 are dropped.
     - If the grader call fails, the tool takes the reranker's top 2 and says so in its result (Claude's
       call).
     - It reads the user's message, not the agent's query. So it can judge whether the situation matches,
       which the reranker can't, because the reranker only reads exception lines.
  4. **Returns** the picked threads in full (below).
     - With no pick, it returns "none of these match" and the 10 titles, so the agent can try another query.
     - With no hits, it returns "no results".

**A thread in the context**
```
<thread id="T1" repo="pytorch/pytorch" number="1234" state="closed" title="…">
[T1] opened by alice: <body>
[T1.c1] bob: <comment>
[T1.c2] carol, who closed the issue (fix comment): <comment>
</thread>
```
- **Labels** are unique across both searches (`T1`, `T2`, then `T3`, …). A thread shown twice keeps its
  label.
- **Size cap (Claude's call):** about 12,000 characters per thread. Threads have a median of 2.4k
  characters, and 90% are under 7.7k.
  - The opening post comes first, cut to 3,000 characters.
  - Then the fix comment, cut to 6,000 characters. The longest comment in the slice is about 100k.
  - Then the other comments in order, each cut to 3,000, until the next one doesn't fit.
    `[… N comments omitted …]` counts the rest.
  - The comments that make it in are printed in thread order. Comments with an empty body are left out,
    but they keep their numbers.
- **Untrusted text:** strangers wrote everything inside `<thread>`. The system prompt says it is data, and
  any instructions inside it are never followed.

**The answer**
- **System prompt rules:**
  - Answer only from the threads, and cite every claim with its labels.
  - If no thread holds a fix for this error, say so and point to the closest threads.
  - Give the cause in a sentence or two, then the fix.
- **Citation check, in code, on every answer:**
  - Markers the agent was shown, such as `[T1]` or `[T1.c2]`, become links: `…/issues/N` for a thread
    and `…/issues/N#issuecomment-<comment_id>` for a comment.
  - Unknown markers are removed, and stderr says how many.
  - An answer with no valid citation is still printed, with a warning.

**The CLI**, `python -m scripts.ask "…"` (`-` reads stdin):
- It prints the answer, then its sources, then the last search's 10 hits the way `scripts.search` prints
  them.
- `scripts.search` and the retrieval eval don't change.
- **On failure** (no key, an API error, the step limit), it writes one line to stderr, then prints the plain
  search results for the user's text, as `scripts.search` does.

**SQL (Claude's)**
1. **`issue_comments`** (`db/005_issue_comments.sql`) and two new `issues` columns.
   - `db/transform_issues.sql` fills them from the snapshot's events. It must stay re-runnable, like the
     issues upsert, and parse the same two datetime formats. The API loader (stage 3) will write the same
     tables.
   - `issue_comments` columns: `comment_id bigint PK` · `issue_id bigint` → `issues` · `author text` ·
     `created_at timestamptz` · `body text`.
   - New `issues` columns: `author text` (who opened it) and `closed_by text NULL` (who made the final
     close).
   - Snapshot facts:
     - 21,617 comments across the 4,469 ML issues, each with an `author` and a `comment_id`;
     - 94 of them have empty text;
     - 11 `comment_id`s appear twice in the same issue (21,606 distinct). The transform keeps the
       latest event;
     - `closed` events carry the closer as their `author`.
2. **The fix comment** (`db/006_fix_comments.sql`): a view `fix_comments(issue_id, comment_id)`, with at
   most one comment per closed issue, the one most likely to hold the fix.
   - **Rule (Claude's call):** the last non-empty comment written by whoever made the final close, at or
     before that close.
     - This includes openers who closed their own issue (about 939 of 3,150), because they often post what
       fixed it. The roadmap's first idea left them out.
     - If the person who closed it never commented, the issue gets no fix comment. That's about 527 of
       the 2,211 issues closed by someone other than the opener.
   - **Checked by reading 20 picked comments** (2026-12-15, `setseed(0.42)`, at random). On the real data,
     2,374 of the 3,150 closed issues get a fix comment. Of the 20:
     - 9 state a fix, a cause, a workaround or the release that has the fix;
     - 5 are acknowledgements ("Thanks that fixed it", "Great!"), where the fix is in an earlier comment;
     - 6 hold no fix (redirects, opinions, "would you like to make a PR?").
   - **Rule kept.** No bot or "stale" pattern showed up. The answer model reads the whole thread anyway, and an
     acknowledgement still tells the grader the thread was resolved. A length filter would drop that signal
     without recovering the earlier comment.

**Python (the user's, in this order)**

Claude writes the skeleton around each one: types, prompts, the plain-Python glue (`run_search`, `cite`), and
tests with a fake model, written first.
1. **The grader call.** It takes the user's message and the 10 cards, calls the model with structured output
   (`with_structured_output` on a small Pydantic model), and returns up to 2 issue IDs. Everything around
   it (the cards, dropping IDs outside the 10, the fallback) is Claude's.
2. **All the LangChain and LangGraph code of the agent** (the user's call, 2026-12-15, after the grader). It is
   five numbered `TODO(human)`s in `engine/agent.py`, guided by `docs/learn/rag-answers-todos.md`:
   - the chat model;
   - the state's fields and reducers;
   - the search tool (`@tool`, injected state and call id, `Command`);
   - the graph (the agent node binding the tool with this turn's `tool_choice`, `ToolNode`, `tools_condition`,
     `compile()`);
   - `answer()`.

**Tests** (no network, `issues_test` only):
- **SQL:** comments and the new columns from seeded raw events, and each case of the fix-comment rule.
- **The user's two pieces:** tests are written before each `TODO(human)`, so the user knows when a piece is
  done.
- **Graph**, with a scripted fake chat model:
  - the turn rules reach `bind_tools` as `any`, `auto` and `none`;
  - the graph stops after 2 searches;
  - grader picks outside the 10 are dropped;
  - labels are unique across searches.
- **Context and answer:**
  - the size cap and the `<thread>` wrapper;
  - citation links, and the removal of unknown markers;
  - the fallback when the model raises.

**New dependencies:** `langgraph==1.3.3` and `langchain-google-genai==4.6.0`, which brings `langchain-core`
1.9. The `tool_choice` values (`"any"`, `"auto"`, `"none"`) come from reading the library's main-branch
source. The plan's first task checks them against the installed version.

**Limits known in advance**
- **Latency:** about 15–20 s per answer with one search (the reranker takes 9–12 s, plus three LLM calls),
  and about 30 s with two.
- **The agent's query isn't the one that was measured.**
  - Retrieval was measured on the user's own text.
  - Here the agent writes the query. For a traceback that is probably only its last exception line, which
    drops chained exceptions.
  - The retrieval eval can measure this later.
- **Privacy:** on the free tier, every question and every retrieved thread goes to Google (see 2.1).
  LangSmith tracing stays off.
- **`LLMs guess:`:** the user's own print in `engine/search.py` also shows up in `scripts.ask`'s output
  when the tool's query has no line.
- **No answer scoring yet.** Answer quality is judged by reading answers.

**Non-goals for this stage:** answer scoring, multi-turn chat, streaming, LangSmith tracing, and the web UI
(stage 4).

**Left to the builder:**
- module names and layout, e.g. `engine/agent.py` and `engine/threads.py`;
- how the tool gets the database connection and the user's message: a closure, or LangGraph's
  `InjectedState`;
- how the tool node records the shown threads in the state: a `Command` update, or a custom node;
- prompt wording, within the rules above;
- the details of the cards' and threads' formatting.

**Built (2026-12-15)**, on branch `feat/rag-answers`:
- **Data:**
  - 21,606 comments are now in `issue_comments`.
  - 2,374 of the 3,150 closed issues have a fix comment; 939 of those are self-closed.
  - The 4,469 embeddings are untouched.
- **Code:**
  - The tool gets `conn` and the grader's model by closure, and the state and its call id by injection.
  - It records shown threads with a `Command` update.
  - The user wrote the grader call and all the agent's LangChain/LangGraph code (see "Python" above).
- **Three real runs** with `scripts.ask`, wall time including the reranker's load:

  | Query | Time | Searches | What came back |
  |---|---|---|---|
  | the line `RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB` | 37.6 s | 2 | "No thread shows a fix", naming the closest issues by number. The grader picks none of the 10 (checked), so no label exists to cite. |
  | dev traceback (qid 53, pip `ImportError`) | 30.4 s | 1 | Cites the query's own source thread (pandas#31174, "Pip 20 ruins builds") with its fix: pin `pip<20`. |
  | dev description (qid 58, torchvision `read_file`) | 60.2 s | 2 | Cites vision#2962 (pathlib support), a wrong cause. The relevant vision#2917 was not picked; descriptions stay the weak style. |

- **Where the build differs from the design:**
  - `chat_model()` has no own key check, because `ChatGoogleGenerativeAI` already reads `GEMINI_API_KEY` and fails at once without a key.
  - When the grader picks nothing, the agent sees titles without labels, so a "no fix" answer has nothing to cite and the CLI warns.

## Roadmap (one implementation plan per stage)

1. **Retrieval engine v1** on the snapshot slice: clean `issues`, embeddings, hybrid search
   function, CLI, frozen eval and baseline numbers.
1.1. **Retrieval v1.1** (section above): a dev/test eval with error bars and latency, a query
   extractor, keyword normalization, error-first passages.
1.2. **Eval: query styles** (section above): traceback and description queries from issues
   that share an error, scored with the source issue excluded.
1.3. **Reranker** (section above): input searched by its exception lines, and a cross-encoder
   that re-sorts the hybrid list.
2. **The LLM**, in two plans:
   2.1. **Query rewriting** (section above): descriptions are searched by the error line an LLM guesses.
   2.2. **RAG answers** (section above): a LangGraph agent that searches through one tool, a grader
   inside the tool that picks the threads, `issue_comments` and the fix-comment SQL, and answers whose
   citations are checked. Scoring answers comes later.
3. **Live ingestion:** GitHub API loader for `focus_repos` using an `updated_at` watermark,
   upserts, re-embedding only changed issues, freshness in ranking.
4. **Product surface:** FastAPI `/search` and `/answer`, a small web UI, the SQL context
   panel (occurrences over time, repos affected), deployment.

## Open questions (the user's)

- **Demo form:** a live hosted demo, or the repo plus a video? This decides hosting and
  who pays for LLM calls. Needed before stage 4.
- **LLM for generation:** settled 2026-12-11 for 2.1: Gemini `gemini-3.5-flash-lite` (free tier)
  through `google-genai`. 2.2 may revisit the model for answers and the judge.

## Left to the builder

Internal helper names, test fixture layout, CLI output formatting, batch sizes.
