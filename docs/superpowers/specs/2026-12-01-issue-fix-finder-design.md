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

## Roadmap (one implementation plan per stage)

1. **Retrieval engine v1** on the snapshot slice: clean `issues`, embeddings, hybrid search
   function, CLI, frozen eval and baseline numbers.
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
