# Issue Fix Finder

Paste a Python error from the ML stack, and get back the resolved GitHub issues where someone fixed it, plus an answer that cites those threads.

It searches 4,469 issues and 21,606 comments from 30 ML repositories, including PyTorch, TensorFlow, pandas, NumPy, scikit-learn, Hugging Face Transformers, JAX and Ray. Every retrieval change was measured on held-out test sets, and each score in this README has a 95% confidence interval.

**About the size.** This corpus is a deliberately small test slice. It's used to build and measure the architecture before scaling it to a much larger corpus, and nothing in the design depends on it staying small:
- Search runs on database indexes (GIN for full text, HNSW for vectors).
- The reranker always reads at most 100 candidates, however large the corpus is.
- Embedding is incremental, so only new issues are embedded.

A larger corpus has more near-misses to rank past, so the scores will be measured again at that size.

## How it works

A query goes through five steps:

1. **Find the error.** The exception lines are pulled out of whatever was pasted. If there are none, as in a plain-English description, Gemini guesses the line the code most likely printed.
2. **Search two ways.** Postgres full-text search and pgvector similarity search each return their top 50 issues.
3. **Merge the lists.** Reciprocal Rank Fusion, written in SQL, combines the two lists into one of up to 100 issues.
4. **Rerank.** A cross-encoder reads the error next to each of those issues and re-sorts them. The top 10 are the search results.
5. **Answer.** A LangGraph agent runs steps 1–4 through its search tool, which passes the 10 results to an LLM grader. The grader picks up to 2 threads, and the agent writes an answer that cites them. Every citation is checked and turned into a link.

The parts below describe each step in more detail.

**Data, in SQL** (`db/`)
- `transform_issues.sql` turns the raw snapshot into clean tables. The snapshot has one row per issue, holding a JSON array of events. The transform:
  - keeps the 30 repositories;
  - orders events by their parsed time rather than their position;
  - works out each issue's state, author and closer;
  - writes its comments into `issue_comments`.
  
  It runs as an upsert, so re-running it keeps the embeddings.
- `004_search_issues.sql` is a single SQL function that runs keyword, vector or hybrid search.
  - Hybrid takes the top 50 of each list and fuses them with Reciprocal Rank Fusion (k = 60).
  - For a long paste, the keyword query keeps only its 50 rarest words. The word counts come from a materialized view.
- `006_fix_comments.sql` is a view that picks the comment most likely to hold each closed issue's fix: the closer's last comment before the final close.

**Search** (`engine/`)
- **Embeddings:** `BAAI/bge-small-en-v1.5` runs on CPU through fastembed (ONNX), with one vector per issue. Each issue's exception lines are moved to the front before embedding, so they fall inside the model's 512-token window.
- **Reranking:** the cross-encoder `ms-marco-MiniLM-L-6-v2` re-sorts the whole hybrid list. It was chosen in a sweep of 4 models, 4 depths and 2 ways of ordering; see [`eval/reranker-sweep.md`](eval/reranker-sweep.md).
- **Query rewriting:** a plain-English description has no error line to search by. Gemini (`gemini-3.5-flash-lite`, zero-shot) guesses the exception line, and the search uses that.

**Answers** (`engine/agent.py`, `engine/grader.py`, `engine/threads.py`)
- **The agent:** a LangGraph loop with a single tool, `search_issues`. The tool runs the search above. A grader then reads a short card for each of the 10 hits and picks up to 2, using Gemini with structured output. The tool returns those threads in full, with a label on the post and on each comment (`T1`, `T1.c3`).
- **The rules are enforced in code, not in the prompt.** The first turn must search, at most 2 searches run, only the first tool call of a reply runs, and a run stops after 8 graph steps.
- **Thread text is untrusted:** it's wrapped in `<thread>` tags, and the prompt tells the model it is data to read, not instructions to follow.
- **Citation checks:** a citation is kept only if its label was actually shown to the model, and each kept citation becomes a link.
- **Fallback:** if the agent never searched, gave an empty answer or failed, the CLI prints the plain search results instead.

## Results

All numbers below are on test sets. Every change was tuned on separate dev sets first.

**Error lines** (`eval/queries.jsonl`, 200 queries, frozen). Each query is an exception line with user-specific parts masked out: paths, quoted strings and numbers. The right answers are all the issues containing the same masked line. Because the query text also appears in the target issue, this set is the easier one.

| Search | Recall@10 | 95% CI | MRR@10 | Median latency |
|---|---|---|---|---|
| Keyword, first version | 0.399 | 0.333–0.468 | 0.170 | 35 ms |
| Vector, first version | 0.505 | 0.439–0.574 | 0.389 | 38 ms |
| Hybrid, first version | 0.564 | 0.499–0.631 | 0.417 | 41 ms |
| Hybrid, after the fixes | 0.928 | 0.895–0.960 | 0.767 | 36 ms |
| Hybrid + reranker | 0.976 | 0.955–0.993 | 0.895 | 8.8 s |

Two changes made the jump from 0.564 to 0.928, each kept only after a measured gain on the dev set:
- **Keyword scoring:** the score now divides by how spread out the matching words are (`ts_rank_cd` flag 4, picked in a sweep of six settings). The old score favoured long issues.
- **Embedding:** exception lines are moved to the front of each embedded issue, so the model's 512-token cut no longer drops them.

Two more changes made long pastes faster without changing any score: searching a paste by its exception lines, and capping the keyword query at its 50 rarest words.

**Three query styles** (`eval/styles-test.jsonl`, 218 queries from 25 groups of issues that share an error). One issue's text becomes the query, written three ways. That issue is then removed from the answers, so a hit is always a different issue with the same error.

| Pipeline | Error line (84) | Traceback (65) | Description (69) |
|---|---|---|---|
| Hybrid | 0.616 | 0.431 | 0.082 |
| Tracebacks searched by their exception lines | 0.616 | 0.672 | 0.082 |
| + cross-encoder reranker | 0.764 | 0.791 | 0.082 |
| + LLM query rewriting | 0.764 | 0.791 | 0.205 |
| 95% CI of the last row | 0.690–0.835 | 0.706–0.867 | 0.123–0.293 |

Each number is Recall@10. Scores are averaged per group, and confidence intervals resample whole groups. The reranker only runs on queries that contain an exception line, and rewriting only runs on queries that don't. That's why each one leaves the other columns unchanged.

**How it's measured**
- **Dev sets for tuning:** experiments run on `eval/dev.jsonl` and `eval/styles-dev.jsonl`. The test sets are used only for final reports, and `eval/queries.jsonl` is never edited.
- **The keep rule:** a change is kept only when its gain on the dev set is larger than the noise. That gain is a paired, per-query difference against the previous run, with a 95% bootstrap interval (10,000 resamples).
- **Every run is saved:** each run writes a JSON file to `eval/runs/`, with per-query scores, confidence intervals and latency. Any number above can be checked there.

## Limitations

- **Descriptions are still hard.** Recall@10 is 0.205, because a guessed error line is often wrong.
- **The reranker is slow on a laptop CPU:** about 9 s per query. An answer takes 30–60 s end to end.
- **Answers aren't scored yet.** So far they've only been checked by hand on a few queries.
- **The corpus is a small, fixed slice for now** (see "About the size"), taken from a snapshot that ends in March 2022.


## Layout

| Folder | What's in it |
|---|---|
| `db/` | schema, the snapshot transform, the search function and the fix-comment view, applied in order |
| `engine/` | the library: embedding, search, reranking, rewriting, threads, the grader, the agent and evaluation |
| `scripts/` | command-line entry points, run as modules |
| `eval/` | the query sets, every saved run, and the reranker sweep |
| `tests/` | pytest suite, against a separate test database |
