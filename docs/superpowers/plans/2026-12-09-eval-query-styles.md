# Eval: Query Styles Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how today's retrieval does when the user pastes a whole traceback or describes the problem in words, not only a single error line.

**Architecture:** Some corpus issues share their error line with another issue: these are the eval's groups. Issue A's text becomes a query in three styles (`line`, `traceback`, `description`). The right answers are the other closed issues in A's group, and A is dropped from the results before scoring. Two new query files follow the existing dev/test split. The runner scores each style and mode with error bars over groups, and with each style's paired difference from `line`. No retrieval code changes.

**Tech Stack:** PostgreSQL 16.16 + pgvector 0.8.7 (Docker) · Python 3.13 · psycopg 3.3.9 · fastembed 0.9.1 · numpy · pytest 9.2.0

**Spec:** `docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md`, section "Eval: query styles (scoped 2026-12-09)"

## Global Constraints

- Branch `feat/eval-query-styles` (already created from `main`).
- Shell setup for every command, from the project root: `set -a && . ./.env && set +a`.
- Run scripts as modules: `.venv/bin/python -m scripts.<name>`.
- Tests use the database `issues_test` only. Tests may read `eval/*.jsonl`, but never write under `eval/`.
- `eval/queries.jsonl` and `eval/dev.jsonl` are not edited. `eval/styles-test.jsonl` is frozen once committed, and run exactly once in this stage: `--set styles-test --name v1.1` (Task 6).
- No retrieval change: `search()`, `search_issues`, the embeddings, `kw_norm` and `search_text` stay as they are. The keep rule is unchanged and still judged on `eval/dev.jsonl`.
- Bootstrap: 95% percentile interval, 10,000 resamples, seed 0 (the existing `bootstrap_ci`). k = 10.
- Description queries keep only bodies with at least 200 characters left after the removals.
- No new dependencies. No core SQL in this stage, so there is no `TODO(human)`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never push without asking. There is no `gh`: the user opens the PR on the GitHub web page.

## Review Focus

1. **Windows line endings** (`\r\n`) in a body: the traceback must still end at its exception line, and the `line` query must not keep a trailing `\r`. Tests: Task 1 `test_traceback_query_crlf`, Task 2 `test_style_queries_line_is_stripped`.
2. **An unclosed code fence** (a user forgot the closing ```): its code must not leak into the description. Test: Task 1 `test_description_unclosed_fence`.
3. **A truncated traceback** (a header with no exception line after it): it gives no traceback query, and its frames don't leak into the description. Test: Task 1 `test_truncated_traceback`.
4. **An open source issue vs a closed one:** an open A keeps all of the group's answers, a closed A is removed from its own answers, and an A that is the group's only closed issue gives no queries. Test: Task 2 `test_style_queries_answers_exclude_source`.
5. **The source issue ranked first:** it is dropped and the next issue moves up, still returning k results. Test: Task 3 `test_evaluate_excludes_source`.

---

### Task 1: Traceback and description extractors

**Files:**
- Modify: `engine/evaluation.py`
- Test: `tests/test_evaluation.py` (append)
- Also commit: the spec change and this plan

**Interfaces:**
- Consumes: `engine.errors.ERROR_LINE` (compiled, MULTILINE).
- Produces, in `engine/evaluation.py`:
  - `MIN_DESCRIPTION = 200`
  - `traceback_query(body: str) -> str | None`: from the first `Traceback (most recent call last):` through the end of the first `ERROR_LINE` match after it, stripped. `None` when either is missing. A chained traceback is cut at its first link.
  - `description_query(body: str) -> str | None`: the body after three removals, with whitespace collapsed (`" ".join(text.split())`). `None` if fewer than `MIN_DESCRIPTION` characters remain. The removals, in order:
    1. fenced blocks: from ```` ``` ```` to the next ```` ``` ````, or to the end of the body if the fence is never closed;
    2. every traceback block: each header through the first exception line after it, or through the end of the body when there is none;
    3. every remaining line that matches `ERROR_LINE`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_evaluation.py`, and add the new names to its import)

```python
TB = ('Traceback (most recent call last):\n  File "train.py", line 3, in <module>\n    main()\n'
      "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n")
PROSE = "When I resume training from a checkpoint on two GPUs the job dies after the first epoch. " * 3

def test_traceback_query():
    assert traceback_query(f"I ran it.\n{TB}\nAny idea?") == TB.strip()

def test_traceback_query_cut_at_first_link():
    chained = TB + "\nDuring handling of the above exception, another exception occurred:\n\n" + TB.replace("Runtime", "Value")
    assert traceback_query(chained) == TB.strip()

def test_traceback_query_crlf():
    assert traceback_query(TB.replace("\n", "\r\n")).endswith("2.00 GiB")

def test_truncated_traceback():
    body = PROSE + '\nTraceback (most recent call last):\n  File "secret_frame.py", line 9'
    assert traceback_query(body) is None
    assert "secret_frame" not in description_query(body)

def test_description_query_removes_code_tracebacks_and_error_lines():
    body = f"{PROSE}\n```\nimport torch\n```\n{TB}\nValueError: shapes do not match at all\nThanks!"
    d = description_query(body)
    assert d.startswith("When I resume") and d.endswith("Thanks!")
    assert "import torch" not in d and "Traceback" not in d and "Error:" not in d
    assert "RuntimeError: CUDA" in description_query(PROSE + "Sometimes RuntimeError: CUDA out of memory shows up.")

def test_description_unclosed_fence():
    assert "import torch" not in description_query(PROSE + "\n```python\nimport torch\nmodel.cuda()")

def test_description_query_short_is_none():
    assert description_query("It crashes:\n" + TB) is None
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/pytest tests/test_evaluation.py -v`
Expected: a collection error, `ImportError: cannot import name 'traceback_query'`.

- [ ] **Step 3: Implement `traceback_query` and `description_query` in `engine/evaluation.py`**

Find each header with `str.find` (or a header-only regex), then end its block with `ERROR_LINE.search(body, header_end)`. Don't wrap `ERROR_LINE` in a DOTALL regex: its `.{8,}` would then run across lines.

- [ ] **Step 4: Run the whole suite**

Run: `.venv/bin/pytest`
Expected: 83 passed.

- [ ] **Step 5: Commit**

```bash
git add engine/evaluation.py tests/test_evaluation.py docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md docs/superpowers/plans/2026-12-09-eval-query-styles.md
git commit -m "feat: traceback and description query extractors for the query-styles eval"
```

---

### Task 2: Style query sets

**Files:**
- Modify: `engine/evaluation.py`, `scripts/build_eval_set.py`
- Create: `eval/styles-dev.jsonl`, `eval/styles-test.jsonl` (generated, committed)
- Test: `tests/test_evaluation.py` (append)

**Interfaces:**
- Consumes: `traceback_query`, `description_query` (Task 1), `mask_error_line`.
- Produces, in `engine/evaluation.py`:
  - `STYLES = ("line", "traceback", "description")`
  - `style_queries(rows: list[tuple[int, str, str, str]], dev: list[dict], test: list[dict]) -> tuple[list[dict], list[dict]]`
    - `rows` are `(issue_id, state, body, first_error_line)` for every corpus issue that has an error line, open or closed.
    - `dev` and `test` are the entries of `eval/dev.jsonl` and `eval/queries.jsonl`.
    - It returns the styles-dev and styles-test queries: `{"qid", "group", "style", "source", "query", "relevant"}`.
      - `group` is the entry's `query` (the masked line). The members are the rows whose `mask_error_line(line)` equals it.
      - For each member A, in `issue_id` order: `relevant` is the entry's `relevant` minus A, and A is skipped if that is empty.
      - The `line` query is `line.strip()`. The `traceback` and `description` queries are added when their extractor returns text.
      - Order: (group, source, style in `STYLES` order), with qids 1..n per file.
    - It raises `ValueError` naming the qid when an entry's `relevant` differs from the sorted ids of its closed members.
- `python -m scripts.build_eval_set --styles`:
  - selects `issue_id, state, body, substring(body from ERROR_LINE)` over all of `issues`, keeping the rows where the line is not NULL;
  - writes `eval/styles-dev.jsonl` and `eval/styles-test.jsonl`, and prints the groups and the queries per style for each file;
  - exits with an error, writing nothing, if `eval/styles-test.jsonl` already exists.

- [ ] **Step 1: Write the failing tests** (append, and add `style_queries` to the import; `TB` and `PROSE` come from Task 1)

```python
LINE = "KeyError: 'a' while indexing the dataframe"
GROUP = "KeyError: '' while indexing the dataframe"

def rows_for(*members):  # (issue_id, state, body); every body holds LINE
    return [(i, s, b + "\n" + LINE, LINE) for i, s, b in members]

def test_style_queries_answers_exclude_source():
    rows = rows_for((1, "closed", PROSE), (2, "closed", ""), (3, "open", TB))
    dev, test = style_queries(rows, [{"qid": 1, "query": GROUP, "relevant": [1, 2]}], [])
    assert test == []
    assert [(q["source"], q["style"], q["relevant"]) for q in dev] == [
        (1, "line", [2]), (1, "description", [2]), (2, "line", [1]), (3, "line", [1, 2]), (3, "traceback", [1, 2])]
    assert [q["qid"] for q in dev] == [1, 2, 3, 4, 5] and {q["group"] for q in dev} == {GROUP}

def test_style_queries_skip_lone_closed_source():
    rows = rows_for((1, "closed", PROSE))
    assert style_queries(rows, [], [{"qid": 1, "query": GROUP, "relevant": [1]}]) == ([], [])

def test_style_queries_line_is_stripped():
    rows = [(1, "open", LINE + "\r\n", LINE + "\r"), (2, "closed", LINE, LINE)]
    dev, _ = style_queries(rows, [{"qid": 1, "query": GROUP, "relevant": [2]}], [])
    assert dev[0]["query"] == LINE

def test_style_queries_reject_a_changed_corpus():
    rows = rows_for((1, "closed", ""), (2, "closed", ""))
    with pytest.raises(ValueError):
        style_queries(rows, [{"qid": 7, "query": GROUP, "relevant": [1]}], [])
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/pytest tests/test_evaluation.py -v -k style_queries`
Expected: a collection error, `ImportError: cannot import name 'style_queries'`.

- [ ] **Step 3: Implement `style_queries` in `engine/evaluation.py`, then add `--styles` to `scripts/build_eval_set.py`**

The `--styles` query reuses the script's Postgres `ERROR_LINE`. Copy the existing frozen-file guard's wording for the refusal.

- [ ] **Step 4: Run the whole suite**

Run: `.venv/bin/pytest`
Expected: 87 passed.

- [ ] **Step 5: Build the files**

Run: `.venv/bin/python -m scripts.build_eval_set --styles`
Expected: about 32 dev groups and 25 test groups, with traceback and description queries in each file. The recon found 57 groups in total, holding 147 traceback and 149 description candidates. If either group count is off by more than about 5, stop and check the grouping before going on.

- [ ] **Step 6: Check the freeze**

Run the same command again.
Expected: it exits with the refusal message, and `git status --short eval/` shows only the two new files.

- [ ] **Step 7: Spot-check the queries by eye**

Print 3 random `traceback` queries and 3 random `description` queries from `eval/styles-dev.jsonl` (seed 0).
Expected: the tracebacks start at the header and end at an exception line. The descriptions hold prose with no code, frames or exception lines. Report what you saw. If an extraction is wrong, fix the extractor and its test, delete both files, and rebuild.

- [ ] **Step 8: Commit**

```bash
git add engine/evaluation.py scripts/build_eval_set.py tests/test_evaluation.py eval/styles-dev.jsonl eval/styles-test.jsonl
git commit -m "feat: line, traceback and description query sets from issues that share an error"
```

---

### Task 3: Drop the source issue before scoring

**Files:**
- Modify: `engine/evaluation.py` (`evaluate`)
- Create: `eval/runs/dev-source-filter.json` (a run, committed)
- Test: `tests/test_evaluation.py` (append)

**Interfaces:**
- Changes `evaluate(conn, queries, mode, k=10, kw_norm=None) -> dict`, with an unchanged signature. When a query has `"source"`, it fetches `k + 1` hits, drops that issue_id, and keeps the first k. A query without `"source"` searches exactly as before.

- [ ] **Step 1: Write the failing test** (append)

```python
def test_evaluate_excludes_source(conn):
    add_issue(conn, 1, "tokenizer crash")
    add_issue(conn, 2, "tokenizer warning")
    add_issue(conn, 3, "memory leak in dataloader")
    embed_missing(conn)
    q = {"qid": 1, "query": "tokenizer crash", "relevant": [2]}
    assert evaluate(conn, [q], mode="keyword", k=1)["per_query"][0]["rr"] == 0.0  # issue 1 takes the only slot
    assert evaluate(conn, [{**q, "source": 1}], mode="keyword", k=1)["per_query"][0]["rr"] == 1.0
```

- [ ] **Step 2: Run it to verify it fails**

Run: `.venv/bin/pytest tests/test_evaluation.py::test_evaluate_excludes_source -v`
Expected: FAIL, the second assert (0.0 != 1.0).

- [ ] **Step 3: Implement the filter in `evaluate`**

- [ ] **Step 4: Run the whole suite**

Run: `.venv/bin/pytest`
Expected: 88 passed.

- [ ] **Step 5: Regression run on the old dev set**

Run: `.venv/bin/python -m scripts.eval_retrieval --name source-filter --against wordcap`
Expected: every mode shows Δrecall@10 and Δmrr@10 of `+0.000 [0.000, 0.000]`. Anything else means the filter changed the old path: stop and fix it.

- [ ] **Step 6: Commit**

```bash
git add engine/evaluation.py tests/test_evaluation.py eval/runs/dev-source-filter.json
git commit -m "feat: eval drops a query's source issue from its results"
```

---

### Task 4: Style report

**Files:**
- Modify: `engine/evaluation.py`, `scripts/eval_retrieval.py`
- Test: `tests/test_evaluation.py` (append)

**Interfaces:**
- Consumes: `evaluate` (Task 3), `bootstrap_ci`, `STYLES` (Task 2).
- Produces, in `engine/evaluation.py`:
  - `group_scores(per_query: list[dict], queries: list[dict], metric: str, against: list[dict] | None = None) -> list[float]`
    - It returns one value per group, in sorted group order: the mean of `metric` over that group's queries.
    - With `against` (the `line` style's `per_query` from the same mode), each value is first taken as `this − line` for the same `source`.
    - `queries` is the whole query file, which it uses to look up each qid's `group` and `source`.
  - `evaluate_styles(conn, queries: list[dict], k: int = 10, kw_norm: int | None = None, modes: tuple[str, ...] = ("keyword", "vector", "hybrid")) -> dict`
    - It returns `{style: {mode: summary}}` for every style present, in `STYLES` order.
    - `summary` is `evaluate()` on that style's queries, plus:
      - `"groups"`: `{"n", f"recall@{k}", f"recall@{k}_ci", f"mrr@{k}", f"mrr@{k}_ci"}`, the mean of `group_scores` and its `bootstrap_ci`;
      - for every style but `line`, `"vs_line"`: `{"recall": [mean, [lo, hi]], "rr": [mean, [lo, hi]]}`, from `group_scores(..., against=line)`.
- `scripts/eval_retrieval.py`:
  - `SETS` gains `"styles-dev": eval/styles-dev.jsonl` and `"styles-test": eval/styles-test.jsonl`.
  - For those sets it calls `evaluate_styles` and writes `results` in its shape to `eval/runs/{set}-{name}.json`, inside the same envelope as today.
  - It prints two tables:
    - style × mode: groups, queries, group-level recall@10 and MRR@10 with CIs, p50 and p95;
    - per style and mode, Δ vs `line`.
  - `--against` with a styles set is a `parser.error` (comparing runs on these sets is out of scope).

- [ ] **Step 1: Write the failing tests** (append, and add `group_scores` and `evaluate_styles` to the import)

```python
QS = [{"qid": 1, "group": "g1", "style": "line", "source": 10}, {"qid": 2, "group": "g1", "style": "description", "source": 10},
      {"qid": 3, "group": "g1", "style": "line", "source": 11}, {"qid": 4, "group": "g2", "style": "line", "source": 12},
      {"qid": 5, "group": "g2", "style": "description", "source": 12}]

def test_group_scores_average_within_groups():
    line = [{"qid": 1, "rr": 1.0}, {"qid": 3, "rr": 0.0}, {"qid": 4, "rr": 1.0}]
    assert group_scores(line, QS, "rr") == [0.5, 1.0]

def test_group_scores_against_line_pairs_by_source():
    line = [{"qid": 1, "rr": 1.0}, {"qid": 3, "rr": 0.0}, {"qid": 4, "rr": 1.0}]
    desc = [{"qid": 2, "rr": 0.5}, {"qid": 5, "rr": 0.0}]
    assert group_scores(desc, QS, "rr", against=line) == [-0.5, -1.0]

def test_evaluate_styles_shape(conn):
    add_issue(conn, 1, "tokenizer crash on load")
    add_issue(conn, 2, "tokenizer crash")
    embed_missing(conn)
    qs = [{"qid": 1, "group": "g", "style": "line", "source": 1, "query": "tokenizer crash", "relevant": [2]},
          {"qid": 2, "group": "g", "style": "description", "source": 1, "query": "tokenizer", "relevant": [2]}]
    r = evaluate_styles(conn, qs, modes=("keyword",))
    assert list(r) == ["line", "description"] and r["line"]["keyword"]["groups"]["n"] == 1
    assert "vs_line" not in r["line"]["keyword"] and set(r["description"]["keyword"]["vs_line"]) == {"recall", "rr"}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/pytest tests/test_evaluation.py -v -k "group_scores or evaluate_styles"`
Expected: a collection error, `ImportError: cannot import name 'group_scores'`.

- [ ] **Step 3: Implement `group_scores` and `evaluate_styles`, then the styles path in `scripts/eval_retrieval.py`**

- [ ] **Step 4: Run the whole suite**

Run: `.venv/bin/pytest`
Expected: 91 passed.

- [ ] **Step 5: Commit**

```bash
git add engine/evaluation.py scripts/eval_retrieval.py tests/test_evaluation.py
git commit -m "feat: per-style report with group-level error bars and deltas vs the line style"
```

---

### Task 5: Dev run and results

**Files:**
- Create: `eval/runs/styles-dev-v1.1.json`
- Modify: the spec, a "Results" subsection at the end of "Eval: query styles"

- [ ] **Step 1: Run the dev set**

Run: `.venv/bin/python -m scripts.eval_retrieval --set styles-dev --name v1.1`
Expected: both tables print, for 3 styles × 3 modes. There is no expected value: these queries can no longer find themselves, so nothing earlier predicts them. If any style shows recall 0.000 in every mode, suspect the source filter or the file before suspecting retrieval.

- [ ] **Step 2: Write the Results subsection in the spec**

Include:
- both tables, with the dev groups and queries per style;
- the paste-latency p95 per style;
- "What the numbers do and don't show", in the v1.1 Results style. Cover at least the two "limits known in advance", and whether hybrid beats vector for any style (open finding 2 in the v1.1 Results).

- [ ] **Step 3: Show the user the dev tables, and wait for their go-ahead before Task 6** (the test set runs only once)

- [ ] **Step 4: Commit**

```bash
git add eval/runs/styles-dev-v1.1.json docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md
git commit -m "docs: query-styles results on dev"
```

---

### Task 6: Test-set report (the one run this stage)

**Files:**
- Create: `eval/runs/styles-test-v1.1.json`
- Modify: the spec's query-styles "Results"

- [ ] **Step 1: Run the test set, once**

Run: `.venv/bin/python -m scripts.eval_retrieval --set styles-test --name v1.1`
Expected: both tables print. Don't re-run it, whatever it shows.

- [ ] **Step 2: Add the test tables to Results, next to dev, with a line on where they agree and where they don't**

- [ ] **Step 3: Run the whole suite**

Run: `.venv/bin/pytest`
Expected: 91 passed.

- [ ] **Step 4: Commit**

```bash
git add eval/runs/styles-test-v1.1.json docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md
git commit -m "docs: query-styles results on the held-out test set"
```
