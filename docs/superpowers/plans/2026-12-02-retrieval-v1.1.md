# Retrieval v1.1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve v1 retrieval through measured experiments: a dev/test eval with error bars and latency, a query extractor for pasted traces, keyword length normalization, and error-first passages for embedding.

**Architecture:** The eval gains a dev set (the 251 unsampled error groups) and a run log, `eval/runs/*.json`. Each run file holds per-query results, bootstrap CIs and latency, so any two runs can be compared pairwise. Engine changes go through that loop one at a time. Each is kept or reverted by the keep rule on dev, and the frozen test set is run only for the v1 baseline and the final report.

**Tech Stack:** PostgreSQL 16.16 + pgvector 0.8.7 (Docker) · Python 3.13 · psycopg 3.3.9 · fastembed 0.9.1 · numpy (already installed with fastembed) · pytest 9.2.0

**Spec:** `docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md`, section "Retrieval v1.1"

## Global Constraints

- Branch `feat/retrieval-v1.1` (already created from `main`).
- Shell setup for every command, from the project root: `set -a && . ./.env && set +a`.
- Run scripts as modules: `.venv/bin/python -m scripts.<name>`.
- Tests use the database `issues_test` only. Tests may read `eval/*.jsonl` but never write under `eval/`.
- `db/0*.sql` files stay idempotent. Apply with `docker compose exec -T db psql -U issues -d issues -v ON_ERROR_STOP=1 < db/FILE.sql`.
- `eval/queries.jsonl` (the test set) is never edited or regenerated. It is run exactly twice: `--set test --name v1` (Task 2) and `--set test --name v1.1` (Task 6).
- **Keep rule** (hybrid mode, dev set, against the current champion run): keep a change when recall@10 or MRR@10 has a paired-difference CI entirely above 0, neither metric's CI is entirely below 0, and hybrid p95 latency is ≤ 300 ms. Otherwise revert it and commit the run anyway.
- **Latency budget:** hybrid p95 ≤ 300 ms over the dev queries; ≤ 1 s for a real 10k-char traceback paste through `search()`.
- Bootstrap: 95% percentile interval, 10,000 resamples, seed 0.
- Embedding model, query prefix, RRF constant 60 and 50 candidates per list stay unchanged.
- No new dependencies.
- **👤 steps are written by the user** (learn-by-doing). The executor writes the tests first, leaves exactly one `TODO(human)`, makes a Learn-by-Doing request, and stops until the user says it's done.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never push without asking. There is no `gh`: the user opens the PR on the GitHub web page.

## Review Focus

1. **A paste with no Python exception line** (a C++/CUDA abort, a segfault, a warning) must still search, using the paste's tail. Test: Task 3 `test_search_text_without_error_keeps_tail`.
2. **Chained exceptions** ("During handling of the above exception…") must search with both exception lines, in order. Test: Task 3 `test_chained_exceptions_in_order`.
3. **A paste with Windows line endings** must give the same lines as with `\n`. Test: Task 3 `test_windows_line_endings`.
4. **A single huge error line** (a tensor or config dump in the message) must be cut so search stays fast. Test: Task 3 `test_long_line_capped`.
5. **Running the eval while embeddings are incomplete** (mid re-embed) must refuse rather than write a misleading run. Test: Task 2 `test_eval_refuses_missing_embeddings`.

---

### Task 1: Dev set

**Files:**
- Modify: `engine/evaluation.py`, `scripts/build_eval_set.py`
- Create: `eval/dev.jsonl` (generated, committed)
- Test: `tests/test_evaluation.py` (append)
- Also commit: the spec change and this plan

**Interfaces:**
- Produces `dev_queries(rows: list[tuple[int, str]], frozen: list[dict]) -> list[dict]` in `engine/evaluation.py`:
  - it uses the eligible groups of `build_queries` (same masking, `MIN_LEN`, `MAX_GROUP`) and drops the groups whose masked line is a frozen `query`;
  - it sorts what is left by masked line and returns `{"qid": 1.., "query": masked, "relevant": sorted ids}`;
  - it raises `ValueError` naming the qid when a frozen query has no group, or when its group's ids differ from its `relevant`.
- Share the grouping between `build_queries` and `dev_queries`. `build_queries`'s output must not change (its existing tests pin it).
- `python -m scripts.build_eval_set --dev`: reads `eval/queries.jsonl`, writes `eval/dev.jsonl`, prints `{n} dev queries; frozen test set has {m}`.
- Without `--dev`, the script exits with an error, writing nothing, if `eval/queries.jsonl` exists.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_evaluation.py`, and add `dev_queries` to its import):

```python
ROWS = [(1, "KeyError: 'a' while indexing the dataframe"), (2, "KeyError: 'b' while indexing the dataframe"),
        (3, "TypeError: unsupported operand type(s) for +"), (4, "ValueError: shapes do not match in the matmul")]
FROZEN = {"qid": 1, "query": "TypeError: unsupported operand type(s) for +", "relevant": [3]}

def test_dev_queries_are_the_unsampled_groups():
    assert dev_queries(ROWS, [FROZEN]) == [
        {"qid": 1, "query": "KeyError: '' while indexing the dataframe", "relevant": [1, 2]},
        {"qid": 2, "query": "ValueError: shapes do not match in the matmul", "relevant": [4]}]

@pytest.mark.parametrize("stale", [{**FROZEN, "relevant": [3, 99]},
                                   {**FROZEN, "query": "OSError: a group that no longer exists"}])
def test_dev_queries_reject_a_stale_frozen_set(stale):
    with pytest.raises(ValueError):
        dev_queries(ROWS, [stale])
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_evaluation.py -v`. Expected: FAIL (`cannot import name 'dev_queries'`).
- [ ] **Step 3:** Implement `dev_queries` and the script changes per Interfaces.
- [ ] **Step 4:** Run `.venv/bin/pytest tests/test_evaluation.py -v`. Expected: all passed.
- [ ] **Step 5:** Run `.venv/bin/python -m scripts.build_eval_set --dev`. Expected: `251 dev queries; frozen test set has 200`. Then run `.venv/bin/python -m scripts.build_eval_set` with no flag. Expected: an error exit, and `git diff --exit-code eval/queries.jsonl` passes.
- [ ] **Step 6:** Commit: `git add docs/superpowers engine/evaluation.py scripts/build_eval_set.py eval/dev.jsonl tests/test_evaluation.py && git commit -m "feat: dev eval set from the unsampled error groups"`

### Task 2: Eval runner with error bars, latency and a run log

**Files:**
- Modify: `engine/evaluation.py`, `scripts/eval_retrieval.py`, `CLAUDE.md`
- Create: `eval/runs/dev-v1.json`, `eval/runs/test-v1.json` (generated, committed)
- Delete: `eval/results.json` (replaced by `eval/runs/test-v1.json`, after it reproduces it)
- Test: `tests/test_evaluation.py`

**Interfaces:**
- Consumes `dev_queries` output (`eval/dev.jsonl`, Task 1).
- Produces in `engine/evaluation.py`:
  - `bootstrap_ci(values: list[float], n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]`: the 95% percentile interval of the mean. Use `numpy.random.default_rng(seed)`, resample indices with replacement, take percentiles 2.5 and 97.5, return Python floats.
  - `paired_delta(base: list[dict], new: list[dict], metric: str) -> tuple[float, tuple[float, float]]`: takes the `new - base` difference of `metric` (`"recall"` or `"rr"`) per qid. Returns its mean and `bootstrap_ci` of the differences. Raises `ValueError` if the two qid sets differ.
  - `evaluate(conn, queries, mode, k=10) -> dict` now returns `{f"recall@{k}", f"recall@{k}_ci": [lo, hi], f"mrr@{k}", f"mrr@{k}_ci": [lo, hi], "n", "latency_ms": {"p50", "p95"}, "per_query": [{"qid", "recall", "rr"}]}`. Latency is the `time.perf_counter` wall time of each `search()` call (the embedding included); the percentiles come from `numpy.percentile`.
- `scripts/eval_retrieval.py`:
  - Flags: `--set {dev,test}` (default `dev`), `--name NAME` (required), `--against NAME` (optional).
  - Before running anything, if any issue has no embedding, it exits non-zero with `{n} issues have no embedding; run scripts.embed_issues first` and writes nothing.
  - Writes `eval/runs/{set}-{name}.json` as `{"name", "set", "created", "model", "k", "n_queries", "results": {mode: evaluate(...)}}`.
  - Prints `| mode | recall@10 [95% CI] | mrr@10 [95% CI] | p50 ms | p95 ms |`. With `--against`, it loads `eval/runs/{set}-{against}.json` and also prints `| mode | Δrecall@10 [95% CI] | Δmrr@10 [95% CI] |`.

- [ ] **Step 1: Write the failing tests.** In `tests/test_evaluation.py`, replace the last assertion of `test_evaluate_keyword_mode` with:

```python
    r = evaluate(conn, queries, mode="keyword")
    assert (r["recall@10"], r["mrr@10"], r["n"]) == (0.5, 0.5, 2)
    assert r["per_query"] == [{"qid": 1, "recall": 1.0, "rr": 1.0}, {"qid": 2, "recall": 0.0, "rr": 0.0}]
    assert r["recall@10_ci"] == [0.0, 1.0] and set(r["latency_ms"]) == {"p50", "p95"}
```

and append:

```python
import os, subprocess, sys
from pathlib import Path
from engine.evaluation import bootstrap_ci, paired_delta

def test_bootstrap_ci():
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0)
    lo, hi = bootstrap_ci([0.0, 1.0] * 50)
    assert lo < 0.5 < hi and hi - lo < 0.25
    assert bootstrap_ci([0.0, 1.0] * 50) == (lo, hi)

def test_paired_delta_matches_by_qid():
    base = [{"qid": 1, "rr": 0.5}, {"qid": 2, "rr": 0.0}]
    new = [{"qid": 2, "rr": 1.0}, {"qid": 1, "rr": 0.5}]
    assert paired_delta(base, new, "rr") == (0.5, (0.0, 1.0))

def test_paired_delta_rejects_different_query_sets():
    with pytest.raises(ValueError):
        paired_delta([{"qid": 1, "rr": 0.0}], [{"qid": 2, "rr": 0.0}], "rr")

def test_eval_refuses_missing_embeddings(conn):
    add_issue(conn, 1, "tokenizer crash")
    out = subprocess.run([sys.executable, "-m", "scripts.eval_retrieval", "--name", "guard"], capture_output=True,
                         text=True, env={**os.environ, "PGDATABASE": "issues_test"})
    assert out.returncode != 0 and "have no embedding" in out.stderr
    assert not Path("eval/runs/dev-guard.json").exists()
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_evaluation.py -v`. Expected: FAIL (`cannot import name 'bootstrap_ci'`).
- [ ] **Step 3:** Implement per Interfaces.
- [ ] **Step 4:** Run `.venv/bin/pytest -v`. Expected: all passed.
- [ ] **Step 5:** Dev baseline: `.venv/bin/python -m scripts.eval_retrieval --name v1`. Expected: a 3-row table with CIs, and `eval/runs/dev-v1.json`. Hybrid p95 should be ≤ 300 ms (v1 measured about 90 ms). If it isn't, stop and report.
- [ ] **Step 6:** Test baseline, the first of the test set's two runs: `.venv/bin/python -m scripts.eval_retrieval --set test --name v1`. Then check that it reproduces the committed numbers:

```bash
.venv/bin/python -c "import json; a=json.load(open('eval/results.json'))['results']; b=json.load(open('eval/runs/test-v1.json'))['results']; assert all(a[m][x] == b[m][x] for m in a for x in ('recall@10', 'mrr@10')); print('reproduced')"
```

Expected: `reproduced`. If not, stop and report: the data or the index changed since v1.
- [ ] **Step 7:** `git rm eval/results.json`. In `CLAUDE.md`:
  - Replace the `eval/queries.jsonl and eval/results.json` layout bullet with three lines: `eval/queries.jsonl` is the frozen test set (never edited; run only for the v1 baseline and final reports), `eval/dev.jsonl` is the dev set every experiment runs on, and `eval/runs/` holds one committed JSON per eval run.
  - Change the Eval command to `.venv/bin/python -m scripts.eval_retrieval --name NAME [--against NAME] [--set test]`.
  - Change "judged against `eval/results.json`" to "judged on the dev set by the keep rule in the spec's Retrieval v1.1 section".
- [ ] **Step 8:** Commit: `git add -A engine/evaluation.py scripts/eval_retrieval.py tests/test_evaluation.py eval CLAUDE.md && git commit -m "feat: eval run log with bootstrap CIs, latency and dev/test sets"`

### Task 3: Query extractor for pasted traces

**Files:**
- Create: `engine/errors.py`, `tests/test_errors.py`
- Modify: `engine/search.py`, `scripts/search.py`, `tests/test_search.py`

**Interfaces:**
- Consumes `eval/dev.jsonl` (Task 1) in a test. Consumes the runner (Task 2).
- Produces in `engine/errors.py`:
  - `ERROR_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception): \S.{8,})$", re.MULTILINE)`. This is the Python twin of the Postgres pattern in `scripts/build_eval_set.py`; leave that file's pattern alone.
  - `error_lines(text: str, max_lines: int = 3, max_chars: int = 1000) -> list[str]`: group 1 of each match, stripped. Duplicates are dropped (first appearance wins), only the last `max_lines` are kept, and each is cut to its first `max_chars` characters.
  - `search_text(text: str) -> str`: `text` unchanged when it has at most `FIT_CHARS = 1800` characters. Otherwise `"\n".join(error_lines(text))`, or `text[-1800:].strip()` when there are none. (Amended after Task 3 to option B, the user's call: short input keeps its description.)
- `search()` in `engine/search.py` passes `search_text(query)` to both `search_issues` and `embed_query`. Its signature is unchanged.
- `scripts/search.py` prints `{len(hits)} hits in {seconds:.2f}s` to stderr. `seconds` times the `search()` call only.

- [ ] **Step 1: Write the failing tests** `tests/test_errors.py`:

```python
import json
from pathlib import Path
from engine.errors import error_lines, search_text

FINAL = "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB"
TRACE = f'Traceback (most recent call last):\n  File "train.py", line 3, in <module>\n    model.cuda()\n{FINAL}\n'

def test_final_exception_line():
    assert error_lines(TRACE) == [FINAL]

def test_chained_exceptions_in_order():
    text = "KeyError: 'missing column name'\n\nDuring handling of the above exception, another exception occurred:\n\n" + TRACE
    assert error_lines(text) == ["KeyError: 'missing column name'", FINAL]

def test_distinct_and_last_three():
    lines = [f"ValueError: failure number {c} happened" for c in "abcd"]
    assert error_lines("\n".join(lines + lines[:1])) == lines[1:]

def test_code_lines_are_not_errors():
    assert error_lines("    except KeyError: pass\nraise ValueError('bad input value')\n") == []

def test_windows_line_endings():
    assert error_lines(TRACE.replace("\n", "\r\n")) == [FINAL]

def test_long_line_capped():
    assert len(error_lines("ValueError: " + "x" * 50_000)[0]) == 1000

def test_search_text_long_paste():
    assert search_text("noise line\n" * 2000 + TRACE) == FINAL

def test_search_text_without_error_keeps_tail():
    text = search_text("a" * 5000 + "\nSegmentation fault (core dumped)\n")
    assert text.endswith("Segmentation fault (core dumped)") and len(text) <= 2000

def test_eval_queries_unchanged():
    root = Path(__file__).resolve().parents[1] / "eval"
    for name in ("queries.jsonl", "dev.jsonl"):
        for line in (root / name).read_text().splitlines():
            q = json.loads(line)["query"]
            assert search_text(q) == q
```

In `tests/test_search.py::test_cli_reads_stdin`, add `assert "hits in" in out.stderr`.
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_errors.py tests/test_search.py -v`. Expected: FAIL (`No module named 'engine.errors'`).
- [ ] **Step 3:** Implement per Interfaces.
- [ ] **Step 4:** Run `.venv/bin/pytest -v`. Expected: all passed.
- [ ] **Step 5:** Latency probe on a real paste. v1 took 4.7 s on this one; see the spec.

```bash
docker compose exec -T db psql -U issues -d issues -Atc "SELECT left(body, 10000) FROM issues WHERE body LIKE '%Traceback (most recent call last)%' AND length(body) BETWEEN 9000 AND 14000 ORDER BY issue_id LIMIT 1" | .venv/bin/python -m scripts.search -
```

Expected: 10 result lines, and on stderr `10 hits in X.XXs` with X ≤ 1.00.
- [ ] **Step 6:** `.venv/bin/python -m scripts.eval_retrieval --name extractor --against v1`. Expected: every Δ is exactly 0.000, because the extractor leaves eval queries unchanged, and hybrid p95 ≤ 300 ms.
- [ ] **Step 7:** Commit: `git add engine/errors.py engine/search.py scripts/search.py tests/test_errors.py tests/test_search.py eval/runs && git commit -m "feat: search pasted traces by their exception lines"`

### Task 4: Keyword length normalization 👤

**Files:**
- Modify: `db/004_search_issues.sql` (👤), `engine/search.py`, `engine/evaluation.py`, `scripts/eval_retrieval.py`
- Test: `tests/test_search_sql.py`, `tests/test_search.py`

**Interfaces:**
- SQL: `search_issues(q text, q_vec vector(384), k integer DEFAULT 10, mode text DEFAULT 'hybrid', kw_norm integer DEFAULT 0)`, where `kw_norm` is `ts_rank_cd`'s third argument (the normalization bitmask). After the file is applied to a database that has the v1 4-argument function, exactly one `search_issues` exists. `CREATE OR REPLACE` with a new parameter list creates a second, overloaded function, and then 4-argument calls fail as ambiguous.
- `search(conn, query, k=10, mode="hybrid", kw_norm: int | None = None)`: when `None`, the call leaves the argument out so the SQL default applies. Otherwise it passes `kw_norm => %s`.
- `evaluate(conn, queries, mode, k=10, kw_norm: int | None = None)` passes it through to `search`.
- Runner flag `--kw-norm N`, recorded in the run file as `"kw_norm": N` (`null` when not given).

- [ ] **Step 1: Write the failing tests.** Append to `tests/test_search_sql.py`:

```python
SQL5 = "SELECT issue_id FROM search_issues(%s, %s::vector, 10, 'keyword', %s)"

def test_kw_norm_counters_long_documents(conn):
    add_issue(conn, 1, "Training fails", body="tokenizer crash memory error. " * 5 + "lorem ipsum dolor sit amet " * 60)
    add_issue(conn, 2, "tokenizer crash", body="memory error on load")
    ranked = lambda n: [r[0] for r in conn.execute(SQL5, ("tokenizer crash memory", vec_literal(unit(0)), n))]
    assert ranked(0) == [1, 2]
    assert ranked(2) == [2, 1]

def test_one_search_issues_function(db):
    assert db.execute("SELECT count(*) FROM pg_proc WHERE proname = 'search_issues'").fetchone()[0] == 1
```

Append to `tests/test_search.py`:

```python
def test_search_passes_kw_norm(conn):
    seed(conn)
    assert [h.issue_id for h in search(conn, "CUDA out of memory", k=1, mode="keyword", kw_norm=2)] == [1]
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_search_sql.py tests/test_search.py -v`. Expected: FAIL (the function takes 4 arguments).
- [ ] **Step 3:** Put a single `TODO(human)` comment in `db/004_search_issues.sql` above `CREATE OR REPLACE FUNCTION`, then make the Learn-by-Doing request. Explain three things from the basics: what `ts_rank_cd`'s normalization flags do (0 none, 1 divide by 1 + log(length), 2 divide by length, 4 divide by mean distance between matches, 8 divide by unique words, 16 divide by 1 + log(unique words)); why a new parameter list creates a second function; and the spec numbers behind the change (6,648 vs 2,746 chars). Stop until the user says it's done.
- [ ] **Step 4: 👤 The user edits `db/004_search_issues.sql`:** adds the `kw_norm` parameter, uses it in the keyword ranking, and keeps the file re-runnable on a database that still has the 4-argument function.
- [ ] **Step 5:** Run `.venv/bin/pytest tests/test_search_sql.py -v`. Expected: all passed.
- [ ] **Step 6:** Pass `kw_norm` through `search`, `evaluate` and the runner, per Interfaces. Run `.venv/bin/pytest -v`. Expected: all passed.
- [ ] **Step 7:** Apply `db/004_search_issues.sql` to `issues`.
- [ ] **Step 8:** The sweep, on dev only:

```bash
for n in 0 1 2 4 8 16; do .venv/bin/python -m scripts.eval_retrieval --name kwnorm-$n --kw-norm $n --against v1; done
```

Expected: `kwnorm-0` shows every Δ as exactly 0.000. If it doesn't, the parameter is wired wrong, so stop.
- [ ] **Step 9:** Decide. `n*` = the value with the highest hybrid MRR@10. Apply the keep rule to `kwnorm-n*` against `v1`. Check the mechanism: compare the median `length(body)` of each dev query's keyword-mode top-1 hit under `kw_norm` 0 and under `n*` with the median over the relevant issues. Don't commit that snippet. Report the sweep table, the decision and the three medians to the user.
- [ ] **Step 10:** If kept, change the SQL default to `n*` (tell the user, since it's their file), re-apply it to `issues`, and run `.venv/bin/pytest -v`. If a v1 test's expected order changes, pin that call to `kw_norm` 0: those tests check fusion, not normalization. If reverted, leave the default at 0. The champion run is now `kwnorm-n*` if kept, else `v1`.
- [ ] **Step 11:** Commit: `git add db/004_search_issues.sql engine scripts tests eval/runs && git commit -m "feat: keyword length normalization, swept on dev"`

### Task 5: Error-first passages

**Files:**
- Modify: `engine/embed.py`
- Test: `tests/test_embed.py`

**Interfaces:**
- Consumes `error_lines` (Task 3) and the champion run name (Task 4).
- `issue_text(title: str, body: str) -> str` returns `f"{title}\n\n{lines}\n\n{body}"`, where `lines` is `"\n".join(error_lines(body))`. With no lines it returns `f"{title}\n\n{body}"`, as in v1.

- [ ] **Step 1: Write the failing test** (append to `tests/test_embed.py`; the existing `test_issue_text` keeps pinning the no-error case):

```python
def test_issue_text_puts_error_lines_first():
    body = "intro\nValueError: bad thing happened here\nmore"
    assert issue_text("T", body) == f"T\n\nValueError: bad thing happened here\n\n{body}"
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_embed.py -v`. Expected: FAIL on the new test.
- [ ] **Step 3:** Implement per Interfaces.
- [ ] **Step 4:** Run `.venv/bin/pytest -v`. Expected: all passed.
- [ ] **Step 5:** Back up the v1 vectors, then clear the table. If the backup table already exists, this fails and the backup stays intact.

```bash
docker compose exec -T db psql -U issues -d issues -v ON_ERROR_STOP=1 -c "CREATE TABLE issue_embeddings_v1 AS TABLE issue_embeddings" -c "TRUNCATE issue_embeddings"
```

- [ ] **Step 6:** Run `.venv/bin/python -m scripts.embed_issues` in the background (about 12 min). Expected: `Embedded 4469 issues in …s`.
- [ ] **Step 7:** `.venv/bin/python -m scripts.eval_retrieval --name errfirst --against <champion>`. Apply the keep rule and report the table and the decision to the user.
- [ ] **Step 8:** If reverted, restore the v1 vectors and the v1 `issue_text`:

```bash
docker compose exec -T db psql -U issues -d issues -v ON_ERROR_STOP=1 -c "TRUNCATE issue_embeddings" -c "INSERT INTO issue_embeddings SELECT * FROM issue_embeddings_v1"
git checkout engine/embed.py tests/test_embed.py
```

Either way, then drop the backup: `docker compose exec -T db psql -U issues -d issues -c "DROP TABLE issue_embeddings_v1"`.
- [ ] **Step 9:** Commit: `git add engine/embed.py tests/test_embed.py eval/runs && git commit -m "feat: error-first passages for embedding"`. If reverted, commit only the run, with `-m "eval: error-first passages, reverted by the keep rule"`.

### Task 6: Final test-set report

**Files:**
- Modify: `docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md` (the Retrieval v1.1 "Results" paragraph)
- Create: `eval/runs/test-v1.1.json` (generated, committed)

- [ ] **Step 1:** Run `.venv/bin/pytest -v`. Expected: all passed.
- [ ] **Step 2:** The second and last test-set run: `.venv/bin/python -m scripts.eval_retrieval --set test --name v1.1 --against v1`.
- [ ] **Step 3:** Replace the spec's "Results" paragraph with:
  - a table of experiments: extractor, `kwnorm-*`, errfirst. Each row gives its dev ΔRecall@10 and ΔMRR@10 with CIs against its champion, hybrid p95, and kept or reverted;
  - the final test-set table, v1.1 against v1, with paired CIs;
  - the 10k-paste latency before and after;
  - one line on the unmeasured interaction: `kw_norm` was not re-swept after the passage change.
- [ ] **Step 4:** Commit: `git add docs eval/runs && git commit -m "docs: retrieval v1.1 results"`
- [ ] **Step 5:** Bring the test table to the user. Update the memory "Retrieval v1 findings" with which failures are fixed and the new baseline. Ask before pushing; the user opens the PR on the GitHub web page.
