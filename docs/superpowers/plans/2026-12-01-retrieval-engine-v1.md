# Retrieval Engine v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Hybrid (keyword + vector) search over the ML-ecosystem slice of the snapshot, with a frozen evaluation comparing keyword, vector and hybrid retrieval.

**Architecture:** A SQL transform turns `raw_issues` into a clean `issues` table with a weighted `tsvector`. fastembed computes one bge-small vector per issue into pgvector. A plpgsql function fuses `ts_rank_cd` and cosine rankings with Reciprocal Rank Fusion. A thin Python layer embeds, searches (CLI) and evaluates.

**Tech Stack:** PostgreSQL 16.16 + pgvector 0.8.7 (Docker) · Python 3.13 · psycopg 3.3.9 · fastembed 0.9.1 · pgvector (Python) 0.5.1 · pytest 9.2.0

**Spec:** `docs/superpowers/specs/2026-12-01-issue-fix-finder-design.md`

## Global Constraints

- Work on branch `feat/retrieval-engine-v1`; `main` is already pushed.
- Shell setup for every command: `set -a && . ./.env && set +a`, from the project root.
- Run scripts as modules from the project root (`.venv/bin/python -m scripts.<name>`), so `import engine` resolves.
- Tests use the database `issues_test` only; nothing in `tests/` touches `issues`.
- Every `db/0*.sql` file is idempotent (`IF NOT EXISTS`, `CREATE OR REPLACE`, `ON CONFLICT`). Apply with `docker compose exec -T db psql -U issues -d issues -v ON_ERROR_STOP=1 < FILE`.
- `db/transform_issues.sql` contains no `BEGIN`/`COMMIT`. Run it in production with psql's `-1` (single transaction).
- Embedding model `BAAI/bge-small-en-v1.5`, 384 dimensions, unit-normalized, query prefix exactly `Represent this sentence for searching relevant passages: ` (trailing space included). Model cache: `~/.cache/fastembed`.
- RRF constant 60 · 50 candidates per list · ties broken by `issue_id` ascending.
- Repo names are stored lowercase.
- Pinned dependencies: `fastembed==0.9.1`, `pgvector==0.5.1`, `pytest==9.2.0` (added to the existing pins in `requirements.txt`).
- **👤 steps are written by the user** (learn-by-doing). The executor writes the tests first, leaves exactly one `TODO(human)` placeholder, makes a Learn-by-Doing request, and stops until the user says it's done.

## Review Focus

1. **A pasted multi-line stack trace over 10,000 characters** must return results without error. Test: Task 6, `test_search_handles_long_multiline_trace`.
2. **A query with no searchable words** (`!!! 0x7f ???`) gives an empty keyword list, but hybrid still returns vector hits with no exception. Tests: Task 5 `test_no_lexemes`, Task 6 `test_search_symbol_only_query`.
3. **An issue whose opening post is empty or only an HTML template** is kept with `body = ''`, embedded, and findable by title. Tests: Task 3 `test_empty_body_kept`, Task 4 `test_embed_missing_is_incremental`.
4. **An issue inserted but not yet embedded** is still found by keyword in hybrid mode. Test: Task 5 `test_unembedded_issue_found_by_keyword`.
5. **Re-running the transform or the embedding job** creates no duplicates and keeps existing embeddings. Tests: Task 3 `test_rerun_is_idempotent`, Task 4 `test_embed_missing_is_incremental`.

---

### Task 1: Dependencies and test harness

**Files:**
- Modify: `requirements.txt`, `.gitignore` (add `.pytest_cache/`)
- Create: `pytest.ini`, `tests/__init__.py`, `tests/conftest.py`, `tests/helpers.py`
- Test: `tests/test_harness.py`

**Interfaces:**
- Produces fixture `db` (session scope): a `psycopg.Connection` to `issues_test` with `autocommit=True`. It creates the database if it's missing, then applies every `db/0*.sql` in name order.
- Produces fixture `conn` (function scope): `db` after `TRUNCATE … RESTART IDENTITY CASCADE` of every table in schema `public` except `focus_repos`.
- Produces fixture `add_raw`: `add_raw(issue_id: int, repo: str, events: list[dict], pull_request: dict | None = None, issue_number: int | None = None) -> None`. It inserts one `raw_issues` row; `issue_number` defaults to `issue_id`, `content` is the event texts joined with `"\n"`, `text_size = len(content)`, `usernames = '[]'`.
- Produces in `tests/helpers.py`:
  - `ev(action: str, when: str, text: str = "", title: str | None = None) -> dict`: one snapshot event; `type` is `'comment'` when `action == 'created'`, else `'issue'`; author fields `'u0'`; `comment_id` None.
  - `unit(i: int, dim: int = 384) -> list[float]`: one-hot vector.
  - `vec_literal(v: list[float]) -> str`: `'[a,b,…]'`.
  - `add_issue(conn, issue_id: int, title: str, body: str = "", embedding: list[float] | None = None, repo: str = "pytorch/pytorch", state: str = "closed") -> None`: inserts into `issues` (`number = issue_id`, timestamps `now()`, `source 'stack'`), plus an `issue_embeddings` row with `model 'test'` when an embedding is given. Usable from Task 5 on.

- [ ] **Step 1:** `git switch -c feat/retrieval-engine-v1`
- [ ] **Step 2:** `.venv/bin/pip install fastembed==0.9.1 pgvector==0.5.1 pytest==9.2.0`, then append those three pins to `requirements.txt`. Check: `.venv/bin/python -c "import fastembed, pgvector, pytest"` exits 0.
- [ ] **Step 3: Write the failing test** `tests/test_harness.py`:

```python
from tests.helpers import ev

def test_schema_applied_to_test_database(db):
    assert db.info.dbname == "issues_test"
    assert db.execute("SELECT to_regclass('raw_issues') IS NOT NULL").fetchone()[0]

def test_add_raw_inserts_row(conn, add_raw):
    add_raw(7, "pytorch/pytorch", [ev("opened", "2021-03-01T10:00:00Z", "body", title="t")])
    assert conn.execute("SELECT issue_id, issue_number FROM raw_issues").fetchall() == [(7, 7)]

def test_conn_starts_empty(conn):
    assert conn.execute("SELECT count(*) FROM raw_issues").fetchone()[0] == 0
```

- [ ] **Step 4:** Run `.venv/bin/pytest tests/test_harness.py -v`. Expected: FAIL (`fixture 'db' not found`).
- [ ] **Step 5:** Create `pytest.ini` (`testpaths = tests`, `pythonpath = .`), an empty `tests/__init__.py`, and `conftest.py` plus `helpers.py` per Interfaces. Create the database from a separate `psycopg.connect(autocommit=True)` to the default database, only if `pg_database` lacks `issues_test`.
- [ ] **Step 6:** Run `.venv/bin/pytest tests/test_harness.py -v`. Expected: 3 passed.
- [ ] **Step 7:** Commit: `git add -A && git commit -m "test: pytest harness with issues_test database"`

### Task 2: `issues` and `focus_repos` tables 👤

**Files:**
- Create: `db/002_issues.sql`
- Test: `tests/test_issues_schema.py`

**Interfaces:**
- Produces `focus_repos(repo text PRIMARY KEY)`, seeded with the spec's 30 repos.
- Produces `issues`, columns in this order: `issue_id bigint PK, repo text, number integer, title text, body text, state text, state_reason text, created_at timestamptz, closed_at timestamptz, updated_at timestamptz, comment_count integer, labels text[], source text, search_tsv tsvector`.
  - All columns `NOT NULL` except `state_reason` and `closed_at`.
  - `comment_count DEFAULT 0`, `labels DEFAULT '{}'`.
  - `CHECK (state IN ('open','closed'))`, `CHECK (source IN ('stack','github_api'))`.
  - `search_tsv` is `GENERATED ALWAYS … STORED` from title (weight A) and body (weight B) with `'english'`, indexed by GIN index `issues_search_tsv_idx`.

- [ ] **Step 1: Write the failing test** `tests/test_issues_schema.py`:

```python
import psycopg, pytest

COLUMNS = ["issue_id", "repo", "number", "title", "body", "state", "state_reason", "created_at",
           "closed_at", "updated_at", "comment_count", "labels", "source", "search_tsv"]
INSERT = ("INSERT INTO issues (issue_id, repo, number, title, body, state, created_at, updated_at, source) "
          "VALUES (%s, 'pytorch/pytorch', %s, %s, %s, %s, now(), now(), 'stack')")

def test_issues_columns(db):
    rows = db.execute("SELECT column_name FROM information_schema.columns "
                      "WHERE table_name = 'issues' ORDER BY ordinal_position").fetchall()
    assert [r[0] for r in rows] == COLUMNS

def test_focus_repos_seeded_lowercase(db):
    repos = [r[0] for r in db.execute("SELECT repo FROM focus_repos")]
    assert len(repos) == 30 and all(r == r.lower() for r in repos)
    assert {"pytorch/pytorch", "conda/conda", "huggingface/transformers"} <= set(repos)

def test_search_tsv_weights_title_over_body(conn):
    conn.execute(INSERT, (1, 1, "CUDA out of memory", "", "open"))
    conn.execute(INSERT, (2, 2, "Unrelated", "cuda mentioned in body", "open"))
    q = "to_tsquery('english', 'cuda')"
    ranked = conn.execute(f"SELECT issue_id FROM issues WHERE search_tsv @@ {q} "
                          f"ORDER BY ts_rank_cd(search_tsv, {q}) DESC").fetchall()
    assert [r[0] for r in ranked] == [1, 2]

def test_defaults(conn):
    conn.execute(INSERT, (1, 1, "t", "", "open"))
    assert conn.execute("SELECT labels, comment_count FROM issues").fetchone() == ([], 0)

def test_state_is_checked(conn):
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(INSERT, (1, 1, "t", "", "merged"))
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_issues_schema.py -v`. Expected: FAIL (`issues` does not exist).
- [ ] **Step 3: 👤 Write `db/002_issues.sql`** per Interfaces. The seed uses `INSERT … ON CONFLICT DO NOTHING`.
- [ ] **Step 4:** Run `.venv/bin/pytest tests/test_issues_schema.py -v`. Expected: 5 passed.
- [ ] **Step 5:** Apply to `issues` (the command is in Global Constraints). Check: `SELECT count(*) FROM focus_repos` returns 30.
- [ ] **Step 6:** Commit: `git add db/002_issues.sql tests/test_issues_schema.py && git commit -m "feat: issues and focus_repos tables"`

### Task 3: Snapshot transform 👤

**Files:**
- Create: `db/transform_issues.sql`
- Test: `tests/test_transform.py`

**Interfaces:**
- Consumes `raw_issues`, `focus_repos`, `issues` (Task 2); fixture `add_raw` and helper `ev` (Task 1).
- Produces: running the file's text upserts snapshot issues into `issues` following the spec's transform rules.

- [ ] **Step 1: Write the failing test** `tests/test_transform.py`:

```python
from datetime import datetime, timezone
from pathlib import Path
from tests.helpers import ev

T1, T2, T3 = "2021-03-01 10:00:00+00:00", "2021-03-02T09:00:00Z", "2021-03-03 08:00:00+00:00"
def utc(d, h): return datetime(2021, 3, d, h, tzinfo=timezone.utc)
def run(conn): conn.execute(Path("db/transform_issues.sql").read_text())
def one(conn, cols): return conn.execute(f"SELECT {cols} FROM issues").fetchone()

def test_keeps_focus_repo_issue_and_lowercases_repo(conn, add_raw):
    add_raw(1, "PyTorch/PyTorch", [ev("opened", T1, "body", title="Crash")])
    run(conn)
    assert one(conn, "repo, number, title, body, source") == ("pytorch/pytorch", 1, "Crash", "body", "stack")

def test_excludes_prs_non_focus_repos_and_threads_without_opened(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t")], pull_request={"number": 1})
    add_raw(2, "someone/toy", [ev("opened", T1, "b", title="t")])
    add_raw(3, "pytorch/pytorch", [ev("created", T1, "only a comment")])
    run(conn)
    assert one(conn, "count(*)") == (0,)

def test_orders_events_by_time_and_parses_both_formats(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("created", T2, "later comment"), ev("opened", T1, "body", title="t")])
    run(conn)
    assert one(conn, "created_at, updated_at, comment_count, title") == (utc(1, 10), utc(2, 9), 1, "t")

def test_closed_issue_gets_closed_at(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t"), ev("closed", T2)])
    run(conn)
    assert one(conn, "state, closed_at") == ("closed", utc(2, 9))

def test_reopened_issue_is_open(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t"), ev("closed", T2), ev("reopened", T3, title="t")])
    run(conn)
    assert one(conn, "state, closed_at") == ("open", None)

def test_strips_html_comment_templates(conn, add_raw):
    body = "<!-- Please fill\nthe template -->\n\nThe error is X\n<!-- end -->\n"
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, body, title="t")])
    run(conn)
    assert one(conn, "body") == ("The error is X",)

def test_empty_body_kept(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "<!-- template only -->", title="Title only")])
    run(conn)
    assert one(conn, "title, body") == ("Title only", "")

def test_rerun_is_idempotent(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t")])
    run(conn); run(conn)
    assert one(conn, "count(*)") == (1,)

def test_api_rows_are_never_overwritten(conn, add_raw):
    conn.execute("INSERT INTO issues (issue_id, repo, number, title, body, state, created_at, updated_at, source) "
                 "VALUES (1, 'pytorch/pytorch', 1, 'from api', '', 'open', now(), now(), 'github_api')")
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="from snapshot")])
    run(conn)
    assert one(conn, "title, source") == ("from api", "github_api")
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_transform.py -v`. Expected: FAIL (`FileNotFoundError: db/transform_issues.sql`).
- [ ] **Step 3: 👤 Write `db/transform_issues.sql`**: one `INSERT INTO issues (…) SELECT … ON CONFLICT (issue_id) DO UPDATE SET … WHERE issues.source = 'stack'`. Building blocks:
  - `JOIN focus_repos f ON f.repo = lower(r.repo)`;
  - `CROSS JOIN LATERAL (SELECT … FROM jsonb_array_elements(r.events) e) x`;
  - `(e->>'datetime')::timestamptz` parses both formats;
  - ordered picks: `(array_agg(… ORDER BY ts) FILTER (WHERE …))[1]`;
  - template removal: `btrim(regexp_replace(text, '<!--.*?-->', '', 'g'), E' \t\r\n')`.
- [ ] **Step 4:** Run `.venv/bin/pytest tests/test_transform.py -v`. Expected: 9 passed.
- [ ] **Step 5:** Run on real data: `docker compose exec -T db psql -U issues -d issues -1 -v ON_ERROR_STOP=1 < db/transform_issues.sql`. Reconcile: `SELECT count(*), count(DISTINCT repo) FROM issues` returns `4469 | 27`.
- [ ] **Step 6:** Commit: `git add db/transform_issues.sql tests/test_transform.py && git commit -m "feat: SQL transform raw_issues -> issues"`

### Task 4: Embeddings

**Files:**
- Create: `db/003_issue_embeddings.sql`, `engine/__init__.py`, `engine/embed.py`, `scripts/embed_issues.py`
- Test: `tests/test_embed.py`

**Interfaces:**
- Produces table `issue_embeddings`:
  - columns: `issue_id bigint PRIMARY KEY REFERENCES issues ON DELETE CASCADE`, `model text NOT NULL`, `embedding vector(384) NOT NULL`, `embedded_at timestamptz NOT NULL DEFAULT now()`;
  - HNSW index `issue_embeddings_hnsw_idx` using `vector_cosine_ops`;
  - the file begins with `CREATE EXTENSION IF NOT EXISTS vector;`.
- Produces in `engine/embed.py`:
  - constants `MODEL_NAME`, `DIM = 384`, `QUERY_PREFIX` (values from Global Constraints);
  - `issue_text(title: str, body: str) -> str` returns `f"{title}\n\n{body}"`;
  - `embed_passages(texts: list[str]) -> np.ndarray`: float32, shape `(n, 384)`, unit rows;
  - `embed_query(text: str) -> np.ndarray`: shape `(384,)`, unit, `QUERY_PREFIX` prepended;
  - `embed_missing(conn, batch_size: int = 64) -> int`: embeds every issue without an `issue_embeddings` row, writes `model = MODEL_NAME`, commits after each batch when the connection isn't autocommit, and returns the number embedded.
- The model loads once (`functools.cache`) as `TextEmbedding(MODEL_NAME, cache_dir=str(Path.home() / ".cache" / "fastembed"))`. Normalize with numpy; don't rely on the library to do it.
- `scripts/embed_issues.py`: connects, calls `embed_missing`, prints `Embedded {n} issues in {s:.0f}s`.

- [ ] **Step 1: Write the failing test** `tests/test_embed.py`:

```python
import numpy as np
from engine.embed import MODEL_NAME, embed_missing, embed_passages, embed_query, issue_text
from tests.helpers import add_issue

def test_embed_query_is_unit_384():
    v = embed_query("CUDA out of memory")
    assert v.shape == (384,) and abs(np.linalg.norm(v) - 1) < 1e-5

def test_embed_passages_shape_and_norm():
    m = embed_passages(["a", "b"])
    assert m.shape == (2, 384) and np.allclose(np.linalg.norm(m, axis=1), 1, atol=1e-5)

def test_query_prefix_is_applied():
    assert float(embed_query("tokenizer crash") @ embed_passages(["tokenizer crash"])[0]) < 0.9999

def test_related_text_is_closer():
    q = embed_query("RuntimeError: CUDA out of memory")
    near, far = embed_passages(["GPU runs out of memory during training", "pandas read_csv fails on encoding"])
    assert q @ near > q @ far

def test_issue_text():
    assert issue_text("T", "B") == "T\n\nB"

def test_embed_missing_is_incremental(conn):
    add_issue(conn, 1, "CUDA out of memory")
    add_issue(conn, 2, "Template only", body="")
    assert embed_missing(conn) == 2
    assert embed_missing(conn) == 0
    assert conn.execute("SELECT count(*) FROM issue_embeddings WHERE model = %s", (MODEL_NAME,)).fetchone()[0] == 2
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_embed.py -v`. Expected: FAIL (`No module named 'engine'`).
- [ ] **Step 3:** Write `db/003_issue_embeddings.sql`, `engine/__init__.py` (empty), `engine/embed.py` and `scripts/embed_issues.py` per Interfaces. `embed_missing` registers the adapter with `pgvector.psycopg.register_vector(conn)` and inserts with `executemany`.
- [ ] **Step 4:** Run `.venv/bin/pytest tests/test_embed.py -v`. Expected: 6 passed (the first run downloads the model, about 70 MB).
- [ ] **Step 5:** Apply `db/003_issue_embeddings.sql` to `issues`, run `.venv/bin/python -m scripts.embed_issues`. Expected: `Embedded 4469 issues in …s`. Run it again: `Embedded 0 issues`.
- [ ] **Step 6:** Commit: `git add db/003_issue_embeddings.sql engine scripts/embed_issues.py tests/test_embed.py && git commit -m "feat: bge-small embeddings in pgvector"`

### Task 5: `search_issues` SQL function 👤

**Files:**
- Create: `db/004_search_issues.sql`
- Test: `tests/test_search_sql.py`

**Interfaces:**
- Consumes `issues` (Task 2), `issue_embeddings` (Task 4); helpers `add_issue`, `unit`, `vec_literal` (Task 1).
- Produces `search_issues(q text, q_vec vector(384), k integer DEFAULT 10, mode text DEFAULT 'hybrid') RETURNS TABLE (issue_id bigint, score double precision, kw_rank bigint, vec_rank bigint)`:
  - `LANGUAGE plpgsql`;
  - declared with `SET hnsw.ef_search = 100`: an HNSW scan returns at most `ef_search` rows (default 40), fewer than the 50 candidates needed;
  - `RAISE EXCEPTION` unless `mode` is `keyword`, `vector` or `hybrid`;
  - keyword list: top 50 by `ts_rank_cd` for `replace(plainto_tsquery('english', q)::text, '&', '|')::tsquery`;
  - vector list: top 50 by `embedding <=> q_vec`;
  - each list ranked 1-based with `row_number()`, ties by `issue_id`;
  - score = the sum of `1.0 / (60 + rank)` over the lists the mode uses; `kw_rank`/`vec_rank` are NULL when absent;
  - ordered by score desc, then `issue_id`; `LIMIT k`.

- [ ] **Step 1: Write the failing test** `tests/test_search_sql.py`:

```python
import psycopg, pytest
from tests.helpers import add_issue, unit, vec_literal

SQL = "SELECT issue_id, score, kw_rank, vec_rank FROM search_issues(%s, %s::vector, %s, %s)"
V3 = [0.0] * 384; V3[0] = V3[2] = 2 ** -0.5

@pytest.fixture
def three(conn):
    add_issue(conn, 1, "tokenizer crash", embedding=unit(1))
    add_issue(conn, 2, "memory leak", embedding=unit(0))
    add_issue(conn, 3, "tokenizer memory error", embedding=V3)
    return conn

def ids(conn, q, mode, k=10, qv=None):
    return [r[0] for r in conn.execute(SQL, (q, vec_literal(qv or unit(0)), k, mode))]

def test_keyword_mode(three):
    assert ids(three, "tokenizer memory", "keyword") == [3, 1, 2]

def test_vector_mode(three):
    assert ids(three, "tokenizer memory", "vector") == [2, 3, 1]

def test_hybrid_rrf_scores(three):
    rows = three.execute(SQL, ("tokenizer memory", vec_literal(unit(0)), 10, "hybrid")).fetchall()
    assert [r[0] for r in rows] == [3, 2, 1]
    assert rows[0][1:] == pytest.approx((1 / 61 + 1 / 62, 1, 2))

def test_keyword_or_semantics(three):
    assert set(ids(three, "tokenizer xyzzy plugh", "keyword")) == {1, 3}

def test_no_lexemes(three):
    assert ids(three, "!!! ???", "keyword") == []
    assert ids(three, "!!! ???", "hybrid") == [2, 3, 1]

def test_unembedded_issue_found_by_keyword(three):
    add_issue(three, 4, "tokenizer")
    row = [r for r in three.execute(SQL, ("tokenizer", vec_literal(unit(0)), 10, "hybrid")) if r[0] == 4]
    assert row and row[0][3] is None

def test_k_limits_results(three):
    assert len(ids(three, "tokenizer memory", "hybrid", k=1)) == 1

def test_invalid_mode_raises(three):
    with pytest.raises(psycopg.errors.RaiseException):
        ids(three, "x", "fuzzy")
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_search_sql.py -v`. Expected: FAIL (`function search_issues(...) does not exist`).
- [ ] **Step 3:** Write `db/004_search_issues.sql` with the signature, the mode check, and two CTEs (`kw`, `vec`) producing `(issue_id, rank)` per Interfaces. Leave the final fused `SELECT` as the single `TODO(human)`.
- [ ] **Step 4: 👤 Write the fusion**: `FULL OUTER JOIN` of `kw` and `vec` on `issue_id`, RRF score by mode, order and limit.
- [ ] **Step 5:** Run `.venv/bin/pytest tests/test_search_sql.py -v`. Expected: 8 passed.
- [ ] **Step 6:** Apply `db/004_search_issues.sql` to `issues`.
- [ ] **Step 7:** Commit: `git add db/004_search_issues.sql tests/test_search_sql.py && git commit -m "feat: hybrid search_issues with RRF"`

### Task 6: Python search and CLI

**Files:**
- Create: `engine/search.py`, `scripts/search.py`
- Test: `tests/test_search.py`

**Interfaces:**
- Consumes `embed_query`, `embed_missing` (Task 4) and `search_issues` (Task 5).
- Produces in `engine/search.py`:
  - `@dataclass(frozen=True) class Hit` with fields `issue_id: int, repo: str, number: int, title: str, state: str, score: float, kw_rank: int | None, vec_rank: int | None`, and a property `url -> str` giving `https://github.com/{repo}/issues/{number}`;
  - `search(conn, query: str, k: int = 10, mode: str = "hybrid") -> list[Hit]`: one SQL call, `search_issues(...)` joined to `issues` for the display fields, ordered by score desc then `issue_id`.
- CLI: `python -m scripts.search QUERY [--k 10] [--mode hybrid]`, where `QUERY` of `-` reads stdin (for pasted traces). Prints `{rank}. [{state}] {repo}#{number} {title}  {url}` per hit.

- [ ] **Step 1: Write the failing test** `tests/test_search.py`:

```python
import os, subprocess, sys
from engine.embed import embed_missing
from engine.search import search
from tests.helpers import add_issue

def seed(conn):
    add_issue(conn, 1, "RuntimeError: CUDA out of memory when training", repo="pytorch/pytorch")
    add_issue(conn, 2, "read_csv UnicodeDecodeError", repo="pandas-dev/pandas")
    embed_missing(conn)

def test_search_returns_ranked_hits_with_urls(conn):
    seed(conn)
    hits = search(conn, "CUDA out of memory. Tried to allocate 2.00 GiB", k=2)
    assert hits[0].issue_id == 1
    assert hits[0].url == "https://github.com/pytorch/pytorch/issues/1"

def test_search_handles_long_multiline_trace(conn):
    seed(conn)
    trace = "Traceback (most recent call last):\n" + '  File "x.py", line 1, in <module>\n' * 400 + "RuntimeError: CUDA out of memory"
    assert len(trace) > 10_000 and search(conn, trace)[0].issue_id == 1

def test_search_symbol_only_query(conn):
    seed(conn)
    hits = search(conn, "!!! 0x7f ???")
    assert len(hits) == 2 and all(h.kw_rank is None for h in hits)

def test_cli_reads_stdin(conn):
    seed(conn)
    out = subprocess.run([sys.executable, "-m", "scripts.search", "-", "--k", "1"], input="CUDA out of memory",
                         capture_output=True, text=True, env={**os.environ, "PGDATABASE": "issues_test"}, check=True)
    assert "pytorch/pytorch#1" in out.stdout
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_search.py -v`. Expected: FAIL (`No module named 'engine.search'`).
- [ ] **Step 3:** Implement `engine/search.py` and `scripts/search.py` per Interfaces. `search` calls `register_vector(conn)` and passes the numpy query vector as a parameter.
- [ ] **Step 4:** Run `.venv/bin/pytest tests/test_search.py -v`. Expected: 4 passed.
- [ ] **Step 5:** Run against real data: `.venv/bin/python -m scripts.search "RuntimeError: CUDA out of memory. Tried to allocate"`. Expected: 10 lines, from ML repos.
- [ ] **Step 6:** Commit: `git add engine/search.py scripts/search.py tests/test_search.py && git commit -m "feat: search CLI over hybrid retrieval"`

### Task 7: Frozen evaluation set

**Files:**
- Create: `engine/evaluation.py`, `scripts/build_eval_set.py`, `eval/queries.jsonl` (generated, committed)
- Test: `tests/test_evaluation.py`

**Interfaces:**
- Produces in `engine/evaluation.py`:
  - `MIN_LEN = 25`, `MAX_GROUP = 20`.
  - `mask_error_line(line: str) -> str`. Rules, in order:
    1. quoted strings become empty quotes (`'…'` → `''`, `"…"` → `""`);
    2. remove any token containing `/` or `\`;
    3. remove `0x[0-9a-fA-F]+`;
    4. remove `\b\d+(?:\.\d+)?\b`;
    5. collapse whitespace and strip.
  - `build_queries(rows: list[tuple[int, str]], n: int = 200, seed: int = 42) -> list[dict]`:
    - group rows by masked line;
    - drop groups whose masked line is shorter than `MIN_LEN` or that have more than `MAX_GROUP` members;
    - sort the groups by masked line, then `random.Random(seed).sample(groups, min(n, len(groups)))`;
    - return `{"qid": 1.., "query": masked, "relevant": sorted ids}` in sampled order.
  - `recall_at_k(ranked: list[int], relevant: list[int], k: int = 10) -> float`
  - `mrr_at_k(ranked: list[int], relevant: list[int], k: int = 10) -> float`
- `scripts/build_eval_set.py`:
  - selects `issue_id, substring(body from '(?n)^\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception): \S.{8,})$')` from closed issues where that substring isn't NULL;
  - writes one JSON object per line to `eval/queries.jsonl`;
  - prints `{candidates} candidate issues -> {len(queries)} queries`.

- [ ] **Step 1: Write the failing test** `tests/test_evaluation.py`:

```python
import pytest
from engine.evaluation import build_queries, mask_error_line, mrr_at_k, recall_at_k

@pytest.mark.parametrize("line, expected", [
    ("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 15.78 GiB total capacity)",
     "RuntimeError: CUDA out of memory. Tried to allocate GiB (GPU ; GiB total capacity)"),
    ("FileNotFoundError: [Errno 2] No such file or directory: '/home/u/data.csv'",
     "FileNotFoundError: [Errno ] No such file or directory: ''"),
    ("ValueError: object at 0x7f3a2b1c is not callable", "ValueError: object at is not callable"),
    ("ImportError: cannot import name 'foo' from partially initialized module",
     "ImportError: cannot import name '' from partially initialized module"),
])
def test_mask_error_line(line, expected):
    assert mask_error_line(line) == expected

def test_groups_identical_masked_lines():
    rows = [(1, "KeyError: 'a' while indexing the dataframe"), (2, "KeyError: 'b' while indexing the dataframe"),
            (3, "TypeError: unsupported operand type(s) for +")]
    assert sorted(q["relevant"] for q in build_queries(rows, n=10)) == [[1, 2], [3]]

def test_drops_short_and_generic_groups():
    rows = [(1, "KeyError: 'x'")] + [(i, "ValueError: something generic happened here") for i in range(10, 31)]
    assert build_queries(rows, n=10) == []

def test_sampling_is_deterministic_and_capped():
    rows = [(i, f"ValueError: distinct failure {chr(97 + i)} in module") for i in range(10)]
    a, b = build_queries(rows, n=3, seed=42), build_queries(rows, n=3, seed=42)
    assert a == b and [q["qid"] for q in a] == [1, 2, 3]

def test_recall_and_mrr():
    assert recall_at_k([5, 1, 9], [1, 2]) == 0.5
    assert mrr_at_k([5, 1, 9], [1, 2]) == 0.5
    assert mrr_at_k([5, 9], [1]) == 0.0
    assert recall_at_k([5, 1], [1], k=1) == 0.0
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_evaluation.py -v`. Expected: FAIL (`No module named 'engine.evaluation'`).
- [ ] **Step 3:** Implement `engine/evaluation.py` and `scripts/build_eval_set.py` per Interfaces.
- [ ] **Step 4:** Run `.venv/bin/pytest tests/test_evaluation.py -v`. Expected: 8 passed.
- [ ] **Step 5:** Run `.venv/bin/python -m scripts.build_eval_set`. Expected: one line of counts, and `eval/queries.jsonl` with between 1 and 200 lines (`wc -l eval/queries.jsonl`).
- [ ] **Step 6:** Commit: `git add engine/evaluation.py scripts/build_eval_set.py eval/queries.jsonl tests/test_evaluation.py && git commit -m "feat: frozen error-message eval set"`

### Task 8: Evaluation runner and baseline numbers

**Files:**
- Modify: `engine/evaluation.py` (add `evaluate`)
- Create: `scripts/eval_retrieval.py`, `eval/results.json` (generated, committed)
- Test: `tests/test_evaluation.py` (append)

**Interfaces:**
- Consumes `search` (Task 6), `recall_at_k`, `mrr_at_k` (Task 7), `MODEL_NAME` (Task 4).
- Produces `evaluate(conn, queries: list[dict], mode: str, k: int = 10) -> dict`, returning `{f"recall@{k}": mean, f"mrr@{k}": mean, "n": len(queries)}`.
- `scripts/eval_retrieval.py`:
  - runs `keyword`, `vector` and `hybrid` over `eval/queries.jsonl`;
  - prints a markdown table (`mode | recall@10 | mrr@10`);
  - writes `eval/results.json` as `{"model", "created" (ISO date), "n_queries", "k": 10, "results": {mode: metrics}}`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_evaluation.py`):

```python
from engine.embed import embed_missing
from engine.evaluation import evaluate
from tests.helpers import add_issue

def test_evaluate_keyword_mode(conn):
    add_issue(conn, 1, "tokenizer crash on load")
    add_issue(conn, 2, "memory leak in dataloader")
    embed_missing(conn)
    queries = [{"qid": 1, "query": "tokenizer crash", "relevant": [1]},
               {"qid": 2, "query": "zzzqqq", "relevant": [2]}]
    assert evaluate(conn, queries, mode="keyword") == {"recall@10": 0.5, "mrr@10": 0.5, "n": 2}
```

- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_evaluation.py::test_evaluate_keyword_mode -v`. Expected: FAIL (`cannot import name 'evaluate'`).
- [ ] **Step 3:** Implement `evaluate` and `scripts/eval_retrieval.py` per Interfaces.
- [ ] **Step 4:** Run `.venv/bin/pytest -v` (the whole suite). Expected: all passed.
- [ ] **Step 5:** Run `.venv/bin/python -m scripts.eval_retrieval`. Expected: a 3-row table and `eval/results.json`. Bring the numbers back to the user, with the spec's known limitation (keyword search is favoured because the query text appears in the target issue).
- [ ] **Step 6:** Commit: `git add engine/evaluation.py scripts/eval_retrieval.py eval/results.json tests/test_evaluation.py && git commit -m "feat: retrieval eval runner and baseline results"`
