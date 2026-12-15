import psycopg, pytest

COLUMNS = ["issue_id", "repo", "number", "title", "body", "state", "state_reason", "created_at",
           "closed_at", "updated_at", "comment_count", "labels", "source", "search_tsv",
           "author", "closed_by"]  # added by db/005_issue_comments.sql, so they come last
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
