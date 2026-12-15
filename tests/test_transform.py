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

def test_comment_after_close_keeps_it_closed(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t"), ev("closed", T2), ev("created", T3, "thanks, that fixed it")])
    run(conn)
    assert one(conn, "state, closed_at") == ("closed", utc(2, 9))

def test_body_comes_from_opened_event(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("created", "2021-02-28 09:00:00+00:00", "comment dated before the opening post"),
                                   ev("opened", T1, "the real body", title="t")])
    run(conn)
    assert one(conn, "body, comment_count") == ("the real body", 1)

T4 = "2021-03-04 08:00:00+00:00"
def comments(conn):
    return conn.execute("SELECT comment_id, issue_id, author, created_at, body FROM issue_comments ORDER BY comment_id").fetchall()

def test_copies_comments_with_author_time_and_text(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t", author="alice"),
                                   ev("created", T2, "try x", author="bob", comment_id=11)])
    run(conn)
    assert comments(conn) == [(11, 1, "bob", utc(2, 9), "try x")]

def test_issue_gets_opener_and_final_closer(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t", author="alice"), ev("closed", T2, author="bob"),
                                   ev("reopened", T3, title="t", author="alice"), ev("closed", T4, author="carol")])
    run(conn)
    assert one(conn, "author, closed_by") == ("alice", "carol")

def test_open_issue_has_no_closer(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t", author="alice"), ev("closed", T2, author="bob"),
                                   ev("reopened", T3, title="t", author="alice")])
    run(conn)
    assert one(conn, "author, closed_by") == ("alice", None)

def test_no_comments_for_prs_or_other_repos(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t"), ev("created", T2, "c", comment_id=11)],
            pull_request={"number": 1})
    add_raw(2, "someone/toy", [ev("opened", T1, "b", title="t"), ev("created", T2, "c", comment_id=12)])
    run(conn)
    assert comments(conn) == []

def test_duplicate_comment_events_keep_the_latest(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t"), ev("created", T2, "first text", comment_id=11),
                                   ev("created", T3, "edited text", comment_id=11)])
    run(conn)
    assert [c[4] for c in comments(conn)] == ["edited text"]

def test_comments_rerun_is_idempotent(conn, add_raw):
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t"), ev("created", T2, "c", comment_id=11)])
    run(conn); run(conn)
    assert len(comments(conn)) == 1

def test_api_issue_comments_are_not_written(conn, add_raw):
    conn.execute("INSERT INTO issues (issue_id, repo, number, title, body, state, created_at, updated_at, source) "
                 "VALUES (1, 'pytorch/pytorch', 1, 'from api', '', 'open', now(), now(), 'github_api')")
    add_raw(1, "pytorch/pytorch", [ev("opened", T1, "b", title="t"), ev("created", T2, "c", comment_id=11)])
    run(conn)
    assert comments(conn) == []
