from pathlib import Path
from tests.helpers import ev

T = ["2021-03-01 10:00:00+00:00", "2021-03-02 10:00:00+00:00", "2021-03-03 10:00:00+00:00",
     "2021-03-04 10:00:00+00:00", "2021-03-05 10:00:00+00:00", "2021-03-06 10:00:00+00:00"]
def run(conn): conn.execute(Path("db/transform_issues.sql").read_text())
def fix(conn): return conn.execute("SELECT issue_id, comment_id FROM fix_comments ORDER BY issue_id").fetchall()
def thread(add_raw, *events):
    add_raw(1, "pytorch/pytorch", [ev("opened", T[0], "b", title="t", author="alice"), *events])
def c(i, when, author, text="a fix"): return ev("created", when, text, author=author, comment_id=i)

def test_closers_last_comment_before_the_close(conn, add_raw):
    thread(add_raw, c(11, T[1], "bob", "try a"), c(12, T[2], "bob", "fixed by b"), ev("closed", T[3], author="bob"))
    run(conn); assert fix(conn) == [(1, 12)]

def test_opener_who_closed_their_issue(conn, add_raw):
    thread(add_raw, c(11, T[1], "alice", "solved it: pin numpy"), ev("closed", T[2], author="alice"))
    run(conn); assert fix(conn) == [(1, 11)]

def test_comment_after_the_close_is_not_the_fix(conn, add_raw):
    thread(add_raw, c(11, T[1], "bob"), ev("closed", T[2], author="bob"), c(12, T[3], "bob", "thanks"))
    run(conn); assert fix(conn) == [(1, 11)]

def test_comment_at_the_close_time_counts(conn, add_raw):
    thread(add_raw, c(11, T[2], "bob"), ev("closed", T[2], author="bob"))
    run(conn); assert fix(conn) == [(1, 11)]

def test_closer_who_never_commented_gives_none(conn, add_raw):
    thread(add_raw, c(11, T[1], "carol"), ev("closed", T[2], author="bob"))
    run(conn); assert fix(conn) == []

def test_open_issue_has_no_fix(conn, add_raw):
    thread(add_raw, c(11, T[1], "bob"), ev("closed", T[2], author="bob"), ev("reopened", T[3], title="t", author="alice"))
    run(conn); assert fix(conn) == []

def test_empty_comment_is_skipped(conn, add_raw):
    thread(add_raw, c(11, T[1], "bob", "the real fix"), c(12, T[2], "bob", ""), ev("closed", T[3], author="bob"))
    run(conn); assert fix(conn) == [(1, 11)]

def test_uses_the_final_close_and_its_closer(conn, add_raw):
    thread(add_raw, c(11, T[1], "bob"), ev("closed", T[2], author="bob"), ev("reopened", T[3], title="t", author="alice"),
           c(12, T[4], "carol"), ev("closed", T[5], author="carol"))
    run(conn); assert fix(conn) == [(1, 12)]
