from tests.helpers import ev

def test_schema_applied_to_test_database(db):
    assert db.info.dbname == "issues_test"
    assert db.execute("SELECT to_regclass('raw_issues') IS NOT NULL").fetchone()[0]

def test_add_raw_inserts_row(conn, add_raw):
    add_raw(7, "pytorch/pytorch", [ev("opened", "2021-03-01T10:00:00Z", "body", title="t")])
    assert conn.execute("SELECT issue_id, issue_number FROM raw_issues").fetchall() == [(7, 7)]

def test_conn_starts_empty(conn):
    assert conn.execute("SELECT count(*) FROM raw_issues").fetchone()[0] == 0
