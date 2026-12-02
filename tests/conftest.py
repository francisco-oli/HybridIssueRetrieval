from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.types.json import Jsonb

TEST_DB = "issues_test"
SCHEMA_DIR = Path(__file__).resolve().parents[1] / "db"


@pytest.fixture(scope="session")
def db():
    # CREATE DATABASE can't run inside a transaction, hence a separate autocommit connection.
    with psycopg.connect(autocommit=True) as admin:
        if not admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)).fetchone():
            admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(TEST_DB)))
    # dbname overrides PGDATABASE, so tests never touch the real database.
    with psycopg.connect(dbname=TEST_DB, autocommit=True) as conn:
        for path in sorted(SCHEMA_DIR.glob("0*.sql")):
            conn.execute(path.read_text())
        yield conn


@pytest.fixture
def conn(db):
    tables = [r[0] for r in db.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename <> 'focus_repos'")]
    if tables:
        db.execute(sql.SQL("TRUNCATE {} RESTART IDENTITY CASCADE").format(
            sql.SQL(", ").join(map(sql.Identifier, tables))))
    return db


@pytest.fixture
def add_raw(conn):
    def add(issue_id, repo, events, pull_request=None, issue_number=None):
        content = "\n".join(e["text"] for e in events)
        conn.execute(
            "INSERT INTO raw_issues (issue_id, repo, issue_number, pull_request, events, text_size, content, usernames) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, '[]')",
            (issue_id, repo, issue_id if issue_number is None else issue_number,
             None if pull_request is None else Jsonb(pull_request), Jsonb(events), len(content), content))
    return add
