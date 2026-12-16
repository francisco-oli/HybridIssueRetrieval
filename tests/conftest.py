from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
from psycopg import sql
from psycopg.types.json import Jsonb

from tests.helpers import hit, issue_url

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


@pytest.fixture
def searched(monkeypatch):
    """Replaces engine.agent.run_search: each call is recorded (query, question, links) and returns a fake thread T<n>,
    its link and one hit, where n follows the thread labels already shown."""
    import engine.agent as agent  # here, so that a broken engine/agent.py fails only the tests that use it
    calls = []
    def fake(conn, model, query, question, links):
        calls.append(SimpleNamespace(query=query, question=question, links=dict(links)))
        n = 1 + sum("." not in label for label in links)
        return f'<thread id="T{n}">…</thread>', {f"T{n}": issue_url(n)}, [hit(n)]
    monkeypatch.setattr(agent, "run_search", fake)
    return calls
