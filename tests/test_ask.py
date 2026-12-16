import contextlib
import os
import subprocess
import sys

import scripts.ask as ask
from engine.agent import Answer
from engine.embed import embed_missing
from engine.search import Hit
from tests.helpers import add_issue

URL = "https://github.com/pytorch/pytorch/issues/1"
HIT = Hit(1, "pytorch/pytorch", 1, "CUDA OOM", "closed", 1.0, None, None)


def run_main(monkeypatch, result, query="RuntimeError: x"):
    monkeypatch.setattr(ask, "answer", lambda conn, q: result)
    monkeypatch.setattr(ask.psycopg, "connect", lambda: contextlib.nullcontext(None))
    monkeypatch.setattr(sys, "argv", ["ask", query])
    ask.main()

def test_ask_prints_answer_then_sources_then_hits(monkeypatch, capsys):
    run_main(monkeypatch, Answer("Fix it [T1].", [("T1", URL)], 0, [HIT]))
    out = capsys.readouterr().out
    assert out.index("Fix it [T1].") < out.index(f"[T1] {URL}") < out.index(f"pytorch/pytorch#1 CUDA OOM  {URL}")

def test_ask_warns_about_dropped_and_missing_citations(monkeypatch, capsys):
    run_main(monkeypatch, Answer("no labels here", [], 2, [HIT]))
    err = capsys.readouterr().err
    assert "2 unknown citations removed" in err and "cites no thread" in err

def test_cli_falls_back_without_a_key(conn):
    add_issue(conn, 1, "RuntimeError: CUDA out of memory when training")
    embed_missing(conn)
    env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
    out = subprocess.run([sys.executable, "-m", "scripts.ask", "-"], input="RuntimeError: CUDA out of memory",
                         capture_output=True, text=True, env={**env, "PGDATABASE": "issues_test"}, check=True)
    assert "pytorch/pytorch#1" in out.stdout and "answer unavailable" in out.stderr
