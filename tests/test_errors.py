import time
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
    assert text.endswith("Segmentation fault (core dumped)") and len(text) <= 1800

def test_eval_queries_unchanged():
    root = Path(__file__).resolve().parents[1] / "eval"
    for name in ("queries.jsonl", "dev.jsonl"):
        for line in (root / name).read_text().splitlines():
            q = json.loads(line)["query"]
            assert search_text(q) == q

MIXED = ("I'm fine-tuning BERT on an M1 Mac. After upgrading transformers to 4.30 training crashes with:\n\n"
         "RuntimeError: MPS backend out of memory (MPS allocated: 18.00 GB)\n\nIt worked fine on 4.29.")

def test_input_with_error_searched_by_its_lines():  # revises option B: the prose around the line is dropped
    assert search_text(MIXED) == "RuntimeError: MPS backend out of memory (MPS allocated: 18.00 GB)"

def test_short_traceback_searched_by_its_lines():
    assert search_text(TRACE) == FINAL

def test_input_without_error_searched_as_typed():  # passes already: pins the fallback
    text = "My training job dies after the first epoch on two GPUs, and nothing is printed."
    assert search_text(text) == text

def test_blank_line_runs_stay_fast():
    start = time.perf_counter()
    assert error_lines("\n" * 20_000) == []
    assert time.perf_counter() - start < 0.5  # was 2.5 s: the regex rescanned every later blank line
