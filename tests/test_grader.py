from engine.grader import MAX_PICKS, Picks, choose, grade
from engine.threads import Thread
from tests.helpers import FakeChat

def threads(n):
    return [Thread(i, "pytorch/pytorch", i, f"title {i}", "closed", "a", "b", "", ()) for i in range(1, n + 1)]
def ids(chosen): return [t.issue_id for t in chosen]

def test_grade_asks_for_picks_with_the_question_and_cards():
    fake = FakeChat(picks=[[3, 1]])
    assert grade(fake, "my question", "[1] card one") == [3, 1]
    assert fake.schemas == [Picks]
    assert "my question" in str(fake.seen[0]) and "[1] card one" in str(fake.seen[0])

def test_choose_maps_cards_to_threads_best_first():
    chosen, note = choose(FakeChat(picks=[[3, 1]]), "q", threads(5))
    assert (ids(chosen), note) == ([3, 1], "")

def test_choose_drops_unknown_and_repeated_cards_and_keeps_two():
    chosen, _ = choose(FakeChat(picks=[[0, 7, 2, 2, 4, 5]]), "q", threads(5))
    assert ids(chosen) == [2, 4] and MAX_PICKS == 2

def test_choose_with_no_pick_returns_none():
    assert choose(FakeChat(picks=[[]]), "q", threads(5)) == ([], "")

def test_choose_falls_back_to_the_search_order_when_the_grader_fails():
    chosen, note = choose(FakeChat(picks=[RuntimeError("boom")]), "q", threads(5))
    assert ids(chosen) == [1, 2] and "grader failed" in note and "boom" in note
