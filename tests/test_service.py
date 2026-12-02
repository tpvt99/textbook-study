import pytest

from studyengine.grading import InvalidResponse
from studyengine.mastery import Status
from studyengine.service import Forbidden
from conftest import BOOK, TOPIC, correct_exit_answers


def test_initial_statuses(service):
    st = service.statuses(BOOK)
    assert st[TOPIC] == Status.AVAILABLE
    assert st["cs.cones"] == Status.LOCKED
    assert service.next_topic(BOOK) == TOPIC


def test_locked_topic_is_forbidden(service):
    with pytest.raises(Forbidden):
        service.set_step(BOOK, "cs.cones", 0)


def test_check_reveals_only_after_attempt_and_records(service):
    data = service.lesson(BOOK, TOPIC)
    assert data["attempts"] == {}
    res = service.check(BOOK, "ac-theta-value", "1/4", "high")
    assert res["correct"] and res["answer"] == 0.25 and res["explanation"]
    assert service.lesson(BOOK, TOPIC)["attempts"]["ac-theta-value"]["correct"]


def test_hints_are_levelled_and_counted(service):
    h1 = service.hint(BOOK, "ac-theta-value")
    h2 = service.hint(BOOK, "ac-theta-value")
    h3 = service.hint(BOOK, "ac-theta-value")
    assert (h1["level"], h2["level"]) == (1, 2) and h3["hint"] is None
    assert service.check(BOOK, "ac-theta-value", "0.25", "medium")["hints_used"] == 2
    # a new attempt starts a fresh hint count
    assert service.check(BOOK, "ac-theta-value", "0.25", "medium")["hints_used"] == 0


def test_exit_quiz_pass_unlocks_and_introduces_cards(service, clock):
    res = service.submit_exit(BOOK, TOPIC, correct_exit_answers(service))
    assert res["passed"] and res["score"] == 1.0
    assert res["cards_introduced"] == 10
    assert res["status"] == Status.PRACTISING
    assert "cs.cones" in res["unlocked"]
    assert service.statuses(BOOK)["cs.cones"] == Status.AVAILABLE
    assert len(service.review_queue()) == 10


def test_mastery_needs_two_different_days(service, clock):
    service.submit_exit(BOOK, TOPIC, correct_exit_answers(service))
    clock.advance(hours=1)
    service.submit_exit(BOOK, TOPIC, correct_exit_answers(service))
    assert service.statuses(BOOK)[TOPIC] == Status.PRACTISING
    clock.advance(days=1)
    service.submit_exit(BOOK, TOPIC, correct_exit_answers(service))
    assert service.statuses(BOOK)[TOPIC] == Status.MASTERED


def test_hints_block_a_pass(service):
    service.hint(BOOK, "ac-exit-true")
    res = service.submit_exit(BOOK, TOPIC, correct_exit_answers(service))
    assert res["score"] == 1.0 and not res["passed"] and res["hints_used"] == 1
    assert service.statuses(BOOK)["cs.cones"] == Status.LOCKED


def test_failed_exit_still_completes_lesson(service):
    answers = correct_exit_answers(service)
    answers["ac-exit-true"]["response"] = "a"
    answers["ac-exit-hull"]["response"] = "a"
    res = service.submit_exit(BOOK, TOPIC, answers)
    assert not res["passed"] and res["score"] == pytest.approx(0.6)
    assert service.statuses(BOOK)[TOPIC] == Status.PRACTISING


def test_exit_requires_all_answers_and_records_nothing_on_error(service):
    answers = correct_exit_answers(service)
    answers.pop("ac-exit-true")
    with pytest.raises(InvalidResponse):
        service.submit_exit(BOOK, TOPIC, answers)
    answers = correct_exit_answers(service)
    answers["ac-exit-theta"]["response"] = "not a number"
    with pytest.raises(InvalidResponse):
        service.submit_exit(BOOK, TOPIC, answers)
    assert service.store.attempts(BOOK) == []


def test_review_flow_and_stats(service, clock):
    service.submit_exit(BOOK, TOPIC, correct_exit_answers(service))
    q = service.review_queue()
    first = q[0]
    with pytest.raises(Exception):
        service.review(first["uid"], 9, "medium")
    assert "back" in service.reveal_card(first["uid"])
    out = service.review(first["uid"], 3, "medium", duration_s=12)
    assert out["next_due"] > clock().isoformat()
    assert len(service.review_queue()) == 9
    st = service.stats()
    assert st["streak"] == 1 and st["active_today"]
    clock.advance(days=1)
    assert service.stats()["streak"] == 1  # yesterday counts until today ends
    clock.advance(days=1)
    assert service.stats()["streak"] == 0


def test_cannot_review_unscheduled_card(service):
    with pytest.raises(Forbidden):
        service.review(f"{BOOK}:ac.def-convex", 3, "medium")
    with pytest.raises(Forbidden):
        service.reveal_card(f"{BOOK}:ac.def-convex")


def test_plan_roundtrip(service):
    view = service.set_plan({"days": ["MO", "TH"], "start": "06:30", "timezone": "Asia/Ho_Chi_Minh"})
    assert service.plan.days == ["MO", "TH"]
    pv = service.plan_view()
    # the projection covers every book this site carries
    assert pv["projection"]["lessons_remaining"] == sum(len(b.lessons) for b in service.library.values())
    assert "BEGIN:VEVENT" in service.ics()


def test_reset_topic_backs_up_and_clears_everything(service):
    service.hint(BOOK, "ac-theta-value")
    service.check(BOOK, "ac-theta-value", "0.3", "high")
    service.set_step(BOOK, TOPIC, 5)
    service.submit_exit(BOOK, TOPIC, correct_exit_answers(service))
    uid = service.review_queue()[0]["uid"]
    service.review(uid, 3, "medium")
    assert service.statuses(BOOK)["cs.cones"] == Status.AVAILABLE

    out = service.reset_topic(BOOK, TOPIC)
    assert (service.paths.repo / out["backup"]).is_file()
    assert out["deleted"]["cards"] == 10 and out["deleted"]["reviews"] == 1
    assert service.store.attempts(BOOK) == [] and service.store.cards() == []
    assert service.store.hints_since_last_attempt(BOOK, "ac-theta-value") == 0
    st = service.statuses(BOOK)
    assert st[TOPIC] == Status.AVAILABLE and st["cs.cones"] == Status.LOCKED
    assert service.lesson(BOOK, TOPIC)["progress"] == {"step_index": 0, "completed": False}


def test_reset_all_requires_confirmation_and_keeps_plan(service):
    service.set_plan({"days": ["MO"], "timezone": "Asia/Ho_Chi_Minh"})
    service.check(BOOK, "ac-theta-value", "0.25", "high")
    with pytest.raises(InvalidResponse):
        service.reset_all("yes")
    assert service.store.attempts(BOOK)
    service.reset_all("ERASE")
    assert service.store.attempts(BOOK) == []
    assert service.plan.days == ["MO"]
