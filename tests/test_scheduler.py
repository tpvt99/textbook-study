from datetime import datetime, timedelta, timezone

import fsrs
import pytest

from studyengine.scheduler import Confidence, Outcome, Scheduler, rate
from studyengine.store import Store

NOW = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
R = fsrs.Rating


@pytest.mark.parametrize("outcome,expected", [
    (Outcome(False, Confidence.HIGH), R.Again),
    (Outcome(True, Confidence.MEDIUM, hints=1), R.Hard),
    (Outcome(True, Confidence.LOW), R.Hard),
    (Outcome(True, Confidence.MEDIUM), R.Good),
    (Outcome(True, Confidence.HIGH, duration_s=60), R.Good),
    (Outcome(True, Confidence.HIGH, duration_s=5), R.Easy),
    (Outcome(True, Confidence.HIGH, hints=2, self_rating=R.Easy), R.Hard),
    (Outcome(True, Confidence.MEDIUM, self_rating=R.Easy), R.Easy),
])
def test_rating_policy(outcome, expected):
    assert rate(outcome) == expected


def test_introduce_is_idempotent_and_due_now():
    s = Scheduler(Store(":memory:"), enable_fuzzing=False)
    assert s.introduce(card_uid="b:c", book="b", topic="t", now=NOW)
    assert not s.introduce(card_uid="b:c", book="b", topic="t", now=NOW)
    assert [c.card_uid for c in s.store.due_cards(NOW)] == ["b:c"]


def test_good_reviews_space_out():
    s = Scheduler(Store(":memory:"), enable_fuzzing=False)
    s.introduce(card_uid="b:c", book="b", topic="t", now=NOW)
    t, gaps = NOW, []
    for _ in range(5):
        due = s.review("b:c", Outcome(True, Confidence.MEDIUM), t)
        gaps.append(due - t)
        t = due
    assert gaps[-1] > gaps[0]
    assert gaps[-1] > timedelta(days=3)
    assert len(s.store.reviews()) == 5


def test_hypercorrect_comes_back_soon_and_is_flagged():
    s = Scheduler(Store(":memory:"), enable_fuzzing=False)
    s.introduce(card_uid="b:c", book="b", topic="t", now=NOW)
    for i in range(3):
        s.review("b:c", Outcome(True, Confidence.MEDIUM), NOW + timedelta(days=10 * i))
    t = NOW + timedelta(days=60)
    due = s.review("b:c", Outcome(False, Confidence.HIGH), t)
    assert due <= t + timedelta(minutes=10)
    assert s.store.card("b:c").flag == "hypercorrect"


def test_unknown_card_raises():
    with pytest.raises(KeyError):
        Scheduler(Store(":memory:")).review("nope", Outcome(True, Confidence.MEDIUM), NOW)
