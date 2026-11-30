from datetime import datetime, timedelta, timezone

import pytest

from studyengine.review import build_queue, interleave
from studyengine.store import CardRow

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def card(uid, topic, mins=0, flag=None):
    return CardRow(uid, "b", topic, "{}", T0 + timedelta(minutes=mins), T0, flag)


def adjacent_repeats(cards):
    return sum(a.topic == b.topic for a, b in zip(cards, cards[1:]))


def test_interleave_avoids_repeats_when_possible():
    cards = [card(f"a{i}", "A", i) for i in range(3)] + [card(f"b{i}", "B", 10 + i) for i in range(3)]
    out = interleave(cards)
    assert adjacent_repeats(out) == 0
    assert sorted(c.card_uid for c in out) == sorted(c.card_uid for c in cards)


def test_interleave_dominant_topic():
    cards = [card(f"a{i}", "A", i) for i in range(4)] + [card("b0", "B", 9), card("c0", "C", 10)]
    out = interleave(cards)
    assert adjacent_repeats(out) == 1  # 4 A's among 6 cards: one repeat is unavoidable


def test_queue_priorities_and_limit():
    cards = [card("old", "A", 0), card("new", "B", 50), card("flag", "C", 99, flag="hypercorrect"),
             card("pre", "D", 1)]
    q = build_queue(cards, limit=3, deprioritised_topics=frozenset({"D"}))
    assert [c.card_uid for c in q][0] == "flag"
    assert "pre" not in {c.card_uid for c in q}
    with pytest.raises(ValueError):
        build_queue(cards, limit=0)
