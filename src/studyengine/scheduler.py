"""FSRS scheduling and the outcome -> rating policy (design doc §5.1)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

import fsrs

from .store import Store


class Confidence(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class Outcome:
    """What happened when the learner answered a card or question."""

    correct: bool
    confidence: Confidence
    hints: int = 0
    duration_s: float | None = None
    self_rating: fsrs.Rating | None = None  # self-graded cards: the learner's own rating


def rate(outcome: Outcome, fast_seconds: float = 20.0) -> fsrs.Rating:
    """Map an outcome to an FSRS rating. Pure function, the single source of the policy."""
    if not outcome.correct:
        return fsrs.Rating.Again
    if outcome.self_rating is not None:
        rating = outcome.self_rating
        if rating == fsrs.Rating.Again:
            return rating
        if outcome.hints > 0:  # P10: help used caps the grade at Hard
            return min(rating, fsrs.Rating.Hard)
        return rating
    if outcome.hints > 0 or outcome.confidence == Confidence.LOW:
        return fsrs.Rating.Hard
    fast = outcome.duration_s is not None and outcome.duration_s <= fast_seconds
    if outcome.confidence == Confidence.HIGH and fast:
        return fsrs.Rating.Easy
    return fsrs.Rating.Good


def is_hypercorrect(outcome: Outcome) -> bool:
    """A confident error (P9): flagged so the learner sees it again soon."""
    return not outcome.correct and outcome.confidence == Confidence.HIGH


class Scheduler:
    def __init__(self, store: Store, desired_retention: float = 0.9, enable_fuzzing: bool = True):
        if not 0.7 <= desired_retention <= 0.97:
            raise ValueError("desired_retention must be in [0.7, 0.97]")
        self.store = store
        self.fsrs = fsrs.Scheduler(desired_retention=desired_retention, enable_fuzzing=enable_fuzzing)

    def introduce(self, *, card_uid: str, book: str, topic: str, now: datetime) -> bool:
        """Add a card to the schedule (due now). Idempotent; returns True if newly added."""
        if self.store.card(card_uid) is not None:
            return False
        card = fsrs.Card(due=now)
        self.store.upsert_card(card_uid=card_uid, book=book, topic=topic, fsrs_json=card.to_json(),
                               due=card.due, introduced=now)
        return True

    def review(self, card_uid: str, outcome: Outcome, now: datetime, fast_seconds: float = 20.0) -> datetime:
        """Apply one review; returns the next due time."""
        row = self.store.card(card_uid)
        if row is None:
            raise KeyError(f"card {card_uid} is not scheduled")
        rating = rate(outcome, fast_seconds)
        card = fsrs.Card.from_json(row.fsrs_json)
        card, _log = self.fsrs.review_card(card, rating, review_datetime=now)
        flag = "hypercorrect" if is_hypercorrect(outcome) else None
        due = card.due
        if flag:  # a confident error comes back within the session-ish window
            due = min(due, now + timedelta(minutes=10))
        self.store.upsert_card(card_uid=card_uid, book=row.book, topic=row.topic, fsrs_json=card.to_json(),
                               due=due, introduced=row.introduced, flag=flag)
        self.store.add_review(
            card_uid=card_uid, ts=now, rating=int(rating), correct=outcome.correct,
            confidence=str(outcome.confidence), hints=outcome.hints,
            duration_ms=None if outcome.duration_s is None else int(outcome.duration_s * 1000),
        )
        return due

    def retrievability(self, card_uid: str, now: datetime) -> float:
        row = self.store.card(card_uid)
        if row is None:
            raise KeyError(card_uid)
        return self.fsrs.get_card_retrievability(fsrs.Card.from_json(row.fsrs_json), current_datetime=now)
