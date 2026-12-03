"""Topic status and the mastery gate (design doc §5.3)."""

from __future__ import annotations

from datetime import datetime, tzinfo
from enum import StrEnum

from .content import Gate, LoadedBook
from .graph import topo_order
from .store import Store, parse_iso


class Status(StrEnum):
    LOCKED = "locked"
    AVAILABLE = "available"
    LEARNING = "learning"
    PRACTISING = "practising"
    MASTERED = "mastered"


def is_pass(score: float, hints: int, gate: Gate) -> bool:
    """An exit-quiz attempt counts toward mastery only when unaided (P10)."""
    return hints == 0 and score >= gate.threshold - 1e-12


def pass_days(timestamps: list[datetime], tz: tzinfo) -> set:
    return {ts.astimezone(tz).date() for ts in timestamps}


def topic_statuses(book: LoadedBook, store: Store, tz: tzinfo) -> dict[str, Status]:
    progress = store.all_lesson_progress(book.slug)
    passes: dict[str, list[datetime]] = {}
    for r in store.exit_results(book.slug):
        if r["passed"]:
            passes.setdefault(r["topic"], []).append(parse_iso(r["ts"]))

    requires = {t.id: t.requires for t in book.topics.values()}
    status: dict[str, Status] = {}
    for tid in topo_order(requires):  # prerequisites are decided first
        # labs and checkpoints are complete after one pass. (Their timing and study depth live in the
        # browser engine, engine/engine.js, like the depth levels; the convex book that the parity test uses has none.)
        needed = book.book.gate.passes if book.topics[tid].kind == "lesson" else 1
        if len(pass_days(passes.get(tid, []), tz)) >= needed:
            status[tid] = Status.MASTERED
            continue
        p = progress.get(tid)
        if p is not None and p["completed"]:
            status[tid] = Status.PRACTISING
        elif p is not None:
            status[tid] = Status.LEARNING
        # Unlock once every prerequisite has at least one unaided pass. Requiring full mastery
        # (passes on two different days) would force a wait of a day per topic and stall motivation;
        # the second, spaced pass is still required for MASTERED.
        elif all(passes.get(r) for r in requires[tid]):
            status[tid] = Status.AVAILABLE
        else:
            status[tid] = Status.LOCKED
    return status
