"""SQLite progress store. All timestamps are timezone-aware UTC ISO-8601 strings.

The schema is versioned with ``PRAGMA user_version``; add a new entry to MIGRATIONS
(never edit an old one) to change it.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MIGRATIONS: list[str] = [
    # v1
    """
    CREATE TABLE card_state (
        card_uid     TEXT PRIMARY KEY,
        book         TEXT NOT NULL,
        topic        TEXT NOT NULL,
        fsrs         TEXT NOT NULL,          -- fsrs.Card.to_json()
        due          TEXT NOT NULL,
        introduced   TEXT NOT NULL,
        flag         TEXT                    -- e.g. 'hypercorrect'
    );
    CREATE INDEX card_state_due ON card_state(due);

    CREATE TABLE reviews (
        id           INTEGER PRIMARY KEY,
        card_uid     TEXT NOT NULL,
        ts           TEXT NOT NULL,
        rating       INTEGER NOT NULL,       -- 1 Again .. 4 Easy
        correct      INTEGER,                -- NULL when self-graded without a check
        confidence   TEXT NOT NULL,
        hints        INTEGER NOT NULL,
        duration_ms  INTEGER
    );
    CREATE INDEX reviews_ts ON reviews(ts);

    CREATE TABLE attempts (
        id           INTEGER PRIMARY KEY,
        book         TEXT NOT NULL,
        topic        TEXT NOT NULL,
        question_id  TEXT NOT NULL,
        ts           TEXT NOT NULL,
        correct      INTEGER NOT NULL,
        score        REAL NOT NULL,
        confidence   TEXT NOT NULL,
        hints        INTEGER NOT NULL,
        response     TEXT NOT NULL           -- JSON
    );
    CREATE INDEX attempts_q ON attempts(book, question_id, ts);

    CREATE TABLE hint_events (
        id           INTEGER PRIMARY KEY,
        book         TEXT NOT NULL,
        question_id  TEXT NOT NULL,
        ts           TEXT NOT NULL
    );
    CREATE INDEX hint_events_q ON hint_events(book, question_id, ts);

    CREATE TABLE lesson_progress (
        book         TEXT NOT NULL,
        topic        TEXT NOT NULL,
        step_index   INTEGER NOT NULL,
        started      TEXT NOT NULL,
        completed    TEXT,
        PRIMARY KEY (book, topic)
    );

    CREATE TABLE exit_results (
        id           INTEGER PRIMARY KEY,
        book         TEXT NOT NULL,
        topic        TEXT NOT NULL,
        ts           TEXT NOT NULL,
        score        REAL NOT NULL,
        hints        INTEGER NOT NULL,
        passed       INTEGER NOT NULL
    );

    CREATE TABLE exercise_runs (
        id           INTEGER PRIMARY KEY,
        book         TEXT NOT NULL,
        exercise     TEXT NOT NULL,
        ts           TEXT NOT NULL,
        passed       INTEGER NOT NULL,
        total        INTEGER NOT NULL,
        output       TEXT NOT NULL
    );

    CREATE TABLE kv (
        key          TEXT PRIMARY KEY,
        value        TEXT NOT NULL           -- JSON
    );
    """,
]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise ValueError("naive datetime; use timezone-aware UTC")
    return dt.astimezone(timezone.utc).isoformat()


def parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s)


@dataclass(frozen=True)
class CardRow:
    card_uid: str
    book: str
    topic: str
    fsrs_json: str
    due: datetime
    introduced: datetime
    flag: str | None


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # One shared connection guarded by a lock: simple and safe for a single-user local app
        # (FastAPI runs sync endpoints in a thread pool).
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._lock = threading.RLock()
        self._migrate()

    # ------------------------------------------------------------------ plumbing

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _q(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _migrate(self) -> None:
        with self._lock:
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            for i, script in enumerate(MIGRATIONS[version:], start=version + 1):
                self._conn.executescript(f"BEGIN; {script}; PRAGMA user_version = {i}; COMMIT;")

    @property
    def schema_version(self) -> int:
        return self._q("PRAGMA user_version")[0][0]

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ backups and resets

    def backup(self, dest: Path) -> Path:
        """Consistent online copy of the whole database (sqlite3 backup API)."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            target = sqlite3.connect(str(dest))
            try:
                self._conn.backup(target)
            finally:
                target.close()
        return dest

    def reset_topic(self, book: str, topic: str, question_ids: list[str], card_uids: list[str],
                    exercise_ids: list[str]) -> dict[str, int]:
        """Delete every progress row for one topic. Returns rows deleted per table."""
        def many(col: str, values: list[str]) -> tuple[str, list[str]]:
            return f"{col} IN ({','.join('?' * len(values))})" if values else "0", list(values)

        counts: dict[str, int] = {}
        with self.tx() as c:
            counts["attempts"] = c.execute("DELETE FROM attempts WHERE book = ? AND topic = ?", (book, topic)).rowcount
            cond, vals = many("question_id", question_ids)
            counts["hint_events"] = c.execute(f"DELETE FROM hint_events WHERE book = ? AND {cond}", [book, *vals]).rowcount
            counts["lesson_progress"] = c.execute("DELETE FROM lesson_progress WHERE book = ? AND topic = ?", (book, topic)).rowcount
            counts["exit_results"] = c.execute("DELETE FROM exit_results WHERE book = ? AND topic = ?", (book, topic)).rowcount
            cond, vals = many("card_uid", card_uids)
            counts["reviews"] = c.execute(f"DELETE FROM reviews WHERE {cond}", vals).rowcount
            counts["cards"] = c.execute("DELETE FROM card_state WHERE book = ? AND topic = ?", (book, topic)).rowcount
            cond, vals = many("exercise", exercise_ids)
            counts["exercise_runs"] = c.execute(f"DELETE FROM exercise_runs WHERE book = ? AND {cond}", [book, *vals]).rowcount
        return counts

    def reset_all(self) -> None:
        """Delete all progress; keeps settings (the kv table, e.g. the study plan)."""
        with self.tx() as c:
            for table in ("attempts", "hint_events", "lesson_progress", "exit_results", "reviews", "card_state",
                          "exercise_runs"):
                c.execute(f"DELETE FROM {table}")

    # ------------------------------------------------------------------ cards

    def card(self, card_uid: str) -> CardRow | None:
        rows = self._q("SELECT * FROM card_state WHERE card_uid = ?", (card_uid,))
        return _card_row(rows[0]) if rows else None

    def cards(self, book: str | None = None) -> list[CardRow]:
        if book is None:
            rows = self._q("SELECT * FROM card_state")
        else:
            rows = self._q("SELECT * FROM card_state WHERE book = ?", (book,))
        return [_card_row(r) for r in rows]

    def due_cards(self, now: datetime) -> list[CardRow]:
        rows = self._q("SELECT * FROM card_state WHERE due <= ? ORDER BY due", (iso(now),))
        return [_card_row(r) for r in rows]

    def upsert_card(self, *, card_uid: str, book: str, topic: str, fsrs_json: str, due: datetime,
                    introduced: datetime, flag: str | None = None) -> None:
        with self.tx() as c:
            c.execute(
                """INSERT INTO card_state(card_uid, book, topic, fsrs, due, introduced, flag)
                   VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(card_uid) DO UPDATE SET fsrs=excluded.fsrs, due=excluded.due,
                       topic=excluded.topic, flag=excluded.flag""",
                (card_uid, book, topic, fsrs_json, iso(due), iso(introduced), flag),
            )

    def add_review(self, *, card_uid: str, ts: datetime, rating: int, correct: bool | None,
                   confidence: str, hints: int, duration_ms: int | None) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO reviews(card_uid, ts, rating, correct, confidence, hints, duration_ms) VALUES (?,?,?,?,?,?,?)",
                (card_uid, iso(ts), rating, None if correct is None else int(correct), confidence, hints, duration_ms),
            )

    def reviews(self, since: datetime | None = None) -> list[sqlite3.Row]:
        if since is None:
            return self._q("SELECT * FROM reviews ORDER BY ts")
        return self._q("SELECT * FROM reviews WHERE ts >= ? ORDER BY ts", (iso(since),))

    # ------------------------------------------------------------------ hints and attempts

    def add_hint_event(self, book: str, question_id: str, ts: datetime) -> None:
        with self.tx() as c:
            c.execute("INSERT INTO hint_events(book, question_id, ts) VALUES (?,?,?)", (book, question_id, iso(ts)))

    def hints_since_last_attempt(self, book: str, question_id: str) -> int:
        """Hints requested for a question since it was last attempted (i.e. for the current attempt)."""
        last = self._q(
            "SELECT MAX(ts) AS ts FROM attempts WHERE book = ? AND question_id = ?", (book, question_id)
        )[0]["ts"]
        if last is None:
            sql, params = "SELECT COUNT(*) FROM hint_events WHERE book = ? AND question_id = ?", (book, question_id)
        else:
            sql = "SELECT COUNT(*) FROM hint_events WHERE book = ? AND question_id = ? AND ts > ?"
            params = (book, question_id, last)
        return self._q(sql, params)[0][0]

    def add_attempt(self, *, book: str, topic: str, question_id: str, ts: datetime, correct: bool,
                    score: float, confidence: str, hints: int, response: Any) -> None:
        with self.tx() as c:
            c.execute(
                """INSERT INTO attempts(book, topic, question_id, ts, correct, score, confidence, hints, response)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (book, topic, question_id, iso(ts), int(correct), score, confidence, hints, json.dumps(response)),
            )

    def attempts(self, book: str | None = None, question_id: str | None = None) -> list[sqlite3.Row]:
        sql, params = "SELECT * FROM attempts WHERE 1=1", []
        if book is not None:
            sql += " AND book = ?"
            params.append(book)
        if question_id is not None:
            sql += " AND question_id = ?"
            params.append(question_id)
        return self._q(sql + " ORDER BY ts", tuple(params))

    def has_attempted(self, book: str, question_id: str) -> bool:
        return bool(self._q("SELECT 1 FROM attempts WHERE book = ? AND question_id = ? LIMIT 1", (book, question_id)))

    # ------------------------------------------------------------------ lessons

    def lesson_progress(self, book: str, topic: str) -> sqlite3.Row | None:
        rows = self._q("SELECT * FROM lesson_progress WHERE book = ? AND topic = ?", (book, topic))
        return rows[0] if rows else None

    def all_lesson_progress(self, book: str) -> dict[str, sqlite3.Row]:
        return {r["topic"]: r for r in self._q("SELECT * FROM lesson_progress WHERE book = ?", (book,))}

    def set_lesson_step(self, book: str, topic: str, step_index: int, now: datetime) -> None:
        with self.tx() as c:
            c.execute(
                """INSERT INTO lesson_progress(book, topic, step_index, started) VALUES (?,?,?,?)
                   ON CONFLICT(book, topic) DO UPDATE SET step_index = MAX(step_index, excluded.step_index)""",
                (book, topic, step_index, iso(now)),
            )

    def complete_lesson(self, book: str, topic: str, now: datetime) -> None:
        with self.tx() as c:
            c.execute(
                """INSERT INTO lesson_progress(book, topic, step_index, started, completed) VALUES (?,?,0,?,?)
                   ON CONFLICT(book, topic) DO UPDATE SET completed = COALESCE(completed, excluded.completed)""",
                (book, topic, iso(now), iso(now)),
            )

    # ------------------------------------------------------------------ exit quizzes

    def add_exit_result(self, *, book: str, topic: str, ts: datetime, score: float, hints: int, passed: bool) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO exit_results(book, topic, ts, score, hints, passed) VALUES (?,?,?,?,?,?)",
                (book, topic, iso(ts), score, hints, int(passed)),
            )

    def exit_results(self, book: str, topic: str | None = None) -> list[sqlite3.Row]:
        if topic is None:
            return self._q("SELECT * FROM exit_results WHERE book = ? ORDER BY ts", (book,))
        return self._q("SELECT * FROM exit_results WHERE book = ? AND topic = ? ORDER BY ts", (book, topic))

    # ------------------------------------------------------------------ exercises

    def add_exercise_run(self, *, book: str, exercise: str, ts: datetime, passed: int, total: int, output: str) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO exercise_runs(book, exercise, ts, passed, total, output) VALUES (?,?,?,?,?,?)",
                (book, exercise, iso(ts), passed, total, output),
            )

    def exercise_runs(self, book: str, exercise: str) -> list[sqlite3.Row]:
        return self._q("SELECT * FROM exercise_runs WHERE book = ? AND exercise = ? ORDER BY ts", (book, exercise))

    # ------------------------------------------------------------------ key/value

    def get_kv(self, key: str, default: Any = None) -> Any:
        rows = self._q("SELECT value FROM kv WHERE key = ?", (key,))
        return json.loads(rows[0]["value"]) if rows else default

    def set_kv(self, key: str, value: Any) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT INTO kv(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value)),
            )

    # ------------------------------------------------------------------ activity

    def activity_timestamps(self) -> list[datetime]:
        rows = self._q("SELECT ts FROM reviews UNION ALL SELECT ts FROM attempts")
        return [parse_iso(r["ts"]) for r in rows]


def _card_row(r: sqlite3.Row) -> CardRow:
    return CardRow(
        card_uid=r["card_uid"], book=r["book"], topic=r["topic"], fsrs_json=r["fsrs"],
        due=parse_iso(r["due"]), introduced=parse_iso(r["introduced"]), flag=r["flag"],
    )
