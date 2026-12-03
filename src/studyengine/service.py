"""StudyService: the one place that combines content, progress, scheduling and grading.

Both the web app and the CLI call this; neither contains learning logic of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import fsrs

from . import exercises as ex
from .content import (
    ExitQuizStep,
    LoadedBook,
    Proof,
    Question,
    iter_questions,
    public_lesson,
)
from .grading import Grade, InvalidResponse, check
from .graph import ancestors, depth, topo_order
from .mastery import Status, is_pass, pass_days, topic_statuses
from .planner import Plan, google_calendar_link, next_sessions, project, to_ics
from .review import build_queue
from .scheduler import Confidence, Outcome, Scheduler
from .store import Store, parse_iso, utcnow

PLAN_KEY = "plan"


class NotFound(LookupError):
    pass


class Forbidden(PermissionError):
    pass


@dataclass
class Paths:
    repo: Path
    books: Path
    workspace: Path
    db: Path

    @classmethod
    def from_repo(cls, repo: Path) -> "Paths":
        return cls(repo=repo, books=repo / "books", workspace=repo / "workspace", db=repo / "progress" / "study.db")


class StudyService:
    def __init__(self, library: dict[str, LoadedBook], store: Store, paths: Paths,
                 now: Callable[[], datetime] = utcnow, fuzz: bool = True):
        self.library = library
        self.store = store
        self.paths = paths
        self.now = now
        self._fuzz = fuzz

    # ------------------------------------------------------------------ helpers

    @property
    def plan(self) -> Plan:
        return Plan.model_validate(self.store.get_kv(PLAN_KEY, {}))

    def set_plan(self, data: dict[str, Any]) -> Plan:
        plan = Plan.model_validate(data)
        self.store.set_kv(PLAN_KEY, plan.model_dump(mode="json"))
        return plan

    @property
    def scheduler(self) -> Scheduler:
        return Scheduler(self.store, desired_retention=self.plan.desired_retention, enable_fuzzing=self._fuzz)

    def book(self, slug: str) -> LoadedBook:
        try:
            return self.library[slug]
        except KeyError:
            raise NotFound(f"unknown book {slug!r}") from None

    def _question(self, b: LoadedBook, qid: str) -> tuple[str, Question]:
        found = b.find_question(qid)
        if found is None:
            raise NotFound(f"unknown question {qid!r}")
        lesson, q = found
        return lesson.topic, q

    def statuses(self, slug: str) -> dict[str, Status]:
        return topic_statuses(self.book(slug), self.store, self.plan.tz)

    def _require_open(self, b: LoadedBook, topic: str) -> None:
        if topic not in b.topics:
            raise NotFound(f"unknown topic {topic!r}")
        if self.statuses(b.slug)[topic] == Status.LOCKED:
            missing = [r for r in b.topics[topic].requires
                       if not any(x["passed"] for x in self.store.exit_results(b.slug, r))]
            raise Forbidden(f"topic {topic!r} is locked; first pass: {', '.join(missing) or 'its prerequisites'}")

    # ------------------------------------------------------------------ books and graph

    def books_summary(self) -> list[dict[str, Any]]:
        out = []
        for b in self.library.values():
            st = self.statuses(b.slug)
            out.append({
                "slug": b.slug, "title": b.book.title, "authors": b.book.authors,
                "topics": len(b.topics), "lessons": len(b.lessons), "theme": b.book.theme,
                "mastered": sum(s == Status.MASTERED for s in st.values()),
                "started": sum(s in (Status.LEARNING, Status.PRACTISING, Status.MASTERED) for s in st.values()),
            })
        return out

    def graph(self, slug: str) -> dict[str, Any]:
        b = self.book(slug)
        st = self.statuses(slug)
        requires = {t.id: t.requires for t in b.topics.values()}
        dep = depth(requires)
        progress = self.store.all_lesson_progress(slug)
        tz = self.plan.tz
        nodes = []
        for tid in topo_order(requires):
            t = b.topics[tid]
            passes = [parse_iso(r["ts"]) for r in self.store.exit_results(slug, tid) if r["passed"]]
            nodes.append({
                "id": t.id, "title": t.title, "chapter": t.chapter, "sections": t.sections,
                "pages": t.pages, "requires": t.requires, "summary": t.summary,
                "status": st[tid], "depth": dep[tid], "has_lesson": tid in b.lessons,
                "minutes": b.lessons[tid].minutes if tid in b.lessons else None,
                "step": progress[tid]["step_index"] if tid in progress else 0,
                "steps": len(b.lessons[tid].steps) if tid in b.lessons else 0,
                "pass_days": len(pass_days(passes, tz)), "passes_needed": b.book.gate.passes if t.kind == "lesson" else 1,
            })
        return {"book": {"slug": slug, "title": b.book.title, "chapters": [c.model_dump() for c in b.book.chapters],
                         "pdf_page_offset": b.book.pdf_page_offset, "homepage": b.book.homepage},
                "topics": nodes}

    def next_topic(self, slug: str) -> str | None:
        """The topic to study next: an in-progress lesson first, else the first available one."""
        st = self.statuses(slug)
        b = self.book(slug)
        order = topo_order({t.id: t.requires for t in b.topics.values()})
        for wanted in (Status.LEARNING, Status.AVAILABLE):
            for tid in order:
                if st[tid] == wanted and tid in b.lessons:
                    return tid
        return None

    # ------------------------------------------------------------------ lessons

    def lesson(self, slug: str, topic: str) -> dict[str, Any]:
        b = self.book(slug)
        self._require_open(b, topic)
        if topic not in b.lessons:
            raise NotFound(f"no lesson for topic {topic!r} yet")
        lesson = b.lessons[topic]
        prog = self.store.lesson_progress(slug, topic)
        attempts: dict[str, dict[str, Any]] = {}
        for q in iter_questions(lesson):
            rows = self.store.attempts(slug, q.id)
            if rows:
                last = rows[-1]
                attempts[q.id] = {"correct": bool(last["correct"]), "score": last["score"], "count": len(rows),
                                  **self._reveal(q)}
        t = b.topics[topic]
        return {
            "lesson": public_lesson(lesson),
            "topic": {"id": t.id, "title": t.title, "pages": t.pages, "sections": t.sections},
            "pdf_page_offset": b.book.pdf_page_offset,
            "progress": {"step_index": prog["step_index"] if prog else 0,
                         "completed": bool(prog and prog["completed"])},
            "attempts": attempts,
            "status": self.statuses(slug)[topic],
        }

    def set_step(self, slug: str, topic: str, step_index: int) -> None:
        b = self.book(slug)
        self._require_open(b, topic)
        if topic not in b.lessons:
            raise NotFound(topic)
        if not 0 <= step_index < len(b.lessons[topic].steps):
            raise InvalidResponse("step index out of range")
        self.store.set_lesson_step(slug, topic, step_index, self.now())

    # ------------------------------------------------------------------ hints and checking

    def hint(self, slug: str, qid: str) -> dict[str, Any]:
        b = self.book(slug)
        topic, q = self._question(b, qid)
        self._require_open(b, topic)
        used = self.store.hints_since_last_attempt(slug, qid)
        if used >= len(q.hints):
            return {"level": used, "hint": None, "remaining": 0}
        self.store.add_hint_event(slug, qid, self.now())
        return {"level": used + 1, "hint": q.hints[used], "remaining": len(q.hints) - used - 1}

    @staticmethod
    def _reveal(q: Question) -> dict[str, Any]:
        data: dict[str, Any] = {"explanation": q.explanation}
        if isinstance(q, Proof):
            data |= {"rubric": q.rubric, "model_answer": q.model_answer}
        elif hasattr(q, "answer"):
            data["answer"] = q.answer
        return data

    def rubric(self, slug: str, qid: str, text: str) -> dict[str, Any]:
        """Proof questions: the rubric is shown only once a proof has been written."""
        b = self.book(slug)
        topic, q = self._question(b, qid)
        self._require_open(b, topic)
        if not isinstance(q, Proof):
            raise InvalidResponse("not a proof question")
        if not text.strip():
            raise InvalidResponse("write your proof first")
        return {"rubric": q.rubric}

    def check(self, slug: str, qid: str, response: Any, confidence: str) -> dict[str, Any]:
        b = self.book(slug)
        topic, q = self._question(b, qid)
        self._require_open(b, topic)
        conf = Confidence(confidence)
        grade = check(q, response)
        hints = self.store.hints_since_last_attempt(slug, qid)
        self.store.add_attempt(book=slug, topic=topic, question_id=qid, ts=self.now(), correct=grade.correct,
                               score=grade.score, confidence=conf, hints=hints, response=response)
        return {"correct": grade.correct, "score": grade.score, "feedback": grade.feedback, "hints_used": hints,
                "hypercorrect": (not grade.correct) and conf == Confidence.HIGH, **self._reveal(q)}

    def submit_exit(self, slug: str, topic: str, answers: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Grade the whole exit quiz at once; record attempts, the gate result, and introduce cards."""
        b = self.book(slug)
        if topic not in b.lessons:
            raise NotFound(topic)
        self._require_open(b, topic)
        quiz: ExitQuizStep = b.lessons[topic].exit_quiz()
        expected = {q.id for q in quiz.questions}
        if set(answers) != expected:
            raise InvalidResponse(f"answer every exit question: expected {sorted(expected)}")
        now = self.now()
        results: dict[str, Any] = {}
        grades: list[tuple[Question, Grade, Confidence, int]] = []
        for q in quiz.questions:  # validate all before recording anything
            a = answers[q.id]
            grades.append((q, check(q, a.get("response")), Confidence(a.get("confidence", "medium")),
                           self.store.hints_since_last_attempt(slug, q.id)))
        total_hints = 0
        for q, g, conf, hints in grades:
            total_hints += hints
            self.store.add_attempt(book=slug, topic=topic, question_id=q.id, ts=now, correct=g.correct,
                                   score=g.score, confidence=conf, hints=hints, response=answers[q.id].get("response"))
            results[q.id] = {"correct": g.correct, "score": g.score, "hints_used": hints, **self._reveal(q)}
        score = sum(g.score for _, g, _, _ in grades) / len(grades)
        passed = is_pass(score, total_hints, b.book.gate)
        self.store.add_exit_result(book=slug, topic=topic, ts=now, score=score, hints=total_hints, passed=passed)
        first_completion = not (p := self.store.lesson_progress(slug, topic)) or not p["completed"]
        self.store.complete_lesson(slug, topic, now)
        introduced = 0
        sched = self.scheduler
        for c in b.cards.values():
            if c.topic == topic and sched.introduce(card_uid=b.card_uid(c.id), book=slug, topic=topic, now=now):
                introduced += 1
        st = self.statuses(slug)
        tz = self.plan.tz
        days = len(pass_days([parse_iso(r["ts"]) for r in self.store.exit_results(slug, topic) if r["passed"]], tz))
        return {"score": score, "passed": passed, "hints_used": total_hints, "threshold": b.book.gate.threshold,
                "results": results, "status": st[topic], "pass_days": days, "passes_needed": b.book.gate.passes,
                "cards_introduced": introduced, "first_completion": first_completion,
                "unlocked": [t.id for t in b.topics.values() if topic in t.requires and st[t.id] == Status.AVAILABLE]}

    # ------------------------------------------------------------------ reviews

    def _recently_exercised_prereqs(self, now: datetime) -> frozenset[str]:
        since = now - timedelta(hours=24)
        out: set[str] = set()
        for slug, b in self.library.items():
            requires = {t.id: t.requires for t in b.topics.values()}
            for r in self.store.attempts(slug):
                if r["correct"] and parse_iso(r["ts"]) >= since and r["topic"] in requires:
                    out |= ancestors(requires, r["topic"])
        return frozenset(out)

    def _card(self, card_uid: str):
        slug, _, cid = card_uid.partition(":")
        b = self.book(slug)
        if cid not in b.cards:
            raise NotFound(f"unknown card {card_uid!r}")
        return b, b.cards[cid]

    def review_queue(self) -> list[dict[str, Any]]:
        now = self.now()
        due = [c for c in self.store.due_cards(now) if self._known(c.card_uid)]
        queue = build_queue(due, limit=self.plan.daily_review_limit,
                            deprioritised_topics=self._recently_exercised_prereqs(now))
        out = []
        for row in queue:
            b, card = self._card(row.card_uid)
            out.append({"uid": row.card_uid, "book": b.slug, "topic": row.topic,
                        "topic_title": b.topics[row.topic].title, "kind": card.kind, "front": card.front,
                        "flag": row.flag, "due": row.due.isoformat()})
        return out

    def _known(self, card_uid: str) -> bool:
        try:
            self._card(card_uid)
            return True
        except NotFound:
            return False  # card removed from content; keep its history, don't show it

    def reveal_card(self, card_uid: str) -> dict[str, Any]:
        _, card = self._card(card_uid)
        if self.store.card(card_uid) is None:
            raise Forbidden("card is not scheduled yet; finish its lesson first")
        return {"uid": card_uid, "back": card.back}

    def review(self, card_uid: str, rating: int, confidence: str, hints: int = 0,
               duration_s: float | None = None) -> dict[str, Any]:
        _, card = self._card(card_uid)
        if self.store.card(card_uid) is None:
            raise Forbidden("card is not scheduled yet; finish its lesson first")
        try:
            r = fsrs.Rating(rating)
        except ValueError:
            raise InvalidResponse("rating must be 1 (Again) .. 4 (Easy)") from None
        if hints < 0 or (duration_s is not None and duration_s < 0):
            raise InvalidResponse("hints and duration must be non-negative")
        outcome = Outcome(correct=r != fsrs.Rating.Again, confidence=Confidence(confidence), hints=hints,
                          duration_s=duration_s, self_rating=r)
        due = self.scheduler.review(card_uid, outcome, self.now(), fast_seconds=card.fast_seconds)
        return {"uid": card_uid, "next_due": due.isoformat()}

    # ------------------------------------------------------------------ exercises

    def exercise(self, slug: str, exercise_id: str) -> dict[str, Any]:
        b = self.book(slug)
        e = b.exercises.get(exercise_id)
        if e is None:
            raise NotFound(f"unknown exercise {exercise_id!r}")
        sol = ex.ensure_solution(self.paths.workspace, slug, e)
        runs = self.store.exercise_runs(slug, exercise_id)
        return {"id": e.id, "title": e.title, "topic": e.topic, "readme": e.readme,
                "code": sol.read_text(encoding="utf-8"), "starter": e.starter,
                "solution_path": str(sol.relative_to(self.paths.repo)) if sol.is_relative_to(self.paths.repo) else str(sol),
                "last_run": None if not runs else {"passed": runs[-1]["passed"], "total": runs[-1]["total"],
                                                   "ts": runs[-1]["ts"]},
                "download_url": f"/api/books/{slug}/exercises/{e.id}/download", "can_run": True}

    def save_exercise(self, slug: str, exercise_id: str, code: str) -> None:
        b = self.book(slug)
        e = b.exercises.get(exercise_id)
        if e is None:
            raise NotFound(exercise_id)
        if len(code) > 200_000:
            raise InvalidResponse("code too long")
        sol = ex.ensure_solution(self.paths.workspace, slug, e)
        sol.write_text(code, encoding="utf-8")

    def run_exercise(self, slug: str, exercise_id: str, code: str | None = None) -> dict[str, Any]:
        if code is not None:
            self.save_exercise(slug, exercise_id, code)
        b = self.book(slug)
        e = b.exercises[exercise_id]
        sol = ex.ensure_solution(self.paths.workspace, slug, e)
        result = ex.run(e, sol.parent)
        self.store.add_exercise_run(book=slug, exercise=exercise_id, ts=self.now(), passed=result.passed,
                                    total=result.total, output=result.output)
        return {"passed": result.passed, "total": result.total, "all_passed": result.all_passed,
                "timed_out": result.timed_out, "output": result.output,
                "tests": [{"name": t.name, "passed": t.passed, "message": t.message} for t in result.tests]}

    def exercise_zip(self, slug: str, exercise_id: str) -> bytes:
        b = self.book(slug)
        e = b.exercises.get(exercise_id)
        if e is None:
            raise NotFound(exercise_id)
        return ex.pack_zip(e)

    # ------------------------------------------------------------------ resets (always back up first)

    def _backup(self, label: str) -> Path:
        stamp = self.now().strftime("%Y%m%d-%H%M%S")
        return self.store.backup(self.paths.db.parent / "backups" / f"study-{stamp}-{label}.db")

    def reset_topic(self, slug: str, topic: str) -> dict[str, Any]:
        b = self.book(slug)
        if topic not in b.topics:
            raise NotFound(f"unknown topic {topic!r}")
        backup = self._backup(f"reset-{topic}")
        qids = [q.id for q in iter_questions(b.lessons[topic])] if topic in b.lessons else []
        counts = self.store.reset_topic(
            slug, topic, qids,
            [b.card_uid(c.id) for c in b.cards.values() if c.topic == topic],
            [e.id for e in b.exercises.values() if e.topic == topic],
        )
        return {"deleted": counts, "backup": str(backup.relative_to(self.paths.repo))
                if backup.is_relative_to(self.paths.repo) else str(backup)}

    def reset_all(self, confirm: str) -> dict[str, Any]:
        if confirm != "ERASE":
            raise InvalidResponse('type ERASE to confirm')
        backup = self._backup("reset-all")
        self.store.reset_all()
        return {"backup": str(backup.relative_to(self.paths.repo)) if backup.is_relative_to(self.paths.repo) else str(backup)}

    # ------------------------------------------------------------------ plan and stats

    def plan_view(self, base_url: str = "http://127.0.0.1:8000") -> dict[str, Any]:
        plan = self.plan
        now = self.now()
        remaining: list[int] = []
        for b in self.library.values():
            st = self.statuses(b.slug)
            remaining += [lesson.minutes for t, lesson in b.lessons.items()
                          if st[t] in (Status.LOCKED, Status.AVAILABLE, Status.LEARNING)]
        return {"plan": plan.model_dump(mode="json"),
                "projection": project(plan, remaining, now.astimezone(plan.tz).date()).model_dump(mode="json"),
                "next_sessions": [d.isoformat() for d in next_sessions(plan, now, 5)],
                "google_calendar_link": google_calendar_link(plan, now, url=base_url)}

    def ics(self, base_url: str = "http://127.0.0.1:8000") -> str:
        return to_ics(self.plan, self.now(), url=base_url)

    def stats(self) -> dict[str, Any]:
        now = self.now()
        tz = self.plan.tz
        today = now.astimezone(tz).date()
        days = {ts.astimezone(tz).date() for ts in self.store.activity_timestamps()}
        streak = 0
        d = today if today in days else today - timedelta(days=1)
        while d in days:
            streak += 1
            d -= timedelta(days=1)

        # calibration: confidence vs. accuracy over objective outcomes (P11)
        buckets = {c.value: [0, 0] for c in Confidence}
        for r in self.store.attempts():
            buckets[r["confidence"]][0] += r["correct"]
            buckets[r["confidence"]][1] += 1
        for r in self.store.reviews():
            if r["correct"] is not None:
                buckets[r["confidence"]][0] += r["correct"]
                buckets[r["confidence"]][1] += 1

        start = today - timedelta(days=27)
        per_day = {start + timedelta(days=i): 0 for i in range(28)}
        for r in self.store.reviews():
            day = parse_iso(r["ts"]).astimezone(tz).date()
            if day in per_day:
                per_day[day] += 1

        due_now = [c for c in self.store.due_cards(now) if self._known(c.card_uid)]
        end_of_today = datetime.combine(today + timedelta(days=1), datetime.min.time(), tzinfo=tz)
        due_today = [c for c in self.store.due_cards(end_of_today) if self._known(c.card_uid)]
        return {
            "streak": streak, "active_today": today in days,
            "due_now": len(due_now), "due_today": len(due_today),
            "cards_total": len(self.store.cards()),
            "calibration": [{"confidence": k, "correct": v[0], "total": v[1],
                             "accuracy": None if v[1] == 0 else v[0] / v[1]} for k, v in buckets.items()],
            "reviews_per_day": [{"date": k.isoformat(), "count": v} for k, v in per_day.items()],
            "next_topic": {slug: self.next_topic(slug) for slug in self.library},
        }
