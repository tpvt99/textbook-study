from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from studyengine.content import load_library
from studyengine.service import Paths, StudyService
from studyengine.store import Store

REPO = Path(__file__).resolve().parents[1]
BOOK = "convex-optimization"
TOPIC = "cs.affine-convex"


class Clock:
    def __init__(self, start: datetime):
        self.t = start

    def __call__(self) -> datetime:
        return self.t

    def advance(self, **kw) -> None:
        self.t += timedelta(**kw)


@pytest.fixture
def clock() -> Clock:
    return Clock(datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc))


@pytest.fixture
def repo_copy(tmp_path: Path) -> Path:
    """A throwaway copy of the real content (without the PDF), so tests never touch real progress."""
    dst = tmp_path / "repo"
    shutil.copytree(REPO / "books", dst / "books", ignore=shutil.ignore_patterns("source", "__pycache__"))
    shutil.copytree(REPO / "tutor", dst / "tutor")
    (dst / "pyproject.toml").write_text("")
    return dst


@pytest.fixture
def service(repo_copy: Path, clock: Clock) -> StudyService:
    paths = Paths.from_repo(repo_copy)
    return StudyService(load_library(paths.books), Store(paths.db), paths, now=clock, fuzz=False)


def correct_exit_answers(service: StudyService, book: str = BOOK, topic: str = TOPIC) -> dict:
    quiz = service.book(book).lessons[topic].exit_quiz()
    out = {}
    for q in quiz.questions:
        if q.kind == "proof":
            resp = {"text": "proof", "checked": list(range(len(q.rubric)))}
        else:
            resp = q.answer
        out[q.id] = {"response": resp, "confidence": "medium"}
    return out
