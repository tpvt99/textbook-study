"""Load and validate book content from ``books/<slug>/``.

Content is read-only at runtime. Everything is validated eagerly so broken content
fails loudly (``study validate`` and the test-suite) instead of mid-session.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .graph import find_cycle

ID_PATTERN = r"^[a-z0-9][a-z0-9._-]*$"
Id = Annotated[str, Field(pattern=ID_PATTERN)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- book


class Chapter(Strict):
    number: int
    title: str
    pages: tuple[int, int]


class Gate(Strict):
    passes: int = Field(default=2, ge=1)
    threshold: float = Field(default=0.8, gt=0, le=1)


class Book(Strict):
    slug: Id
    title: str
    authors: list[str]
    pdf: str | None = None
    pdf_page_offset: int = 0
    homepage: str | None = None
    code_language: str = "python"
    theme: Literal["atlas", "typeset"] = "atlas"   # the site's look; one site per book, so each book picks its own
    chapters: list[Chapter] = []
    gate: Gate = Gate()


# --------------------------------------------------------------------------- graph


LEVELS = ("aware", "working", "master")   # study depths, shallow to deep


class LevelAdvice(Strict):
    level: Literal["master", "working", "aware"]
    why: str = Field(min_length=1)


class Topic(Strict):
    id: Id
    title: str
    chapter: int
    sections: list[str] = []
    pages: tuple[int, int] | None = None
    requires: list[Id] = []
    summary: str = ""
    levels: dict[Id, LevelAdvice] = {}   # recommended depth per study goal (field id from books/goals.yaml)
    # lesson: a normal topic. lab: an applied lesson after a chapter. checkpoint: mixed problems after a chapter.
    # Labs and checkpoints never block anything (no topic may require them) and one exit-quiz pass completes them.
    kind: Literal["lesson", "lab", "checkpoint"] = "lesson"
    delay_days: int = Field(default=0, ge=0, le=30)    # checkpoint: opens this many days after its prerequisites are passed
    retake_days: int = Field(default=0, ge=0, le=30)   # checkpoint: a failed attempt's fresh retake opens this many days later

    @model_validator(mode="after")
    def _kind(self) -> "Topic":
        if self.kind != "checkpoint" and (self.delay_days or self.retake_days):
            raise ValueError(f"topic {self.id}: delay_days and retake_days are only for checkpoints")
        return self


# --------------------------------------------------------------------------- questions


class Option(Strict):
    id: Id
    text: str


class QuestionBase(Strict):
    id: Id
    prompt: str
    hints: list[str] = []
    explanation: str = ""
    covers: list[Id] = []   # checkpoint questions: the topics a problem draws on (missing it brings their cards back)


class MCQ(QuestionBase):
    kind: Literal["mcq"]
    options: list[Option] = Field(min_length=2)
    answer: Id

    @model_validator(mode="after")
    def _answer_is_option(self) -> "MCQ":
        ids = [o.id for o in self.options]
        if len(set(ids)) != len(ids):
            raise ValueError(f"question {self.id}: duplicate option ids")
        if self.answer not in ids:
            raise ValueError(f"question {self.id}: answer {self.answer!r} is not an option")
        return self


class Multi(QuestionBase):
    kind: Literal["multi"]
    options: list[Option] = Field(min_length=2)
    answer: list[Id]

    @model_validator(mode="after")
    def _answers_are_options(self) -> "Multi":
        ids = [o.id for o in self.options]
        if len(set(ids)) != len(ids):
            raise ValueError(f"question {self.id}: duplicate option ids")
        missing = set(self.answer) - set(ids)
        if missing:
            raise ValueError(f"question {self.id}: answers {sorted(missing)} are not options")
        return self


class Numeric(QuestionBase):
    kind: Literal["numeric"]
    answer: float
    tolerance: float = Field(default=1e-6, ge=0)


class Proof(QuestionBase):
    kind: Literal["proof"]
    rubric: list[str] = Field(min_length=1)
    model_answer: str = ""
    pass_fraction: float = Field(default=1.0, gt=0, le=1)


Question = Annotated[MCQ | Multi | Numeric | Proof, Field(discriminator="kind")]

# Fields that must never be sent to the browser before an attempt (P10).
SECRET_FIELDS = frozenset({"answer", "explanation", "rubric", "model_answer", "tolerance"})


# --------------------------------------------------------------------------- lesson steps


class StepBase(Strict):
    id: Id
    title: str = ""
    notes: list[str] = []   # side notes (markdown), shown in the margin where the theme has one


class PrequestionStep(StepBase):
    type: Literal["prequestion"]
    question: Question


class ReadStep(StepBase):
    type: Literal["read"]
    body: str
    pages: tuple[int, int] | None = None


class ExampleLine(Strict):
    text: str
    why: str | None = None  # optional self-explanation prompt (P6)
    question: Question | None = None  # set => this line is faded (P4)


class WorkedExampleStep(StepBase):
    type: Literal["worked_example"]
    problem: str
    lines: list[ExampleLine] = Field(min_length=1)

    @model_validator(mode="after")
    def _no_blanks(self) -> "WorkedExampleStep":
        if any(line.question for line in self.lines):
            raise ValueError(f"step {self.id}: worked_example lines cannot be faded; use faded_example")
        return self


class FadedExampleStep(StepBase):
    type: Literal["faded_example"]
    problem: str
    lines: list[ExampleLine] = Field(min_length=1)

    @model_validator(mode="after")
    def _has_blank(self) -> "FadedExampleStep":
        if not any(line.question for line in self.lines):
            raise ValueError(f"step {self.id}: faded_example needs at least one faded line")
        return self


class WidgetStep(StepBase):
    type: Literal["widget"]
    widget: Id
    task: str
    params: dict[str, Any] = {}
    question: Question | None = None


class QuestionStep(StepBase):
    type: Literal["question"]
    question: Question


class CodeStep(StepBase):
    type: Literal["code"]
    exercise: Id
    intro: str = ""


class ExitQuizStep(StepBase):
    type: Literal["exit_quiz"]
    questions: list[Question] = Field(min_length=1)
    # checkpoints: a second problem set with fresh numbers, served on alternate attempts
    retake_questions: list[Question] = []

    @model_validator(mode="after")
    def _retake(self) -> "ExitQuizStep":
        if self.retake_questions and len(self.retake_questions) != len(self.questions):
            raise ValueError(f"exit quiz {self.id}: retake_questions must have as many questions as questions")
        return self


Step = Annotated[
    PrequestionStep
    | ReadStep
    | WorkedExampleStep
    | FadedExampleStep
    | WidgetStep
    | QuestionStep
    | CodeStep
    | ExitQuizStep,
    Field(discriminator="type"),
]


class Lesson(Strict):
    topic: Id
    title: str
    minutes: int = Field(default=45, ge=5)
    objectives: list[str] = []
    steps: list[Step] = Field(min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> "Lesson":
        step_ids = [s.id for s in self.steps]
        if len(set(step_ids)) != len(step_ids):
            raise ValueError(f"lesson {self.topic}: duplicate step ids")
        q_ids = [q.id for q in iter_questions(self)]
        dupes = {q for q in q_ids if q_ids.count(q) > 1}
        if dupes:
            raise ValueError(f"lesson {self.topic}: duplicate question ids {sorted(dupes)}")
        exits = [s for s in self.steps if s.type == "exit_quiz"]
        if len(exits) != 1 or self.steps[-1].type != "exit_quiz":
            raise ValueError(f"lesson {self.topic}: must end with exactly one exit_quiz step")
        return self

    def exit_quiz(self) -> ExitQuizStep:
        step = self.steps[-1]
        assert isinstance(step, ExitQuizStep)
        return step


def iter_questions(lesson: Lesson):
    """Yield every question in a lesson, in step order."""
    for step in lesson.steps:
        match step:
            case PrequestionStep() | QuestionStep():
                yield step.question
            case WidgetStep() if step.question is not None:
                yield step.question
            case WorkedExampleStep() | FadedExampleStep():
                for line in step.lines:
                    if line.question is not None:
                        yield line.question
            case ExitQuizStep():
                yield from step.questions
                yield from step.retake_questions


# --------------------------------------------------------------------------- cards


class Card(Strict):
    id: Id
    topic: Id
    kind: Literal["recall", "why", "proof"] = "recall"
    front: str
    back: str
    fast_seconds: int = Field(default=20, ge=1)


# --------------------------------------------------------------------------- exercises


class Exercise(Strict):
    id: Id
    topic: Id
    title: str
    path: Path
    readme: str
    starter: str
    playground: str = ""   # example code for "Run": imports from solution and prints results

    @field_validator("path")
    @classmethod
    def _exists(cls, p: Path) -> Path:
        if not (p / "test_solution.py").is_file():
            raise ValueError(f"exercise {p}: missing test_solution.py")
        return p


# --------------------------------------------------------------------------- loaded book


class LoadedBook(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    root: Path
    book: Book
    topics: dict[str, Topic]
    lessons: dict[str, Lesson]
    cards: dict[str, Card]
    exercises: dict[str, Exercise]

    @property
    def slug(self) -> str:
        return self.book.slug

    def card_uid(self, card_id: str) -> str:
        return f"{self.slug}:{card_id}"

    def pdf_page(self, book_page: int) -> int:
        return book_page + self.book.pdf_page_offset

    def find_question(self, question_id: str) -> tuple[Lesson, Question] | None:
        for lesson in self.lessons.values():
            for q in iter_questions(lesson):
                if q.id == question_id:
                    return lesson, q
        return None


class ContentError(Exception):
    """Raised with a list of human-readable problems."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("\n".join(problems))


def _read_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ancestors(topics: dict[str, "Topic"], tid: str) -> set[str]:
    """Every topic ``tid`` builds on, directly or through others (unknown ids are skipped)."""
    seen: set[str] = set()
    todo = list(topics[tid].requires)
    while todo:
        r = todo.pop()
        if r in topics and r not in seen:
            seen.add(r)
            todo.extend(topics[r].requires)
    return seen


def load_book(root: Path) -> LoadedBook:
    """Load one book folder, raising ContentError listing *all* problems found."""
    problems: list[str] = []

    def parse(model, data, where: str):
        try:
            return model.model_validate(data)
        except Exception as e:  # pydantic.ValidationError or ValueError
            problems.append(f"{where}: {e}")
            return None

    book_file = root / "book.yaml"
    if not book_file.is_file():
        raise ContentError([f"{root}: missing book.yaml"])
    book = parse(Book, _read_yaml(book_file), str(book_file))
    if book is None:
        raise ContentError(problems)
    if book.slug != root.name:
        problems.append(f"{book_file}: slug {book.slug!r} must equal folder name {root.name!r}")

    # topics
    topics: dict[str, Topic] = {}
    graph_file = root / "curriculum" / "graph.yaml"
    raw_topics = (_read_yaml(graph_file) or {}).get("topics", []) if graph_file.is_file() else []
    if not graph_file.is_file():
        problems.append(f"{graph_file}: missing")
    for i, raw in enumerate(raw_topics):
        t = parse(Topic, raw, f"{graph_file} topic #{i}")
        if t is None:
            continue
        if t.id in topics:
            problems.append(f"{graph_file}: duplicate topic id {t.id!r}")
        topics[t.id] = t
    for t in topics.values():
        for r in t.requires:
            if r not in topics:
                problems.append(f"{graph_file}: topic {t.id!r} requires unknown topic {r!r}")
    cycle = find_cycle({t.id: [r for r in t.requires if r in topics] for t in topics.values()})
    if cycle:
        problems.append(f"{graph_file}: prerequisite cycle {' -> '.join(cycle)}")

    # lessons
    lessons: dict[str, Lesson] = {}
    for f in sorted((root / "lessons").glob("*.yaml")):
        lesson = parse(Lesson, _read_yaml(f), str(f))
        if lesson is None:
            continue
        if f.stem != lesson.topic:
            problems.append(f"{f}: file name must equal topic id {lesson.topic!r}")
        if lesson.topic not in topics:
            problems.append(f"{f}: unknown topic {lesson.topic!r}")
        if lesson.topic in lessons:
            problems.append(f"{f}: second lesson for topic {lesson.topic!r}")
        lessons[lesson.topic] = lesson

    # cards
    cards: dict[str, Card] = {}
    for f in sorted((root / "cards").glob("*.yaml")):
        for i, raw in enumerate((_read_yaml(f) or {}).get("cards", [])):
            c = parse(Card, raw, f"{f} card #{i}")
            if c is None:
                continue
            if c.id in cards:
                problems.append(f"{f}: duplicate card id {c.id!r}")
            if c.topic not in topics:
                problems.append(f"{f}: card {c.id!r} has unknown topic {c.topic!r}")
            cards[c.id] = c

    # exercises
    exercises: dict[str, Exercise] = {}
    for d in sorted(p for p in (root / "exercises" / "code").glob("*") if p.is_dir()):
        meta_file = d / "exercise.yaml"
        if not meta_file.is_file():
            problems.append(f"{d}: missing exercise.yaml")
            continue
        meta = _read_yaml(meta_file) or {}
        readme = (d / "README.md").read_text(encoding="utf-8") if (d / "README.md").is_file() else ""
        starter = (d / "starter.py").read_text(encoding="utf-8") if (d / "starter.py").is_file() else ""
        ex = parse(
            Exercise,
            {**meta, "id": d.name, "path": d, "readme": readme, "starter": starter},
            str(meta_file),
        )
        if ex is None:
            continue
        if ex.topic not in topics:
            problems.append(f"{meta_file}: unknown topic {ex.topic!r}")
        exercises[ex.id] = ex

    # labs and checkpoints: nothing may depend on them; a checkpoint's problems each name the topics they cover
    for t in topics.values():
        for r in t.requires:
            if r in topics and topics[r].kind != "lesson":
                problems.append(f"{graph_file}: topic {t.id!r} requires {r!r}, a {topics[r].kind}; labs and checkpoints must never block")
    for lesson in lessons.values():
        t = topics.get(lesson.topic)
        if t is None:
            continue
        quiz = lesson.exit_quiz()
        if t.kind == "checkpoint":
            if not quiz.retake_questions:
                problems.append(f"lesson {lesson.topic}: a checkpoint needs retake_questions (a fresh second problem set)")
            closure = _ancestors(topics, t.id)
            for q in [*quiz.questions, *quiz.retake_questions]:
                if not q.covers:
                    problems.append(f"lesson {lesson.topic}: checkpoint question {q.id!r} must list the topics it covers")
                for c in q.covers:
                    if c not in closure:
                        problems.append(f"lesson {lesson.topic}: question {q.id!r} covers {c!r}, which the checkpoint doesn't build on")
        elif quiz.retake_questions:
            problems.append(f"lesson {lesson.topic}: retake_questions are only for checkpoints")
    for lesson in lessons.values():
        for q in iter_questions(lesson):
            for c in q.covers:
                if c not in topics:
                    problems.append(f"lesson {lesson.topic}: question {q.id!r} covers unknown topic {c!r}")

    # cross references: lesson code steps -> exercises; question ids unique per book
    seen_q: dict[str, str] = {}
    for lesson in lessons.values():
        for step in lesson.steps:
            if isinstance(step, CodeStep) and step.exercise not in exercises:
                problems.append(f"lesson {lesson.topic}: step {step.id} references unknown exercise {step.exercise!r}")
        for q in iter_questions(lesson):
            if q.id in seen_q and seen_q[q.id] != lesson.topic:
                problems.append(f"question id {q.id!r} used in lessons {seen_q[q.id]!r} and {lesson.topic!r}")
            seen_q[q.id] = lesson.topic

    if problems:
        raise ContentError(problems)
    return LoadedBook(root=root, book=book, topics=topics, lessons=lessons, cards=cards, exercises=exercises)


class Goal(Strict):
    id: Id
    title: str
    blurb: str = ""


class Goals(Strict):
    fields: list[Goal]
    paths: list[Goal]


def load_goals(books_dir: Path) -> Goals:
    f = books_dir / "goals.yaml"
    if not f.is_file():
        return Goals(fields=[Goal(id="general", title="General (master everything)")], paths=[])
    try:
        return Goals.model_validate(_read_yaml(f))
    except Exception as e:
        raise ContentError([f"{f}: {e}"]) from None


def check_levels(b: LoadedBook, goals: Goals) -> list[str]:
    """Recommended depths must name known goals, and a topic to master must rest on topics at least at Working."""
    problems: list[str] = []
    fields = {g.id for g in goals.fields}
    rank = {lv: i for i, lv in enumerate(LEVELS)}
    level = lambda t, f: t.levels[f].level if f in t.levels else "master"
    for t in b.topics.values():
        for f in t.levels:
            if f not in fields:
                problems.append(f"{b.slug}: topic {t.id!r} recommends a depth for unknown goal {f!r}")
        for f in fields:
            if level(t, f) != "master":
                continue
            for r in t.requires:
                if rank[level(b.topics[r], f)] < rank["working"]:
                    problems.append(f"{b.slug}: for goal {f!r}, {t.id!r} is master but its prerequisite {r!r} is only "
                                    f"{level(b.topics[r], f)!r} (must be at least working)")
    return problems


def load_library(books_dir: Path) -> dict[str, LoadedBook]:
    """Load every book under ``books_dir`` (folders starting with '_' are templates)."""
    library: dict[str, LoadedBook] = {}
    problems: list[str] = []
    goals = load_goals(books_dir)
    for root in sorted(p for p in books_dir.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        try:
            b = load_book(root)
            library[b.slug] = b
            problems.extend(check_levels(b, goals))
        except ContentError as e:
            problems.extend(e.problems)
    if problems:
        raise ContentError(problems)
    return library


def public_question(q: Question) -> dict[str, Any]:
    """Question as safe to send before an attempt: no answers, no explanations, hint count only."""
    data = q.model_dump(mode="json")
    for key in SECRET_FIELDS:
        data.pop(key, None)
    data["hint_count"] = len(data.pop("hints", []))
    return data


def public_lesson(lesson: Lesson) -> dict[str, Any]:
    """Lesson JSON with every question redacted (recursively)."""

    def redact(node: Any) -> Any:
        if isinstance(node, dict):
            if "kind" in node and "prompt" in node and "id" in node:  # a question
                node = {k: v for k, v in node.items() if k not in SECRET_FIELDS}
                node["hint_count"] = len(node.pop("hints", []))
                return node
            return {k: redact(v) for k, v in node.items()}
        if isinstance(node, list):
            return [redact(v) for v in node]
        return node

    return redact(lesson.model_dump(mode="json"))
