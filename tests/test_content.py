import json
from pathlib import Path

import pytest
import yaml

from studyengine.content import ContentError, Lesson, load_book, load_library, public_lesson
from conftest import BOOK, REPO, TOPIC


def test_real_library_validates():
    lib = load_library(REPO / "books")
    assert BOOK in lib
    assert TOPIC in lib[BOOK].lessons


def test_public_lesson_has_no_secrets():
    lesson = load_library(REPO / "books")[BOOK].lessons[TOPIC]
    data = json.dumps(public_lesson(lesson))
    for secret in ('"answer"', '"explanation"', '"rubric"', '"model_answer"', '"tolerance"', '"hints"'):
        assert secret not in data, f"{secret} leaked to the browser"
    assert '"hint_count"' in data


def _minimal_lesson(**overrides):
    data = {
        "topic": "t.a", "title": "A",
        "steps": [
            {"id": "r", "type": "read", "body": "x"},
            {"id": "e", "type": "exit_quiz", "questions": [
                {"id": "q1", "kind": "mcq", "prompt": "p", "options": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
                 "answer": "a"}]},
        ],
    }
    data.update(overrides)
    return data


def test_lesson_must_end_with_exit_quiz():
    data = _minimal_lesson()
    data["steps"] = list(reversed(data["steps"]))
    with pytest.raises(ValueError):
        Lesson.model_validate(data)


def test_mcq_answer_must_be_option():
    data = _minimal_lesson()
    data["steps"][1]["questions"][0]["answer"] = "zzz"
    with pytest.raises(ValueError):
        Lesson.model_validate(data)


def test_unknown_fields_rejected():
    data = _minimal_lesson()
    data["stpes"] = []
    with pytest.raises(ValueError):
        Lesson.model_validate(data)


def _write_book(root: Path, topics, lesson=None):
    root.mkdir(parents=True)
    (root / "book.yaml").write_text(yaml.safe_dump({"slug": root.name, "title": "T", "authors": ["x"]}))
    (root / "curriculum").mkdir()
    (root / "curriculum" / "graph.yaml").write_text(yaml.safe_dump({"topics": topics}))
    (root / "lessons").mkdir()
    if lesson:
        (root / "lessons" / f"{lesson['topic']}.yaml").write_text(yaml.safe_dump(lesson))


def test_cycle_and_unknown_prereq_reported(tmp_path):
    root = tmp_path / "bk"
    _write_book(root, [
        {"id": "t.a", "title": "A", "chapter": 1, "requires": ["t.b"]},
        {"id": "t.b", "title": "B", "chapter": 1, "requires": ["t.a", "t.zzz"]},
    ])
    with pytest.raises(ContentError) as e:
        load_book(root)
    text = "\n".join(e.value.problems)
    assert "cycle" in text and "t.zzz" in text


def test_lesson_for_unknown_topic_reported(tmp_path):
    root = tmp_path / "bk"
    _write_book(root, [{"id": "t.b", "title": "B", "chapter": 1}], lesson=_minimal_lesson())
    with pytest.raises(ContentError) as e:
        load_book(root)
    assert any("unknown topic" in p for p in e.value.problems)
