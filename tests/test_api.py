import json

import pytest
from fastapi.testclient import TestClient

from studyengine.tutor import UnavailableTutor
from studyengine.web.reference_api import create_reference_app as create_app
from conftest import BOOK, TOPIC, correct_exit_answers


@pytest.fixture
def client(service, repo_copy):
    return TestClient(create_app(repo_copy, service=service, tutor=UnavailableTutor()))


def test_index_and_static(client):
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()
    assert client.get("/lesson/convex-optimization/cs.affine-convex").status_code == 200
    assert client.get("/api/nope").status_code == 404


def test_lesson_payload_is_redacted(client):
    r = client.get(f"/api/books/{BOOK}/lessons/{TOPIC}")
    assert r.status_code == 200
    body = json.dumps(r.json()["lesson"])
    assert '"answer"' not in body and '"explanation"' not in body and '"rubric"' not in body


def test_locked_is_403_unknown_is_404(client):
    assert client.get(f"/api/books/{BOOK}/lessons/cs.cones").status_code == 403
    assert client.get(f"/api/books/{BOOK}/lessons/cs.nope").status_code == 404
    assert client.post(f"/api/books/{BOOK}/lessons/cs.cones/progress", json={"step_index": 0}).status_code == 403
    assert client.get("/api/books/nope/graph").status_code == 404


def test_check_hint_and_bad_input(client):
    r = client.post("/api/hint", json={"book": BOOK, "question_id": "ac-pre-union"})
    assert r.json()["level"] == 1
    r = client.post("/api/check", json={"book": BOOK, "question_id": "ac-pre-union", "response": "c", "confidence": "low"})
    assert r.json()["correct"] and r.json()["hints_used"] == 1
    r = client.post("/api/check", json={"book": BOOK, "question_id": "ac-theta-value", "response": "abc"})
    assert r.status_code == 422
    r = client.post("/api/check", json={"book": BOOK, "question_id": "ac-theta-value", "response": "1", "confidence": "huge"})
    assert r.status_code == 422


def test_proof_rubric_requires_text(client):
    r = client.post("/api/rubric", json={"book": BOOK, "question_id": "ac-intersection-proof", "text": " "})
    assert r.status_code == 422
    r = client.post("/api/rubric", json={"book": BOOK, "question_id": "ac-intersection-proof", "text": "Let x1..."})
    assert len(r.json()["rubric"]) == 4


def test_full_loop_exit_then_review(service, client):
    r = client.post(f"/api/books/{BOOK}/lessons/{TOPIC}/exit", json={"answers": correct_exit_answers(service)})
    assert r.status_code == 200 and r.json()["passed"]
    q = client.get("/api/review/queue").json()
    assert len(q) == 10 and "back" not in q[0]
    uid = q[0]["uid"]
    assert "back" in client.post(f"/api/review/{uid}/reveal").json()
    assert client.post(f"/api/review/{uid}", json={"rating": 3, "confidence": "medium"}).status_code == 200
    assert client.post(f"/api/review/{uid}", json={"rating": 7}).status_code == 422
    graph = client.get(f"/api/books/{BOOK}/graph").json()
    statuses = {t["id"]: t["status"] for t in graph["topics"]}
    assert statuses[TOPIC] == "practising" and statuses["cs.cones"] == "available"


def test_plan_and_ics(client):
    r = client.put("/api/plan", json={"days": ["MO"], "start": "20:00", "timezone": "Asia/Ho_Chi_Minh"})
    assert r.status_code == 200 and r.json()["plan"]["days"] == ["MO"]
    assert client.put("/api/plan", json={"days": ["XX"]}).status_code == 422
    r = client.get("/api/plan.ics")
    assert r.headers["content-type"].startswith("text/calendar") and "TZID=Asia/Ho_Chi_Minh" in r.text


def test_tutor_unavailable_streams_guidance(client):
    assert client.get("/api/tutor/status").json() == {"available": False, "backend": "unavailable"}
    with client.stream("POST", "/api/tutor", json={"message": "help", "book": BOOK, "topic": TOPIC,
                                                    "question_id": "ac-theta-value"}) as r:
        text = "".join(r.iter_text())
    assert "event: meta" in text and "API key" in text and "event: done" in text
    p = client.post("/api/tutor/terminal-prompt", json={"message": "help", "book": BOOK, "topic": TOPIC,
                                                       "question_id": "ac-theta-value"}).json()["prompt"]
    assert "attempted: no" in p and p.startswith("/study tutor")


def test_exercise_endpoints(client):
    r = client.get(f"/api/books/{BOOK}/exercises/cs01-hull-projection")
    assert r.status_code == 200 and "def project_onto_hull" in r.json()["code"]
    r = client.get(f"/api/books/{BOOK}/exercises/cs01-hull-projection/download")
    assert r.headers["content-type"] == "application/zip"


def test_pdf_missing_in_test_copy_is_404(client):
    # the test repo copy excludes source/, so the PDF is absent
    assert client.get(f"/api/books/{BOOK}/pdf").status_code == 404
