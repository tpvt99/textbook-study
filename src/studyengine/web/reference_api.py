"""Reference HTTP API over the Python StudyService.

The website no longer uses these routes: learning logic runs in the browser engine (static/engine/engine.js).
This app is kept as the executable reference that tests/test_static_parity.py compares the browser engine against,
so the two can never silently diverge.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from ..content import Proof
from ..grading import InvalidResponse
from ..scheduler import Confidence
from ..service import Forbidden, NotFound, Paths, StudyService
from ..store import Store
from ..tutor import TutorBackend, TutorContext, chat_prompt, make_tutor, terminal_prompt

STATIC = Path(__file__).parent / "static"


class StepIn(BaseModel):
    step_index: int


class CheckIn(BaseModel):
    book: str
    question_id: str
    response: Any
    confidence: Confidence = Confidence.MEDIUM


class HintIn(BaseModel):
    book: str
    question_id: str


class RubricIn(BaseModel):
    book: str
    question_id: str
    text: str


class ExitIn(BaseModel):
    answers: dict[str, dict[str, Any]]


class ReviewIn(BaseModel):
    rating: int = Field(ge=1, le=4)
    confidence: Confidence = Confidence.MEDIUM
    hints: int = Field(default=0, ge=0)
    duration_s: float | None = Field(default=None, ge=0)


class ResetAllIn(BaseModel):
    confirm: str


class CodeIn(BaseModel):
    code: str


class TutorIn(BaseModel):
    conversation_id: str | None = None
    message: str = Field(min_length=1, max_length=8000)
    book: str
    topic: str | None = None
    step_id: str | None = None
    question_id: str | None = None


def create_reference_app(repo: Path, service: StudyService | None = None, tutor: TutorBackend | None = None) -> FastAPI:
    if service is None:
        from ..content import load_library

        paths = Paths.from_repo(repo)
        service = StudyService(load_library(paths.books), Store(paths.db), paths)
    svc = service
    tut = tutor or make_tutor(repo)

    app = FastAPI(title="Textbook Study", docs_url="/api/docs", openapi_url="/api/openapi.json")

    @app.exception_handler(NotFound)
    async def _nf(_: Request, e: NotFound):
        return JSONResponse({"detail": str(e)}, status_code=404)

    @app.exception_handler(Forbidden)
    async def _fb(_: Request, e: Forbidden):
        return JSONResponse({"detail": str(e)}, status_code=403)

    @app.exception_handler(InvalidResponse)
    async def _ir(_: Request, e: InvalidResponse):
        return JSONResponse({"detail": str(e)}, status_code=422)

    @app.exception_handler(ValidationError)
    async def _ve(_: Request, e: ValidationError):
        return JSONResponse({"detail": e.errors(include_url=False, include_context=False)}, status_code=422)

    # ------------------------------------------------------------------ content and progress

    @app.get("/api/books")
    def books():
        return svc.books_summary()

    @app.get("/api/books/{book}/pdf")
    def pdf(book: str):
        b = svc.book(book)
        if not b.book.pdf:
            raise NotFound("this book has no PDF configured")
        path = (b.root / b.book.pdf).resolve()
        if not path.is_relative_to(b.root.resolve()) or not path.is_file():
            raise NotFound("PDF not found; put it at books/<book>/" + b.book.pdf)
        return FileResponse(path, media_type="application/pdf")

    @app.get("/api/books/{book}/graph")
    def graph(book: str):
        return svc.graph(book)

    @app.get("/api/books/{book}/lessons/{topic}")
    def lesson(book: str, topic: str):
        return svc.lesson(book, topic)

    @app.post("/api/books/{book}/lessons/{topic}/progress")
    def progress(book: str, topic: str, body: StepIn):
        svc.set_step(book, topic, body.step_index)
        return {"ok": True}

    @app.post("/api/books/{book}/lessons/{topic}/exit")
    def exit_quiz(book: str, topic: str, body: ExitIn):
        return svc.submit_exit(book, topic, body.answers)

    @app.post("/api/books/{book}/lessons/{topic}/reset")
    def reset_topic(book: str, topic: str):
        return svc.reset_topic(book, topic)

    @app.post("/api/reset-all")
    def reset_all(body: ResetAllIn):
        return svc.reset_all(body.confirm)

    @app.post("/api/check")
    def check(body: CheckIn):
        return svc.check(body.book, body.question_id, body.response, body.confidence)

    @app.post("/api/hint")
    def hint(body: HintIn):
        return svc.hint(body.book, body.question_id)

    @app.post("/api/rubric")
    def rubric(body: RubricIn):
        return svc.rubric(body.book, body.question_id, body.text)

    # ------------------------------------------------------------------ reviews

    @app.get("/api/review/queue")
    def queue():
        return svc.review_queue()

    @app.post("/api/review/{card_uid}/reveal")
    def reveal(card_uid: str):
        return svc.reveal_card(card_uid)

    @app.post("/api/review/{card_uid}")
    def review(card_uid: str, body: ReviewIn):
        return svc.review(card_uid, body.rating, body.confidence, body.hints, body.duration_s)

    # ------------------------------------------------------------------ exercises

    @app.get("/api/books/{book}/exercises/{exercise}")
    def exercise(book: str, exercise: str):
        return svc.exercise(book, exercise)

    @app.put("/api/books/{book}/exercises/{exercise}")
    def save_exercise(book: str, exercise: str, body: CodeIn):
        svc.save_exercise(book, exercise, body.code)
        return {"ok": True}

    @app.post("/api/books/{book}/exercises/{exercise}/run")
    def run_exercise(book: str, exercise: str, body: CodeIn):
        return svc.run_exercise(book, exercise, body.code)

    @app.get("/api/books/{book}/exercises/{exercise}/download")
    def download(book: str, exercise: str):
        data = svc.exercise_zip(book, exercise)
        return Response(data, media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{exercise}.zip"'})

    # ------------------------------------------------------------------ plan and stats

    @app.get("/api/plan")
    def get_plan(request: Request):
        return svc.plan_view(str(request.base_url).rstrip("/"))

    @app.put("/api/plan")
    def put_plan(request: Request, body: dict[str, Any]):
        svc.set_plan(body)
        return svc.plan_view(str(request.base_url).rstrip("/"))

    @app.get("/api/plan.ics")
    def plan_ics(request: Request):
        return Response(svc.ics(str(request.base_url).rstrip("/")), media_type="text/calendar",
                        headers={"Content-Disposition": 'attachment; filename="study-plan.ics"'})

    @app.get("/api/stats")
    def stats():
        return svc.stats()

    # ------------------------------------------------------------------ tutor

    def _context(body: TutorIn) -> TutorContext:
        b = svc.book(body.book)
        topic = b.topics.get(body.topic) if body.topic else None
        q_prompt = attempted = None
        if body.question_id:
            found = b.find_question(body.question_id)
            if found is None:
                raise NotFound(f"unknown question {body.question_id!r}")
            _, q = found
            q_prompt = q.prompt.strip()
            attempted = svc.store.has_attempted(b.slug, q.id)
            if isinstance(q, Proof):
                q_prompt += "\n(proof question)"
        return TutorContext(book=b.slug, book_title=b.book.title, topic=topic.id if topic else None,
                            topic_title=topic.title if topic else None, step_id=body.step_id,
                            question_id=body.question_id, question_prompt=q_prompt, attempted=attempted,
                            pages=topic.pages if topic else None)

    @app.get("/api/tutor/status")
    def tutor_status():
        return {"available": tut.available, "backend": tut.name}

    @app.post("/api/tutor/terminal-prompt")
    def tutor_terminal(body: TutorIn):
        return {"prompt": terminal_prompt(_context(body), body.message)}

    @app.post("/api/tutor/chat-prompt")
    def tutor_chat_prompt(body: TutorIn):
        rules = (repo / "tutor" / "TUTOR_RULES.md").read_text(encoding="utf-8")
        return {"prompt": chat_prompt(rules, _context(body), body.message)}

    @app.post("/api/tutor")
    async def tutor_chat(body: TutorIn):
        ctx = _context(body)
        conv = body.conversation_id or str(uuid.uuid4())

        async def events():
            yield f"event: meta\ndata: {json.dumps({'conversation_id': conv, 'backend': tut.name})}\n\n"
            try:
                async for chunk in tut.stream(conv, body.message, ctx):
                    yield f"data: {json.dumps({'text': chunk})}\n\n"
            except Exception as e:  # surface backend failures in the chat instead of a dead stream
                yield f"data: {json.dumps({'text': f'(tutor unavailable: {type(e).__name__}: {e})'})}\n\n"
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------ frontend

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        return FileResponse(STATIC / "index.html")

    return app
