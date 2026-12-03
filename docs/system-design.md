# System Design: Textbook Study System

> Status: v1 (2026-11-30). Every rule here traces to a principle `P#` in
> [`learning-science.md`](learning-science.md).

## 1. Goals and non-goals

**Goals**
- Learn hard, cumulative material (math, theory, science) from textbooks and remember it long-term.
- A local website is the main interface: lessons, checkpoints, ticks, reviews, a schedule, coding exercises and a tutor chat.
- One backend serves both interfaces: the website and Claude Code in the terminal use the same engine, content files and progress database.
- Adding a book means adding a folder; the code doesn't change.
- Content is stored as data (YAML/Markdown), so a public multi-user site can later be built on the same files.

**Non-goals for v1**
- Multiple users, accounts or hosting. The server binds to `127.0.0.1` only.
- Re-hosting textbook text. Lessons are original explanations that point to book pages.

## 2. Architecture

```
            ┌──────────────── Browser (http://127.0.0.1:8000) ───────────────┐
            │ Dashboard · Topic map · Lesson player · Review · Code · Schedule │
            │                     Tutor chat drawer (SSE)                      │
            └──────────────────────────────┬──────────────────────────────────┘
                                           │ JSON API
┌──────────────────────────────────────────┴───────────────────────────────────┐
│ src/studyengine/web/app.py   FastAPI (thin: validation + calls into engine)  │
├──────────────────────────────────────────────────────────────────────────────┤
│ studyengine (pure Python, fully unit-tested)                                 │
│  content.py   load + validate books/ (pydantic)   graph.py   prerequisite DAG │
│  store.py     SQLite progress DB                  scheduler.py  FSRS wrapper  │
│  grading.py   check answers                       mastery.py  mastery gates   │
│  review.py    interleaved review queue            exercises.py run pytest     │
│  planner.py   weekly plan + .ics export           tutor.py  tutor backends    │
├──────────────────────────────────────────────────────────────────────────────┤
│ cli.py  `study validate|status|due|serve|ics`  ← used by Claude Code /study  │
└──────────────────────────────────────────────────────────────────────────────┘
        books/<slug>/…  (content, read-only at runtime)      progress/study.db
```

**Why this split:**
- The web layer contains no learning logic. It can be swapped (a static site, a hosted app) without touching the engine.
- The engine takes `now` as a parameter everywhere, so time-dependent behaviour (FSRS, streaks, mastery across days) is testable without real dates.

## 3. Repository layout

```
docs/                     design + evidence
src/studyengine/          engine, CLI, web app (static frontend in web/static/)
books/<slug>/
  book.yaml               metadata, PDF page offset, chapters
  curriculum/graph.yaml   topics + prerequisites (a DAG)
  lessons/<topic>.yaml    lesson steps for one topic
  cards/<chapter>.yaml    flashcards (definitions, why-questions, proof cards)
  exercises/code/<id>/    starter.py, test_solution.py, README.md
  source/                 PDF (git-ignored)
workspace/<slug>/<id>/    your solutions to coding exercises (git-ignored: personal)
progress/study.db         your progress (SQLite; git-ignored: personal, back it up yourself)
tutor/TUTOR_RULES.md      the tutor's rules, shared by the web tutor and the /study skill
.claude/skills/study/     the terminal tutor skill
tests/                    pytest suite
```

## 4. Content model

### 4.1 Topic graph (`curriculum/graph.yaml`)
```yaml
topics:
  - id: cs.convex-sets
    title: Convex sets, combinations and hulls
    chapter: 2
    sections: ["2.1.4"]
    pages: [23, 25]          # book page numbers (PDF page = book page + offset)
    requires: [cs.affine-sets]
```
- Validation rules:
  - Topic ids are unique, and every entry in `requires` must exist.
  - The graph must have no cycles. Validation reports the cycle if there is one.
- A topic is **locked** until every prerequisite has been passed once without help (P8; see §5.3).
- `kind: lab | checkpoint` (default `lesson`) marks a topic that comes after a chapter (§5.3a). A checkpoint also takes
  `delay_days` and `retake_days`. Validation rejects any topic that `requires` a lab or checkpoint, so they never block.

### 4.2 Lessons (`lessons/<topic>.yaml`)
A lesson is an ordered list of **steps**. Each step has a type:

| `type` | Purpose | Principle |
|---|---|---|
| `prequestion` | An attempt before the reading; ungraded, and revisited at the end | P7 |
| `read` | Short original explanation (Markdown + LaTeX) + book pages | — |
| `worked_example` | A full solution shown one step at a time, with "why?" prompts | P4, P6 |
| `faded_example` | A worked example with some steps left as questions | P4 |
| `widget` | An interactive visual plus a task to do with it | P6 |
| `question` | A single checked question | P1 |
| `code` | A reference to a coding exercise | P1, P6 |
| `exit_quiz` | A set of questions answered without help; counts toward mastery | P8, P10 |

**Question types:**
- `mcq`: exactly one correct option.
- `multi`: a set of correct options.
- `numeric`: a value, with a tolerance.
- `proof`: free text, graded against a rubric. You self-grade by ticking the rubric items your answer covers, or ask the tutor to grade it.

**Every question has:**
- `hints`: an ordered list, from a nudge to a near-solution (P10).
- `explanation`: shown only after an attempt.

**Answers never reach the browser before an attempt.** The API removes `answer`, `explanation` and `rubric` from the lesson data and reveals them only through `POST /api/check` (P10).

### 4.3 Cards (`cards/*.yaml`)
```yaml
cards:
  - id: cs.def.convex-set
    topic: cs.convex-sets
    kind: recall            # recall | why | proof
    front: "Define a convex set."
    back: "C is convex if for all x1, x2 ∈ C and θ ∈ [0,1]: θx1 + (1−θ)x2 ∈ C."
```
- A card's global id is `<book>:<id>`.
- **Cards enter the FSRS scheduler only after you complete the topic's lesson.** Spacing starts once something has been learned; untaught material is never scheduled.

## 5. Learning mechanics

### 5.1 Grading → FSRS rating (P1, P2, P9, P10, P11)
For objective questions the rating is computed. Self-graded cards use the rating you pick, then the same caps are applied:

| Outcome | FSRS rating |
|---|---|
| Wrong | Again |
| Correct, but a hint was used **or** your confidence was low | Hard |
| Correct, no hints, normal confidence | Good |
| Correct, no hints, high confidence, answered quickly (under the card's `fast_seconds`, default 20 s) | Easy |

- A self-rating of Good or Easy is capped at Hard if a hint was used.
- **Confidence-based flagging:** confidence is recorded for every attempt (low / medium / high). A *wrong* answer given with *high* confidence is flagged `hypercorrect`, and its next review is moved earlier (relearning step) (P9).

### 5.2 Review queue (P2, P3, P2b)
1. Collect cards due by `now` across **all books**.
2. Sort by most overdue first. Cards whose topic is a prerequisite of a topic you passed in the last 24 h are deprioritized: practising the advanced topic already exercised them (a simplified version of FIRe credit, P2b).
3. **Interleave:** reorder so that no two consecutive cards share a topic, where possible.
4. Cap the queue at a daily limit (default 40) to avoid a pile-up after missed days (P12).

### 5.3 Mastery gate (P8, P10)
A topic's status is one of:
- `locked` → `available` (every prerequisite has at least one unaided exit-quiz pass; waiting for full mastery would stall progress by a day per topic)
- → `learning` (lesson started)
- → `practising` (lesson complete; cards in FSRS)
- → `mastered`

**Mastered** means at least `gate.passes` (default 2) exit-quiz passes on **different calendar days**. A pass is a score ≥ `gate.threshold` (default 0.8) **with no hints used**.

### 5.3a Labs and checkpoints (P1, P2, P3)
After a foundational chapter there can be two extra topics. **Nothing requires them**, so the next chapter is never held back.
- A **lab** applies the chapter to a real problem (for Chapter 2 of *Mathematics for ML*: overparameterized linear models and
  low-rank weight updates). It is an ordinary lesson with code steps; one exit-quiz pass completes it.
- A **checkpoint** is a set of mixed problems from the whole chapter, without lesson labels (P3, interleaving), taken from
  memory (P1). It lists every lesson of the chapter in `requires`.
  - **Delayed (P2).** It opens `delay_days` local calendar days after the *last* prerequisite's first unaided pass (or its
    "marked as read" at Aware depth). Until then it is `locked` and the API says when it opens.
  - **Shown on Today** once open, like reviews. It is never the "next lesson".
  - **Coverage.** Every checkpoint question lists the topics it `covers`. A missed question makes the review cards of those
    topics due at once.
  - **Retakes.** The exit quiz has a second, parallel problem set (`retake_questions`, same length, fresh numbers). A failed
    attempt's retake opens `retake_days` later and uses the other set. Until then the last attempt's set is shown with its
    answers. One pass completes the checkpoint.
- **Depth.** Unless set on the topic itself (or by a goal recommendation), a lab or checkpoint takes the deepest depth among
  its chapter's lessons. A lab counts only at Master; a checkpoint counts at Master and Working. At Aware both are optional,
  and optional topics are left out of progress counts.
- These rules live in the browser engine (`engine/engine.js`), like study depth. The Python reference only knows that one
  pass completes a lab or checkpoint.

### 5.4 Coding exercises
- Each exercise is a folder with `starter.py`, `test_solution.py` and a README. Your solution lives in `workspace/<book>/<id>/solution.py`.
- `POST /api/exercises/{id}/run` copies the tests into a temporary directory next to your solution and runs `pytest` in a subprocess with a timeout. It then returns per-test pass/fail and stores the attempt.
- A download endpoint gives a zip (starter, tests, README) for working in your own editor.

### 5.5 Planner and reminders (P12)
- Input: hours per week, study days and start time, session length, and an optional target date.
- Output: a weekly plan and an **`.ics` file** with a recurring event (`RRULE:FREQ=WEEKLY;BYDAY=…`) and a 10-minute alarm. The file imports into Google Calendar, TickTick or Apple Calendar. The site also offers a one-click "Add to Google Calendar" link.
- From the terminal, Claude Code can also create the events through your connected TickTick or Google Calendar.
- **Streak:** days with at least one review. A day with only a short review still counts.

### 5.6 Tutor (P9, P10)
- `TUTOR_RULES.md` is the single source of the tutor's behaviour:
  - Socratic questioning; help in levels.
  - Never give a full solution before you have recorded an attempt.
  - Diagnose the step that went wrong; keep replies short.
- **Backends** (`tutor.py`):
  - `AgentSDKTutor`: the Claude Agent SDK, working in this repo with read-only tools (`Read`, `Glob`, `Grep`) so it can look at lessons and your progress. **It needs `ANTHROPIC_API_KEY`**: Anthropic doesn't allow Agent SDK apps to use a claude.ai subscription login, so use of the web tutor is billed through the API.
  - `UnavailableTutor`: the fallback when there is no key. The chat drawer then offers a "Continue in terminal" prompt to paste into Claude Code. That path uses your Claude Code session.
- **Context sent with each message:** book, topic, lesson step, and whether you have attempted the current question. The context is built server-side from the database, not trusted from the browser.

## 6. API (v1)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/books` | List books with progress summaries |
| GET | `/api/books/{b}/graph` | Topics with status, for the topic map |
| GET | `/api/books/{b}/lessons/{t}` | Lesson with answers removed + saved progress |
| POST | `/api/books/{b}/lessons/{t}/progress` | Save the current step / mark the lesson complete |
| POST | `/api/check` | Grade an answer, reveal the explanation, record the attempt |
| POST | `/api/hint` | Next hint level for a question (logged) |
| GET | `/api/review/queue` | The interleaved due queue |
| POST | `/api/review/{card}` | Submit a rating, confidence, hints used and duration |
| GET/POST | `/api/books/{b}/exercises/{id}[/run]` | Load/save/run a coding exercise |
| GET | `/api/books/{b}/exercises/{id}/download` | Zip pack |
| GET/PUT | `/api/plan` | The weekly plan |
| GET | `/api/plan.ics` | Calendar file |
| GET | `/api/stats` | Streak, due counts, calibration, review history |
| POST | `/api/tutor` | Tutor chat (Server-Sent Events stream) |

## 7. Quality bar
- Engine modules have unit tests. API tests use FastAPI's `TestClient` with a temporary DB and a fixture book.
- `study validate` checks every book: schema, the DAG, references (lesson → topic, card → topic, code step → exercise folder) and duplicate ids. It runs in the test suite against the real `books/` folder, so broken content fails CI.
- The database schema is versioned with `PRAGMA user_version` and migrated in order.

## 8. Roadmap
1. **v1 (now):** engine, local website, Chapter 2 topic graph, first full lesson (`cs.convex-sets`) with a widget and a coding exercise.
2. **v1.x:** remaining Chapter 2–5 lessons; full FIRe-style implicit credit; FSRS parameter optimisation from your review history.
3. **v2:** a static build of the site (Pyodide for code, progress kept in the browser) for other learners.
4. **v3:** accounts and a hosted tutor, if there is demand.
