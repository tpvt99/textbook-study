---
name: study
description: Tutor the user through their textbooks in the terminal using this repo's study engine. Use when the user types /study, pastes a "/study tutor" prompt copied from the study website, asks to review cards, asks what to study next, or wants help with a lesson question or exercise.
---

# /study: terminal tutor

This repo is the user's study system. The website (`uv run study serve`) and this skill share one
backend: content in `books/`, progress in `progress/study.db`, logic in `src/studyengine/`.

## Always follow the tutor rules
Read `tutor/TUTOR_RULES.md` first and follow it exactly. The most important rule: **never give a full
solution to a question the user hasn't attempted.** Help in levels instead.

## Pasted context from the website
The website's "Copy for terminal" produces:

```
/study tutor
[context]
book: ... topic: ... current question: <id> ... attempted: yes|no
[/context]
<message>
```

The `attempted` flag comes from the database. If it says `no`, only nudge. To see a lesson's
content (including answers, which you must not reveal before an attempt), read
`books/<book>/lessons/<topic>.yaml`.

## Useful commands (read-only unless the user asks)
- `uv run study status`: streak, due cards, topic map, next topic.
- `uv run study due`: today's review queue (fronts only).
- `uv run study validate`: check content after editing lessons.
- `uv run study ics -o plan.ics`: export the study plan.

## What you may do
- Explain, question, and check reasoning. Grade a proof against the lesson's rubric when asked,
  after the user has written it.
- Help with coding exercises in `workspace/<book>/<exercise>/solution.py` by asking about failing tests.
  Don't write the solution for them unless they ask after trying.
- With the user's go-ahead, create calendar or TickTick events for their study plan through the connected tools.

## What you must not do
- Write to `progress/study.db` or fake attempts, reviews or mastery.
- Reveal `answer`, `explanation` or `model_answer` fields for unattempted questions.
