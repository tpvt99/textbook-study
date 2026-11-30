# Textbook study

A personal, evidence-based system for learning hard textbooks: interactive lessons, spaced-repetition
reviews (FSRS), coding exercises with automatic tests, mastery checkpoints, a study plan with calendar
reminders, and a Socratic tutor.

- **Why it works this way:** [`docs/learning-science.md`](docs/learning-science.md)
- **How it's built:** [`docs/system-design.md`](docs/system-design.md)

## Run it

```bash
uv sync                 # first time only
uv run study serve      # then open http://127.0.0.1:8000
```

Other commands:

```bash
uv run study status     # streak, due cards, topic map
uv run study due        # today's review queue
uv run study validate   # check book content after editing
uv run study ics        # export the study plan as a calendar file
uv run pytest           # run the test suite
```

## A study session
1. **Today** shows what's due. Do your **reviews** first (about 15 minutes).
2. Continue the next **lesson**: a guess first, short reading, a worked example, examples with gaps
   to fill, interactive figures, a proof, a coding exercise, then an **exit quiz** without help.
3. Passing the exit quiz unlocks the next topics and adds the topic's cards to your reviews.
   Pass it again on another day to **master** the topic.

## Tutor
- **In the browser** (the *Tutor* button): needs `ANTHROPIC_API_KEY` in the environment when you run
  `study serve`. It's billed per use and capped at $0.50 per conversation. Change the model with `STUDY_TUTOR_MODEL`.
- **In the terminal** (no key needed): click *Copy for terminal* in the browser, then paste into Claude Code
  in this folder, or just type `/study`.

Either way the tutor follows [`tutor/TUTOR_RULES.md`](tutor/TUTOR_RULES.md): it won't hand over a solution
before you've attempted the question.

## Layout
```
books/<slug>/            content per book (graph, lessons, cards, exercises); PDF in source/ (git-ignored)
books/_template/         copy this to add a book
workspace/<slug>/        your exercise solutions (git-ignored)
progress/study.db        your progress (SQLite, git-ignored; back it up yourself)
src/studyengine/         engine, CLI, and web app
tests/                   pytest suite
```

## Books already implemented

### 1. Convex Optimzation by Stephen Boyd and Lieven Vandenberghe

## Licence

- **Code** (everything outside `books/`): [MIT](LICENSE).
- **Course content** (`books/`): [CC BY-NC 4.0](books/LICENSE.md). The lessons are original explanations that accompany
  the textbooks and credit them; no book text or PDF is included.
