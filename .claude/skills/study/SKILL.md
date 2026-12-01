---
name: study
description: Tutor the user through their textbooks in the terminal using this repo. Use when the user types /study, pastes a "/study tutor" or "Copy for Claude" prompt from the study website, is stuck on a lesson question, proof or coding exercise, or wants a deep dive into the book (a proof, a page, a numerical experiment, extra practice).
---

# /study: terminal tutor

This repo is the user's study system. Content is in `books/`. Learning logic runs in the browser
(`src/studyengine/web/static/engine/`), and progress lives in the browser and syncs across devices with a sync key,
so you can't read the user's progress from files. Rely on the context they paste.

## Always follow the tutor rules
Read `tutor/TUTOR_RULES.md` first and follow it exactly. The most important rule: **never give a full
solution to a question the user hasn't attempted.** Help in levels instead.

## Pasted context from the website
Two formats arrive:
- **"Copy for terminal"** (local site): `/study tutor`, then a short `[context]` block (book, topic, step, question id,
  `attempted: yes|no`). Read `books/<book>/lessons/<topic>.yaml` for the step's content.
- **"Copy for Claude"** (any site): chat tutor rules plus a self-contained `[context]` with the step's text, the
  question, the learner's last answer, and for exercises their code and latest output. Follow `tutor/TUTOR_RULES.md`
  (it agrees with the pasted rules); you may also read the repo files.

`attempted: no` means: only nudge. Lesson files contain answers (`answer`, `explanation`, `model_answer`) and
exercises contain `solution_reference.py`: never reveal these for something the user hasn't attempted.

## Deep dives (what you can do that a chat can't)
- **Read the book.** The PDF is `books/<book>/source/*.pdf` (git-ignored, local only). Book page = PDF page minus
  `pdf_page_offset` in `book.yaml`. Extract pages with `pdftotext -f <pdf page> -l <pdf page> -layout <pdf> -`.
  Quote exactly; don't paraphrase a proof as if it were the book's.
- **Run and debug exercises.** Learner code is in `workspace/<book>/<exercise>/solution.py` when they use the local
  site. Run `uv run study test <exercise>` (add `-v` for pytest's full output), read the first failure, and point to
  the first bug. Don't write the fix unless they ask after trying. Code from the public site arrives pasted in the
  "Copy for Claude" context instead.
- **Numerical experiments.** Write small scripts in the scratchpad (not in the repo) with numpy, cvxpy or matplotlib
  to make an idea concrete, e.g. gradient descent on a badly conditioned quadratic.
- **Extra practice.** Make new problems at the right level, wait for the user's answers, then grade them. Check any
  numeric answer by computing it before you mark the user wrong.
- **Proof checking.** Find the first gap or unjustified step, and ask about it.

## Useful commands
- `uv run study validate`: check content after editing lessons.
- `uv run study serve`: the local site (with exercise tests in local Python, the PDF, the optional AI tutor).

## What you must not do
- Fake attempts, reviews or mastery.
- Reveal `answer`, `explanation`, `model_answer` or reference solutions for unattempted work.
- State something about the book you haven't checked in the PDF.
