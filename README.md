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
uv run study validate       # check book content after editing
uv run study test cs01-hull-projection   # run an exercise's tests on your workspace solution
uv run study build-static   # build the public site into dist/
uv run pytest               # run the test suite
```

All learning logic (grading, reviews, mastery, plan) runs in the browser, the same code locally and on the public
site. The local server adds what only your machine can do: running exercise tests, your `workspace/` files, the PDF, and
the optional AI tutor. Progress is saved in the browser; turn on **sync** (Plan page) to share it across devices.

## A study session
1. **Today** shows what's due. Do your **reviews** first (about 15 minutes).
2. Continue the next **lesson**: a guess first, short reading, a worked example, examples with gaps
   to fill, interactive figures, a proof, a coding exercise, then an **exit quiz** without help.
3. Passing the exit quiz unlocks the next topics and adds the topic's cards to your reviews.
   Pass it again on another day to **master** the topic.
4. After a foundational chapter: a **lab** that applies it to an ML problem, and a **checkpoint** of mixed problems that
   opens a few days after you finish the chapter. Neither blocks the next chapter.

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
progress/sync.db         local sync storage when you run `study serve` (git-ignored)
src/studyengine/         engine, CLI, and web app
tests/                   pytest suite
```

## Books already implemented

### 1. Convex Optimzation by Stephen Boyd and Lieven Vandenberghe

## Public website

The same site can be published as static files: the study engine then runs in each visitor's browser and progress is saved
there (Plan page: Export / Import to move it between devices). Coding exercises are downloaded as a zip and tested locally.

```bash
PYTHONPATH=src python -m studyengine.static_build --out dist              # build
PYTHONPATH=src python -m studyengine.static_build --out dist --serve 8770 # build and preview
```

**Cloudflare (Workers with static assets)**: Workers & Pages → Create → import this Git repository:

| Setting | Value |
|---|---|
| Worker name | `convex-optimization` (must match `name` in `wrangler.jsonc`) |
| Build command | `pip install pyyaml "pydantic>=2" && PYTHONPATH=src python -m studyengine.static_build --out dist --book convex-optimization` |
| Deploy command | `npx wrangler deploy` |
| Preview command | `npx wrangler versions upload` |

**One site per book.** Each book is its own Worker built with `--book <slug>`. The second site,
*Mathematics for Machine Learning*, uses `wrangler.mml.jsonc`: create a Worker named `math-for-ml` from the same repo
with build command `… static_build --out dist --book mathematics-for-ml` and deploy command
`npx wrangler deploy --config wrangler.mml.jsonc`. Both bind the same D1 database, so one sync key works on both sites.
Locally, `uv run study serve` carries every book and shows a book switcher in the menu.

Python comes from `.python-version` (3.12). `wrangler.jsonc` serves `dist/` as a single-page app and sends `/api/*` to
`worker/index.js`.

**Sync across devices** (one-time, free tier):
1. Cloudflare dashboard → **Storage & Databases → D1 → Create database**, name it `study-sync`, and copy its **database ID**.
2. Open it → **Console**, paste the contents of `functions/schema.sql`, run it.
3. In `wrangler.jsonc`, uncomment the `d1_databases` line, paste the ID, then commit and push. (With Workers, bindings live in
   `wrangler.jsonc`; a binding added only in the dashboard is replaced on the next deploy.)

The sync code is `worker/sync.js`. It stores only a hash of each sync key. Locally, `study serve` provides the same sync API (in
`progress/sync.db`); set `STUDY_SYNC_URL` to your public site's address to sync your local site with your public progress instead.
(`functions/` keeps the same API working if you deploy with legacy Cloudflare Pages instead.)

Every push to `main` rebuilds the site. Tests in `tests/test_static_parity.py` check that the browser engine behaves
exactly like the Python app.

## Licence

- **Code** (everything outside `books/`): [MIT](LICENSE).
- **Course content** (`books/`): [CC BY-NC 4.0](books/LICENSE.md). The lessons are original explanations that accompany
  the textbooks and credit them; no book text or PDF is included.
