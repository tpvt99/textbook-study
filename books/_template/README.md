# Adding a book

1. Copy this folder: `cp -r books/_template books/<slug>`, then set `slug: <slug>` in `book.yaml`.
2. Put the PDF in `books/<slug>/source/` and set `pdf_page_offset`.
3. Write `curriculum/graph.yaml` (topics + `requires`).
4. Write lessons in `lessons/<topic-id>.yaml` (see `books/convex-optimization/lessons/` for every step type),
   cards in `cards/*.yaml`, and coding exercises in `exercises/code/<id>/`
   (`exercise.yaml`, `README.md`, `starter.py`, `test_solution.py`, `solution_reference.py`).
5. Run `uv run study validate`. Then `uv run pytest` checks every reference solution passes its tests.

Folders starting with `_` are ignored by the app.
