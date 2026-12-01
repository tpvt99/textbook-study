"""'Run tests' on the public site: the real pytest tests, run in the browser by Pyodide (needs Chrome + internet)."""

from __future__ import annotations

import json
import urllib.request

import pytest

from studyengine.static_build import build
from _chrome import CHROME, Browser, StaticServer
from conftest import BOOK, REPO

EX = REPO / "books" / BOOK / "exercises" / "code"


def _online() -> bool:
    try:
        urllib.request.urlopen("https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.js", timeout=10)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(CHROME is None or not _online(), reason="needs Chrome and the Pyodide CDN")


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    out = build(REPO, tmp_path_factory.mktemp("site") / "dist")
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            b.js("(async () => { window.runner = await import('/static/runner.js'); return true; })()")
            yield b
        finally:
            b.close()


def run(page, exercise, code, timeout_ms=None):
    opts = f"{{ timeoutMs: {timeout_ms} }}" if timeout_ms else "{}"
    return page.js(f"window.runner.runInBrowser({json.dumps(BOOK)}, {json.dumps(exercise)}, {json.dumps(code)}, {opts})")


@pytest.mark.parametrize("exercise", sorted(p.name for p in EX.iterdir() if p.is_dir()))
def test_reference_passes_and_starter_fails(page, exercise):
    ref = run(page, exercise, (EX / exercise / "solution_reference.py").read_text())
    assert ref["all_passed"] and ref["total"] >= 10, ref["output"][-2000:]
    start = run(page, exercise, (EX / exercise / "starter.py").read_text())
    assert start["total"] == ref["total"] and start["passed"] == 0


def test_wrong_solution_is_caught(page):
    wrong = (EX / "cs02-cone-membership" / "solution_reference.py").read_text().replace(
        "[theta >= 0]", "[theta >= 0, cp.sum(theta) == 1]")   # projects onto the hull, not the cone
    r = run(page, "cs02-cone-membership", wrong)
    assert r["total"] > 0 and not r["all_passed"]


def test_infinite_loop_is_stopped_and_runner_recovers(page):
    r = run(page, "cs03-hyperplane-geometry", "while True:\n    pass\n", timeout_ms=8000)
    assert r["timed_out"] and not r["all_passed"]
    ok = run(page, "cs03-hyperplane-geometry", (EX / "cs03-hyperplane-geometry" / "solution_reference.py").read_text())
    assert ok["all_passed"]


def test_published_tests_exclude_reference_solutions(tmp_path):
    out = build(REPO, tmp_path / "dist")
    for f in (out / "data" / "exercises" / BOOK).glob("*.json"):
        files = json.loads(f.read_text())["files"]
        assert "test_solution.py" in files
        assert not any("reference" in name or name == "starter.py" for name in files)


EXPECTED_IN_OUTPUT = {
    "cs01-hull-projection": ["closest point: [1.  0.5]", "is (0.5, 0.5) in the hull? True"],
    "cs02-cone-membership": ["weights [2. 1.]", "in cone? True False"],
    "cs03-hyperplane-geometry": ["[1.2 1.6]", "and = 7: 2.0"],
    "cs04-affine-hull": ["affine dimension: 2", "as points: 1", "in the hull? True"],
    "cs05-balls-ellipsoids": ["norms of (3,-4): 7.0 5.0 4.0", "ball: False True", "semi-axes: [2.8284 1.4142]",
                              "unit ball: [0.6 0.8]", "(array([1.8, 2.4]), 3.0)"],
    "cs06-polyhedra": ["(3,1) in P? True   (3,0.5) in P? False", "cube: inequalities 6  vertices 8",
                       "(0.2,0.2) in triangle? True  (0.6,0.6)? False"],
    "cs07-psd-cone": ["[[1,2],[2,1]] PSD? False   [[2,1],[1,2]] PSD? True", "(4, 6, 9): True   (4, 6.1, 9): False",
                      "diag(0,1): neither", "[[1.5 1.5]"],
}


@pytest.mark.parametrize("exercise", sorted(EXPECTED_IN_OUTPUT))
def test_examples_run_against_reference_and_fail_clearly_on_starter(page, exercise):
    import yaml

    play = yaml.safe_load((EX / exercise / "exercise.yaml").read_text())["playground"]
    snippet = lambda code: page.js(f"window.runner.runSnippet({json.dumps(code)}, {json.dumps(play)})")
    ok = snippet((EX / exercise / "solution_reference.py").read_text())
    assert ok["ok"], ok["output"]
    for expected in EXPECTED_IN_OUTPUT[exercise]:
        assert expected in ok["output"], (expected, ok["output"])
    bad = snippet((EX / exercise / "starter.py").read_text())
    assert not bad["ok"] and "NotImplementedError" in bad["output"] and "/run/" not in bad["output"]


def test_exercise_page_editor_run_and_submit(tmp_path):
    out = build(REPO, tmp_path / "dist")
    ref = (EX / "cs03-hyperplane-geometry" / "solution_reference.py").read_text()
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/")
        try:
            b.wait("document.querySelector('main .page')")
            # open the hyperplanes lesson (unlock it by passing lesson 1's exit quiz through the engine)
            b.js("""(async () => { const u = await import('/static/util.js'); const e = await u.engine();
                const lib = await (await fetch('/data/library.json')).json();
                const q = lib.books['convex-optimization'].lessons['cs.affine-convex'].steps.at(-1).questions;
                e.handle('POST', '/api/books/convex-optimization/lessons/cs.affine-convex/exit',
                  { answers: Object.fromEntries(q.map((x) => [x.id, { response: x.answer, confidence: 'medium' }])) });
                const steps = lib.books['convex-optimization'].lessons['cs.hyperplanes'].steps;
                e.handle('POST', '/api/books/convex-optimization/lessons/cs.hyperplanes/progress', { step_index: steps.findIndex((s) => s.type === 'code') });
                return true; })()""")
            b.call("Page.navigate", url=srv.url + "/lesson/convex-optimization/cs.hyperplanes")
            b.wait("document.querySelectorAll('.cm-editor').length === 2", timeout=30)
            assert b.js("document.querySelectorAll('.code-editor .cm-line span').length") > 5   # syntax colouring
            b.js(f"""(() => {{ const e = document.querySelector('.code-editor').studyEditor; e.value = {json.dumps(ref)}; e.focus(); }})()""")
            for kind in ("rawKeyDown", "keyUp"):   # a real Ctrl+Enter keypress, as a user would type it
                b.call("Input.dispatchKeyEvent", type=kind, modifiers=2, key="Enter", code="Enter",
                       windowsVirtualKeyCode=13, nativeVirtualKeyCode=13)
            b.wait("document.querySelector('.console-title')", timeout=150)
            assert b.js("document.querySelector('.console-title').textContent") == "Example ran"
            assert "[1.2 1.6]" in b.js("document.querySelector('.console-out').textContent")
            b.js("document.querySelector('[data-run]').click()")
            b.wait("/tests passed/.test(document.querySelector('.console-title')?.textContent || '')", timeout=60)
            assert b.js("document.querySelector('.console-title').textContent").startswith("37/37")
            assert b.js("document.querySelector('[data-saved]').textContent") == "Saved"
            # "Copy for Claude" carries the live code and the latest test results
            b.js("window.__copied = null; navigator.clipboard.writeText = async (t) => { window.__copied = t; }")
            b.js("document.querySelector('#tutor-input').value = 'I want to understand the code'")
            b.js("document.querySelector('[data-copy-chat]').click()")
            b.wait("window.__copied")
            copied = b.js("window.__copied")
            assert "def project_onto_halfspace" in copied and "37/37 tests passed" in copied
            assert "Exercise task:" in copied and copied.rstrip().endswith("My question: I want to understand the code")
        finally:
            b.close()
