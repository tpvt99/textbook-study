"""Mathematics for Machine Learning: answer keys, the la01 exercise, and one-site-per-book builds."""

from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np
import pytest
import yaml

from studyengine import exercises as ex
from studyengine.content import load_library
from studyengine.static_build import build, library_json
from _chrome import CHROME, Browser, StaticServer
from conftest import REPO

MML = "mathematics-for-ml"
LIB = load_library(REPO / "books")[MML]
EXDIR = REPO / "books" / MML / "exercises" / "code" / "la01-matrix-basics"


def q(qid):
    found = LIB.find_question(qid)
    assert found, qid
    return found[1]


# ---------------------------------------------------------------- la.systems-matrices answer keys

def test_lsm_numeric_answers():
    A, B = np.array([[1, 1], [0, 1]]), np.array([[1, 0], [1, 1]])
    assert not np.array_equal(A @ B, B @ A) and q("lsm-pre-commute").answer == "differ"
    x = np.linalg.solve(np.array([[1, 1], [1, -1]]), np.array([4, 2]))
    assert q("lsm-column-x1").answer == pytest.approx(x[0])
    A = np.array([[1, 0, 2], [-1, 3, 1]]); B = np.array([[2, 1], [0, 1], [1, -2]])
    assert q("lsm-product-entry").answer == (A @ B)[0, 1]
    assert (B @ A).shape == (3, 3) and q("lsm-shape").answer == "three"
    assert q("lsm-inverse-entry").answer == pytest.approx(np.linalg.inv(np.array([[2, 1], [5, 3]]))[1, 0])
    assert q("lsm-exit-entry").answer == (np.array([[2, -1], [0, 3]]) @ np.array([[1, 4], [2, -1]]))[1, 0]
    assert q("lsm-exit-inverse").answer == pytest.approx(np.linalg.inv(np.array([[4, 7], [2, 6]]))[0, 1])


def _count(A, b):
    A, b = np.array(A, float), np.array(b, float)
    rA, rAb = np.linalg.matrix_rank(A), np.linalg.matrix_rank(np.column_stack([A, b]))
    return "none" if rAb > rA else ("one" if rA == A.shape[1] else "infinite")


def test_lsm_solution_counts():
    systems = {"parallel": ([[1, 2], [2, 4]], [3, 7]), "crossing": ([[1, 1], [1, -1]], [4, 2]),
               "same": ([[1, 2], [2, 4]], [3, 6]), "three": ([[1, 1, 1], [1, 1, 1]], [1, 2]), "single": ([[1, -1]], [0])}
    assert set(q("lsm-no-solution").answer) == {k for k, (A, b) in systems.items() if _count(A, b) == "none"}
    assert _count([[1, 3], [2, 6]], [2, 4]) == "infinite" and q("lsm-exit-count").answer == "infinite"
    # the reading's examples and the worked example
    assert _count([[1, 1], [1, 1]], [4, 6]) == "none" and _count([[1, 1], [2, 2]], [4, 8]) == "infinite"
    assert np.allclose(np.array([[2, 1], [1, -3]]) @ np.array([2, 1]), [5, -1])


def test_lsm_rules_keys_by_random_matrices():
    rng = np.random.default_rng(0)
    key = set(q("lsm-rules").answer)
    A, B = rng.normal(size=(2, 3, 3))
    assert not np.allclose(np.linalg.inv(A @ B), np.linalg.inv(A) @ np.linalg.inv(B)) and "inv-product" not in key
    assert np.allclose((A @ B).T, B.T @ A.T) and np.allclose((A + B).T, A.T + B.T)
    S1, S2 = A + A.T, B + B.T
    assert not np.allclose(S1 @ S2, (S1 @ S2).T) and "sym-product" not in key
    assert np.allclose(np.linalg.inv(S1), np.linalg.inv(S1).T) and "sym-inverse" in key
    P = np.array([[1, 0], [0, 0]]) @ np.array([[0, 1], [1, 0]])          # the reading's counterexample
    assert np.array_equal(P, [[0, 1], [0, 0]]) and not np.array_equal(P, P.T)
    assert {"transpose-product", "transpose-sum", "sym-inverse"} == key
    assert set(q("lsm-exit-facts").answer) == {"double-t", "inv-order", "sym-sum"}
    M = np.arange(4.0).reshape(2, 2)
    assert not np.array_equal(M * M, M @ M)                                  # Hadamard is not the matrix product


# ---------------------------------------------------------------- la01 exercise

def test_la01_reference_passes_and_starter_fails(tmp_path):
    e = LIB.exercises["la01-matrix-basics"]
    for name, should_pass in [("solution_reference.py", True), ("starter.py", False)]:
        d = tmp_path / name
        d.mkdir()
        (d / "solution.py").write_text((EXDIR / name).read_text())
        r = ex.run(e, d)
        assert r.all_passed == should_pass and (should_pass or r.passed == 0), (name, r.passed, r.total)


REF = (EXDIR / "solution_reference.py").read_text()
MISTAKES = {
    "matmul: indices swapped": ("A[i, l] * B[l, j]", "A[l, i] * B[j, l]"),
    "matmul: elementwise instead": ("C[i, j] = sum(A[i, l] * B[l, j] for l in range(n))", "C[i, j] = A[i, j] * B[i, j] if i < n and j < n else 0"),
    "matmul: no shape check": ('raise ValueError(f"cannot multiply {A.shape} by {B.shape}")', "pass"),
    "matvec: uses rows": ("out = out + x[j] * A[:, j]", "out = out + x[j] * A[j, :A.shape[0]]"),
    "inverse: forgets the sign": ("return np.array([[d, -b], [-c, a]]) / det", "return np.array([[d, b], [c, a]]) / det"),
    "inverse: wrong determinant": ("det = a * d - b * c", "det = a * d + b * c"),
    "classify: assumes infinite when singular": ('return "none" if np.linalg.matrix_rank(np.column_stack([A, b])) > np.linalg.matrix_rank(A) else "infinite"',
                                                 'return "infinite"'),
}


@pytest.mark.parametrize("label", MISTAKES)
def test_la01_rejects_mistake(tmp_path, label):
    old, new = MISTAKES[label]
    assert old in REF, label
    (tmp_path / "solution.py").write_text(REF.replace(old, new))
    r = ex.run(LIB.exercises["la01-matrix-basics"], tmp_path)
    assert not r.all_passed, f"tests accepted a wrong solution ({label})"


def test_la01_example_prints_what_it_promises(tmp_path):
    play = yaml.safe_load((EXDIR / "exercise.yaml").read_text())["playground"]
    (tmp_path / "solution.py").write_text(REF)
    (tmp_path / "example.py").write_text(play)
    out = subprocess.run([sys.executable, "example.py"], cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    for expected in ["[[ 4. -3.]", "[-1.  0.]]", "Ax by columns: [4. 2.]", "transpose shape: (3, 2)", "[[ 3. -1.]",
                     "infinite none one"]:
        assert expected in out, (expected, out)


# ---------------------------------------------------------------- one site per book

def test_build_with_one_book(tmp_path):
    lib = library_json(REPO, [MML])
    assert list(lib["books"]) == [MML]
    out = build(REPO, tmp_path / "dist", [MML])
    data = json.loads((out / "data" / "library.json").read_text())
    assert list(data["books"]) == [MML]
    assert not (out / "data" / "exercises" / "convex-optimization").exists()
    assert (out / "data" / "exercises" / MML / "la01-matrix-basics.json").is_file()
    with pytest.raises(SystemExit):
        build(REPO, tmp_path / "bad", ["no-such-book"])


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_single_book_site_shows_that_book(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/plan")
        try:
            b.wait("document.querySelector('main .page')", timeout=20)
            assert b.js("document.title") == "Mathematics for Machine Learning"
            assert b.js("document.querySelector('[data-nav=map]').getAttribute('href')") == f"/roadmap/{MML}"
            assert not b.js("!!document.getElementById('book-switch')"), "one book: no switcher"
            b.call("Page.navigate", url=srv.url + f"/lesson/{MML}/la.systems-matrices")
            b.wait("document.querySelector('.step-kicker')", timeout=20)
            b.js(f"""(async () => {{ const u = await import('/static/util.js'); const e = await u.engine();
                e.handle('POST', '/api/books/{MML}/lessons/la.systems-matrices/progress', {{ step_index: 3 }}); return 1; }})()""")
            b.call("Page.navigate", url=srv.url + f"/lesson/{MML}/la.systems-matrices")
            b.wait("document.querySelector('.widget .readout')", timeout=20)
            assert "Ax = x₁a₁ + x₂a₂" in b.js("document.querySelector('.readout').textContent")
            b.js("""(() => { for (const [k, v] of [['x₁', 3], ['x₂', 1]]) { const i = document.querySelector(`.widget input[data-k="${k}"]`);
                i.value = v; i.dispatchEvent(new Event('input')); } })()""")
            assert "You've hit b" in b.js("document.querySelector('.readout').textContent")
            assert b.js("document.querySelectorAll('.katex-error').length") == 0
        finally:
            b.close()


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_two_book_site_has_a_switcher(tmp_path):
    out = build(REPO, tmp_path / "dist")
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/plan")
        try:
            b.wait("document.getElementById('book-switch')", timeout=20)
            b.js(f"(() => {{ const s = document.getElementById('book-switch'); s.value = '{MML}'; s.dispatchEvent(new Event('change')); }})()")
            b.wait(f"document.querySelector('[data-nav=map]').getAttribute('href') === '/roadmap/{MML}'", timeout=10)
            assert b.js("document.title") == "Mathematics for Machine Learning"
            b.call("Page.navigate", url=srv.url + "/roadmap/convex-optimization")
            b.wait("document.querySelector('.map-node')", timeout=20)
            assert b.js("document.title") == "Convex Optimization", "opening a book's page switches to that book"
            time.sleep(0.2)
            assert b.js("document.getElementById('book-switch').value") == "convex-optimization"
        finally:
            b.close()


def test_lsm_whole_product_options_are_what_they_claim():
    A = np.array([[1, 2, 0], [0, 1, 3], [2, 0, 1]]); B = np.array([[1, 0, 1], [1, 1, 0], [0, 2, 1]])
    opts = {o.id: o.text for o in q("lsm-whole-product").options}
    def parse(t):
        rows = t.split("bmatrix}")[1].rsplit("\\end", 1)[0].split("\\\\")
        return np.array([[float(v) for v in r.split("&")] for r in rows])
    assert np.array_equal(parse(opts["ab"]), A @ B) and q("lsm-whole-product").answer == "ab"
    assert np.array_equal(parse(opts["ba"]), B @ A)
    assert np.array_equal(parse(opts["hadamard"]), A * B)
    assert np.array_equal(parse(opts["transposed"]), (A @ B).T)
    A2 = np.array([[2, 0, 1], [1, 3, 0]]); B2 = np.array([[1, 2], [0, 1], [3, 0]])
    opts = {o.id: o.text for o in q("lsm-exit-whole").options}
    assert np.array_equal(parse(opts["ab"]), A2 @ B2) and q("lsm-exit-whole").answer == "ab"
    assert np.array_equal(parse(opts["transposed"]), (A2 @ B2).T) and np.array_equal(parse(opts["ba"]), B2 @ A2)


def test_lsm_defined_products_key():
    shapes = {"tall-square": ((3, 2), (3, 3)), "square-tall": ((3, 3), (3, 2)), "row-col": ((1, 3), (3, 1)),
              "col-row": ((3, 1), (1, 3)), "row-row": ((1, 3), (1, 3))}
    defined = set()
    for k, (s1, s2) in shapes.items():
        try:
            np.ones(s1) @ np.ones(s2)
            defined.add(k)
        except ValueError:
            pass
    assert set(q("lsm-defined").answer) == defined


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_typeset_theme_on_mml_and_atlas_on_convex(tmp_path):
    """Each book's site wears its own theme: Typeset (margin layout, ribbon, spread) for MML; Atlas stays for Convex."""
    for slug, expect in [(MML, "typeset"), ("convex-optimization", "atlas")]:
        out = build(REPO, tmp_path / slug, [slug])
        with StaticServer(out) as srv:
            b = Browser(srv.url + "/plan")
            try:
                b.call("Emulation.setDeviceMetricsOverride", width=1440, height=1000, deviceScaleFactor=1, mobile=False)
                b.wait("document.querySelector('main .page')", timeout=20)
                assert b.js("document.body.dataset.bookTheme") == expect
                icon = b.js("document.querySelector('link[rel=icon]').getAttribute('href')")
                assert icon == ("/static/icon-typeset.svg" if expect == "typeset" else "/static/icon.svg")
                if expect == "atlas":
                    assert b.js("getComputedStyle(document.querySelector('.rail')).flexDirection") == "column"
                    continue
                # top bar, tutor button visible in it
                assert b.js("getComputedStyle(document.querySelector('.rail')).flexDirection") == "row"
                assert b.js("getComputedStyle(document.getElementById('tutor-toggle')).display") != "none"
                # the review count stays readable: white on the crimson accent
                assert b.js("getComputedStyle(document.getElementById('due-badge')).color") == "rgb(255, 255, 255)"
                b.js(f"""(async () => {{ const u = await import('/static/util.js'); const e = await u.engine();
                    e.handle('POST', '/api/books/{MML}/lessons/la.systems-matrices/progress', {{ step_index: 6 }}); return 1; }})()""")
                b.call("Page.navigate", url=srv.url + f"/lesson/{MML}/la.systems-matrices")
                b.wait("document.querySelector('.ribbon')", timeout=20)
                b.js("[...document.querySelectorAll('[data-goto-step]')].find((x) => x.textContent === '6').click()")
                b.wait("document.querySelector('.step-kicker').textContent.includes('Step 6')", timeout=10)
                assert b.js("document.querySelectorAll('.margin .side-note:not(.side-ref)').length") == 2, "the step's notes sit in the margin"
                assert b.js("getComputedStyle(document.querySelector('.prose')).fontFamily").startswith('"STIX Two Text"')
                assert b.js("document.querySelector('.margin').getBoundingClientRect().left > document.querySelector('#step').getBoundingClientRect().right")
                b.js("[...document.querySelectorAll('[data-goto-step]')].find((x) => x.textContent === '4').click()")
                b.wait("document.querySelector('.lesson-page.spread')", timeout=10)
                assert b.js("document.querySelector('.w-figure').getBoundingClientRect().left > document.querySelector('.w-text').getBoundingClientRect().right"), "figure beside the text"
                assert not b.js("document.documentElement.scrollWidth > document.documentElement.clientWidth")
            finally:
                b.close()
