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


# ---------------------------------------------------------------- la.solving

def _is_ref(M):
    M = np.array(M, float)
    last, seen_zero = -1, False
    for r in M:
        nz = np.nonzero(r)[0]
        if not len(nz):
            seen_zero = True
            continue
        if seen_zero or nz[0] <= last:
            return False
        last = nz[0]
    return True


def test_ls_numeric_answers():
    assert q("ls-pre-wide").answer == "none-or-inf"
    A = np.array([[1, 1, 1], [0, 2, 5], [2, 5, -1]]); x = np.linalg.solve(A, [6, -4, 27])
    assert np.allclose(x, [5, 3, -2]) and q("ls-workbench-x3").answer == pytest.approx(x[2])
    x = np.linalg.solve(np.array([[1, 2, 1], [2, 5, 3], [-1, 1, 4]]), [4, 11, 9])
    assert np.allclose(x, [0, 1, 2])                                       # the worked example
    Ai = np.linalg.inv(np.array([[1, 0, 1], [0, 1, 1], [1, 1, 1]]))
    assert q("ls-inverse-entry").answer == pytest.approx(Ai[2, 2])
    x = np.linalg.solve(np.array([[1, 3, 1], [2, 1, -1], [1, -1, 2]]), [2, 0, 9])
    assert q("ls-exit-solve").answer == pytest.approx(x[0])
    Bi = np.linalg.inv(np.array([[2, 1, 0], [1, 1, 0], [0, 0, 3]]))
    assert q("ls-exit-inverse").answer == pytest.approx(Bi[1, 1])
    assert q("ls-free-count").answer == 5 - 3 and q("ls-exit-free").answer == 6 - 4


def test_ls_general_solution_examples():
    A = np.array([[1, 0, 3, -2], [0, 1, -1, 5]]); b = np.array([7, 4])
    xp, n1, n2 = np.array([7, 4, 0, 0]), np.array([3, -1, -1, 0]), np.array([-2, 5, 0, -1])
    assert np.array_equal(A @ xp, b) and not (A @ n1).any() and not (A @ n2).any()
    cands = {"xp": xp, "xp-n1": xp + n1, "n1": n1, "two-xp": 2 * xp, "combo": xp - 2 * n2}
    assert np.array_equal(cands["xp-n1"], [10, 3, -1, 0]) and np.array_equal(cands["combo"], [11, -6, 0, 2])
    assert set(q("ls-which-solve").answer) == {k for k, v in cands.items() if np.array_equal(A @ v, b)}
    R = np.array([[1, 2, 0, -1], [0, 0, 1, 4]])                             # the reading's RREF
    assert np.array_equal(R @ [3, 0, 5, 0], [3, 5]) and not (R @ [2, -1, 0, 0]).any() and not (R @ [-1, 0, 4, -1]).any()
    R = np.array([[1, 0, 2], [0, 1, -1]])                                   # the faded example
    assert np.array_equal(R @ [1, 3, 0], [1, 3]) and not (R @ [2, -1, -1]).any() and np.array_equal(R @ [3, 2, -1], [1, 3])
    R = np.array([[1, 0, -3], [0, 1, 4]])                                   # exit: general solution
    assert np.array_equal(R @ [2, -1, 0], [2, -1]) and not (R @ [-3, 4, -1]).any() and q("ls-exit-general").answer == "right"


def test_ls_ref_and_ops_keys():
    mats = {"stair": [[2, 1, 0], [0, 0, 3], [0, 0, 0]], "zero-mid": [[1, 4, 2], [0, 0, 0], [0, 1, 5]],
            "same-col": [[1, 2, 3], [0, 4, 1], [0, 5, 2]], "reduced": [[1, 0, 7], [0, 1, -2]], "identity": [[1, 0], [0, 1]]}
    assert set(q("ls-which-ref").answer) == {k for k, M in mats.items() if _is_ref(M)}
    assert set(q("ls-exit-ops").answer) == {"swap", "scale", "add"}
    assert q("ls-exit-inconsistent").answer == "none"


REF2 = (REPO / "books" / MML / "exercises" / "code" / "la02-gaussian-elimination" / "solution_reference.py").read_text()
MISTAKES2 = {
    "no row swap (zero pivot)": ("        R[[r, p]] = R[[p, r]]\n", ""),
    "only clears below (REF, not RREF)": ("            if i != r:", "            if i > r:"),
    "forgets to scale the pivot to 1": ("        R[r] = R[r] / R[r, c]\n", ""),
    "misses inconsistency": ("    if n in piv:\n        return None\n", ""),
    "minus-1 trick: +1 instead of -1": ("        N[j, k] = -1.0", "        N[j, k] = 1.0"),
    "particular: reads the wrong column": ("        xp[c] = R[row, n]", "        xp[c] = R[row, c]"),
    "inverse: no singular check": ('    if piv[:n] != list(range(n)):\n        raise ValueError("A is singular")\n', ""),
}


@pytest.mark.parametrize("label", MISTAKES2)
def test_la02_rejects_mistake(tmp_path, label):
    old, new = MISTAKES2[label]
    assert old in REF2, label
    (tmp_path / "solution.py").write_text(REF2.replace(old, new))
    r = ex.run(LIB.exercises["la02-gaussian-elimination"], tmp_path)
    assert not r.all_passed, f"tests accepted a wrong solution ({label})"


def test_la02_reference_passes_starter_fails_and_example(tmp_path):
    d = REPO / "books" / MML / "exercises" / "code" / "la02-gaussian-elimination"
    e = LIB.exercises["la02-gaussian-elimination"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    play = yaml.safe_load((d / "exercise.yaml").read_text())["playground"]
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text(REF2)
    (w / "example.py").write_text(play)
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["pivot columns: [0, 1, 2]", "particular: [3. 0. 5. 0.]", "no solution -> None", "[[ 0. -1.  1.]"]:
        assert s in out, (s, out)


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_rowops_widget_reaches_rref_with_exact_fractions(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            b.js("""(async () => { const w = await import('/static/widgets.js'); const d = document.createElement('div');
                document.body.append(d); w.mountWidget(d, 'rowops', { m: [[1, 1, 1, 6], [0, 2, 5, -4], [2, 5, -1, 27]] }); window.W = d; return 1; })()""")
            def op(kind, i, j=0, c=""):
                b.js(f"""(() => {{ const q = (s) => W.querySelector(s); q('[data-op]').value = '{kind}'; q('[data-op]').dispatchEvent(new Event('change'));
                    q('[data-i]').value = '{i}'; q('[data-j]').value = '{j}'; q('[data-c]').value = '{c}'; q('[data-apply]').click(); }})()""")
            ro = lambda: b.js("W.querySelector('.readout').textContent")
            op("add", 2, 0, "-2"); op("add", 2, 1, "-3/2")
            assert "Row-echelon form: yes" in ro() and "−21/2" in b.js("W.querySelector('table').textContent")
            op("scale", 1, 0, "1/2"); op("scale", 2, 0, "-2/21")
            op("add", 1, 2, "-5/2"); op("add", 0, 2, "-1"); op("add", 0, 1, "-1")
            assert b.js("W.querySelector('.readout').dataset.state") == "rref"
            assert "x1 = 5, x2 = 3, x3 = −2" in ro()
            op("scale", 0, 0, "0")
            assert "not allowed" in ro()
            op("add", 1, 1, "2")
            assert "two different rows" in ro()
            b.js("W.querySelector('[data-undo]').click()")
            assert "Undone" in ro() and b.js("W.querySelector('.readout').dataset.state") != "rref"
        finally:
            b.close()


# ---------------------------------------------------------------- la.vector-spaces

def _closed(member, sample, rng, trials=400):
    """Search for a violation of subspace closure among samples of the set (returns True if none found)."""
    if not member(np.zeros(3)):
        return False
    pts = [sample(rng) for _ in range(60)]
    for _ in range(trials):
        x, y = pts[rng.integers(len(pts))], pts[rng.integers(len(pts))]
        lam = rng.choice([-1.0, 0.5, 2.0, -3.7])
        if not member(x + y) or not member(lam * x):
            return False
    return True


def test_vs_subspace_keys_by_closure_search():
    rng = np.random.default_rng(1)
    close = lambda a, b: abs(a - b) < 1e-9
    sets = {
        "line": (lambda x: close(x[1], 2 * x[0]) and close(x[2], -x[0]), lambda r: (t := r.normal()) * np.array([1, 2, -1])),
        "plane0": (lambda x: close(x[0] - x[1] + 4 * x[2], 0), lambda r: np.array([(a := r.normal()) - 4 * (b := r.normal()), a, b])),
        "plane1": (lambda x: close(x[0] + x[1], 1), lambda r: np.array([(a := r.normal()), 1 - a, r.normal()])),
        "square": (lambda x: close(x[0], x[1] ** 2) and close(x[2], 0), lambda r: np.array([(s := r.normal()) ** 2, s, 0.0])),
        "integer": (lambda x: close(x[2], round(x[2])), lambda r: np.array([r.normal(), r.normal(), float(r.integers(-3, 4))])),
        "twoparam": (lambda x: close(x[0], x[1] + x[2]), lambda r: np.array([(a := r.normal()) + (b := r.normal()), a, b])),
    }
    found = {k for k, (m, s) in sets.items() if _closed(m, s, rng)}
    assert found == set(q("vs-which-subspaces").answer)
    exit_sets = {
        "plane": (lambda x: close(2 * x[0] - x[2], 0), lambda r: np.array([(a := r.normal()), r.normal(), 2 * a])),
        "product": (lambda x: close(x[0] * x[1], 0), lambda r: np.array([0.0, r.normal(), r.normal()]) if r.random() < .5 else np.array([r.normal(), 0.0, r.normal()])),
        "zero": (lambda x: np.allclose(x, 0), lambda r: np.zeros(3)),
        "shifted": (lambda x: close(x[0], x[1]) and close(x[2], 1), lambda r: np.array([(t := r.normal()), t, 1.0])),
    }
    found = {k for k, (m, s) in exit_sets.items() if _closed(m, s, rng)}
    assert found == set(q("vs-exit-subspaces").answer)
    assert q("vs-pre-plane").answer == "not" and not close(2 * 1 + 0 + 0, 1)


def test_vs_groups_keys():
    key = set(q("vs-which-groups").answer)
    assert (1 + 1) % 2 == 0 and "odd" not in key                       # odd + odd is even: closure fails
    assert np.linalg.matrix_rank(np.zeros((2, 2))) < 2 and "all-matrices" not in key
    A, B = np.array([[1, 1], [0, 1]]), np.array([[1, 0], [1, 1]])
    assert not np.array_equal(A @ B, B @ A)                              # GL(2) is not Abelian
    assert key == {"even", "rationals", "invertible"} and q("vs-exit-group").answer == "inverse"


def test_vs_independence_and_combinations():
    rk = lambda vs: np.linalg.matrix_rank(np.array(vs, float).T)
    sets = {"par": [(1, 2), (2, 4)], "plane": [(1, 0, 0), (0, 1, 0), (1, 1, 0)], "cycle": [(1, 1, 0), (0, 1, 1), (1, 0, 1)],
            "zero": [(1, 2, 3), (0, 0, 0), (4, 5, 6)], "three2d": [(1, 0), (0, 1), (1, 1)]}
    assert set(q("vs-exit-independent").answer) == {k for k, v in sets.items() if rk(v) == len(v)}
    a, b = np.linalg.solve(np.array([[1, 3], [2, 1]]), [5, 5])
    assert q("vs-widget-a").answer == pytest.approx(a) and b == pytest.approx(1)
    x = np.linalg.solve(np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1]]), [3, 5, 4])
    assert q("vs-combination").answer == pytest.approx(x[1])
    x = np.linalg.solve(np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]]).T, [1, -1, 4])
    assert q("vs-exit-coefficient").answer == pytest.approx(x[2])
    x1, x2, x3 = np.array([1, 0, 2]), np.array([2, 1, 3]), np.array([0, 1, -1])
    assert np.array_equal(x2 - 2 * x1, x3) and rk([x1, x2, x3]) == 2      # the faded example
    vs = [np.array(v) for v in [(1, 2, 1), (2, 4, 2), (0, 1, 1), (1, 3, 2)]]
    piv = [j for j in range(4) if rk(vs[: j + 1]) > (rk(vs[:j]) if j else 0)]
    assert {f"v{j + 1}" for j in piv} == set(q("vs-exit-pivots").answer)


REF3 = (REPO / "books" / MML / "exercises" / "code" / "la03-independence" / "solution_reference.py").read_text()
MISTAKES3 = {
    "vectors as rows instead of columns": ("return np.column_stack([np.asarray(v, dtype=float) for v in vectors])",
                                           "return np.vstack([np.asarray(v, dtype=float) for v in vectors])"),
    "independent if any pivot": ("return len(pivot_columns(vectors, tol)) == len(vectors)", "return len(pivot_columns(vectors, tol)) > 0"),
    "coefficients: no span check": ("    if k in piv:\n        return None\n", ""),
    "dependency: returns zero vector": ("    lam[j] = -1.0\n", ""),
    "dependency: never None": ("    if not free:\n        return None\n", "    if not free:\n        return np.zeros(X.shape[1])\n"),
    "no row swaps": ("        R[[r, p]] = R[[p, r]]\n", ""),
}


@pytest.mark.parametrize("label", MISTAKES3)
def test_la03_rejects_mistake(tmp_path, label):
    old, new = MISTAKES3[label]
    assert old in REF3, label
    (tmp_path / "solution.py").write_text(REF3.replace(old, new))
    r = ex.run(LIB.exercises["la03-independence"], tmp_path)
    assert not r.all_passed, f"tests accepted a wrong solution ({label})"


def test_la03_reference_starter_and_example(tmp_path):
    d = REPO / "books" / MML / "exercises" / "code" / "la03-independence"
    e = LIB.exercises["la03-independence"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text(REF3)
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["pivot columns: [0, 2]", "independent? False True", "coefficients of (1,-1,4): [ 3.  1. -2.]", "(2,2)? None"]:
        assert s in out, (s, out)


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_span2_widget(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            b.js("""(async () => { const w = await import('/static/widgets.js'); const d = document.createElement('div');
                document.body.append(d); w.mountWidget(d, 'span2', { v1: [1, 2], v2: [3, 1], v3: [5, 5] }); window.W = d; return 1; })()""")
            a, bb = (float(v) for v in b.js("W.querySelector('.readout').dataset.coeffs").split(","))
            assert a == pytest.approx(2) and bb == pytest.approx(1)
            assert "span the whole plane" in b.js("W.querySelector('.readout').textContent")
            b.js("""(async () => { const w = await import('/static/widgets.js'); W.innerHTML = '';
                w.mountWidget(W, 'span2', { v1: [1, 2], v2: [2, 4], v3: [3, 6] }); return 1; })()""")
            assert "same line" in b.js("W.querySelector('.readout').textContent") and "v₃ is on it" in b.js("W.querySelector('.readout').textContent")
        finally:
            b.close()


# ---------------------------------------------------------------- la.basis-rank

def test_br_answer_keys():
    rk = lambda M: np.linalg.matrix_rank(np.array(M, float))
    cands = {"std": [(1, 0, 0), (0, 1, 0), (0, 0, 1)], "tri": [(1, 0, 0), (1, 1, 0), (1, 1, 1)], "nine": [(1, 2, 3), (4, 5, 6), (7, 8, 9)],
             "two": [(1, 0, 0), (0, 1, 0)], "four": [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]}
    assert set(q("br-which-bases").answer) == {k for k, v in cands.items() if len(v) == 3 and rk(np.array(v).T) == 3}
    assert q("br-pre-basis").answer == "not" and rk([(1, 0, 0), (0, 1, 0), (1, 1, 0)]) == 2
    ys = np.array([(1, 1, 0, 2), (2, 1, 1, 3), (0, 1, -1, 1), (3, 2, 1, 5)]).T
    assert q("br-dim-span").answer == rk(ys)
    W = [[1, 2, 0, 3], [2, 4, 1, 7], [3, 6, 1, 10]]
    assert q("br-widget-rank").answer == rk(W)
    assert q("br-exit-rank").answer == rk([[1, 2, 1, 0], [2, 4, 0, 2], [1, 2, -1, 2]])
    assert q("br-exit-nullity").answer == 7 - 3
    E2 = np.array([[1, 0, 2], [0, 1, -1], [1, 1, 1]])
    ok = {k for k, b in {"b123": (1, 2, 3), "b124": (1, 2, 4), "b000": (0, 0, 0)}.items() if rk(np.column_stack([E2, b])) == rk(E2)}
    assert ok == set(q("br-exit-solvable").answer)
    U, Wm = np.array([(1, 0, 0), (0, 1, 0)]).T, np.array([(0, 1, 0), (0, 0, 1)]).T
    assert q("br-exit-intersection").answer == rk(U) + rk(Wm) - rk(np.hstack([U, Wm]))
    assert set(q("br-rank-facts").answer) == {"transpose", "bound", "kernel", "square"} and q("br-exit-basis").answer == "right"


def test_br_worked_and_intersection_examples():
    rk = lambda M: np.linalg.matrix_rank(np.array(M, float))
    xs = np.array([(1, 2, 0, 1), (2, 4, 0, 2), (0, 1, 1, 0), (1, 3, 1, 1), (0, 0, 1, 1)]).T
    piv = [j for j in range(5) if rk(xs[:, : j + 1]) > (rk(xs[:, :j]) if j else 0)]
    assert piv == [0, 2, 4] and rk(xs) == 3
    A = np.array([[1, 1, 2], [2, 1, 3], [3, 2, 5]])                         # the faded example
    assert rk(A) == 2 and rk(np.column_stack([A, (1, 2, 3)])) == 2 and rk(np.column_stack([A, (1, 2, 4)])) == 3
    assert np.array_equal(A @ [1, 0, 0], [1, 2, 3]) and not (A @ [1, 1, -1]).any()
    U, Wm = np.array([(1, 0, 1), (0, 1, 1)]).T, np.array([(1, 1, 0), (0, 0, 1)]).T   # the reading's intersection
    assert rk(U) + rk(Wm) - rk(np.hstack([U, Wm])) == 1
    v = np.array([1, 1, 2])
    assert rk(np.column_stack([U, v])) == 2 and rk(np.column_stack([Wm, v])) == 2


REF4 = (REPO / "books" / MML / "exercises" / "code" / "la04-basis-rank" / "solution_reference.py").read_text()
MISTAKES4 = {
    "column basis from the reduced form": ("    return A[:, _rref(A, tol)[1]]", "    R, piv = _rref(A, tol)\n    return R[:, piv]"),
    "row basis uses columns": ("    return R[: len(piv)].T.copy()", "    return np.asarray(A, dtype=float)[:, piv]"),
    "null space: +1 for the free variable": ("        N[j, k] = -1.0", "        N[j, k] = 1.0"),
    "solvable: ignores b": ("    return rank(A, tol) == rank(np.column_stack([A, np.asarray(b, dtype=float)]), tol)", "    return True"),
    "intersection: wrong half of the null vector": ("    V = U @ N[: U.shape[1]]", "    V = U @ N[-U.shape[1]:]"),
    "intersection: keeps dependent vectors": ("    return column_space_basis(V, tol)", "    return V"),
}


@pytest.mark.parametrize("label", MISTAKES4)
def test_la04_rejects_mistake(tmp_path, label):
    old, new = MISTAKES4[label]
    assert old in REF4, label
    (tmp_path / "solution.py").write_text(REF4.replace(old, new))
    r = ex.run(LIB.exercises["la04-basis-rank"], tmp_path)
    assert not r.all_passed, f"tests accepted a wrong solution ({label})"


def test_la04_reference_starter_and_example(tmp_path):
    d = REPO / "books" / MML / "exercises" / "code" / "la04-basis-rank"
    e = LIB.exercises["la04-basis-rank"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text(REF4)
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["rank: 2", "null-space basis shape: (4, 2)", "solvable? True False", "intersection basis:"]:
        assert s in out, (s, out)


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_rowops_reports_rank(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            b.js("""(async () => { const w = await import('/static/widgets.js'); const d = document.createElement('div');
                document.body.append(d); w.mountWidget(d, 'rowops', { m: [[1, 2, 0, 3], [2, 4, 1, 7], [3, 6, 1, 10]], aug: false }); window.W = d; return 1; })()""")
            def op(kind, i, j=0, c=""):
                b.js(f"""(() => {{ const q = (s) => W.querySelector(s); q('[data-op]').value = '{kind}'; q('[data-op]').dispatchEvent(new Event('change'));
                    q('[data-i]').value = '{i}'; q('[data-j]').value = '{j}'; q('[data-c]').value = '{c}'; q('[data-apply]').click(); }})()""")
            op("add", 1, 0, "-2"); op("add", 2, 0, "-3"); op("add", 2, 1, "-1")
            assert "2 pivots, so the rank is 2" in b.js("W.querySelector('.readout').textContent")
        finally:
            b.close()


# ---------------------------------------------------------------- la.linear-maps

def test_lm_answer_keys():
    B = np.array([[1, 1], [1, -1]]).T
    assert np.allclose(np.linalg.solve(B, [5, 1]), [3, 2]) and q("lm-coords").answer == "right"
    assert np.allclose(np.linalg.solve(B, [4, 0]), [2, 2]) and q("lm-exit-coords").answer == "right"
    phi = lambda x: np.array([2 * x[0] - x[2], x[0] + x[1] + x[2]])
    A = np.column_stack([phi(e) for e in np.eye(3)])
    assert np.array_equal(A, [[2, 0, -1], [1, 1, 1]]) and np.array_equal(A @ [1, 1, 1], [1, 3])
    assert np.array_equal(np.array([[2, -1], [1, 3]]) @ [1, 1], [1, 4]) and q("lm-widget").answer == "right"
    S = np.array([[1, 1], [1, -1]])
    assert np.allclose(np.linalg.inv(S) @ np.array([[3, 1], [1, 3]]) @ S, np.diag([4, 2])) and q("lm-faded-change").answer == "right"
    R, D = np.array([[0, -1], [1, 0]]), np.array([[2, 0], [0, 1]])
    assert np.array_equal(D @ R, [[0, -2], [1, 0]]) and np.array_equal(R @ D, [[0, -1], [2, 0]]) and q("lm-compose").answer == "right"
    S2 = np.array([[1, 1], [0, 1]])
    assert np.allclose(np.linalg.inv(S2) @ np.array([[2, 1], [0, 1]]) @ S2, [[2, 2], [0, 1]])
    assert np.array_equal(np.array([[2, 1], [0, 1]]) @ S2, [[2, 3], [0, 1]]) and q("lm-exit-change").answer == "right"
    psi = lambda x: np.array([x[0] + x[1], x[0] - x[1], 2 * x[1]])
    assert np.array_equal(np.column_stack([psi(e) for e in np.eye(2)]), [[1, 1], [1, -1], [0, 2]]) and q("lm-exit-matrix").answer == "right"
    assert q("lm-exit-iso").answer == 6 and q("lm-pre-shift").answer == "no-zero"
    assert set(q("lm-which-linear").answer) == {"mix", "deriv"} and set(q("lm-exit-linear").answer) == {"a", "d"}


# ---------------------------------------------------------------- la.kernel-image-affine

def test_ki_answer_keys():
    rk = lambda M: np.linalg.matrix_rank(np.array(M, float))
    A = np.array([[1, 2, 1, 0], [2, 4, 3, 1]])
    assert rk(A) == 2 and not (A @ [2, -1, 0, 0]).any() and not (A @ [-1, 0, 1, -1]).any()
    assert rk(np.array([[2, -1, 0, 0], [-1, 0, 1, -1]])) == 2 and rk(A[:, [0, 2]]) == 2
    F = np.array([[1, 1, 0], [0, 1, 1], [1, 2, 1]])
    assert rk(F) == 2 and not (F @ [1, -1, 1]).any() and (F @ [-1, 1, 0]).any() and q("ki-faded-kernel").answer == "right"
    M = np.array([[1, 2], [2, 4]])
    assert rk(M) == 1 and not (M @ [2, -1]).any() and q("ki-widget").answer == "right"
    assert q("ki-nullity").answer == 5 - 2 and q("ki-exit-nullity").answer == 7 - 4
    K = np.array([[1, 1, 0], [0, 0, 1]])
    assert not (K @ [1, -1, 0]).any() and rk(K) == 2 and q("ki-exit-kernel").answer == "right"
    x0, d = np.array([1, 2, 0]), np.array([1, -1, 3])
    on = {k for k, p in {"p3": (3, 0, 6), "p0": (0, 0, 0), "x0": (1, 2, 0), "miss": (2, 1, 2)}.items()
          if rk(np.column_stack([d, np.array(p) - x0])) == 1 or not (np.array(p) - x0).any()}
    assert on == set(q("ki-affine-line").answer)
    assert set(q("ki-exit-props").answer) == {"surj", "inf", "always"} and q("ki-exit-affine").answer == "right"
    subs = {"zero-line": True, "one-line": False, "shifted": (1 + 1) == 0, "span": True}
    assert {k for k, v in subs.items() if v} == set(q("ki-exit-subspace").answer) and q("ki-pre").answer == "never"


MMLEX = REPO / "books" / MML / "exercises" / "code"
REF5 = (MMLEX / "la05-linear-maps" / "solution_reference.py").read_text()
REF6 = (MMLEX / "la06-kernel-image" / "solution_reference.py").read_text()
MISTAKES56 = {
    ("la05-linear-maps", "matrix from rows"): ("    return np.column_stack([np.asarray(phi(np.eye(n)[:, j]), dtype=float) for j in range(n)])",
                                               "    return np.vstack([np.asarray(phi(np.eye(n)[:, j]), dtype=float) for j in range(n)])"),
    ("la05-linear-maps", "coordinates: B times x"): ("    return np.linalg.solve(np.asarray(B, dtype=float), np.asarray(x, dtype=float))",
                                                   "    return np.asarray(B, dtype=float) @ np.asarray(x, dtype=float)"),
    ("la05-linear-maps", "basis change: forgets T inverse"): ("    return np.linalg.solve(np.asarray(T, dtype=float), np.asarray(A, dtype=float) @ np.asarray(S, dtype=float))",
                                                             "    return np.asarray(A, dtype=float) @ np.asarray(S, dtype=float)"),
    ("la05-linear-maps", "basis change: S and T roles swapped"): ("    return np.linalg.solve(np.asarray(T, dtype=float), np.asarray(A, dtype=float) @ np.asarray(S, dtype=float))",
                                                                 "    return np.linalg.solve(np.asarray(S, dtype=float).T, (np.asarray(A, dtype=float) @ np.asarray(T, dtype=float)).T).T if np.shape(A)[0] == np.shape(A)[1] else np.asarray(A) @ np.asarray(S)"),
    ("la05-linear-maps", "compose: wrong order"): ("    return np.asarray(A_psi, dtype=float) @ np.asarray(A_phi, dtype=float)",
                                                  "    return np.asarray(A_phi, dtype=float) @ np.asarray(A_psi, dtype=float) if np.shape(A_phi)[0] == np.shape(A_psi)[1] else np.asarray(A_psi) @ np.asarray(A_phi)"),
    ("la05-linear-maps", "linearity: only checks scaling"): ("        if not np.allclose(phi(lam * x + psi * y), lam * np.asarray(phi(x)) + psi * np.asarray(phi(y))):",
                                                            "        if not np.allclose(phi(lam * x), lam * np.asarray(phi(x))):"),
    ("la06-kernel-image", "kernel: +1 for the free variable"): ("        N[j, k] = -1.0", "        N[j, k] = 1.0"),
    ("la06-kernel-image", "image from the reduced form"): ("    return A[:, _rref(A, tol)[1]]", "    R, piv = _rref(A, tol)\n    return R[:, piv]"),
    ("la06-kernel-image", "surjective compares with n"): ("    return _rank(A, tol) == A.shape[0]", "    return _rank(A, tol) == A.shape[1]"),
    ("la06-kernel-image", "affine: never reports no solution"): ("    if n in piv:\n        return None\n", ""),
    ("la06-kernel-image", "in_affine: ignores the support point"): ("    d = np.asarray(y, dtype=float) - np.asarray(x0, dtype=float)",
                                                                   "    d = np.asarray(y, dtype=float)"),
}


@pytest.mark.parametrize("key", MISTAKES56, ids=[f"{e}:{l}" for e, l in MISTAKES56])
def test_la05_la06_reject_mistakes(tmp_path, key):
    ex_id, label = key
    ref = REF5 if ex_id.startswith("la05") else REF6
    old, new = MISTAKES56[key]
    assert old in ref, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    assert not ex.run(LIB.exercises[ex_id], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


@pytest.mark.parametrize("ex_id,expect", [
    ("la05-linear-maps", ["[[ 2.  0. -1.]", "coordinates of (5, 1) in B: [3. 2.]", "linear? True False"]),
    ("la06-kernel-image", ["dim ker = 2  dim Im = 2  sum = 4", "injective? False  surjective? True", "direction dim: 2", "no solution: None"]),
])
def test_la05_la06_reference_starter_and_example(tmp_path, ex_id, expect):
    d, e = MMLEX / ex_id, LIB.exercises[ex_id]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in expect:
        assert s in out, (s, out)


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_linmap2_widget(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            def mount(m):
                return b.js(f"""(async () => {{ const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                    const d = document.createElement('div'); document.body.append(d);
                    w.mountWidget(d, 'linmap2', {{ m: {m}, x: [1, 1] }}); const r = d.querySelector('.readout');
                    return r.dataset.rank + '|' + r.textContent; }})()""")
            rank, text = mount("[[2, -1], [1, 3]]").split("|", 1)
            assert rank == "2" and "Ax = (1, 4)" in text and "bijective" in text
            rank, text = mount("[[1, 2], [2, 4]]").split("|", 1)
            assert rank == "1" and "Ax = (3, 6)" in text and "(−2, 1)" in text
            assert mount("[[0, 0], [0, 0]]").startswith("0|")
        finally:
            b.close()


def test_one_book_site_has_its_look_before_any_script_runs(tmp_path):
    """No flash of the convex (Atlas) look: a one-book build writes the theme, icon, fonts, title and brand into index.html."""
    html = (build(REPO, tmp_path / "mml", [MML]) / "index.html").read_text()
    assert '<body data-book-theme="typeset">' in html
    assert 'rel="icon" type="image/svg+xml" href="/static/icon-typeset.svg"' in html and "STIX+Two+Text" in html
    assert "<title>Mathematics for Machine Learning</title>" in html
    brand = html.split('<a class="brand"')[1].split("</a>")[0]
    assert "icon-typeset.svg" in brand and "<polygon" not in brand, "the convex gradient mark is gone"
    assert (tmp_path / "mml" / "favicon.ico").read_bytes() == (REPO / "src/studyengine/web/static/icon-typeset.svg").read_bytes()
    cvx = (build(REPO, tmp_path / "cvx", ["convex-optimization"]) / "index.html").read_text()
    assert "<body>" in cvx and "<polygon" in cvx and "data-book-theme=" not in cvx.split("<body")[1].split(">")[0]
    both = (build(REPO, tmp_path / "both") / "index.html").read_text()
    assert "<body>" in both and "textbook-study-theme" in both, "multi-book: the remembered theme is applied before paint"


# ---------------------------------------------------------------- ag.norms-inner

def _opt_vectors(qid):
    """Parse options written as "$(a, b, ...)$" into numpy vectors."""
    import re
    out = {}
    for o in q(qid).options:
        m = re.search(r"\(([-0-9., ]+)\)", o.text)
        out[o.id] = np.array([float(t) for t in m.group(1).split(",")])
    return out


def _norm_violations(f, rng, n=4000):
    """Search for a counterexample to each norm rule; return the set of rules that fail."""
    bad = set()
    pts = rng.normal(size=(n, 2)) * rng.choice([0.1, 1, 10], size=(n, 1))
    pts = np.vstack([pts, np.eye(2), -np.eye(2)])
    for i in range(len(pts) - 1):
        x, y, lam = pts[i], pts[i + 1], rng.normal() * 3
        if f(x) < -1e-12 or (np.any(x) and abs(f(x)) < 1e-12):
            bad.add("positive")
        if abs(f(lam * x) - abs(lam) * f(x)) > 1e-9 * (1 + abs(f(x))):
            bad.add("homogeneous")
        if f(x + y) > f(x) + f(y) + 1e-9:
            bad.add("triangle")
    return bad


def test_ni_answer_keys():
    rng = np.random.default_rng(3)
    assert np.linalg.norm([2, -3, 6]) == q("ni-l2").answer and np.abs([2, -3, 6]).sum() == 11
    fs = {"double": lambda x: 2 * np.linalg.norm(x), "sum": lambda x: x[0] + x[1], "first": lambda x: abs(x[0]),
          "square": lambda x: x @ x, "mix": lambda x: abs(x[0]) + 3 * abs(x[1])}
    assert {k for k, f in fs.items() if not _norm_violations(f, rng)} == set(q("ni-which-norms").answer)
    A = np.array([[2, 1], [1, 1]])
    assert np.linalg.eigvalsh(A).min() > 0
    for x in rng.normal(size=(50, 2)):
        assert np.isclose(x @ A @ x, x[0] ** 2 + (x[0] + x[1]) ** 2)
    F = np.array([[1, 2], [2, 3]])
    vals = {k: v @ F @ v for k, v in _opt_vectors("ni-faded-witness").items()}
    assert {k for k, v in vals.items() if v <= 0} == {q("ni-faded-witness").answer} and vals["right"] == -1
    for x in rng.normal(size=(50, 2)):
        assert np.isclose(x @ F @ x, (x[0] + 2 * x[1]) ** 2 - x[1] ** 2)
    N = np.array([[1, 1], [0, 1]])
    assert np.linalg.eigvalsh((N + N.T) / 2).min() > 0 and N[0, 1] != N[1, 0] and q("ni-nonsym").answer == "no-sym"
    d = np.array([2, 1]) - np.array([1, -1])
    assert d @ A @ d == q("ni-distance").answer and d @ d == 5
    ang = lambda x, y, M=np.eye(2): np.degrees(np.arccos(x @ M @ y / np.sqrt((x @ M @ x) * (y @ M @ y))))
    assert np.isclose(ang(np.array([1, 0, 1]), np.array([0, 1, 1]), np.eye(3)), q("ni-angle").answer)
    D3 = np.diag([1, 3])
    assert np.isclose(ang(np.array([1, 1]), np.array([-1, 1]), D3), 60)          # the widget task's claim
    assert np.isclose(ang(np.array([1, 1]), np.array([-1, 1])), 90)
    orth = {k for k, v in _opt_vectors("ni-widget").items() if abs(np.array([1, 1]) @ D3 @ v) < 1e-12}
    assert orth == set(q("ni-widget").answer)
    assert np.sqrt(3) > 1.5 and 2 ** 2 >= 1 * 3, "the widget's a12 slider reaches a non-inner-product"
    s = 1 / np.sqrt(2)
    Ms = {"perm": [[0, 1], [1, 0]], "rot": [[s, s], [-s, s]], "unnorm": [[1, 1], [-1, 1]], "stretch": [[2, 0], [0, .5]], "refl": [[1, 0], [0, -1]]}
    assert {k for k, M in Ms.items() if np.allclose(np.array(M).T @ np.array(M), np.eye(2))} == set(q("ni-orth-matrix").answer)
    assert np.linalg.norm([4, -1, -2, 2]) == q("ni-exit-l2").answer
    E = np.array([[1, -1], [-1, 3]])
    assert np.linalg.eigvalsh(E).min() > 0 and q("ni-exit-inner").answer == "inner"
    for x in rng.normal(size=(50, 2)):
        assert np.isclose(x @ E @ x, (x[0] - x[1]) ** 2 + 2 * x[1] ** 2)
    assert np.isclose(ang(np.array([1, 0]), np.array([-1, 1])), q("ni-exit-angle").answer)
    G = np.array([[2, 1], [1, 3]])
    d = np.array([1, 2]) - np.array([0, 1])
    assert d @ G @ d == 7 and d @ d == 2 and q("ni-exit-distance").answer == "right"
    assert set(q("ni-exit-facts").answer) == {"depends", "zero", "inverse"} and q("ni-pre-orth").answer == "measure"
    # the lesson's claim that the Manhattan norm comes from no inner product: it breaks the parallelogram law
    x, y = np.array([1, 0]), np.array([0, 1])
    n1 = lambda v: np.abs(v).sum()
    assert n1(x + y) ** 2 + n1(x - y) ** 2 != 2 * n1(x) ** 2 + 2 * n1(y) ** 2
    # Cauchy-Schwarz exercise: (sum a)^2 <= n sum a^2
    for _ in range(200):
        a = rng.normal(size=int(rng.integers(1, 9)))
        assert a.sum() ** 2 <= len(a) * (a @ a) + 1e-12


# ---------------------------------------------------------------- ag.orthogonality

def test_or_answer_keys():
    b1, b2 = np.array([0.6, 0.8]), np.array([-0.8, 0.6])
    assert np.allclose([np.array([3, 4]) @ b1, np.array([3, 4]) @ b2], [5, 0]) and q("or-pre-coords").answer == "right"
    s = 1 / np.sqrt(2)
    sets = {"a": [[s, s], [s, -s]], "b": [[1, 1], [1, -1]], "c": [[.6, .8], [.8, .6]], "d": [[1, 0, 0], [0, .6, .8], [0, -.8, .6]], "e": [[1, 0, 0], [0, 1, 0]]}
    onb = {k for k, v in sets.items() if (B := np.array(v, float).T).shape[0] == B.shape[1] and np.allclose(B.T @ B, np.eye(B.shape[1]))}
    assert onb == set(q("or-which-onb").answer)
    B = np.array([[1, 2, 2], [2, 1, -2], [2, -2, 1]]).T / 3
    assert np.allclose(B.T @ B, np.eye(3)) and np.allclose(B.T @ [0, 3, 3], [4, -1, -1]) and q("or-faded-coords").answer == "right"
    assert not np.allclose(B.T @ [0, 3, 3], [0, 3, 3]), "coordinates differ from the entries"
    O = np.array([[1, 1, 0], [1, -1, 1], [-1, 1, 2]]).T
    G = O.T @ O
    assert np.allclose(G, np.diag(np.diag(G)))
    alpha = (O.T @ [3, 1, 4]) / np.diag(G)
    assert np.allclose(alpha, [2, 2, 1]) and np.allclose(O @ alpha, [3, 1, 4]) and alpha[1] == q("or-orth-coef").answer
    W = np.array([[1, 1, 1], [1, 0, -1]])
    assert not (W @ [1, -2, 1]).any() and np.linalg.matrix_rank(W) == 2
    U = np.array([[1, 0, 2, 0], [0, 1, 0, -1]])
    assert 4 - np.linalg.matrix_rank(U) == q("or-comp-dim").answer
    members = {"a": [-2, 0, 1, 0], "b": [0, 1, 0, 1], "c": [2, 0, -1, 1], "d": [1, 0, 2, 0], "z": [0, 0, 0, 0]}
    assert {k for k, v in members.items() if not (U @ v).any()} == set(q("or-comp-members").answer)
    t = np.linspace(-np.pi, np.pi, 400001)
    integ = lambda y: np.trapezoid(y, t)
    pairs = {"one-x": t, "x-sin": t * np.sin(t), "s1s2": np.sin(t) * np.sin(2 * t), "one-x2": t * t, "c1c2": np.cos(t) * np.cos(2 * t)}
    vals = {k: integ(y) for k, y in pairs.items()}
    assert {k for k, v in vals.items() if abs(v) < 1e-6} == set(q("or-fn-pairs").answer)
    assert np.isclose(vals["x-sin"], 2 * np.pi) and np.isclose(vals["one-x2"], 2 * np.pi ** 3 / 3)
    assert np.isclose(integ(np.sin(t) * np.cos(t)), 0, atol=1e-9)
    for j in range(4):                                          # 1, cos x, cos 2x, cos 3x pairwise orthogonal
        for k in range(j + 1, 4):
            assert abs(integ(np.cos(j * t) * np.cos(k * t))) < 1e-6
    x = np.array([1, 2])
    assert np.allclose([x @ b1, x @ b2], [2.2, 0.4]) and np.allclose(2.2 * b1 + 0.4 * b2, x) and q("or-exit-coords").answer == "right"
    u = np.array([1, 2, -1])
    ex_m = {"a": [1, 0, 1], "b": [2, -1, 0], "c": [1, 1, 1], "d": [0, 1, 2]}
    assert {k for k, v in ex_m.items() if u @ v == 0} == set(q("or-exit-members").answer)
    assert q("or-exit-dim").answer == 7 - 3 and q("or-exit-odd").answer == "ortho"
    s1 = np.linspace(-1, 1, 200001)
    assert abs(np.trapezoid(s1 ** 3, s1)) < 1e-12
    assert set(q("or-exit-facts").answer) == {"cap", "normal"}


MISTAKES_AG = {
    ("ag01-inner-products", "angle without clipping"): (
        "    return float(np.arccos(np.clip(c, -1.0, 1.0)))", "    return float(np.arccos(c))"),
    ("ag01-inner-products", "angle in degrees"): (
        "    return float(np.arccos(np.clip(c, -1.0, 1.0)))", "    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))"),
    ("ag01-inner-products", "norm without square root"): (
        "    return float(np.sqrt(inner(x, x, A)))", "    return float(inner(x, x, A))"),
    ("ag01-inner-products", "inner ignores A"): (
        "    return float(x @ _A(A, len(x)) @ y)", "    return float(x @ y)"),
    ("ag01-inner-products", "positive diagonal only"): (
        "        for i in range(k + 1, n):\n            U[i] -= U[i, k] / U[k, k] * U[k]\n", ""),
    ("ag01-inner-products", "no symmetry check"): (
        "    if not np.allclose(A, A.T, atol=tol, rtol=0):\n        return False\n", ""),
    ("ag01-inner-products", "orthogonal matrix need not be square"): (
        "    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:\n        return False\n    return bool(np.allclose(Q.T @ Q, np.eye(len(Q)), atol=tol, rtol=0))",
        "    return bool(np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=tol, rtol=0))"),
    ("ag01-inner-products", "orthogonal columns are enough"): (
        "    return bool(np.allclose(Q.T @ Q, np.eye(len(Q)), atol=tol, rtol=0))",
        "    G = Q.T @ Q\n    return bool(np.allclose(G - np.diag(np.diag(G)), 0, atol=tol))"),
    ("ag01-inner-products", "norm1 without absolute values"): (
        "    return float(np.sum(np.abs(np.asarray(x, dtype=float))))", "    return float(np.sum(np.asarray(x, dtype=float)))"),
    ("ag02-orthonormal", "orthogonal coordinates without dividing"): (
        '    return (B.T @ M @ x) / np.einsum("ij,ij->j", B, M @ B)', "    return B.T @ M @ x"),
    ("ag02-orthonormal", "orthonormal = orthogonal"): (
        "    return bool(np.allclose(G, np.eye(B.shape[1]), atol=tol, rtol=0))",
        "    return bool(np.allclose(G - np.diag(np.diag(G)), 0, atol=tol))"),
    ("ag02-orthonormal", "normalize with the dot product"): (
        '    return B / np.sqrt(np.einsum("ij,ij->j", B, M @ B))', '    return B / np.sqrt(np.einsum("ij,ij->j", B, B))'),
    ("ag02-orthonormal", "onb coordinates ignore A"): ("    return B.T @ _A(A, len(x)) @ x", "    return B.T @ x"),
    ("ag02-orthonormal", "kernel of U instead of U^T"): (
        "    R, piv = _rref(U.T, tol)\n    D = U.shape[0]", "    R, piv = _rref(U, tol)\n    D = U.shape[1]"),
    ("ag02-orthonormal", "Simpson without h/3"): ("    return float(h / 3 * (", "    return float(("),
    ("ag02-orthonormal", "trapezoid rule"): (
        "    return float(h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum()))",
        "    return float(h * (f[0] / 2 + f[-1] / 2 + f[1:-1].sum()))"),
    ("ag02-orthonormal", "ignores the interval"): ("    x = np.linspace(a, b, n + 1)", "    x = np.linspace(-np.pi, np.pi, n + 1)"),
}


@pytest.mark.parametrize("key", MISTAKES_AG, ids=[f"{e}:{l}" for e, l in MISTAKES_AG])
def test_ag01_ag02_reject_mistakes(tmp_path, key):
    ex_id, label = key
    ref = (MMLEX / ex_id / "solution_reference.py").read_text()
    old, new = MISTAKES_AG[key]
    assert ref.count(old) == 1, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    assert not ex.run(LIB.exercises[ex_id], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


@pytest.mark.parametrize("ex_id,expect", [
    ("ag01-inner-products", ["dot: 1.0  with A: 2.0", "lengths of (3, -4): 7.0 5.0", "d(x, y)^2 with A: 10.0",
                             "inner products? True False", "orthogonal? True False"]),
    ("ag02-orthonormal", ["coordinates of (0, 3, 3): [ 4. -1. -1.]", "orthonormal? False  coordinates of (3, 1, 4): [2. 2. 1.]",
                          "normalized: True", "U-perp has 1 basis vector(s); first is [ 1. -2.  1.]",
                          "<sin, cos> on [-pi, pi]: 0.0", "<x, sin x> on [-pi, pi]: 6.283185  2*pi = 6.283185"]),
])
def test_ag01_ag02_reference_starter_and_example(tmp_path, ex_id, expect):
    d, e = MMLEX / ex_id, LIB.exercises[ex_id]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in expect:
        assert s in out, (s, out)
    assert "angle (degrees): 60" in out if ex_id.startswith("ag01") else True


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_inner2_and_fninner_widgets(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            def mount(name, params):
                return b.js(f"""(async () => {{ const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                    const d = document.createElement('div'); document.body.append(d);
                    w.mountWidget(d, '{name}', {json.dumps(params)}); const r = d.querySelector('.readout');
                    return {{ ...r.dataset, text: r.textContent }}; }})()""")
            r = mount("inner2", {"a": [[1, 0], [0, 3]], "x": [1, 1], "y": [-1, 1]})
            assert r["pd"] == "true" and r["angle"] == "60" and r["orth"] == "false"
            assert "With the dot product: 90° (orthogonal)" in r["text"]
            r = mount("inner2", {"a": [[1, 0], [0, 3]], "x": [1, 1], "y": [3, -1]})
            assert r["orth"] == "true" and "x ⊥ y" in r["text"]
            r = mount("inner2", {"a": [[1, 2], [2, 3]], "x": [1, 1], "y": [-1, 1]})
            assert r["pd"] == "false" and "v = (−2, 1)" in r["text"] and "⟨v, v⟩ = −1" in r["text"]
            r = mount("inner2", {"a": [[-1, 0], [0, 2]]})
            assert r["pd"] == "false" and "v = (1, 0)" in r["text"] and "⟨v, v⟩ = −1" in r["text"]
            r = mount("inner2", {"a": [[1, 0], [0, 1]], "x": [0, 0], "y": [1, 2]})
            assert "orthogonal to everything" in r["text"]
            # arrow keys move a snapping handle by one half-unit (not 0.1, which the snap would undo); screen readers hear real coordinates
            key = lambda k: b.js(f"""(() => {{ const h = document.querySelector('.handle'); h.dispatchEvent(new KeyboardEvent('keydown', {{ key: '{k}', bubbles: true }}));
                return [document.querySelector('.readout').textContent, h.getAttribute('aria-valuetext')]; }})()""")
            mount("inner2", {"a": [[1, 0], [0, 1]], "x": [1, 1], "y": [-1, 1]})
            text, aria = key("ArrowRight")
            assert "‖x‖ = 1.8" in text and aria == "x (1.50, 1.00)", (text, aria)
            b.js("""(async () => { const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                const d = document.createElement('div'); document.body.append(d); w.mountWidget(d, 'linmap2', { m: [[2, -1], [1, 3]], x: [1, 1] }); return 1; })()""")
            text, aria = key("ArrowUp")
            assert "A = [2 −1; 1.5 3]" in text and aria == "Ae₁ (2.00, 1.50)", (text, aria)
            for u, v, val in [("sin x", "cos x", 0), ("x", "sin x", 2 * np.pi), ("1", "x²", 2 * np.pi ** 3 / 3),
                              ("sin x", "sin 2x", 0), ("cos x", "cos 2x", 0), ("sin x", "sin x", np.pi), ("1", "x", 0)]:
                r = mount("fninner", {"u": u, "v": v})
                assert abs(float(r["value"]) - val) < 1e-4, (u, v, r)
                assert ("orthogonal" in r["text"]) == (val == 0) or "not orthogonal" in r["text"]
        finally:
            b.close()


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
@pytest.mark.parametrize("topic", [t for t in LIB.lessons if LIB.topics[t].kind != "checkpoint"])
def test_lessons_render_on_a_phone(tmp_path, topic):
    """Every step of every lesson, on a 390 px wide phone: no math errors and no sideways scrolling."""
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/plan")
        try:
            b.call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=1, mobile=True)
            b.wait("document.querySelector('main .page')", timeout=20)
            others = [t for t in LIB.topics if t in LIB.lessons and t != topic and LIB.topics[t].kind == "lesson"]   # graph order
            b.js(f"""(async () => {{ const u = await import('/static/util.js'); const e = await u.engine();
                const lib = await (await fetch('/data/library.json')).json();
                for (const t of {json.dumps(others)}) {{     // unlock everything but this topic
                  const qs = lib.books['{MML}'].lessons[t].steps.at(-1).questions;
                  try {{ e.handle('POST', '/api/books/{MML}/lessons/' + t + '/exit', {{ answers: Object.fromEntries(qs.map((x) => [x.id,
                    {{ response: x.kind === 'proof' ? {{ text: 'p', checked: x.rubric.map((_, i) => i) }} : x.answer }}])) }}); }} catch (err) {{}} }}
                return 1; }})()""")
            for i, step in enumerate(LIB.lessons[topic].steps):
                b.js(f"""(async () => {{ const u = await import('/static/util.js'); const e = await u.engine();
                    e.handle('POST', '/api/books/{MML}/lessons/{topic}/progress', {{ step_index: {i} }}); return 1; }})()""")
                b.call("Page.navigate", url=srv.url + f"/lesson/{MML}/{topic}")
                b.wait("document.querySelector('#step')", timeout=20)
                time.sleep(0.6)
                assert b.js("document.querySelector('.step-kicker').textContent").startswith(f"Step {i + 1}"), (topic, step.id)
                errs = b.js("[...document.querySelectorAll('.katex-error')].map((e) => e.textContent.slice(0, 80))")
                assert errs == [], (topic, step.id, errs)
                assert not b.js("document.documentElement.scrollWidth > document.documentElement.clientWidth"), (topic, step.id)
                if step.type == "widget":
                    assert b.js("!!document.querySelector('.widget .readout')"), step.id
        finally:
            b.close()


# ---------------------------------------------------------------- ag.projections

def _proj(x, B):
    B = np.asarray(B, float).reshape(len(x), -1)
    return B @ np.linalg.lstsq(B, np.asarray(x, float), rcond=None)[0]


def test_pj_answer_keys():
    rng = np.random.default_rng(5)
    x, b = np.array([1, 3.]), np.array([2, 1.])
    line_pts = {"same-x": [1, .5], "right": [2, 1], "same-y": [6, 3], "nodiv": [10, 5]}
    dist = {k: np.linalg.norm(x - v) for k, v in line_pts.items()}
    assert min(dist, key=dist.get) == q("pj-pre-closest").answer and np.allclose(_proj(x, b), [2, 1])
    assert np.allclose(np.array(line_pts["nodiv"]), (b @ x) * b)
    for k in ("same-x", "same-y", "nodiv", "right"):                      # every option is on the line
        assert abs(np.linalg.det(np.array([b, line_pts[k]]))) < 1e-12
    # worked example
    b, x = np.array([2, -1, 2.]), np.array([3, 3, 0.])
    p = _proj(x, b)
    assert np.allclose(p, np.array([2, -1, 2]) / 3) and np.isclose(np.linalg.norm(x - p), np.sqrt(17))
    assert np.allclose(9 * np.outer(b, b) / (b @ b), [[4, -2, 4], [-2, 1, -2], [4, -2, 4]])
    b, x = np.array([1, 0, 2.]), np.array([2, 1, 4.])
    assert (b @ x) / (b @ b) == q("pj-line-lambda").answer and np.isclose(np.linalg.norm(_proj(x, b)), 10 / np.sqrt(5))
    b = np.array([3, 1.])
    same = {k for k, v in _opt_vectors("pj-widget-same").items() if np.allclose(_proj(v, b), [3, 1])}
    assert same == set(q("pj-widget-same").answer)
    assert np.allclose(_proj([1, 3.], b), [1.8, .6]) and np.isclose(np.linalg.norm(np.array([1, 3.]) - [1.8, .6]), np.sqrt(6.4))
    # faded: plane spanned by (1,0,1), (0,1,1)
    B, x = np.array([[1, 0], [0, 1], [1, 1.]]), np.array([3, 4, 4.])
    lam = np.linalg.solve(B.T @ B, B.T @ x)
    opts = {"right": [2, 3], "rhs": [7, 8], "swap": [3, 2], "entries": [3, 4]}
    assert {k for k, v in opts.items() if np.allclose(v, lam)} == {q("pj-faded-lambda").answer}
    assert np.allclose(B @ lam, [2, 3, 5]) and np.allclose(x - B @ lam, [1, 1, -1]) and np.allclose(B.T @ x, [7, 8])
    # dependent spanning set
    D, x = np.array([[1, 2, 0], [0, 1, 1], [1, 3, 1.]]).T, np.array([3, 1, 1.])
    assert np.linalg.matrix_rank(D) == 2 and abs(np.linalg.det(D.T @ D)) < 1e-9
    assert np.isclose(np.sum((x - _proj(x, D)) ** 2), q("pj-dependent").answer) and np.allclose(_proj(x, D), [1, 2, 0])
    # orthonormal shortcut
    Q, x = np.array([[1, 0, 1], [0, np.sqrt(2), 0]]).T / np.sqrt(2), np.array([3, 5, 1.])
    assert np.allclose(Q.T @ Q, np.eye(2))
    onb = {"right": [2, 5, 2], "unnorm": [4, 5, 4], "itself": [3, 5, 1], "one": [2, 0, 2]}
    assert {k for k, v in onb.items() if np.allclose(v, Q @ Q.T @ x)} == {q("pj-onb").answer}
    assert np.allclose(np.array([[1, 0, 1], [0, 1, 0.]]).T @ (np.array([[1, 0, 1], [0, 1, 0.]]) @ x), onb["unnorm"])
    # least squares
    A, y = np.ones((3, 1)), np.array([1, 2, 6.])
    assert np.allclose(np.linalg.lstsq(A, y, rcond=None)[0], [q("pj-lsq").answer]) and (y - 3).sum() == 0
    # matrix facts, checked on random proper subspaces
    for _ in range(20):
        n = int(rng.integers(2, 6)); m = int(rng.integers(1, n))
        B = rng.normal(size=(n, m)); P = B @ np.linalg.solve(B.T @ B, B.T)
        facts = {"idem": np.allclose(P @ P, P), "sym": np.allclose(P, P.T), "inv": np.linalg.matrix_rank(P) == n,
                 "fix": np.allclose(P @ B, B)}
        assert {k for k, v in facts.items() if v} == {"idem", "sym", "fix"}
    O = np.array([[1, 1], [0, 0.]])
    assert np.allclose(O @ O, O) and not np.allclose(O, O.T)
    r = np.array([0, 1.]) - O @ [0, 1.]
    assert np.allclose(O @ [0, 1.], [1, 0]) and r @ [1, 0] != 0
    assert set(q("pj-matrix-facts").answer) == {"idem", "sym", "fix"}
    # Pythagoras, numerically
    for _ in range(50):
        B, x = rng.normal(size=(4, 2)), rng.normal(size=4)
        p, u = _proj(x, B), B @ rng.normal(size=2)
        assert np.isclose(np.sum((x - u) ** 2), np.sum((x - p) ** 2) + np.sum((p - u) ** 2))
    # Gram-Schmidt
    b1, b2, b3 = np.array([1, 1, 0.]), np.array([2, 0, 1.]), np.array([0, 1, 3.])
    u1 = b1; u2 = b2 - (b2 @ u1) / (u1 @ u1) * u1
    assert np.allclose(u2, [1, -1, 1]) and u1 @ u2 == 0 and np.allclose(u2, b2 - b1)
    u3 = b3 - (b3 @ u1) / (u1 @ u1) * u1 - (b3 @ u2) / (u2 @ u2) * u2
    gs = {"right": 7 / 6 * np.array([-1, 1, 2]), "oldb": [-1.7, .5, 2.4], "nodiv": [-3, 2, 1], "onlylast": np.array([-2, 5, 7]) / 3}
    assert {k for k, v in gs.items() if np.allclose(v, u3)} == {q("pj-gs-third").answer}
    assert np.allclose(gs["oldb"], b3 - .5 * u1 - (b3 @ b2) / (b2 @ b2) * b2) and np.isclose(np.array(gs["oldb"]) @ u1, -1.2)
    assert np.allclose(gs["nodiv"], b3 - (b3 @ u1) * u1 - (b3 @ u2) * u2)
    assert np.allclose(gs["onlylast"], b3 - (b3 @ u2) / (u2 @ u2) * u2) and gs["onlylast"] @ u1 != 0
    # affine
    x0, d, x = np.array([0, 2.]), np.array([1, 1.]), np.array([3, 1.])
    aff = {"right": [1, 3], "noshift": [2, 2], "noback": [1, 1], "x0plus": [2, 4]}
    pl = x0 + _proj(x - x0, d)
    assert {k for k, v in aff.items() if np.allclose(v, pl)} == {q("pj-affine").answer} and np.isclose(np.linalg.norm(x - pl), 2 * np.sqrt(2))
    assert np.allclose(aff["noshift"], _proj(x, d)) and np.allclose(aff["noback"], _proj(x - x0, d))
    assert np.allclose(aff["x0plus"], x0 + _proj(x, d)) and abs(np.linalg.det(np.array([np.array(aff["x0plus"]) - x0, d]))) < 1e-12
    # exit quiz
    assert np.isclose(np.linalg.norm(_proj([5, 0.], [3, 4.])), q("pj-exit-length").answer)
    mats = {"right": np.ones((2, 2)) / 2, "nodiv": np.ones((2, 2)), "sqrt": np.ones((2, 2)) / np.sqrt(2), "perp": np.array([[1, -1], [-1, 1]]) / 2}
    assert {k for k, M in mats.items() if np.allclose(M, np.outer([1, 1], [1, 1]) / 2)} == {q("pj-exit-matrix").answer}
    assert np.allclose(mats["perp"] @ [1, -1], [1, -1]) and np.allclose(mats["sqrt"] @ mats["sqrt"], np.sqrt(2) * mats["sqrt"])
    B, x = np.array([[1, 1, 1, 1], [1, -1, 1, -1.]]).T, np.array([1, 2, 3, 4.])
    assert np.isclose(np.sum((x - _proj(x, B)) ** 2), q("pj-exit-distance").answer)
    c1 = np.array([3, 4.]) / 5; u2 = np.array([1, 0.]) - (3 / 25) * np.array([3, 4.])
    assert np.allclose(u2, [.64, -.48]) and np.allclose(u2 / np.linalg.norm(u2), [.8, -.6]) and q("pj-exit-gs").answer == "right"
    assert u2 @ [1, 0] > 0 and np.allclose(c1, [.6, .8])
    assert set(q("pj-exit-facts").answer) == {"resid", "affine"} and q("pj-pre-closest").answer == "right"


MISTAKES_PJ = {
    "line lambda without dividing": ("    lam = float(b @ x / (b @ b))", "    lam = float(b @ x)"),
    "line lambda divided by the norm": ("    lam = float(b @ x / (b @ b))", "    lam = float(b @ x / np.sqrt(b @ b))"),
    "projection matrix B B^T": ("    return B @ np.linalg.solve(B.T @ B, B.T)", "    return B @ B.T"),
    "coordinates B^T x (only for an ONB)": ("    lam = np.linalg.solve(B.T @ B, B.T @ x)", "    lam = B.T @ x"),
    "Gram-Schmidt without normalizing": ("            cols.append(u / n)", "            cols.append(u)"),
    "Gram-Schmidt keeps dependent columns": ("        if n > tol * max(1.0, np.linalg.norm(b)):", "        if n > 0:"),
    "Gram-Schmidt projects onto the original columns": (
        "        for q in cols:\n            u -= (q @ b) * q",
        "        for j in range(k):\n            c = B[:, j] / np.linalg.norm(B[:, j])\n            u -= (c @ b) * c"),
    "Gram-Schmidt subtracts nothing": ("            u -= (q @ b) * q", "            pass"),
    "affine without adding x0 back": ("    return x0 + Q @ (Q.T @ (x - x0))", "    return Q @ (Q.T @ (x - x0))"),
    "affine without shifting first": ("    return x0 + Q @ (Q.T @ (x - x0))", "    return x0 + Q @ (Q.T @ x)"),
    "distance squared": ("    return float(np.linalg.norm(np.asarray(x, dtype=float) - project_affine(x, x0, B)))",
                         "    return float(np.sum((np.asarray(x, dtype=float) - project_affine(x, x0, B)) ** 2))"),
    "least squares drops the extra equations": ("    return np.linalg.solve(A.T @ A, A.T @ y)",
                                                "    k = A.shape[1]\n    return np.linalg.solve(A[:k], y[:k])"),
}


@pytest.mark.parametrize("label", MISTAKES_PJ)
def test_ag03_rejects_mistake(tmp_path, label):
    ref = (MMLEX / "ag03-projections" / "solution_reference.py").read_text()
    old, new = MISTAKES_PJ[label]
    assert ref.count(old) == 1, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    assert not ex.run(LIB.exercises["ag03-projections"], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


def test_ag03_reference_starter_and_example(tmp_path):
    d, e = MMLEX / "ag03-projections", LIB.exercises["ag03-projections"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["onto a line: lambda = 0.333333  point = [ 0.666667 -0.333333  0.666667]", "onto a plane: lambda = [2. 3.]  point = [2. 3. 5.]",
              "P^2 = P? True  symmetric? True", "Q^T Q = I? True  third column * sqrt(6): [-1.  1.  2.]",
              "dependent spanning set -> 2 orthonormal columns", "onto the line (0,2) + t(1,1): [1. 3.]  distance: 2.828427",
              "least squares for c = 1, 2, 6: [3.]"]:
        assert s in out, (s, out)


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_proj2_widget(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            def mount(params):
                return b.js(f"""(async () => {{ const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                    const d = document.createElement('div'); document.body.append(d);
                    w.mountWidget(d, 'proj2', {json.dumps(params)}); const r = d.querySelector('.readout');
                    return {{ ...r.dataset, text: r.textContent }}; }})()""")
            r = mount({"b": [3, 1], "x": [1, 3], "t": 1})
            assert r["lambda"] == "0.6" and r["proj"] == "1.8,0.6" and r["dist"] == "2.53", r
            assert "distance 2.83 ≥ 2.53" in r["text"]
            for x in ([3, 1], [4, -2], [2, 4]):                    # the widget question's answers
                assert mount({"b": [3, 1], "x": x})["proj"] == "3,1"
            assert mount({"b": [6, 2], "x": [1, 3]})["proj"] == "1.8,0.6", "a longer b: same point"
            assert mount({"b": [-3, -1], "x": [1, 3]})["lambda"] == "−0.6"
            r = mount({"b": [3, 1], "x": [1, 3], "t": 0.6})
            assert "the minimum, because t = λ" in r["text"]
            assert "its own projection" in mount({"b": [2, 1], "x": [4, 2]})["text"]
            assert "Drag b away" in mount({"b": [0, 0], "x": [1, 3]})["text"]
            mount({"b": [3, 1], "x": [1, 3], "t": 1})
            text, aria = b.js("""(() => { const h = document.querySelectorAll('.handle')[1];
                h.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
                return [document.querySelector('.readout').dataset.proj, h.getAttribute('aria-valuetext')]; })()""")
            assert text == "2.25,0.75" and aria == "x (1.50, 3.00)", (text, aria)
            r = b.js("""(() => { const s = document.querySelector('.widget input[type=range]'); s.value = '0.8'; s.dispatchEvent(new Event('input'));
                return document.querySelector('.readout').textContent; })()""")
            assert "t = 0.8" in r
        finally:
            b.close()


# ---------------------------------------------------------------- ag.rotations

def _R(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def _R3(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return {1: np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), 2: np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            3: np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def test_ro_answer_keys():
    rng = np.random.default_rng(9)
    x = np.array([1, 0, 2.])
    a, b = _R3(1, 90) @ _R3(3, 90) @ x, _R3(3, 90) @ _R3(1, 90) @ x
    assert np.allclose(a, [0, -2, 1]) and np.allclose(b, [2, 1, 0]) and q("ro-pre-order").answer == "differ"
    assert np.allclose(_R3(3, 90) @ x, [0, 1, 2]) and np.allclose(_R3(1, 90) @ x, [1, -2, 0])
    assert np.isclose(np.linalg.norm(a), np.sqrt(5)) and np.isclose(np.linalg.norm(b), np.sqrt(5))
    # the derivation: images of e1, e2
    for t in rng.uniform(-360, 360, 10):
        assert np.allclose(_R(t)[:, 1], [np.cos(np.radians(90 + t)), np.sin(np.radians(90 + t))])
    # worked example
    y = _R(60) @ [2, 2]
    assert np.allclose(y, [1 - np.sqrt(3), 1 + np.sqrt(3)]) and np.isclose(y @ y, 8) and np.allclose(_R(60).T @ y, [2, 2])
    assert np.isclose(np.degrees(np.arctan2(y[1], y[0])), 105)
    assert np.isclose((_R(30) @ [4, 2])[0], q("ro-rotate-30").answer, atol=1e-4) and abs(2 * np.sqrt(3) + 1 - q("ro-rotate-30").answer) > 1
    # inverse options, for many angles
    ok = set()
    for k, f in {"neg": lambda t: _R(-t), "transp": lambda t: _R(t).T, "minus": lambda t: -_R(t), "full": lambda t: _R(360 - t),
                 "recip": lambda t: 1 / _R(t)}.items():
        with np.errstate(divide="ignore"):
            if all(np.allclose(f(t) @ _R(t), np.eye(2)) for t in [17, 50, 133, -71]):
                ok.add(k)
    assert ok == set(q("ro-inverse").answer)
    assert np.isclose(-_R(40), _R(220)).all()
    # widget question
    sols = [t for t in np.arange(-180, 180.5, 0.5) if np.allclose(_R(t) @ [3, 4], [4, -3])]
    assert sols == [q("ro-widget-angle").answer] and np.allclose(_R(90) @ [3, 4], [-4, 3])
    # rotation or not
    mats = {"quarter": [[0, -1], [1, 0]], "refl": [[1, 0], [0, -1]], "pyth": [[.6, -.8], [.8, .6]], "refl2": [[.6, .8], [.8, -.6]],
            "scaled": [[1, -1], [1, 1]]}
    is_rot = lambda M: any(np.allclose(M, _R(t)) for t in np.arange(-180, 180, 0.01)) if np.allclose(np.array(M).T @ M, np.eye(2)) else False
    assert {k for k, M in mats.items() if is_rot(np.array(M, float))} == set(q("ro-which").answer)
    assert np.allclose(np.array(mats["refl2"]).T @ mats["refl2"], np.eye(2)) and np.isclose(np.degrees(np.arctan2(.8, .6)), 53.1301, atol=1e-4)
    assert np.allclose(mats["scaled"], np.sqrt(2) * _R(45))
    # R3 signs and the cyclic convention
    e = np.eye(3)
    sent = {"e1": e[0], "me1": -e[0], "e2": e[1], "e3": e[2]}
    assert {k for k, v in sent.items() if np.allclose(_R3(2, 90) @ e[2], v)} == {q("ro-r2-sign").answer}
    assert np.allclose(_R3(1, 90) @ e[1], e[2]) and np.allclose(_R3(3, 90) @ e[0], e[1]) and np.allclose(_R3(2, 90) @ e[0], -e[2])
    # Givens
    def G(n, i, j, deg):
        M = np.eye(n); c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        M[i, i] = M[j, j] = c; M[i, j] = -s; M[j, i] = s
        return M
    v = np.array([1, 2, 3, 4.])
    giv = {"right": [-3, 2, 1, 4], "sign": [3, 2, -1, 4], "plane12": [-2, 1, 3, 4], "swap": [3, 2, 1, 4]}
    assert {k for k, w in giv.items() if np.allclose(G(4, 0, 2, 90) @ v, w)} == {q("ro-givens").answer}
    assert np.allclose(G(4, 0, 2, -90) @ v, giv["sign"]) and np.allclose(G(4, 0, 1, 90) @ v, giv["plane12"])
    for t in rng.uniform(-200, 200, 5):
        assert np.allclose(_R3(1, t), G(3, 1, 2, t)) and np.allclose(_R3(3, t), G(3, 0, 1, t)) and np.allclose(_R3(2, t), G(3, 0, 2, -t))
        p, r = rng.normal(size=3), rng.normal(size=3)
        assert np.isclose(np.linalg.norm(_R3(2, t) @ (p - r)), np.linalg.norm(p - r)) and np.isclose((_R3(1, t) @ p) @ (_R3(1, t) @ r), p @ r)
        s = rng.uniform(-200, 200)
        assert np.allclose(_R(s) @ _R(t), _R(s + t)) and np.allclose(_R(s) @ _R(t), _R(t) @ _R(s))
    # exit quiz
    ex_r = {"right": [1, 2], "cw": [-1, -2], "swap": [-1, 2], "half": [-2, 1]}
    assert {k for k, w in ex_r.items() if np.allclose(_R(90) @ [2, -1], w)} == {q("ro-exit-rotate").answer}
    assert np.allclose(_R(-90) @ [2, -1], ex_r["cw"]) and np.allclose(_R(180) @ [2, -1], ex_r["half"])
    assert np.isclose(np.linalg.norm(_R(73) @ [3, 4]), q("ro-exit-length").answer)
    assert {k for k, w in sent.items() if np.allclose(_R3(1, 90) @ e[1], w)} == {q("ro-exit-r1").answer}
    assert np.allclose(_R(50) @ _R(-20) @ _R(100), _R(q("ro-exit-compose").answer)) and 0 <= q("ro-exit-compose").answer < 360
    assert np.allclose(_R3(3, 37)[2], [0, 0, 1])
    assert set(q("ro-exit-facts").answer) == {"noncomm", "dist", "transp"}


MISTAKES_RO = {
    "rot2 clockwise": ("    return np.array([[c, -s], [s, c]])", "    return np.array([[c, s], [-s, c]])"),
    "rot2 in degrees": ("def rot2(theta):\n    c, s = np.cos(theta), np.sin(theta)",
                        "def rot2(theta):\n    c, s = np.cos(np.radians(theta)), np.sin(np.radians(theta))"),
    "R2 with the 2D sign pattern": ("        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])",
                                    "        return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])"),
    "R1 turns the wrong plane": ("        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])",
                                 "        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])"),
    "Givens signs swapped": ("    G[i, j] = -s\n    G[j, i] = s", "    G[i, j] = s\n    G[j, i] = -s"),
    "Givens uses the next index": ("    G[j, j] = c\n    G[i, j] = -s\n    G[j, i] = s",
                                   "    G[i + 1, i + 1] = c\n    G[i, i + 1] = -s\n    G[i + 1, i] = s"),
    "reflections accepted": ("    return bool(abs(R[0, 0] - R[1, 1]) <= tol and abs(R[0, 1] + R[1, 0]) <= tol)", "    return True"),
    "stretched rotations accepted": ("    if not np.allclose(R.T @ R, np.eye(2), atol=tol, rtol=0):\n        return False\n", ""),
    "angle by arccos loses the sign": ("    return float(np.arctan2(R[1, 0] + 0.0, R[0, 0]))", "    return float(np.arccos(R[0, 0]))"),
    "angle by arctan loses the quadrant": ("    return float(np.arctan2(R[1, 0] + 0.0, R[0, 0]))", "    return float(np.arctan(R[1, 0] / R[0, 0]))"),
    "givens_zero wrong sign": ("    return float(np.arctan2(-x[j], x[i]))", "    return float(np.arctan2(x[j], x[i]))"),
    "givens_zero with arctan": ("    return float(np.arctan2(-x[j], x[i]))", "    return float(np.arctan(-x[j] / x[i]))"),
}


@pytest.mark.parametrize("label", MISTAKES_RO)
def test_ag04_rejects_mistake(tmp_path, label):
    ref = (MMLEX / "ag04-rotations" / "solution_reference.py").read_text()
    old, new = MISTAKES_RO[label]
    assert ref.count(old) == 1, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    with np.errstate(all="ignore"):
        assert not ex.run(LIB.exercises["ag04-rotations"], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


def test_ag04_reference_starter_and_example(tmp_path):
    d, e = MMLEX / "ag04-rotations", LIB.exercises["ag04-rotations"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["R(60 deg) (2, 2) = [-0.732051  2.732051]", "R(-90 deg) (3, 4) = [ 4. -3.]", "R2(90 deg) e3 = [1. 0. 0.]",
              "e3 then e1: [ 0. -2.  1.]  e1 then e3: [2. 1. 0.]", "R_13(90 deg) (1, 2, 3, 4) = [-3.  2.  1.  4.]",
              "rotations? True False", "angle of [[0.6, -0.8], [0.8, 0.6]]: 53.1301", "zero entry 3 of (3, 1, 4): [5. 1. 0.]"]:
        assert s in out, (s, out)


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_rot2_widget(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            def mount(params):
                return b.js(f"""(async () => {{ const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                    const d = document.createElement('div'); document.body.append(d);
                    w.mountWidget(d, 'rot2', {json.dumps(params)}); const r = d.querySelector('.readout');
                    return {{ ...r.dataset, text: r.textContent }}; }})()""")
            assert mount({"x": [3, 4], "y": [-1, 2], "theta": -90})["rx"] == "4,−3"
            assert mount({"x": [3, 4], "y": [-1, 2], "theta": 90})["rx"] == "−4,3"
            r = mount({"x": [2, 2], "y": [-1, 2], "theta": 60})
            assert r["rx"] == "−0.73,2.73" and "R(60°) = [0.5 −0.87; 0.87 0.5]" in r["text"]
            for t in (-175, -30, 0, 45, 135, 180):
                r = mount({"x": [3, 4], "y": [-1, 2], "theta": t})
                L = r["lengths"].split(",")
                assert L == ["5", "2.24", "4.47"], (t, L)
                a1, a2 = r["angles"].split(",")
                assert a1 == a2 == "63.43", (t, r["angles"])
            assert "not defined" in mount({"x": [0, 0], "y": [1, 2], "theta": 10})["text"]
            r = b.js("""(() => { const s = document.querySelector('.widget input[type=range]'); s.value = '-90'; s.dispatchEvent(new Event('input'));
                const h = document.querySelector('.handle'); h.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
                const r = document.querySelector('.readout'); return [r.dataset.theta, r.dataset.rx, h.getAttribute('aria-valuetext')]; })()""")
            assert r == ["-90", "0,−0.5", "x (0.50, 0.00)"], r
        finally:
            b.close()


# ---------------------------------------------------------------- md.det-trace

def _sarrus(A):
    a = np.asarray(A, float)
    return (a[0, 0] * a[1, 1] * a[2, 2] + a[1, 0] * a[2, 1] * a[0, 2] + a[2, 0] * a[0, 1] * a[1, 2]
            - a[2, 0] * a[1, 1] * a[0, 2] - a[0, 0] * a[2, 1] * a[1, 2] - a[1, 0] * a[0, 1] * a[2, 2])


def test_dt_answer_keys():
    det, rng = np.linalg.det, np.random.default_rng(11)
    # prequestion: area factors multiply
    for _ in range(5):
        A, B = rng.normal(size=(2, 2)), rng.normal(size=(2, 2))
        A *= np.sqrt(6 / abs(det(A))); B *= np.sqrt(2 / abs(det(B)))
        assert np.isclose(abs(det(A @ B)), 12)
    assert q("dt-pre-area").answer == "prod"
    # Sarrus agrees with det, and the book's examples
    for _ in range(10):
        M = rng.normal(size=(3, 3))
        assert np.isclose(_sarrus(M), det(M))
    assert np.isclose(_sarrus([[1, 2, 3], [3, 1, 2], [0, 0, 1]]), -5) and np.isclose(abs(det([[2, 6, 1], [0, 1, 4], [-8, 0, -1]])), 186)
    A = [[1, 2, 0], [3, -1, 2], [1, 0, 4]]
    assert np.isclose(_sarrus(A), -24) and np.isclose(det(A), -24)
    ks = [k for k in np.arange(-10, 10.001, 0.5) if np.isclose(det([[k, 2], [3, 6]]), 0)]
    assert ks == [q("dt-singular-k").answer]
    assert np.isclose(det([[2, 7, -1], [0, -3, 5], [0, 0, 5]]), q("dt-triangular").answer)
    # widget question: a1 = (2, 1), det 4 positions
    a2s = {"p1": (2, 3), "p2": (4, 4), "p3": (-2, 1), "flip": (0, -2), "near": (1, 2)}
    assert {k for k, v in a2s.items() if np.isclose(det(np.column_stack([(2, 1), v])), 4)} == set(q("dt-widget-same").answer)
    assert np.isclose(det(np.column_stack([(2, 1), (0, 2)])), 4) and np.isclose(det(np.column_stack([(2, 1), (0, -2)])), -4)
    for k in ("p1", "p2", "p3"):
        d = np.subtract(a2s[k], (0, 2))
        assert np.isclose(d[0] * 1 - d[1] * 2, 0), "on the line through (0, 2) parallel to a1"
    # Laplace worked and faded examples
    L = np.array([[2, 0, 1], [1, 3, -1], [4, 0, 5]], float)
    assert np.isclose(det(L), 18) and np.isclose(det([[2, 1], [4, 5]]), 6) and np.isclose(2 * 15 + (0 - 12), 18)
    M = np.array([[1, 0, 2, 0], [3, 2, 1, 1], [0, 0, 4, 0], [2, 0, 1, 3]], float)
    M33 = np.delete(np.delete(M, 2, 0), 2, 1)
    assert np.allclose(M33, [[1, 0, 0], [3, 2, 1], [2, 0, 3]]) and np.isclose(det(M33), 6)
    opts = {"right": 24, "minor": 6, "sign": -24, "zero": 0}
    assert {k for k, v in opts.items() if np.isclose(det(M), v)} == {q("dt-faded-det").answer}
    assert np.count_nonzero(M[0]) == 2
    # elimination
    G = np.array([[0, 2, 1], [1, 1, 1], [2, 4, 5]], float)
    assert np.isclose(det(G), -4) and np.isclose(det([[1, 1, 1], [0, 2, 1], [0, 0, 2]]), 4)
    Q = np.array([[1, 2, 1], [2, 4, 3], [3, 7, 2]], float)
    assert np.allclose(Q[1] - 2 * Q[0], [0, 0, 1]) and np.allclose(Q[2] - 3 * Q[0], [0, 1, -1])
    assert np.isclose(det(Q), q("dt-gauss").answer)
    # rules (3 x 3), checked on random matrices
    ok = set()
    checks = {"scale": lambda A, B: np.isclose(det(2 * A), 2 * det(A)), "transp": lambda A, B: np.isclose(det(A.T @ B), det(A) * det(B)),
              "sum": lambda A, B: np.isclose(det(A + B), det(A) + det(B)), "comm": lambda A, B: np.isclose(det(A @ B), det(B @ A)),
              "swap": lambda A, B: np.isclose(det(A[:, [1, 0, 2]]), det(A))}
    pairs = [(rng.normal(size=(3, 3)), rng.normal(size=(3, 3))) for _ in range(10)]
    ok = {k for k, f in checks.items() if all(f(A, B) for A, B in pairs)}
    assert ok == set(q("dt-rules").answer)
    assert np.isclose(det(2 * np.eye(3)), 8)
    A = rng.normal(size=(3, 3)); A *= np.cbrt(2 / det(A))
    B = rng.normal(size=(3, 3)); B *= np.cbrt(-4 / det(B))
    assert np.isclose(det(A), 2) and np.isclose(det(B), -4) and np.isclose(det(2 * A @ np.linalg.inv(B)), q("dt-combine").answer)
    # orthogonal: rotations +1, reflections -1
    for t in rng.uniform(-7, 7, 5):
        assert np.isclose(det([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]), 1)
    assert np.isclose(det([[1, 0], [0, -1]]), -1)
    # trace
    TA, TB = np.array([[1, 0, 2], [0, 1, -1]]), np.array([[3, 1], [0, 2], [1, 1]])
    assert np.allclose(np.diag(TA @ TB), [5, 1]) and np.allclose(np.diag(TB @ TA), [3, 2, 1])
    assert np.trace(TB @ TA) == q("dt-trace-small").answer
    a, b, c = np.array([[0, 1], [0, 0]]), np.array([[0, 0], [1, 0]]), np.array([[1, 0], [0, 0]])
    assert np.trace(a @ b @ c) == 1 and np.trace(b @ a @ c) == 0
    trios = [tuple(rng.normal(size=(3, 3)) for _ in range(4)) for _ in range(10)]
    tchecks = {"cyc": lambda A, B, C, S: np.isclose(np.trace(A @ B @ C), np.trace(C @ A @ B)),
               "swap": lambda A, B, C, S: np.isclose(np.trace(A @ B @ C), np.trace(B @ A @ C)),
               "prod": lambda A, B, C, S: np.isclose(np.trace(A @ B), np.trace(A) * np.trace(B)),
               "transp": lambda A, B, C, S: np.isclose(np.trace(A.T), np.trace(A)),
               "sim": lambda A, B, C, S: np.isclose(np.trace(np.linalg.inv(S) @ A @ S), np.trace(A))}
    assert {k for k, f in tchecks.items() if all(f(*t) for t in trios)} == set(q("dt-trace-facts").answer)
    # characteristic polynomial
    C = np.array([[4, 1], [2, 3]], float)
    polys = {"right": (1, -7, 10), "sign": (1, 7, 10), "plus": (1, -7, 14), "swapped": (1, -10, 7)}
    assert {k for k, p in polys.items() if all(np.isclose(np.polyval(p, t), det(C - t * np.eye(2))) for t in (-2, 0.5, 3))} == {q("dt-charpoly").answer}
    for _ in range(5):                                            # c0 = det, c_{n-1} = (-1)^{n-1} tr, leading (-1)^n
        for n in (2, 3, 4):
            A = rng.normal(size=(n, n))
            ts = np.arange(n + 1, dtype=float)
            coef = np.polyfit(ts, [det(A - t * np.eye(n)) for t in ts], n)     # highest power first
            assert np.isclose(coef[0], (-1) ** n) and np.isclose(coef[1], (-1) ** (n - 1) * np.trace(A)) and np.isclose(coef[-1], det(A))
    # exit quiz
    assert np.isclose(abs(det([[5, 3], [4, 2]])), q("dt-exit-area").answer) and np.isclose(det([[5, 3], [4, 2]]), -2)
    A = rng.normal(size=(4, 4)); A *= (3 / abs(det(A))) ** 0.25
    A = A if det(A) > 0 else A[[1, 0, 2, 3]]
    assert np.isclose(det(-2 * A), q("dt-exit-scale").answer)
    mats = {"dep": [[1, 2], [2, 4]], "perm": [[0, 1], [1, 0]], "tri0": [[3, 5, 1], [0, 0, 2], [0, 0, 7]], "tri": [[3, 0, 0], [5, -1, 0], [1, 2, 7]],
            "rows": [[1, 2, 3], [4, 5, 6], [1, 2, 3]]}
    assert {k for k, m in mats.items() if abs(det(m)) > 1e-9} == set(q("dt-exit-invertible").answer)
    assert np.isclose(det(mats["tri"]), -21)
    x, y = np.array([1, 2, 3]), np.array([4, -1, 2])
    assert np.trace(np.outer(x, y)) == y @ x == q("dt-exit-trace").answer
    comp = np.array([[2, 5, -6], [1, 0, 0], [0, 1, 0]], float)     # companion matrix of l^3 - 2l^2 - 5l + 6
    for t in (-1.5, 0.0, 2.0, 4.0):
        assert np.isclose(det(comp - t * np.eye(3)), -t ** 3 + 2 * t ** 2 + 5 * t - 6)
    assert np.isclose(np.trace(comp), q("dt-exit-charpoly").answer) and np.isclose(det(comp), -6)
    assert np.allclose(sorted(np.roots([-1, 2, 5, -6])), [-2, 1, 3])


MISTAKES_DT = {
    "Laplace without signs": ("        total += (-1) ** j * A[0, j] * det_laplace(minor)", "        total += A[0, j] * det_laplace(minor)"),
    "Laplace signs shifted": ("        total += (-1) ** j * A[0, j] * det_laplace(minor)", "        total += (-1) ** (j + 1) * A[0, j] * det_laplace(minor)"),
    "Laplace deletes the wrong column": ("        minor = np.delete(A[1:], j, axis=1)", "        minor = np.delete(A[1:], 0, axis=1)"),
    "elimination forgets the sign of a swap": ("            sign = -sign\n", ""),
    "elimination never swaps": ("        p = k + int(np.argmax(np.abs(U[k:, k])))", "        p = k"),
    "elimination changes the input": ("    U = np.array(A, dtype=float)", "    U = np.asarray(A, dtype=float)"),
    "elimination sums the diagonal": ("    return sign * float(np.prod(np.diag(U)))", "    return sign * float(np.sum(np.diag(U)))"),
    "signed area with the wrong sign": ("    return float(a[0] * b[1] - a[1] * b[0])", "    return float(a[1] * b[0] - a[0] * b[1])"),
    "volume can be negative": ("    return abs(det_gauss(np.column_stack(vectors)))", "    return det_gauss(np.column_stack(vectors))"),
    "trace of product without the transpose": ("    return float(np.sum(np.asarray(A) * np.asarray(B).T))", "    return float(np.sum(np.asarray(A) * np.asarray(B)))"),
    "trace of product forms the product": ("    return float(np.sum(np.asarray(A) * np.asarray(B).T))", "    return float(np.trace(np.asarray(A) @ np.asarray(B)))"),
    "char poly with +tr": ("float(-(A[0, 0] + A[1, 1]))", "float(A[0, 0] + A[1, 1])"),
    "char poly with ad + bc": ("A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]", "A[0, 0] * A[1, 1] + A[0, 1] * A[1, 0]"),
    "uses numpy's det": ("    A = np.asarray(A, dtype=float)\n    n = A.shape[0]\n    if n == 1:", "    return float(np.linalg.det(A))\n    n = 0\n    if n == 1:"),
}


@pytest.mark.parametrize("label", MISTAKES_DT)
def test_md01_rejects_mistake(tmp_path, label):
    ref = (MMLEX / "md01-det-trace" / "solution_reference.py").read_text()
    old, new = MISTAKES_DT[label]
    assert ref.count(old) == 1, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    with np.errstate(all="ignore"):
        assert not ex.run(LIB.exercises["md01-det-trace"], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


def test_md01_reference_starter_and_example(tmp_path):
    d, e = MMLEX / "md01-det-trace", LIB.exercises["md01-det-trace"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["Sarrus example: -24.0 -24.0", "4 x 4 example: 24.0 24.0", "needs a swap: -4.0", "signed areas: 4.0 -4.0", "volume: 186.0",
              "tr(AB) = 6.0  tr(BA) = 6.0", "p_A for [[4, 1], [2, 3]]: (10.0, -7.0, 1.0)", "n = 8: Laplace"]:
        assert s in out, (s, out)
    assert out.count("agree: True") == 3


def test_md01_tests_restore_numpy(tmp_path):
    """The exercise switches np.linalg.det off during its tests; in the browser numpy stays loaded, so it must come back."""
    d = MMLEX / "md01-det-trace"
    (tmp_path / "solution.py").write_text((d / "solution_reference.py").read_text())
    (tmp_path / "test_solution.py").write_text((d / "test_solution.py").read_text())
    code = ("import numpy as np, pytest, sys\nr = pytest.main(['-q', '-p', 'no:cacheprovider', '.'])\n"
            "assert r == 0 and np.linalg.det(np.eye(2) * 2) == 4.0 and np.linalg.slogdet(np.eye(2))[1] == 0.0\nprint('restored')")
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert "restored" in out.stdout, out.stdout + out.stderr


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_det2_widget(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            def mount(params, clicks=()):
                return b.js(f"""(async () => {{ const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                    const d = document.createElement('div'); document.body.append(d);
                    w.mountWidget(d, 'det2', {json.dumps(params)});
                    for (const op of {json.dumps(list(clicks))}) d.querySelector(`button[data-op="${{op}}"]`).click();
                    const r = d.querySelector('.readout');
                    const dis = [...d.querySelectorAll('button')].filter((x) => x.disabled).map((x) => x.dataset.op);
                    return {{ ...r.dataset, text: r.textContent, disabled: dis.join(','),
                              fill: d.querySelector('polygon:not([fill=none])').getAttribute('fill') }}; }})()""")
            r = mount({"a1": [2, 1], "a2": [0, 2]})
            assert r["det"] == "4" and r["area"] == "4" and "positive" in r["text"] and r["fill"] == "var(--inside)"
            for a2 in ([2, 3], [4, 4], [-2, 1]):
                assert mount({"a1": [2, 1], "a2": a2})["det"] == "4", a2
            r = mount({"a1": [2, 1], "a2": [0, -2]})
            assert r["det"] == "−4" and r["area"] == "4" and "negative" in r["text"] and r["fill"] == "var(--outside)"
            r = mount({"a1": [2, 1], "a2": [4, 2]})
            assert r["det"] == "0" and "not invertible" in r["text"] and r["fill"] == "var(--graphite)"
            assert mount({"a1": [2, 1], "a2": [0, 2]}, ["swap"])["det"] == "−4"
            assert mount({"a1": [2, 1], "a2": [0, 2]}, ["add", "add", "sub"])["det"] == "4", "shears keep the determinant"
            assert mount({"a1": [2, 1], "a2": [0, 2]}, ["dbl"])["det"] == "8"
            r = mount({"a1": [3, 3], "a2": [-1, 2]})
            assert r["disabled"] == "add,dbl" and r["det"] == "9", r                # a2 + a1 = (2, 5) and 2a1 = (6, 6) are off the board
            assert "det A = 3·2 − (−1)·3 = 9" in r["text"], r["text"]
            r = mount({"a1": [3, 3], "a2": [-1, 2]}, ["dbl"])
            assert r["det"] == "9", "a disabled button does nothing"
            r = b.js("""(() => { const h = document.querySelectorAll('.handle')[1];
                h.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
                const r = document.querySelector('.readout'); return [r.dataset.det, h.getAttribute('aria-valuetext')]; })()""")
            assert r == ["7.5", "a₂ (-0.50, 2.00)"], r
        finally:
            b.close()


# ---------------------------------------------------------------- md.eigen

def _real_eigs(M):
    w = np.linalg.eigvals(np.asarray(M, float))
    return sorted(float(v.real) for v in w if abs(v.imag) < 1e-9)


def _is_eigvec(M, x):
    M, x = np.asarray(M, float), np.asarray(x, float)
    if not x.any():
        return False
    y = M @ x
    return np.allclose(y, (x @ y) / (x @ x) * x)


def _geo(M, lam):
    M = np.asarray(M, float)
    return M.shape[0] - np.linalg.matrix_rank(M - lam * np.eye(M.shape[0]))


def test_eg_answer_keys():
    rng = np.random.default_rng(12)
    S = [[2, 1], [1, 2]]
    pre = {"e1": (1, 0), "diag": (1, 1), "v12": (1, 2), "v21": (2, 1)}
    assert {k for k, v in pre.items() if _is_eigvec(S, v)} == {q("eg-pre-stretch").answer} and _is_eigvec(S, (1, -1))
    A = [[1, 2], [2, 1]]
    opts = {"v11": (1, 1), "v1m1": (1, -1), "v22": (-2, -2), "zero": (0, 0), "e1": (1, 0)}
    assert {k for k, v in opts.items() if _is_eigvec(A, v)} == set(q("eg-which").answer)
    # worked and faded examples
    W = np.array([[5, -2], [1, 2]], float)
    assert _real_eigs(W) == pytest.approx([3, 4]) and np.allclose(W @ [2, 1], [8, 4]) and np.allclose(W @ [1, 1], [3, 3])
    assert np.isclose(np.trace(W), 7) and np.isclose(np.linalg.det(W), 12)
    F = np.array([[4, 1], [2, 3]], float)
    assert _real_eigs(F) == pytest.approx([2, 5]) and np.allclose(F @ [1, 1], [5, 5])
    fo = {"right": (1, -2), "other": (1, 1), "rows": (2, 1), "swap": (-2, 1)}
    assert {k for k, v in fo.items() if _is_eigvec(F, v) and np.allclose(F @ np.array(v, float), 2 * np.array(v, float))} == {q("eg-faded-vec").answer}
    assert np.allclose(F @ [-2, 1], [-7, -1])
    T = [[3, 5, 1], [0, -1, 2], [0, 0, 4]]
    to = {"d1": 3, "d2": -1, "d3": 4, "above": 5, "tr": 6}
    assert {k for k, v in to.items() if any(np.isclose(v, e) for e in _real_eigs(T))} == set(q("eg-triangular").answer) and np.trace(T) == 6
    # geometry read step and widget question
    c = np.cos(np.pi / 4)
    maps = {"stretch": [[3, 0], [0, 0.5]], "shear": [[1, 1], [0, 1]], "rotate": [[c, -c], [c, c]], "collapse": [[0.5, 1], [0.5, 1]], "flip": [[0, 1], [1, 0]]}
    assert _real_eigs(maps["stretch"]) == pytest.approx([0.5, 3]) and _real_eigs(maps["shear"]) == pytest.approx([1, 1]) and _geo(maps["shear"], 1) == 1
    assert _real_eigs(maps["rotate"]) == [] and np.allclose(np.poly(maps["rotate"]), [1, -np.sqrt(2), 1])
    assert _real_eigs(maps["collapse"]) == pytest.approx([0, 1.5]) and _is_eigvec(maps["collapse"], (2, -1)) and _is_eigvec(maps["collapse"], (1, 1))
    assert _real_eigs(maps["flip"]) == pytest.approx([-1, 1]) and _is_eigvec(maps["flip"], (1, 1)) and _is_eigvec(maps["flip"], (1, -1))
    assert np.isclose(np.linalg.det(maps["shear"]), 1) and np.isclose(np.linalg.det(maps["collapse"]), 0)
    grid = [(a / 2, b / 2) for a in range(-9, 10) for b in range(-9, 10)]
    none = {k for k in ("shear", "rotate", "collapse", "flip") if not any(_is_eigvec(maps[k], v) for v in grid)}
    assert none == {q("eg-widget-none").answer}
    # multiplicities
    J = [[3, 1], [0, 3]]
    assert _real_eigs(J) == pytest.approx([3, 3]) and _geo(J, 3) == 1 and _geo(3 * np.eye(2), 3) == 2
    G = [[2, 0, 0], [0, 2, 1], [0, 0, 2]]
    assert _real_eigs(G) == pytest.approx([2, 2, 2]) and _geo(G, 2) == q("eg-geo").answer
    defs = {"jordan": [[3, 1], [0, 3]], "scalar": [[3, 0], [0, 3]], "distinct": [[1, 2], [0, 3]], "nil": [[0, 1], [0, 0]], "zero": [[0, 0], [0, 0]]}
    defective = {k for k, M in defs.items() if sum(_geo(M, l) for l in set(np.round(_real_eigs(M), 8))) < 2}
    assert defective == set(q("eg-defective").answer)
    # spectral worked example
    Sp = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]], float)
    assert _real_eigs(Sp) == pytest.approx([1, 1, 4]) and _geo(Sp, 1) == 2 and np.isclose(np.linalg.det(Sp), 4) and np.trace(Sp) == 6
    x1, x2, x3 = np.array([-1, 1, 0.]), np.array([-1, 0, 1.]), np.array([1, 1, 1.])
    x2p = x2 - (x1 @ x2) / (x1 @ x1) * x1
    assert np.allclose(x2p, [-0.5, -0.5, 1]) and x1 @ x2 == 1
    for v, l in ((x1, 1), (x2, 1), (x2p, 1), (x3, 4)):
        assert np.allclose(Sp @ v, l * v)
    assert np.isclose(x1 @ x2p, 0) and np.isclose(x1 @ x3, 0) and np.isclose(x2p @ x3, 0)
    # trace/det question
    tdo = {"right": (3, -2), "sign": (-3, 2), "swap": (1, -6), "six": (6, -1)}
    assert {k for k, (a, b) in tdo.items() if np.isclose(a + b, 1) and np.isclose(a * b, -6)} == {q("eg-trdet").answer}
    # facts
    U = np.array([[1, 1], [0, 2.]])
    assert _is_eigvec(U, (1, 1)) and not _is_eigvec(U.T, (1, 1)) and _is_eigvec(U.T, (0, 1)) and _real_eigs(U) == _real_eigs(U.T)
    for _ in range(10):
        M = rng.normal(size=(4, 4))
        assert np.allclose(np.sort_complex(np.linalg.eigvals(M)), np.sort_complex(np.linalg.eigvals(M.T)))
        P = M.T @ M
        assert np.allclose(P, P.T) and (np.linalg.eigvalsh(P) >= -1e-10).all()
        assert np.isclose(np.prod(np.linalg.eigvals(M)).real, np.linalg.det(M)) and np.isclose(np.sum(np.linalg.eigvals(M)).real, np.trace(M))
        Q = rng.normal(size=(4, 4)); Q = Q @ Q.T + 0.1 * np.eye(4)
        assert (np.linalg.eigvalsh(Q) > 0).all()
    assert _real_eigs([[0, -1], [1, 0]]) == []
    assert set(q("eg-facts").answer) == {"transp-val", "ata", "indep"}
    # PageRank
    P = np.array([[0.9, 0.5], [0.1, 0.5]])
    assert np.allclose(P.sum(axis=0), 1) and np.allclose(P @ [5, 1], [5, 1]) and _real_eigs(P) == pytest.approx([0.4, 1])
    x = np.array([0.5, 0.5])
    for _ in range(200):
        x = P @ x
    assert np.isclose(x[0], q("eg-pagerank").answer, atol=1e-4)
    # exit quiz
    E = np.array([[3, 1], [2, 2]], float)
    assert np.allclose(E @ [1, -2], q("eg-exit-lambda").answer * np.array([1, -2])) and _real_eigs(E) == pytest.approx([1, 4]) and _is_eigvec(E, (1, 1))
    eo = {"right": (5, -1), "diag": (1, 3), "sign": (-5, 1), "plus": (2, 2)}
    assert {k for k, v in eo.items() if sorted(v) == pytest.approx(_real_eigs([[1, 4], [2, 3]]))} == {q("eg-exit-eigs").answer}
    K = [[4, 1, 0], [0, 4, 1], [0, 0, 4]]
    assert _geo(K, 4) == q("eg-exit-geo").answer
    assert np.isclose(np.linalg.det(np.diag([2, -1, 3])), q("eg-exit-det").answer)
    D = np.diag([1., 2.])
    assert not _is_eigvec(D, (1, 1)) and _is_eigvec(D, (-3, 0)) and set(q("eg-exit-facts").answer) == {"scale", "zero", "sym"}


MISTAKES_EG = {
    "eig2 with t^2 + 4d": ("    disc = t * t - 4 * d", "    disc = t * t + 4 * d"),
    "eig2 smaller first": ("        return ((t + r) / 2, (t - r) / 2)\n    r = cmath", "        return ((t - r) / 2, (t + r) / 2)\n    r = cmath"),
    "eig2 forgets to halve": ("        return ((t + r) / 2, (t - r) / 2)\n    r = cmath", "        return (t + r, t - r)\n    r = cmath"),
    "eig2 drops complex roots": ("    r = cmath.sqrt(disc)\n    return ((t + r) / 2, (t - r) / 2)", "    return (t / 2, t / 2)"),
    "zero vector gets eigenvalue 0": ("    if np.linalg.norm(x) == 0:\n        return None\n", "    if np.linalg.norm(x) == 0:\n        return 0.0\n"),
    "eigenvalue by dividing entries": ("    lam = float(x @ Ax / (x @ x))", "    lam = float(Ax[0] / x[0])"),
    "never rejects": ("    if np.linalg.norm(Ax - lam * x) <= tol * max(1.0, np.linalg.norm(Ax)):\n        return lam\n    return None",
                      "    return lam"),
    "geometric multiplicity is the rank": ("    return int(n - np.linalg.matrix_rank(A - lam * np.eye(n), tol=tol))",
                                           "    return int(np.linalg.matrix_rank(A - lam * np.eye(n), tol=tol))"),
    "algebraic counts distinct values": ("    return int(np.sum(np.abs(np.linalg.eigvals(np.asarray(A, dtype=float)) - lam) <= tol))",
                                         "    return int(np.any(np.abs(np.linalg.eigvals(np.asarray(A, dtype=float)) - lam) <= tol))"),
    "defective checks only the first eigenvalue": ("        if geometric_multiplicity(A, v, tol) < algebraic_multiplicity(A, v, tol):\n            return True\n",
                                                   "        return geometric_multiplicity(A, v, tol) < algebraic_multiplicity(A, v, tol)\n"),
    "defective with the comparison reversed": ("        if geometric_multiplicity(A, v, tol) < algebraic_multiplicity(A, v, tol):",
                                               "        if geometric_multiplicity(A, v, tol) > algebraic_multiplicity(A, v, tol):"),
    "power iteration without rescaling": ("        x = A @ x\n        x = x / np.linalg.norm(x)\n    return", "        x = A @ x\n    x = x / np.linalg.norm(x)\n    return"),
    "power iteration eigenvalue by norm": ("    return float(x @ A @ x), x", "    return float(np.linalg.norm(A @ x)), x"),
    "power iteration changes x0": ("    x = np.asarray(x0, dtype=float)\n    x = x / np.linalg.norm(x)", "    x = np.asarray(x0, dtype=float)\n    x /= np.linalg.norm(x)"),
    "pagerank with unit length": ("        x = x / x.sum()", "        x = x / np.linalg.norm(x)"),
}


@pytest.mark.parametrize("label", MISTAKES_EG)
def test_md02_rejects_mistake(tmp_path, label):
    ref = (MMLEX / "md02-eigen" / "solution_reference.py").read_text()
    old, new = MISTAKES_EG[label]
    assert ref.count(old) == 1, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    with np.errstate(all="ignore"):
        assert not ex.run(LIB.exercises["md02-eigen"], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


def test_md02_reference_starter_and_example(tmp_path):
    d, e = MMLEX / "md02-eigen", LIB.exercises["md02-eigen"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["eigenvalues of [[5, -2], [1, 2]]: (4.0, 3.0)", "rotation by 90 deg: (1j, -1j)", "eigen_check: 3.0 -1.0 None None",
              "lambda = 2: algebraic 3  geometric 2", "defective? True False True", "dominant: 4.0 [0.5774 0.5774 0.5774]",
              "PageRank of two pages: [0.8333 0.1667]", "PageRank of four pages: [0.3871 0.129  0.2903 0.1935]"]:
        assert s in out, (s, out)
    links = np.array([[0, 0, 1, 0.5], [1/3, 0, 0, 0], [1/3, 0.5, 0, 0.5], [1/3, 0.5, 0, 0]])
    assert np.allclose(links.sum(axis=0), 1)
    x = np.array([0.3871, 0.129, 0.2903, 0.1935])
    assert np.allclose(links @ x, x, atol=2e-4)


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_eig2_widget(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            def mount(params):
                return b.js(f"""(async () => {{ const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                    const d = document.createElement('div'); document.body.append(d);
                    w.mountWidget(d, 'eig2', {json.dumps(params)}); const r = d.querySelector('.readout');
                    return {{ ...r.dataset, text: r.textContent }}; }})()""")
            r = mount({"preset": "sym", "x": [2, 0]})
            assert r["eig"] == "no" and "turns it by 26.57°" in r["text"] and r["spectrum"] == "3,1"
            assert mount({"preset": "sym", "x": [1, 1]})["lambda"] == "3"
            assert mount({"preset": "sym", "x": [-1.5, 1.5]})["lambda"] == "1"
            r = mount({"preset": "collapse", "x": [2, -1]})
            assert r["lambda"] == "0" and "kernel" in r["text"]
            r = mount({"preset": "flip", "x": [1, -1]})
            assert r["lambda"] == "−1" and "flipped" in r["text"]
            assert mount({"preset": "shear", "x": [-2, 0]})["lambda"] == "1" and mount({"preset": "shear", "x": [0, 2]})["eig"] == "no"
            assert mount({"preset": "stretch", "x": [0, 3]})["lambda"] == "0.5"
            r = mount({"preset": "rotate", "x": [1, 1], "show": True})
            assert r["eig"] == "no" and r["spectrum"] == "" and "no real eigenvalues" in r["text"] and "turns it by 45°" in r["text"]
            assert mount({"preset": "shear", "x": [1, 0], "show": True})["spectrum"] == "1"
            assert "never an eigenvector" in mount({"preset": "sym", "x": [0, 0]})["text"]
            r = b.js("""(() => { const s = document.querySelector('.widget select'); s.value = 'collapse'; s.dispatchEvent(new Event('change'));
                const h = document.querySelector('.handle'); h.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
                const r = document.querySelector('.readout'); return [r.dataset.preset, h.getAttribute('aria-valuetext'), r.dataset.eig]; })()""")
            assert r == ["collapse", "x (0.50, 0.00)", "no"], r
        finally:
            b.close()


# ---------------------------------------------------------------- md.cholesky-diag

def _chol_or_none(A):
    A = np.asarray(A, float)
    if not np.allclose(A, A.T):
        return None
    try:
        return np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return None


def _diagonalizable(A):
    w, V = np.linalg.eig(np.asarray(A, float))
    return np.abs(w.imag).max() < 1e-9 and np.linalg.matrix_rank(V, tol=1e-6) == len(A)


def test_cd_answer_keys():
    rng = np.random.default_rng(13)
    for _ in range(5):                                              # A^3 = P D^3 P^-1
        P, D = rng.normal(size=(3, 3)), np.diag(rng.normal(size=3))
        A = P @ D @ np.linalg.inv(P)
        assert np.allclose(A @ A @ A, P @ D ** 3 @ np.linalg.inv(P))
    assert q("cd-pre-power").answer == "right"
    # Cholesky: worked, faded, which
    assert np.allclose(_chol_or_none([[4, 2], [2, 5]]), [[2, 0], [1, 2]])
    L = _chol_or_none([[4, 2, -2], [2, 10, 2], [-2, 2, 6]])
    assert np.allclose(L, [[2, 0, 0], [1, 3, 0], [-1, 1, 2]]) and np.isclose(np.prod(np.diag(L)) ** 2, 144)
    l32 = {"right": 1, "nosub": 2 / 3, "sign": 1 / 3, "nodiv": 3}
    assert {k for k, v in l32.items() if np.isclose(v, L[2, 1])} == {q("cd-faded-l32").answer}
    assert np.isclose(2 / 3, 2 / L[1, 1]) and np.isclose(1 / 3, (2 + (-1)) / 3) and np.isclose(3, 2 - (-1) * 1)
    mats = {"ex": [[4, 2], [2, 5]], "indef": [[1, 2], [2, 1]], "nonsym": [[2, 1], [0, 2]], "nine": [[9, 3], [3, 2]], "semi": [[1, 1], [1, 1]]}
    assert {k for k, M in mats.items() if _chol_or_none(M) is not None} == set(q("cd-which").answer)
    assert np.allclose(_chol_or_none(mats["nine"]), [[3, 0], [1, 1]]) and np.allclose(np.linalg.eigvalsh(mats["indef"]), [-1, 3])
    # Cholesky recipe = numpy for random SPD, and the general formulas
    for n in (2, 3, 5):
        M = rng.normal(size=(n, n)); S = M @ M.T + np.eye(n)
        Lr = np.zeros((n, n))
        for j in range(n):
            Lr[j, j] = np.sqrt(S[j, j] - Lr[j, :j] @ Lr[j, :j])
            for i in range(j + 1, n):
                Lr[i, j] = (S[i, j] - Lr[i, :j] @ Lr[j, :j]) / Lr[j, j]
        assert np.allclose(Lr, np.linalg.cholesky(S)) and np.isclose(np.prod(np.diag(Lr)) ** 2, np.linalg.det(S))
    # diagonalization
    A = np.array([[5, -2], [1, 2]], float)
    P, Pi, D = np.array([[2, 1], [1, 1]], float), np.array([[1, -1], [-1, 2]], float), np.diag([4, 3.])
    assert np.allclose(P @ Pi, np.eye(2)) and np.allclose(P @ D, [[8, 3], [4, 3]]) and np.allclose(P @ D @ Pi, A)
    po = {"right": [[1, 2], [1, 1]], "same": [[2, 1], [1, 1]], "transp": [[1, 1], [2, 1]], "inv": [[1, -1], [-1, 2]]}
    ok = {k for k, M in po.items() if abs(np.linalg.det(M)) > 1e-9 and np.allclose(np.array(M) @ np.diag([3, 4.]) @ np.linalg.inv(M), A)}
    assert ok == {q("cd-order").answer}
    dm = {"jordan": [[3, 1], [0, 3]], "tri": [[1, 2], [0, 3]], "sym": [[0, 2], [2, 0]], "rot": [[0, -1], [1, 0]], "scalar": [[2, 0], [0, 2]]}
    assert {k for k, M in dm.items() if _diagonalizable(M)} == set(q("cd-which-diag").answer)
    assert np.allclose(np.array(dm["sym"]) @ [1, 1], [2, 2]) and np.allclose(np.array(dm["sym"]) @ [1, -1], [-2, 2])
    # widget question: semi-axes of A(circle) = singular values = |eigenvalues| for symmetric A
    S = np.array([[3, 1], [1, 3]], float)
    r2 = np.sqrt(0.5)
    Ps = np.array([[r2, -r2], [r2, r2]])
    assert np.allclose(Ps @ np.diag([4, 2.]) @ Ps.T, S) and np.allclose(Ps.T @ Ps, np.eye(2))
    assert np.isclose(np.linalg.svd(S, compute_uv=False).max(), q("cd-widget-axis").answer) and np.isclose(np.linalg.det(S), 8)
    # powers
    assert np.allclose(np.linalg.matrix_power(A, 3), [[101, -74], [37, -10]]) and np.allclose(P @ np.diag([64, 27.]), [[128, 27], [64, 27]])
    assert np.isclose(np.linalg.matrix_power(A, 3)[0, 0], q("cd-power").answer)
    for _ in range(5):
        P2 = rng.normal(size=(3, 3)); d = rng.uniform(0.5, 2, 3)
        B = P2 @ np.diag(d) @ np.linalg.inv(P2)
        assert np.allclose(np.linalg.inv(B), P2 @ np.diag(1 / d) @ np.linalg.inv(P2)) and np.isclose(np.linalg.det(B), np.prod(d))
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        C = Q @ np.diag(d) @ Q.T
        x = rng.normal(size=3)
        assert np.isclose(x @ C @ x, np.sum(d * (Q.T @ x) ** 2)) and x @ C @ x > 0
    # exit quiz
    E = _chol_or_none([[9, 6], [6, 8]])
    assert np.allclose(E, [[3, 0], [2, 2]]) and np.isclose(E[1, 1], q("cd-exit-l22").answer)
    assert np.isclose(np.prod([1, 2, 3]) ** 2, q("cd-exit-det").answer)
    Pc = np.array([[3, 1], [1, 2.]]); Ac = Pc @ np.diag([5, -1.]) @ np.linalg.inv(Pc)
    assert np.allclose(Ac @ Pc[:, 1], -Pc[:, 1]) and q("cd-exit-columns").answer == "right"
    M = np.array([[0.9, 0.5], [0.1, 0.5]])
    assert np.allclose(M @ [5, 1], [5, 1]) and np.allclose(M @ [1, -1], [0.4, -0.4])
    Pm = np.array([[5, 1], [1, -1.]])
    assert np.allclose(np.linalg.inv(Pm), np.array([[1, 1], [1, -5]]) / 6)
    assert np.isclose(np.linalg.matrix_power(M, 200)[0, 0], q("cd-exit-limit").answer, atol=1e-4)
    assert _chol_or_none([[1, 2], [2, 1]]) is None and not _diagonalizable([[3, 1], [0, 3]])
    assert set(q("cd-exit-facts").answer) == {"sym", "inv", "unique"}


MISTAKES_CD = {
    "Cholesky without the subtraction on the diagonal": ("        s = A[j, j] - L[j, :j] @ L[j, :j]", "        s = A[j, j]"),
    "Cholesky without the subtraction below": ("            L[i, j] = (A[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]", "            L[i, j] = A[i, j] / L[j, j]"),
    "Cholesky forgets to divide": ("            L[i, j] = (A[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]", "            L[i, j] = A[i, j] - L[i, :j] @ L[j, :j]"),
    "Cholesky returns the upper factor": ("    return L\n\n\ndef is_positive_definite", "    return L.T\n\n\ndef is_positive_definite"),
    "semidefinite accepted": ("        if s <= 0:", "        if s < 0:"),
    "non-symmetric accepted": ("    if A.shape != (n, n) or not np.allclose(A, A.T):", "    if A.shape != (n, n):"),
    "determinant without the square": ("    return float(np.prod(np.diag(cholesky(A))) ** 2)", "    return float(np.prod(np.diag(cholesky(A))))"),
    "back substitution with L instead of L^T": ("        x[i] = (y[i] - L[i + 1:, i] @ x[i + 1:]) / L[i, i]", "        x[i] = (y[i] - L[i, i + 1:] @ x[i + 1:]) / L[i, i]"),
    "solve skips the second system": ("    return x\n\n\ndef sample_gaussian", "    return y\n\n\ndef sample_gaussian"),
    "samples use L^T z": ("    return mean + Z @ L.T", "    return mean + Z @ L"),
    "samples use the covariance itself": ("    return mean + Z @ L.T", "    return mean + Z @ np.asarray(cov, dtype=float).T"),
    # (no "complex eigenvalues accepted" mutation: conjugate eigenvector pairs have equal real parts, so the rank check catches those matrices too)
    "defective accepted": ("    if np.linalg.matrix_rank(P, tol=1e-6) < A.shape[0]:\n        return None\n", ""),
    "power with P^T": ("    return P @ np.diag(d ** k) @ np.linalg.inv(P)", "    return P @ np.diag(d ** k) @ P.T"),
    "power of the entries": ("    return P @ np.diag(d ** k) @ np.linalg.inv(P)", "    return np.asarray(A, dtype=float) ** k"),
}


@pytest.mark.parametrize("label", MISTAKES_CD)
def test_md03_rejects_mistake(tmp_path, label):
    ref = (MMLEX / "md03-cholesky-diag" / "solution_reference.py").read_text()
    old, new = MISTAKES_CD[label]
    assert ref.count(old) == 1, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    with np.errstate(all="ignore"):
        assert not ex.run(LIB.exercises["md03-cholesky-diag"], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


def test_md03_reference_starter_and_example(tmp_path):
    d, e = MMLEX / "md03-cholesky-diag", LIB.exercises["md03-cholesky-diag"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["L for [[4, 2], [2, 5]]: [[2.0, 0.0], [1.0, 2.0]]", "L for the 3 x 3 example: [[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-1.0, 1.0, 2.0]]",
              "det: 144.0", "positive definite? True False False", "solve: [1. 2. 1.]", "sample mean: [ 1. -2.]",
              "sample covariance: [[4.0, 2.0], [2.0, 5.0]]", "P D P^-1 = [[5.0, -2.0], [1.0, 2.0]]", "A^3 = [[101.0, -74.0], [37.0, -10.0]]",
              "defective / rotation: None None", "click matrix ^ 50: [[0.8333, 0.8333], [0.1667, 0.1667]]"]:
        assert s in out, (s, out)


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_eigdecomp2_widget(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            def mount(params):
                return b.js(f"""(async () => {{ const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                    const d = document.createElement('div'); document.body.append(d);
                    w.mountWidget(d, 'eigdecomp2', {json.dumps(params)}); const r = d.querySelector('.readout');
                    return {{ ...r.dataset, text: r.textContent, disabled: d.querySelector('input[type=range]').disabled }}; }})()""")
            r = mount({"preset": "sym", "stage": 0})
            assert r["axes"] == "1,1" and "still a circle" in r["text"] and r["p1"] == "0.71,0.71"
            r = mount({"preset": "sym", "stage": 1})
            assert r["p1"] == "1,0" and r["p2"] == "0,1" and r["axes"] == "1,1"
            r = mount({"preset": "sym", "stage": 2})
            assert r["axes"] == "4,2" and r["p1"] == "4,0" and r["p2"] == "0,2"
            r = mount({"preset": "sym", "stage": 3})
            assert r["axes"] == "4,2" and r["p1"] == "2.83,2.83" and r["p2"] == "−1.41,1.41"
            r = mount({"preset": "general", "stage": 1})
            assert r["p1"] == "1,0" and r["p2"] == "0,1" and r["axes"] != "1,1", "P^-1 is not a rotation here"
            r = mount({"preset": "general", "stage": 3})
            assert r["p1"] == "8,4" and r["p2"] == "3,3", "A p_i = lambda_i p_i"
            for k in ("shear", "rotate"):
                r = mount({"preset": k})
                assert r["diag"] == "no" and r["disabled"] and "Not diagonalizable" in r["text"]
            r = b.js("""(() => { const s = document.querySelector('.widget select'); s.value = 'sym'; s.dispatchEvent(new Event('change'));
                const g = document.querySelector('.widget input[type=range]'); g.value = '2'; g.dispatchEvent(new Event('input'));
                const r = document.querySelector('.readout'); return [r.dataset.preset, r.dataset.stage, r.dataset.axes, g.disabled]; })()""")
            assert r == ["sym", "2", "4,2", False], r
        finally:
            b.close()


# ---------------------------------------------------------------- md.svd

def test_sv_answer_keys():
    sv = lambda M: np.linalg.svd(np.asarray(M, float), compute_uv=False)
    rng = np.random.default_rng(14)
    assert np.allclose(sv([[3, 0], [0, -2]]), [3, 2]) and q("sv-pre-axes").answer == "abs"
    # shapes question
    A = rng.normal(size=(5, 2)) @ rng.normal(size=(2, 3))
    U, s, Vt = np.linalg.svd(A)
    assert U.shape == (5, 5) and Vt.shape == (3, 3) and np.sum(s > 1e-10) == 2 and (s >= 0).all()
    assert set(q("sv-shape").answer) == {"u", "v", "two"}
    # widget question
    W = np.array([[2, -1], [1, 2]], float)
    assert np.allclose(W.T @ W, 5 * np.eye(2)) and np.allclose(sv(W), [np.sqrt(5)] * 2)
    wo = {"right": [5 ** .5] * 2, "entries": [2, 1], "ata": [5, 5], "rank": [5 ** .5, 0]}
    assert {k for k, v in wo.items() if np.allclose(sv(W), v)} == {q("sv-widget-circle").answer}
    # worked example
    A = np.array([[1, 1], [0, 1], [1, 0]], float)
    v1, v2 = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)
    assert np.allclose(A.T @ A, [[2, 1], [1, 2]]) and np.allclose(A.T @ A @ v1, 3 * v1) and np.allclose(A.T @ A @ v2, v2)
    u1, u2, u3 = A @ v1 / np.sqrt(3), A @ v2, np.array([1, -1, -1]) / np.sqrt(3)
    assert np.allclose(u1, np.array([2, 1, 1]) / np.sqrt(6)) and np.allclose(u2, np.array([0, -1, 1]) / np.sqrt(2))
    Uw = np.column_stack([u1, u2, u3]); Sw = np.array([[np.sqrt(3), 0], [0, 1], [0, 0]])
    assert np.allclose(Uw.T @ Uw, np.eye(3)) and np.allclose(Uw @ Sw @ np.column_stack([v1, v2]).T, A)
    # faded example
    F = np.array([[3, 0], [4, 5]], float)
    assert np.allclose(F.T @ F, [[25, 20], [20, 25]]) and np.allclose(sv(F) ** 2, [45, 5])
    fu1, fu2 = F @ v1 / np.sqrt(45), F @ v2 / np.sqrt(5)
    assert np.allclose(fu1, np.array([1, 3]) / np.sqrt(10)) and np.allclose(F @ v1, np.array([3, 9]) / np.sqrt(2))
    fo = {"right": np.array([3, -1]) / np.sqrt(10), "v2": v2, "unnorm": np.array([3, -1.]), "u1": fu1}
    assert {k for k, v in fo.items() if np.allclose(v, fu2)} == {q("sv-faded-u2").answer}
    assert np.isclose(np.prod(sv(F)), abs(np.linalg.det(F)))
    # from A^T A
    for _ in range(3):
        Q2, _ = np.linalg.qr(rng.normal(size=(2, 2))); Q3, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        B = Q2 @ np.array([[4, 0, 0], [0, 3, 0.]]) @ Q3.T
        assert np.allclose(np.sort(np.linalg.eigvalsh(B.T @ B)), [0, 9, 16]) and np.allclose(sv(B), [4, 3])
    assert q("sv-from-ata").answer == "right"
    # symmetric with a negative eigenvalue (the note on the book's p. 127)
    Sy = np.array([[1, 2], [2, -2]], float)
    assert np.allclose(np.linalg.eigvalsh(Sy), [-3, 2]) and np.allclose(sv(Sy), [3, 2])
    for _ in range(5):
        M = rng.normal(size=(3, 3)); M = M @ M.T
        Us, ss, Vts = np.linalg.svd(M); w, P = np.linalg.eigh(M)
        assert np.allclose(ss, w[::-1]) and np.allclose(np.abs(Us.T @ P[:, ::-1]), np.eye(3), atol=1e-6)
    # proof claim, construction, AA^T
    for _ in range(5):
        A = rng.normal(size=(4, 3))
        lam, V = np.linalg.eigh(A.T @ A)
        G = (A @ V).T @ (A @ V)
        assert np.allclose(G, np.diag(lam), atol=1e-9)
        nz = lambda x: np.sort(x[np.abs(x) > 1e-9])
        assert np.allclose(nz(np.linalg.eigvalsh(A @ A.T)), nz(lam))
    assert set(q("sv-compare").answer) == {"every", "ata", "kernel"}
    # ratings example
    R = np.array([[5, 4, 0], [4, 5, 1], [0, 1, 4], [0, 0, 5]], float)
    U, s, Vt = np.linalg.svd(R)
    assert np.allclose(s, [9.14, 6.34, 1.09], atol=0.005)
    sgn1, sgn2 = np.sign(U[0, 0]), np.sign(U[3, 1])
    assert np.allclose(sgn1 * U[:, 0], [0.68, 0.70, 0.17, 0.12], atol=0.005) and np.allclose(sgn1 * Vt[0], [0.68, 0.70, 0.22], atol=0.005)
    assert np.allclose(sgn2 * U[:, 1], [-0.23, -0.06, 0.60, 0.77], atol=0.005) and np.allclose(sgn2 * Vt[1], [-0.21, -0.09, 0.97], atol=0.005)
    x = np.array([1, 0, 4, 5.])
    c1, c2 = abs(U[:, 0] @ x) / np.linalg.norm(x), abs(U[:, 1] @ x) / np.linalg.norm(x)
    assert np.isclose(c1, 0.30, atol=0.01) and np.isclose(c2, 0.92, atol=0.01) and q("sv-ratings").answer == "u2"
    # exit quiz
    assert np.isclose(sv([[0, 4], [-3, 0]])[0], q("sv-exit-sigma").answer)
    assert np.linalg.svd(rng.normal(size=(2, 4)))[0].shape == (2, 2) and q("sv-exit-shape").answer == "right"
    assert np.isclose(np.linalg.norm([6, 8]), q("sv-exit-image").answer)
    so = {"right": [3, 2], "eig": [2, -3], "sq": [9, 4], "diag": [1, 2]}
    assert {k for k, v in so.items() if np.allclose(sorted(v, reverse=True), sv(Sy))} == {q("sv-exit-sym").answer}
    for _ in range(5):
        A = rng.normal(size=(3, 4)); x = rng.normal(size=4); x /= np.linalg.norm(x)
        assert np.linalg.norm(A @ x) <= sv(A)[0] + 1e-12
        U, s, Vt = np.linalg.svd(A)
        assert np.allclose(A @ A.T @ U, U @ np.diag(s ** 2))
    assert set(q("sv-exit-facts").answer) == {"rank", "aat", "max"}


MISTAKES_SV = {
    "eigenvectors not re-sorted": ("    order = np.argsort(lam)[::-1]", "    order = np.arange(len(lam))"),
    "singular values without square roots": ("    s = np.sqrt(np.clip(lam, 0.0, None))[: min(m, n)]", "    s = np.clip(lam, 0.0, None)[: min(m, n)]"),
    "u_i not divided by sigma_i": ("            us.append(A @ V[:, i] / s[i])", "            us.append(A @ V[:, i])"),
    "u_i from the wrong side": ("            us.append(A @ V[:, i] / s[i])", "            us.append(V[:, i][: m] if n >= m else np.pad(V[:, i], (0, m - n)))"),
    "returns V instead of V^T": ("    return U, s, V.T", "    return U, s, V"),
    "tiny singular values kept": ("    s = np.where(s > tol * max(1.0, s[0] if len(s) else 0.0), s, 0.0)\n", ""),
    "basis not completed": ("        if len(cols) == m:\n            break\n", "        break\n"),
    "completion keeps dependent vectors": ("        if np.linalg.norm(w) > 1e-8:\n            cols.append(w / np.linalg.norm(w))",
                                           "        cols.append(w / max(np.linalg.norm(w), 1e-300))"),
    "rank counts all singular values": ("    return int(np.sum(s > tol * max(1.0, s[0]))) if len(s) else 0", "    return len(s)"),
    "kernel misses v_{m+1..n}": ("    r = int(np.sum(s > 0))\n    return Vt[r:].T", "    r = int(np.sum(s > 0))\n    return Vt[r:len(s)].T"),
    "kernel takes the first rows": ("    r = int(np.sum(s > 0))\n    return Vt[r:].T", "    r = int(np.sum(s > 0))\n    return Vt[: Vt.shape[0] - r].T"),
    "lstsq multiplies by sigma": ("            x += (U[:, i] @ b) / s[i] * Vt[i]", "            x += (U[:, i] @ b) * s[i] * Vt[i]"),
    "lstsq divides by zero sigmas too": ("        if s[i] > 0:\n            x +=", "        if True:\n            x +="),
}


@pytest.mark.parametrize("label", MISTAKES_SV)
def test_md04_rejects_mistake(tmp_path, label):
    ref = (MMLEX / "md04-svd" / "solution_reference.py").read_text()
    old, new = MISTAKES_SV[label]
    assert ref.count(old) == 1, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    with np.errstate(all="ignore"):
        assert not ex.run(LIB.exercises["md04-svd"], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


def test_md04_reference_starter_and_example(tmp_path):
    d, e = MMLEX / "md04-svd", LIB.exercises["md04-svd"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["singular values: [1.7321 1.    ]", "U S V^T == A? True  U orthogonal? True", "faded example: [45.  5.]",
              "ratings: [9.1408 6.3446 1.092 ]", "rank: 2  kernel: [0.4082 0.8165 0.4082]", "rank of a rank-1 matrix: 1",
              "line fit: [0.8333 1.5   ]", "[ 0.6  0.8  0. ]"]:
        assert s in out, (s, out)


def test_md04_reference_is_robust():
    """The A^T A route squares rounding errors; the tolerance must still find the right rank on many random matrices."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("md04ref", MMLEX / "md04-svd" / "solution_reference.py")
    ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
    for seed in range(150):
        rng = np.random.default_rng(1000 + seed)
        m, n = rng.integers(1, 9, size=2)
        r = int(rng.integers(0, min(m, n) + 1))
        A = rng.normal(size=(m, r)) @ rng.normal(size=(r, n))
        U, s, Vt = ref.svd(A)
        S = np.zeros((m, n)); S[: len(s), : len(s)] = np.diag(s)
        assert np.allclose(U.T @ U, np.eye(m), atol=1e-8) and np.allclose(U @ S @ Vt, A, atol=1e-7) and ref.rank(A) == r, seed


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_svd2_widget(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            def mount(params):
                return b.js(f"""(async () => {{ const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                    const d = document.createElement('div'); document.body.append(d);
                    w.mountWidget(d, 'svd2', {json.dumps(params)}); const r = d.querySelector('.readout');
                    return {{ ...r.dataset, text: r.textContent }}; }})()""")
            for a1, a2 in ([[3, 1], [-1, 2]], [[3, 4], [0, 5]], [[1, -2], [0.5, 3]], [[-2, 1], [1.5, -0.5]]):
                A = np.column_stack([a1, a2]).astype(float)
                s = np.linalg.svd(A, compute_uv=False)
                r = mount({"a1": a1, "a2": a2, "stage": 3})
                want = ",".join(f"{v:.2f}".rstrip("0").rstrip(".") for v in s).replace("-", "−")
                assert r["sigma"] == want, (a1, a2, r["sigma"], want)
                u1 = np.array([float(t.replace("−", "-")) for t in r["u1"].split(",")])
                v1 = np.array([float(t.replace("−", "-")) for t in r["v1"].split(",")])
                assert np.allclose(A @ v1, s[0] * u1, atol=0.05)
                w1 = np.array([float(t.replace("−", "-")) for t in r["w1"].split(",")])
                assert np.allclose(w1, s[0] * u1, atol=0.06), "step 3: v1 -> sigma1 u1 (u1 is rounded to 2 decimals)"
                r = mount({"a1": a1, "a2": a2, "stage": 2})
                w1 = np.array([float(t.replace("−", "-")) for t in r["w1"].split(",")])
                assert np.allclose(w1, [s[0], 0], atol=0.02), "step 2: sigma1 e1"
                assert mount({"a1": a1, "a2": a2, "stage": 1})["w1"] == "1,0"
            r = mount({"a1": [3, 4], "a2": [0, 5], "stage": 3})
            assert r["sigma"] == "6.71,2.24" and r["u1"] == "0.32,0.95" and r["v1"] == "0.71,0.71"
            r = mount({"a1": [2, 1], "a2": [-1, 2], "stage": 3})
            assert r["sigma"] == "2.24,2.24" and "image is a circle" in r["text"]
            r = mount({"a1": [2, 1], "a2": [4, 2], "stage": 3})
            assert r["sigma"].endswith(",0") and "kernel" in r["text"]
            assert mount({"a1": [0, 0], "a2": [0, 0], "stage": 3})["sigma"] == "0,0"
            r = b.js("""(() => { const g = document.querySelector('.widget input[type=range]'); g.value = '0'; g.dispatchEvent(new Event('input'));
                const h = document.querySelectorAll('.handle')[0]; h.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
                const r = document.querySelector('.readout'); return [r.dataset.stage, r.dataset.sigma, h.getAttribute('aria-valuetext')]; })()""")
            assert r == ["0", "0.5,0", "Ae₁ (0.50, 0.00)"], r
        finally:
            b.close()


# ---------------------------------------------------------------- md.approx

def _lowrank_image():
    A = np.zeros((32, 32))
    for i in range(32):
        for j in range(32):
            v = 0.85 if i < 22 else 0.35
            if (i - 6) ** 2 + (j - 24) ** 2 <= 16: v = 1.0
            if 8 <= i <= 13 and abs(j - 11.5) <= i - 7.5: v = 0.5
            if 14 <= i < 24 and 6 <= j <= 17: v = 0.15
            if 18 <= i < 24 and 10 <= j <= 12: v = 0.6
            if 16 <= i <= 18 and 14 <= j <= 16: v = 0.95
            A[i, j] = v
    return A


def _trunc(A, k):
    U, s, Vt = np.linalg.svd(np.asarray(A, float))
    return (U[:, :k] * s[:k]) @ Vt[:k]


def test_ap_answer_keys():
    rng = np.random.default_rng(15)
    n2 = lambda M: np.linalg.norm(np.asarray(M, float), 2)
    # prequestion and storage
    po = {"right": 5 * (100 + 80 + 1), "full": 8000, "five": 500, "times": 40000}
    assert [k for k, v in po.items() if v == 905] == [q("ap-pre-storage").answer]
    assert 20 * (1000 + 800 + 1) == q("ap-storage").answer and 1432 * 1910 == 2735120 and 5 * (1432 + 1910 + 1) == 16715
    assert 16715 / 2735120 < 0.0062
    # column-times-row expansion and the worked example
    B, C = rng.normal(size=(4, 3)), rng.normal(size=(3, 5))
    assert np.allclose(B @ C, sum(np.outer(B[:, i], C[i]) for i in range(3)))
    A = np.array([[3, 0], [4, 5]], float)
    u1, u2 = np.array([1, 3]) / 10 ** .5, np.array([3, -1]) / 10 ** .5
    v1, v2 = np.array([1, 1]) / 2 ** .5, np.array([1, -1]) / 2 ** .5
    L1, L2 = 45 ** .5 * np.outer(u1, v1), 5 ** .5 * np.outer(u2, v2)
    assert np.allclose(L1, [[1.5, 1.5], [4.5, 4.5]]) and np.allclose(L2, [[1.5, -1.5], [-0.5, 0.5]]) and np.allclose(L1 + L2, A)
    assert np.allclose(_trunc(A, 1), L1) and np.isclose(n2(A - L1), 5 ** .5)
    # widget image
    I = _lowrank_image()
    s = np.linalg.svd(I, compute_uv=False)
    assert np.linalg.matrix_rank(I) == q("ap-widget-rank").answer == 13 and s[13] < 1e-10 * s[0] and s[12] > 1e-3
    assert np.allclose(_trunc(I, 13), I) and not np.allclose(_trunc(I, 12), I)
    assert np.isclose(s[0], 21.56, atol=0.005) and np.isclose(s[1], 3.76, atol=0.005)
    # spectral norm
    assert np.isclose(n2(np.outer([1, 2, 2], [3, 4])), q("ap-norm-rank1").answer) and np.isclose(n2([[1, 1], [1, 1]]), 2)
    for _ in range(5):
        M = rng.normal(size=(4, 3)); x = rng.normal(size=3)
        assert np.linalg.norm(M @ x) <= n2(M) * np.linalg.norm(x) + 1e-12
        U, sv, Vt = np.linalg.svd(M)
        W = Vt[:2].T @ rng.normal(size=2)                                  # span(v1, v2): stretched by at least sigma_2
        assert np.linalg.norm(M @ W) >= sv[1] * np.linalg.norm(W) - 1e-12
    # Eckart-Young
    for _ in range(4):
        m, n = rng.integers(3, 7, size=2); M = rng.normal(size=(m, n)); sv = np.linalg.svd(M, compute_uv=False)
        for k in range(1, min(m, n)):
            assert np.isclose(n2(M - _trunc(M, k)), sv[k])
            for _ in range(20):
                Bk = rng.normal(size=(m, k)) @ rng.normal(size=(k, n))
                assert n2(M - Bk) >= sv[k] - 1e-9
                St = np.vstack([np.linalg.svd(Bk)[2][k:], np.linalg.svd(M)[2][: k + 1]])   # basis of ker B, then v_1..v_{k+1}
                assert np.linalg.matrix_rank(Bk) == k and len(St) == n + 1 and np.linalg.matrix_rank(St) < len(St)   # dependent: they intersect
    assert q("ap-faded-dim").answer == "right"
    D = np.diag([10., 6, 3, 1])
    eo = {"right": 3, "last": 1, "sum": 4, "kept": 6}
    assert [k for k, v in eo.items() if np.isclose(v, n2(D - _trunc(D, 2)))] == [q("ap-error").answer]
    assert np.isclose(n2(np.diag([0, 0, 3., 1])), 3)
    # ratings
    R = np.array([[5, 4, 0], [4, 5, 1], [0, 1, 4], [0, 0, 5]], float)
    R1 = np.array([[4.21, 4.35, 1.35], [4.37, 4.51, 1.40], [1.07, 1.10, 0.34], [0.74, 0.76, 0.24]])
    R2 = np.array([[4.52, 4.48, -0.06], [4.45, 4.55, 1.06], [0.25, 0.75, 4.03], [-0.31, 0.31, 4.96]])
    assert np.allclose(_trunc(R, 1), R1, atol=0.006) and np.allclose(_trunc(R, 2), R2, atol=0.006)
    assert np.isclose(n2(R - _trunc(R, 2)), 1.09, atol=0.005) and np.isclose(n2(R), 9.14, atol=0.005)
    assert q("ap-ratings").answer == "right"
    # phylogeny
    J, P = np.array([[1, 1], [0, 1.]]), np.array([[1, 0], [0, 0.]])
    rot = np.array([[0, -1], [1, 0.]])
    assert np.linalg.det(J) == 1 and np.linalg.matrix_rank(J - np.eye(2)) == 1                  # one eigenvector only: defective
    assert np.linalg.det(P) == 0
    assert np.allclose(rot.T @ rot, np.eye(2)) and np.allclose(rot.T @ rot, rot @ rot.T) and np.allclose(np.sort_complex(np.linalg.eigvals(rot)), [-1j, 1j])
    assert set(q("ap-tree").answer) == {"orth-inv", "pd-chol", "diag-sym"}
    for _ in range(3):
        Ap = rng.normal(size=(3, 3)); Ap = Ap @ Ap.T + 0.1 * np.eye(3)
        np.linalg.cholesky(Ap)
    # pseudo-inverse claim: A+ b is the shortest least-squares solution
    Lr = rng.normal(size=(5, 2)) @ rng.normal(size=(2, 4)); b = rng.normal(size=5)
    U, sv, Vt = np.linalg.svd(Lr); Sp = np.zeros((4, 5)); Sp[:2, :2] = np.diag(1 / sv[:2])
    assert np.allclose(Vt.T @ Sp @ U.T @ b, np.linalg.lstsq(Lr, b, rcond=None)[0])
    # exit quiz
    assert np.isclose(n2(np.diag([7., 4, 1]) - _trunc(np.diag([7., 4, 1]), 1)), q("ap-exit-error").answer)
    assert 3 * (50 + 40 + 1) == q("ap-exit-storage").answer
    no = {"right": 5, "first": 2, "neg": -5, "frob": 29 ** .5}
    assert [k for k, v in no.items() if np.isclose(v, n2([[2, 0], [0, -5]]))] == [q("ap-exit-norm").answer]
    def inv_not_real_diag(M):
        M = np.asarray(M, float); w, V = np.linalg.eig(M)
        real_diag = np.allclose(w.imag, 0) and np.linalg.matrix_rank(V.real, tol=1e-8) == len(M)
        return abs(np.linalg.det(M)) > 1e-12 and not real_diag
    to = {"right": rot, "proj": P, "sym": [[2, 1], [1, 2]], "nil": [[0, 1], [0, 0]]}
    assert [k for k, v in to.items() if inv_not_real_diag(v)] == [q("ap-exit-tree").answer]
    assert set(q("ap-exit-facts").answer) == {"rank", "best", "orth-normal"}


MISTAKES_AP = {
    "keeps k + 1 terms": ("    k = min(k, len(s))\n", "    k = min(k + 1, len(s))\n"),
    "keeps the smallest terms": ("    return (U[:, :k] * s[:k]) @ Vt[:k]", "    return (U[:, len(s) - k:len(s)] * s[len(s) - k:]) @ Vt[len(s) - k:len(s)]"),
    "forgets the singular values": ("    return (U[:, :k] * s[:k]) @ Vt[:k]", "    return U[:, :k] @ Vt[:k]"),
    "returns the eigenvalue of A^T A": ("        new = np.linalg.norm(A @ x)", "        new = np.linalg.norm(A.T @ (A @ x))"),
    "stops after one step": ("        if abs(new - sigma) <= tol * max(1.0, new):", "        if True:"),
    "start vector of ones": ("    x = np.random.default_rng(0).normal(size=A.shape[1])", "    x = np.ones(A.shape[1])"),
    "zero matrix crashes": ("        if ny == 0.0:\n            return 0.0\n", ""),
    "strict boundary": ("        if s[k] <= rel_err * s[0]:", "        if s[k] < rel_err * s[0]:"),
    "off by one rank": ("            return k\n    return len(s)", "            return k + 1\n    return len(s)"),
    "never full rank": ("            return k\n    return len(s)", "            return k\n    return len(s) - 1"),
    "invertible by determinant": ("    if s[-1] > tol * max(1.0, s[0]):", "    if abs(np.linalg.det(A)) > 0:"),
    "orthogonal without normal": ("    if close(A.T @ A, A @ A.T):", "    if close(A.T @ A, A @ A.T) and not close(A.T @ A, np.eye(n)):"),
    "semidefinite counts": ("        if np.linalg.eigvalsh((A + A.T) / 2).min() > tol:", "        if np.linalg.eigvalsh((A + A.T) / 2).min() > -tol:"),
    "every diagonal is identity": ("        if close(A, np.eye(n)):", "        if True:"),
    "nonsquare gets labels": ("    if m != n:\n        return set()\n", "    if m != n:\n        return {\"square\"}\n"),
}


@pytest.mark.parametrize("label", MISTAKES_AP)
def test_md05_rejects_mistake(tmp_path, label):
    ref = (MMLEX / "md05-approx" / "solution_reference.py").read_text()
    old, new = MISTAKES_AP[label]
    assert ref.count(old) == 1, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    with np.errstate(all="ignore"):
        assert not ex.run(LIB.exercises["md05-approx"], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


def test_md05_reference_starter_and_example(tmp_path):
    d, e = MMLEX / "md05-approx", LIB.exercises["md05-approx"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["[[1.5 1.5]\n [4.5 4.5]]", "||A - A(1)||_2 = 2.2361", "||xy^T||_2 = 15.0", "[-0.31  0.31  4.96]", "error of A(2): 1.092",
              "rank for 15% error: 2", "noisy error: 1.156  after rank-2 truncation: 0.736",
              "[[0, -1], [1, 0]] ['invertible', 'normal', 'orthogonal', 'square']", "[[1, 1], [0, 1]] ['invertible', 'square']", "[[1, 2, 3]] []"]:
        assert s in out, (s, out)


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_lowrank_widget(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    I = _lowrank_image()
    s = np.linalg.svd(I, compute_uv=False)
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            def mount(params):
                return b.js(f"""(async () => {{ const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                    const d = document.createElement('div'); document.body.append(d);
                    w.mountWidget(d, 'lowrank', {json.dumps(params)}); const r = d.querySelector('.readout');
                    return {{ ...r.dataset, text: r.textContent }}; }})()""")
            parse = lambda t: np.array([[float(x.replace("−", "-")) for x in row.split(",")] for row in t.split(";")])
            r = mount({"k": 1, "mode": "approx"})
            assert np.allclose(parse(r["image"]), I), "the JS image matches the Python one"
            sig = np.array([float(x) for x in r["sigma"].split(",")])
            assert np.allclose(sig, s[:16], atol=1e-4)
            for k in (0, 1, 2, 4, 8, 12, 13, 16):
                r = mount({"k": k, "mode": "approx"})
                assert np.allclose(parse(r["recon"]), _trunc(I, k), atol=2e-4), k
                assert np.isclose(float(r["err"]), s[k] if k < 13 else 0, atol=1e-4) and r["store"] == str(65 * k)
            assert "σ₁₄ = 0: Â(13) = A exactly" in mount({"k": 13, "mode": "approx"})["text"]
            r = mount({"k": 2, "mode": "layer"})
            assert "σ₂u₂v₂ᵀ" in r["text"] and "σ₃ = 2.00" in r["text"]
            r = b.js("""(() => { const g = document.querySelector('.widget-controls input'); g.value = '4'; g.dispatchEvent(new Event('input'));
                document.querySelector('button[data-mode=error]').click(); const r = document.querySelector('.readout');
                return [r.dataset.k, r.dataset.mode, document.querySelector('button[data-mode=error]').getAttribute('aria-pressed'), r.dataset.err]; })()""")
            assert r == ["4", "error", "true", f"{s[4]:.4f}".rstrip("0")], r
        finally:
            b.close()
