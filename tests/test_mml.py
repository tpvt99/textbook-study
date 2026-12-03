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
