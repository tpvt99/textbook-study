"""Exercise tests must accept every correct approach and reject typical wrong ones.

Solvers are only accurate to ~1e-3 on these problems, so tolerances that are too tight fail
correct code; too loose and wrong code passes. These variants pin both sides.
"""

import textwrap

import pytest

from studyengine import exercises as ex
from studyengine.content import load_library
from conftest import BOOK, REPO

LIB = load_library(REPO / "books")[BOOK]

HEAD = """import numpy as np
import cvxpy as cp

def _solve(V, p):
    V = np.asarray(V, float); p = np.asarray(p, float)
    if V.ndim != 2 or p.ndim != 1 or V.shape[1] != p.shape[0]:
        raise ValueError("shape")
    th = cp.Variable(V.shape[0])
    cp.Problem(cp.Minimize({obj}), {cons}).solve()
    t = th.value
    {post}
    return V.T @ t, t
"""
NORM, SQ = "cp.norm(V.T @ th - p, 2)", "cp.sum_squares(V.T @ th - p)"
CLIP, RENORM = "t = np.clip(t, 0, None)", "t = np.clip(t, 0, None); t = t / t.sum()"
API = {"cs01-hull-projection": ("project_onto_hull", "in_hull"), "cs02-cone-membership": ("project_onto_cone", "in_cone")}

CASES = [
    ("cs01-hull-projection", NORM, "[th >= 0, cp.sum(th) == 1]", RENORM, True),
    ("cs01-hull-projection", SQ, "[th >= 0, cp.sum(th) == 1]", RENORM, True),
    ("cs01-hull-projection", NORM, "[th >= 0]", CLIP, False),            # forgot sum = 1
    ("cs01-hull-projection", NORM, "[cp.sum(th) == 1]", "pass", False),  # forgot th >= 0
    ("cs02-cone-membership", NORM, "[th >= 0]", CLIP, True),
    ("cs02-cone-membership", SQ, "[th >= 0]", CLIP, True),
    ("cs02-cone-membership", NORM, "[th >= 0, cp.sum(th) == 1]", RENORM, False),  # hull, not cone
    ("cs02-cone-membership", NORM, "[]", "pass", False),                           # span, not cone
]


@pytest.mark.parametrize("exid,obj,cons,post,should_pass", CASES)
def test_variant(tmp_path, exid, obj, cons, post, should_pass):
    f, m = API[exid]
    code = HEAD.format(obj=obj, cons=cons, post=post) + textwrap.dedent(f"""
        def {f}(V, p):
            return _solve(V, p)

        def {m}(V, p, tol=1e-3):
            x, _ = _solve(V, p)
            return bool(np.linalg.norm(x - np.asarray(p, float)) <= tol)
        """)
    (tmp_path / "solution.py").write_text(code)
    r = ex.run(LIB.exercises[exid], tmp_path)
    assert r.all_passed == should_pass, r.output[-2000:]


# ---------------------------------------------------------------- cs03: closed-form geometry
REF3 = (REPO / "books" / BOOK / "exercises" / "code" / "cs03-hyperplane-geometry" / "solution_reference.py").read_text()
MISTAKES3 = {
    "divides by ||a|| instead of ||a||^2": ("(b - a @ x0) / (a @ a) * a", "(b - a @ x0) / np.linalg.norm(a) * a"),
    "projects inside points too": ("if a @ x0 > b else x0.copy()", "if True else x0.copy()"),
    "wrong sign of d": ("0.5 * (q @ q - p @ p)", "0.5 * (p @ p - q @ q)"),
    "c points the wrong way": ("return q - p, 0.5", "return p - q, 0.5"),
    "no error for a = 0": ('if not np.any(a):\n        raise ValueError("a must be nonzero")', "pass"),
}


@pytest.mark.parametrize("label", MISTAKES3)
def test_cs03_rejects_mistake(tmp_path, label):
    old, new = MISTAKES3[label]
    assert old in REF3, label
    (tmp_path / "solution.py").write_text(REF3.replace(old, new))
    r = ex.run(LIB.exercises["cs03-hyperplane-geometry"], tmp_path)
    assert not r.all_passed, f"tests accepted a wrong solution ({label})"


# ---------------------------------------------------------------- cs04: affine hulls
REF4 = (REPO / "books" / BOOK / "exercises" / "code" / "cs04-affine-hull" / "solution_reference.py").read_text()
MISTAKES4 = {
    "rank of the points instead of their differences": ("D = V[1:] - V[0]", "D = V"),
    "assumes k points span dimension k - 1": ("d = int((s > tol).sum())", "d = min(D.shape[0], D.shape[1])"),
    "forgets the offset b": ("return A, A @ V[0]", "return A, np.zeros(A.shape[0])"),
    "uses the row space instead of its complement": ("return V, d, Vt[d:]", "return V, d, Vt[:d]"),
}


@pytest.mark.parametrize("label", MISTAKES4)
def test_cs04_rejects_mistake(tmp_path, label):
    old, new = MISTAKES4[label]
    assert old in REF4, label
    (tmp_path / "solution.py").write_text(REF4.replace(old, new))
    r = ex.run(LIB.exercises["cs04-affine-hull"], tmp_path)
    assert not r.all_passed, f"tests accepted a wrong solution ({label})"


# ---------------------------------------------------------------- cs05: norm balls, ellipsoids, SOC
REF5 = (REPO / "books" / BOOK / "exercises" / "code" / "cs05-balls-ellipsoids" / "solution_reference.py").read_text()
MISTAKES5 = {
    "P = A^T A instead of A A^T": ("return A @ A.T", "return A.T @ A"),
    "eigenvalues instead of their square roots": ("return np.sqrt(lam[order]), V[:, order]", "return lam[order], V[:, order]"),
    "smallest semi-axis first": ("order = np.argsort(lam)[::-1]", "order = np.argsort(lam)"),
    "forgets the absolute value in l_p": ("np.sum(np.abs(x) ** p)", "np.sum(x ** p)"),
    "projects inside points too": ("return x0.copy() if n <= r else", "return x0.copy() if False else"),
    "SOC: scales by s instead of (s + t) / 2": ("a = (s + t) / 2", "a = s"),
    "SOC: misses the negative-cone case": ("if s <= -t:\n        return np.zeros_like(x), 0.0", "if False:\n        pass"),
    "accepts p < 1": ('if p < 1:\n        raise ValueError("p must be at least 1")', "pass"),
}


@pytest.mark.parametrize("label", MISTAKES5)
def test_cs05_rejects_mistake(tmp_path, label):
    old, new = MISTAKES5[label]
    assert old in REF5, label
    (tmp_path / "solution.py").write_text(REF5.replace(old, new))
    r = ex.run(LIB.exercises["cs05-balls-ellipsoids"], tmp_path)
    assert not r.all_passed, f"tests accepted a wrong solution ({label})"
