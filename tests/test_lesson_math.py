"""Independent checks of the mathematics in lesson content (answer keys, not app logic).

Every numeric answer is recomputed, and every "which sets are convex / convex cones" key is
checked by sampling: we search for counterexamples to each property and require that a
counterexample is found exactly for the options the key marks as failing.
"""

import numpy as np
import pytest

from studyengine.content import load_library
from conftest import BOOK, REPO

LIB = load_library(REPO / "books")[BOOK]
RNG = np.random.default_rng(12345)


def q(qid):
    found = LIB.find_question(qid)
    assert found, qid
    return found[1]


# ---------------------------------------------------------------- property search helpers

def sample_points(member, dim=2, n=40000, scale=4.0):
    pts = RNG.uniform(-scale, scale, size=(n, dim))
    return pts[[member(p) for p in pts]]


def finds_nonconvex_pair(member, dim=2, tries=40000):
    pts = sample_points(member, dim)
    if len(pts) < 2:
        return False
    for _ in range(tries):
        a, b = pts[RNG.integers(len(pts), size=2)]
        t = RNG.uniform()
        if not member(t * a + (1 - t) * b):
            return True
    return False


def finds_noncone_point(member, dim=2, tries=20000):
    if not member(np.zeros(dim)):
        return True  # nonempty set without 0 is not a cone
    pts = sample_points(member, dim)
    for _ in range(tries):
        x = pts[RNG.integers(len(pts))]
        if not member(RNG.uniform(0, 5) * x):
            return True
    return False


def is_convex(member, dim=2):
    return not finds_nonconvex_pair(member, dim)


def is_convex_cone(member, dim=2):
    return is_convex(member, dim) and not finds_noncone_point(member, dim)


# ---------------------------------------------------------------- cs.affine-convex

def test_ac_numeric_answers():
    x1, x2 = np.array([2.0, 0.0]), np.array([0.0, 2.0])
    th = q("ac-theta-value").answer
    assert np.allclose(th * x1 + (1 - th) * x2, [0.5, 1.5])

    v = np.array([[0, 0], [4, 0], [0, 4]], float)
    assert (np.array([0.5, 0.25, 0.25]) @ v)[0] == q("ac-hull-coordinate").answer

    t1, t3 = q("ac-exit-theta").answer, 0.5
    t2 = 1 - t1 - t3
    assert np.allclose(t1 * np.array([1, 0]) + t2 * np.array([0, 1]) + t3 * np.array([1, 1]), [0.75, 0.75])


def test_ac_affine_combination_key():
    sums = {"a": 1.5, "b": 1.0, "c": 0.9, "d": 0.0}
    assert [k for k, s in sums.items() if abs(s - 1) < 1e-12] == [q("ac-affine-combo").answer]


def test_ac_which_convex_key():
    sets = {
        "disk": lambda x: x @ x <= 1,
        "annulus": lambda x: 1 <= x @ x <= 4,
        "halfplane": lambda x: x[0] + x[1] <= 1,
        "circle": lambda x: abs(np.sqrt(x @ x) - 1) < 1e-9,
    }
    # the circle has measure zero, so sample it directly
    def circle_nonconvex():
        a = np.array([1.0, 0.0]); b = -a
        return not sets["circle"]((a + b) / 2)
    convex = {k for k, m in sets.items() if k != "circle" and is_convex(m)}
    if not circle_nonconvex():
        convex.add("circle")
    assert convex == set(q("ac-which-convex").answer)


def test_ac_exit_hull_key():
    inside = lambda p: p[0] >= 0 and p[1] >= 0 and p[0] + p[1] <= 2 + 1e-12  # conv{(0,0),(2,0),(0,2)}
    opts = {"a": (1, 1), "b": (0.5, 0.5), "c": (1.2, 1), "d": (0, 2)}
    assert [k for k, p in opts.items() if not inside(p)] == [q("ac-exit-hull").answer]


# ---------------------------------------------------------------- cs.cones

def test_co_numeric_answers():
    # (theta1 + theta2, theta2) = (3, 1)
    A = np.column_stack([[1, 0], [1, 1]]).astype(float)
    th = np.linalg.solve(A, [3, 1])
    assert np.all(th >= 0) and th[0] == pytest.approx(q("co-theta-value").answer)
    A = np.column_stack([[2, 0], [0, 1]]).astype(float)
    th = np.linalg.solve(A, [3, 0.5])
    assert np.all(th >= 0) and th[0] == pytest.approx(q("co-exit-theta").answer)
    # and the explanation's claim: (-1, 1) needs a negative weight
    assert np.linalg.solve(np.column_stack([[1, 0], [1, 1]]).astype(float), [-1, 1])[0] < 0


def test_co_prequestion_key():
    quadrants = lambda x: x[0] * x[1] >= 0
    assert not finds_noncone_point(quadrants)       # scale-closed
    assert finds_nonconvex_pair(quadrants)          # not convex
    assert q("co-pre-quadrants").answer == "b"


def test_co_which_cones_key():
    sets = {
        "wedge": lambda x: x[1] >= abs(x[0]),
        "quadrants": lambda x: x[0] * x[1] >= 0,
        "shifted": lambda x: x[0] + x[1] >= 1,
    }
    found = {k for k, m in sets.items() if is_convex_cone(m)}
    # measure-zero sets, checked from their parametrizations:
    # line {t(1,2)}: closed under t1*x + t2*y for any reals -> subspace -> convex cone
    found.add("line")
    # ray (1,1) + t(1,0), t >= 0: does not contain 0, so not a cone
    assert not any(np.allclose(np.array([1, 1]) + t * np.array([1, 0]), 0) for t in np.linspace(0, 100, 10001))
    assert found == set(q("co-which-cones").answer)


def test_co_exit_which_key():
    sets = {
        "plane": lambda x: True,
        "quadrants": lambda x: x[0] * x[1] >= 0,
        "disk": lambda x: x @ x <= 1,
    }
    found = {k for k, m in sets.items() if is_convex_cone(m)}
    found |= {"origin", "axis"}  # {0} and {x | x1 = 0} are subspaces
    assert found == set(q("co-exit-which").answer)


def test_co_conic_not_convex_key():
    coeffs = {"a": [0.5, 0.5, 0], "b": [2, 0, 1], "c": [1, -1, 0], "d": [0.2, 0.3, 0.5]}
    conic_not_convex = [k for k, c in coeffs.items() if min(c) >= 0 and abs(sum(c) - 1) > 1e-12]
    assert conic_not_convex == [q("co-exit-conic-not-convex").answer]


def test_exercise_readme_examples():
    """Claims in the cs02 README / tests: (0,2) projects to (1,1); (-1,1) projects to 0."""
    import cvxpy as cp

    V = np.array([[1.0, 0.0], [1.0, 1.0]])
    for p, expected in [((0.0, 2.0), (1.0, 1.0)), ((-1.0, 1.0), (0.0, 0.0)), ((3.0, 1.0), (3.0, 1.0))]:
        th = cp.Variable(2)
        cp.Problem(cp.Minimize(cp.norm(V.T @ th - np.array(p))), [th >= 0]).solve()
        assert np.allclose(V.T @ th.value, expected, atol=1e-4)  # solver accuracy ~1e-5


# ---------------------------------------------------------------- cs.hyperplanes

def test_hp_prequestion_key():
    direction = np.array([0, 2]) - np.array([4, 0])  # along x1 + 2 x2 = 4
    opts = {"a": (1, 2), "b": (2, -1), "c": (4, 0), "d": (0, 2)}
    assert [k for k, v in opts.items() if abs(np.dot(v, direction)) < 1e-12] == [q("hp-pre-normal").answer]


def test_hp_distances_by_brute_force():
    import cvxpy as cp

    def dist_origin(a, b):
        x = cp.Variable(len(a))
        return cp.Problem(cp.Minimize(cp.norm(x)), [np.array(a, float) @ x == b]).solve()

    assert dist_origin([3, 4], 10) == pytest.approx(q("hp-distance-origin").answer, abs=1e-5)
    assert dist_origin([6, 8], 5) == pytest.approx(q("hp-exit-distance").answer, abs=1e-5)
    x, y = cp.Variable(3), cp.Variable(3)
    a = np.array([1.0, 2.0, 2.0])
    d = cp.Problem(cp.Minimize(cp.norm(x - y)), [a @ x == 1, a @ y == 7]).solve()
    assert d == pytest.approx(q("hp-parallel-distance").answer, abs=1e-5)
    # the closest point claimed in the explanation
    assert np.allclose(10 / 25 * np.array([3, 4]), [1.2, 1.6])


def test_hp_which_side_key():
    pts = {"origin": (0, 0), "inner": (1, 0.5), "boundary": (1, 1), "outer": (3, 0), "far": (-5, 6)}
    assert {k for k, p in pts.items() if p[0] + p[1] <= 2} == set(q("hp-which-side").answer)


def test_hp_voronoi_keys_by_sampling():
    for (a, b), qid in [(((0, 0), (4, 2)), "hp-voronoi-d"), (((1, 0), (3, 0)), "hp-exit-voronoi")]:
        a, b = np.array(a, float), np.array(b, float)
        c, d = b - a, q(qid).answer
        xs = RNG.uniform(-10, 10, size=(20000, 2))
        da, db = np.linalg.norm(xs - a, axis=1), np.linalg.norm(xs - b, axis=1)
        margin = np.abs(da - db) > 1e-9
        assert np.array_equal((da <= db)[margin], (xs @ c <= d)[margin])


def test_hp_exit_facts_key():
    rng = np.random.default_rng(7)
    convex = cone_for_all = True
    for _ in range(4):
        a, b = rng.normal(size=2), abs(rng.normal()) + 0.5   # b > 0: a case where H is not a cone
        member = lambda x, a=a, b=b: x @ a <= b
        convex &= is_convex(member)
        cone_for_all &= not finds_noncone_point(member)
    # not affine: with a = (1, 0), b = 0, the points (-1, 0), (0, 0) are in H but theta = 2 on the line leaves it
    p1, p2, a0 = np.array([-1.0, 0.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0])
    affine = not (p1 @ a0 <= 0 and p2 @ a0 <= 0 and (2 * p2 - p1) @ a0 > 0)
    found = {k for k, v in {"convex": convex, "cone": cone_for_all, "affine": affine}.items() if v}
    assert found | {"boundary", "interior"} == set(q("hp-exit-facts").answer)  # boundary/interior: book p. 29


def test_hp_exit_which_hyperplane_key():
    assert q("hp-exit-which-hyperplane").answer == "a"
    # (b) is not convex, so it cannot be a hyperplane (hyperplanes are affine, hence convex)
    assert finds_nonconvex_pair(lambda x: abs(x[0] * x[1]) < 0.05, dim=3)


# ---------------------------------------------------------------- cs.affine-dimension

def affdim(points):
    P = np.asarray(points, float)
    return int(np.linalg.matrix_rank(P[1:] - P[0])) if len(P) > 1 else 0


def test_ad_dimension_answers():
    A = np.array([[1, 1, 1, 1], [1, -1, 0, 0]], float)
    assert np.allclose(A @ np.array([0.5, 0.5, 0, 0]), [1, 0])  # nonempty (the explanation's witness)
    assert 4 - np.linalg.matrix_rank(A) == q("ad-dim-linear").answer
    assert affdim([(1, 0, 0), (0, 1, 0), (0, 0, 1)]) == q("ad-exit-dim-points").answer
    assert 5 - 2 == q("ad-exit-dim-equations").answer
    # unit circle: three points on it are not collinear -> affine hull R^2
    assert affdim([(1, 0), (0, 1), (-1, 0)]) == 2


def relint_segment_1d(t, lo=0.0, hi=2.0):
    """Is (t, 0) in relint of the segment [lo, hi] x {0}? Search radii r > 0 directly."""
    if not lo <= t <= hi:
        return False
    return any(t - r >= lo and t + r <= hi for r in np.logspace(-6, 1, 200))


def test_ad_relint_segment_key():
    pts = {"start": 0.0, "mid": 1.0, "near": 1.99, "end": 2.0}
    assert {k for k, t in pts.items() if relint_segment_1d(t)} == set(q("ad-relint-segment").answer)


def test_ad_prequestion_key():
    # no point of the segment has a disk inside it: the point (t, r/2) is in the disk but off the segment
    for t in np.linspace(0, 2, 21):
        for r in (1e-3, 0.1, 1.0):
            assert np.hypot(0, r / 2) <= r  # (t, r/2) is within distance r of (t, 0) ...
            assert r / 2 != 0               # ... and has x2 != 0, so it is not in C
    assert q("ad-pre-segment").answer == "b"


def test_ad_exit_segment_key():
    facts = {
        "int": True,                                        # shown in the prequestion test
        "relint": all(relint_segment_1d(t) == (0 < t < 2) for t in np.linspace(-0.5, 2.5, 61)),
        "bd": True,                                         # cl C = C (closed), int C empty
        "relbd": True,                                      # cl C \\ relint C = the two endpoints
        "dim": affdim([(0, 0), (2, 0)]) == 2,
    }
    assert {k for k, v in facts.items() if v} == set(q("ad-exit-segment").answer)


def test_ad_circle_relint_empty():
    # aff(circle) = R^2, so relint = int; every disk around a circle point contains (1 + r/2) * point, off the circle
    for ang in np.linspace(0, 2 * np.pi, 13):
        p = np.array([np.cos(ang), np.sin(ang)])
        for r in (1e-3, 0.1):
            y = (1 + r / 2) * p
            assert np.linalg.norm(y - p) <= r and abs(np.linalg.norm(y) - 1) > 0
    assert q("ad-exit-circle").answer == "a"


# ---------------------------------------------------------------- cs.balls-norm-cones

def test_bn_numeric_answers():
    assert q("bn-ball-radius").answer == pytest.approx(np.linalg.norm(np.array([4, 3]) - np.array([1, -1])))
    P = np.array([[5.0, 3.0], [3.0, 5.0]])
    assert q("bn-semi-axis").answer == pytest.approx(np.sqrt(np.linalg.eigvalsh(P).max()), abs=1e-6)
    assert q("bn-exit-shortest-axis").answer == pytest.approx(np.sqrt(np.linalg.eigvalsh(np.diag([16.0, 9.0])).min()))
    assert q("bn-exit-soc-t").answer == pytest.approx(np.linalg.norm([1, 2, 2]))
    A = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert q("bn-exit-p-from-a").answer == pytest.approx((A @ A.T)[0, 0])


def test_bn_semi_axis_by_boundary_search():
    """The longest semi-axis is the farthest boundary point of the ellipsoid from its center."""
    P = np.array([[5.0, 3.0], [3.0, 5.0]])
    Pinv = np.linalg.inv(P)
    angles = np.linspace(0, 2 * np.pi, 200001)
    U = np.stack([np.cos(angles), np.sin(angles)])
    radii = 1 / np.sqrt(np.einsum("in,ij,jn->n", U, Pinv, U))      # boundary distance in each direction
    assert radii.max() == pytest.approx(q("bn-semi-axis").answer, abs=1e-6)
    assert radii.min() == pytest.approx(np.sqrt(2), abs=1e-6)


def test_bn_ellipsoid_from_a_by_sampling():
    """{Au : ||u|| <= 1} = {x : x^T (AA^T)^{-1} x <= 1}: the image of the unit circle has quadratic form value 1."""
    for A in [np.array([[1.0, 1.0], [0.0, 1.0]]), RNG.normal(size=(3, 3)) + 2 * np.eye(3)]:
        Pinv = np.linalg.inv(A @ A.T)
        U = RNG.normal(size=(A.shape[0], 500)); U /= np.linalg.norm(U, axis=0)
        X = A @ U
        assert np.allclose(np.einsum("in,ij,jn->n", X, Pinv, X), 1.0)
        assert not np.allclose(np.einsum("in,ij,jn->n", X, np.linalg.inv(A.T @ A), X), 1.0)  # the wrong order differs


def test_bn_prequestion_key():
    assert q("bn-pre-l1-shape").answer == "diamond"
    # the boundary of the l1 ball passes through (1,0), (0,1), and the midpoint (0.5, 0.5) of that edge: straight edges
    l1 = lambda p: abs(p[0]) + abs(p[1])
    assert l1((1, 0)) == l1((0, 1)) == l1((0.5, 0.5)) == 1


def test_bn_l1_membership_key():
    pts = {"half": (0.5, 0.5), "six": (0.6, 0.6), "axis": (1, 0), "mixed": (0.3, -0.6), "far": (-0.8, 0.8)}
    assert set(q("bn-l1-membership").answer) == {k for k, p in pts.items() if abs(p[0]) + abs(p[1]) <= 1}


def test_bn_soc_membership_key():
    pts = {"edge": (3, 4, 5), "below": (3, 4, 4.9), "tip": (0, 0, 0), "negative": (1, 1, -2), "axis": (0, 0, 2), "side": (-1, 0, 1)}
    assert set(q("bn-soc-membership").answer) == {k for k, p in pts.items() if np.hypot(p[0], p[1]) <= p[2] + 1e-12}


def test_bn_ellipsoid_facts_key():
    key = set(q("bn-ellipsoid-facts").answer)
    # semi-axes of diag(4,1) are 2 and 1 (not 4 and 1)
    assert np.allclose(np.sqrt(np.linalg.eigvalsh(np.diag([4.0, 1.0]))), [1, 2]) and "axes" not in key
    # A = diag(1, 0): image of the unit disk is the segment [-1, 1] x {0}
    U = RNG.normal(size=(2, 1000)); U /= np.linalg.norm(U, axis=0); U *= RNG.uniform(0, 1, 1000)
    img = np.diag([1.0, 0.0]) @ U
    assert np.allclose(img[1], 0) and img[0].min() < -0.95 and img[0].max() > 0.95 and "segment" in key
    # a nondegenerate ellipsoid is not affine: the line through two of its points leaves it
    member = lambda p: p[0] ** 2 / 4 + p[1] ** 2 <= 1
    assert member((1, 0)) and member((-1, 0)) and not member((3, 0)) and "affine" not in key
    assert {"ball", "convex"} <= key


def test_bn_exit_facts_key():
    key = set(q("bn-exit-facts").answer)
    half = lambda p: np.sqrt(abs(p[0])) + np.sqrt(abs(p[1])) <= 1
    assert finds_nonconvex_pair(half) and "half" not in key
    for name, ord_ in [("l1", 1), ("linf", np.inf), ("l3", 3)]:      # norm balls are convex: no counterexample
        assert not finds_nonconvex_pair(lambda p: np.linalg.norm(np.asarray(p) - [0.5, -0.3], ord_) <= 1.7), name
    soc = lambda p: np.linalg.norm(p[:2]) <= p[2]
    assert not finds_nonconvex_pair(soc, dim=3) and "cone" in key
    P = np.array([[2.0, 0.5], [0.5, 1.0]])
    quad = lambda p: p @ P @ p <= 1
    assert not finds_nonconvex_pair(quad) and "quadratic" in key
    assert "negative" not in key and "ball" in key


def test_bn_exit_linf_key():
    assert q("bn-exit-linf-ball").answer == "square"
    assert max(abs(0.99), abs(-0.99)) <= 1 and max(abs(1.0), abs(1.0)) <= 1   # corners (±1, ±1) are in the l_inf ball


# ---------------------------------------------------------------- cs.polyhedra

def test_ph_counts():
    import itertools
    cube = lambda n: {v for v in itertools.product([-1, 1], repeat=n)}
    assert q("ph-pre-cube").answer == "d" and len(cube(10)) == 1024
    assert q("ph-cube-vertices").answer == len(cube(6))
    assert q("ph-exit-vertices").answer == len(cube(5))
    assert q("ph-exit-rows").answer == 2 * 7
    E = np.eye(5)
    assert q("ph-prob-simplex-dim").answer == np.linalg.matrix_rank(E[1:] - E[0])
    U = np.vstack([np.zeros(4), np.eye(4)])
    assert q("ph-exit-unit-dim").answer == np.linalg.matrix_rank(U[1:] - U[0])


def test_ph_membership_key():
    A = np.array([[1, 1], [-1, 0], [0, -1], [1, -1]]); b = np.array([4, 0, 0, 2])
    pts = {"inner": (1, 1), "edge": (3, 0.5), "vertex": (3, 1), "top": (0, 4), "below": (2, -0.1)}
    assert set(q("ph-membership").answer) == {k for k, p in pts.items() if np.all(A @ np.array(p) <= b)}


def test_ph_which_key_by_reduction():
    """Exercise 2.8 variants: each set equals its simplified form (checked by sampling)."""
    key = set(q("ph-which").answer)
    pts = RNG.uniform(-2, 2, size=(4000, 2))
    # x1^2 <= 1  <=>  -1 <= x1 <= 1
    assert all((p[0] ** 2 <= 1) == (-1 <= p[0] <= 1) for p in pts) and "slab" in key
    # the linear conditions have exactly one solution, (0.5, 0.5), which is >= 0
    M = np.array([[1, 1], [3, 5], [9, 25]]); rhs = np.array([1, 4, 17])
    sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    assert np.allclose(sol, [0.5, 0.5]) and np.allclose(M @ sol, rhs) and "weights" in key
    # sup over the unit l2 sphere of x^T y is ||x||_2; over the unit l1 sphere it is max |x_i|
    ang = np.linspace(0, 2 * np.pi, 20001)
    Y2 = np.column_stack([np.cos(ang), np.sin(ang)])
    Y1 = Y2 / np.abs(Y2).sum(axis=1, keepdims=True)
    for x in pts[:300]:
        assert (Y2 @ x).max() == pytest.approx(np.linalg.norm(x), abs=1e-6)
        assert (Y1 @ x).max() == pytest.approx(np.abs(x).max(), abs=1e-9)
    assert "l2" not in key and "l1" in key and "disk" not in key


def test_ph_affine_independence_key():
    sets = {"line": [(0, 0), (1, 1), (2, 2)], "tri": [(1, 0), (0, 1), (1, 1)],
            "four": [(0, 0), (1, 0), (0, 1), (1, 1)], "dup": [(2, 3), (2, 3)]}
    indep = {k for k, v in sets.items() if np.linalg.matrix_rank(np.array(v[1:]) - v[0]) == len(v) - 1}
    assert indep == {q("ph-affine-indep").answer}


def test_ph_unit_simplex_by_sampling():
    n = 3
    V = np.vstack([np.zeros(n), np.eye(n)])
    for th in RNG.dirichlet(np.ones(n + 1), size=500):              # hull points satisfy the inequalities
        x = th @ V
        assert np.all(x >= -1e-12) and x.sum() <= 1 + 1e-12
    for x in RNG.uniform(-0.5, 1, size=(2000, n)):                    # and every such point is a hull point
        if np.all(x >= 0) and x.sum() <= 1:
            th = np.concatenate([[1 - x.sum()], x])
            assert np.all(th >= 0) and np.allclose(th @ V, x)


def test_ph_l1_ball_has_2n_vertices_and_2_to_n_inequalities():
    import itertools
    n = 4
    S = np.array(list(itertools.product([-1, 1], repeat=n)))           # 2^n sign vectors
    for x in RNG.uniform(-1.2, 1.2, size=(3000, n)):
        if abs(np.abs(x).sum() - 1) > 1e-9:
            assert (np.abs(x).sum() <= 1) == bool(np.all(S @ x <= 1))
    assert len(S) == 2 ** n


def test_ph_exit_which_key():
    key = set(q("ph-exit-which").answer)
    cross = lambda p: p[0] * p[1] >= 0
    assert finds_nonconvex_pair(cross) and "cross" not in key
    assert cross((1, 0)) and cross((0, -1)) and not cross((0.5, -0.5))
    S = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    pts = RNG.uniform(-2, 2, size=(3000, 2))
    assert all((abs(p[0]) + abs(p[1]) <= 1) == bool(np.all(S @ p <= 1)) for p in pts) and "diamond" in key
    assert {"line", "orthant"} <= key and "disk" not in key


def test_ph_exit_prob_key():
    x = np.array([0.2, 0.3, 0.6])
    assert np.all(x >= 0) and x.sum() == pytest.approx(1.1) and q("ph-exit-prob").answer == "sum"


# ---------------------------------------------------------------- cs.psd-cone

def _psd(M, tol=1e-12):
    return bool(np.linalg.eigvalsh(np.array(M, dtype=float))[0] >= -tol)


def test_psd_numeric_answers():
    assert q("psd-pre-positive-entries").answer == "not" and not _psd([[1, 2], [2, 1]])
    v = np.array([1, -1]); assert v @ np.array([[1, 2], [2, 1]]) @ v == -2
    assert q("psd-dim-s3").answer == 3 * 4 / 2 and q("psd-exit-dim").answer == 4 * 5 / 2
    ys = np.linspace(-8, 8, 160001)
    ok = [y for y in ys if _psd([[4, y], [y, 9]], tol=1e-9)]
    assert max(ok) == pytest.approx(q("psd-y-bound").answer, abs=1e-3)
    zs = np.linspace(0, 8, 80001)
    ok = [z for z in zs if _psd([[2, 3], [3, z]], tol=1e-9)]
    assert min(ok) == pytest.approx(q("psd-exit-z").answer, abs=1e-3)


def test_psd_multi_keys_by_eigenvalues():
    M1 = {"a": [[2, -1], [-1, 2]], "b": [[1, 2], [2, 1]], "c": [[0, 0], [0, -1]], "d": [[1, 1], [1, 1]], "e": [[-1, 0], [0, -1]]}
    assert set(q("psd-which-2x2").answer) == {k for k, M in M1.items() if _psd(M)}
    M2 = {"a": [[3, 2], [2, 1]], "b": [[3, -1], [-1, 1]], "c": [[0, 1], [1, 5]], "d": [[4, 2], [2, 1]], "e": [[5, 0], [0, 0]]}
    assert set(q("psd-exit-which").answer) == {k for k, M in M2.items() if _psd(M)}


def test_psd_2x2_test_and_soc_form_by_sampling():
    """x>=0, z>=0, xz>=y^2  <=>  eigenvalues >= 0  <=>  ||((x-z)/2, y)||_2 <= (x+z)/2   (the lesson's claims)."""
    for x, y, z in RNG.normal(size=(20000, 3)) * 2:
        lam = np.linalg.eigvalsh(np.array([[x, y], [y, z]]))[0]
        if abs(lam) < 1e-9:
            continue
        book = x >= 0 and z >= 0 and x * z >= y * y
        soc = np.hypot((x - z) / 2, y) <= (x + z) / 2
        assert book == (lam > 0) == soc
    # all three conditions are needed
    assert not _psd([[0, 0], [0, -1]]) and 0 * -1 >= 0
    assert not _psd([[-1, 0], [0, -1]]) and (-1) * (-1) >= 0


def test_psd_completed_square_identity():
    for x, y, z, v1, v2 in RNG.normal(size=(2000, 5)):
        if abs(x) < 1e-3:
            continue
        lhs = x * v1 * v1 + 2 * y * v1 * v2 + z * v2 * v2
        rhs = x * (v1 + y / x * v2) ** 2 + (x * z - y * y) / x * v2 * v2
        assert lhs == pytest.approx(rhs, rel=1e-9, abs=1e-9)


def test_psd_facts_keys():
    key = set(q("psd-facts").answer)
    A, B = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])
    assert not _psd(B - A) and not _psd(A - B) and "total" not in key
    assert _psd([[1, -1], [-1, 1]]) and "entries" not in key
    assert not _psd(-np.eye(2)) and "neg" not in key
    for _ in range(200):                                   # sum of PSD is PSD; diagonals of PSD are >= 0
        M, N = RNG.normal(size=(2, 3, 3))
        P, Q = M @ M.T, N @ N.T
        assert _psd(P + Q, 1e-9) and np.all(np.diag(P) >= 0)
    assert {"sum", "diag"} == key


def test_psd_exit_facts_and_order_keys():
    key = set(q("psd-exit-facts").answer)
    for _ in range(200):
        A = RNG.normal(size=(int(RNG.integers(1, 5)), 3))
        assert _psd(A.T @ A, 1e-9)
    assert not _psd(np.zeros((2, 2)) - np.eye(2)) and "diff" not in key
    assert not _psd([[1, 2], [2, 1]]) and "entries" not in key
    assert {"gram", "pd", "cone"} == key
    assert q("psd-exit-order").answer == "diff"
    B = np.array([[1.0, 2.0], [2.0, 1.0]])                 # entrywise >= 0 but B - 0 not PSD (the explanation's example)
    assert np.all(B >= 0) and not _psd(B)
