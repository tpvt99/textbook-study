"""Tests for exercise cs06. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import box_inequalities, box_vertices, in_polyhedron, polygon_vertices, simplex_inequalities

RNG_SEEDS = range(10)
P_A = np.array([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, -1.0]])
P_b = np.array([4.0, 0.0, 0.0, 2.0])


def test_known_membership():
    assert in_polyhedron(P_A, P_b, np.array([3.0, 1.0]))            # a vertex: boundary points count
    assert not in_polyhedron(P_A, P_b, np.array([3.0, 0.5]))        # violates x1 - x2 <= 2
    assert not in_polyhedron(P_A, P_b, np.array([2.0, -0.1]))
    assert in_polyhedron(P_A, P_b, np.array([0.0, 4.0]))


def test_membership_with_equalities():
    C, d = np.array([[1.0, 1.0]]), np.array([4.0])                  # the edge x1 + x2 = 4
    assert in_polyhedron(P_A, P_b, np.array([1.0, 3.0]), C, d)
    assert not in_polyhedron(P_A, P_b, np.array([1.0, 1.0]), C, d), "the equality must be checked too"
    assert in_polyhedron(P_A, P_b, np.array([1.0, 3.0 + 1e-12]), C, d), "a tiny rounding error is tolerated"


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_membership_random(seed):
    rng = np.random.default_rng(seed)
    m, n = int(rng.integers(1, 6)), int(rng.integers(1, 5))
    A, b = rng.normal(size=(m, n)), rng.normal(size=m)
    for x in rng.normal(size=(200, n)) * 2:
        r = A @ x - b
        if np.all(np.abs(r) > 1e-6):
            assert in_polyhedron(A, b, x) == bool(np.all(r <= 0))


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_box(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6))
    lo = rng.normal(size=n)
    hi = lo + rng.uniform(0.1, 2, size=n)
    A, b = box_inequalities(lo, hi)
    assert A.shape == (2 * n, n) and b.shape == (2 * n,)
    for x in rng.uniform(lo - 1, hi + 1, size=(300, n)):
        assert in_polyhedron(A, b, x) == bool(np.all((lo <= x) & (x <= hi)))
    V = box_vertices(lo, hi)
    assert V.shape == (2 ** n, n)
    assert len({tuple(np.round(v, 12)) for v in V}) == 2 ** n, "vertices must be distinct"
    for v in V:
        assert np.all((np.isclose(v, lo)) | (np.isclose(v, hi)))
        assert in_polyhedron(A, b, v)


def test_cube_sizes():
    lo, hi = -np.ones(10), np.ones(10)
    assert box_inequalities(lo, hi)[0].shape[0] == 20
    assert box_vertices(lo, hi).shape[0] == 1024


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_simplex_inequalities(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 5))
    V = rng.normal(size=(n + 1, n)) * 2
    A, b = simplex_inequalities(V)
    for v in V:
        assert in_polyhedron(A, b, v, tol=1e-8), "every v_i is in its simplex"
    for _ in range(200):                                              # convex combinations are inside
        th = rng.dirichlet(np.ones(n + 1))
        assert in_polyhedron(A, b, th @ V, tol=1e-8)
    for _ in range(200):                                              # a negative barycentric coordinate is outside
        th = rng.dirichlet(np.ones(n + 1))
        k = int(rng.integers(n + 1))
        th[k] = -rng.uniform(0.05, 0.5)
        th /= th.sum()
        if np.min(th) < -0.01:
            assert not in_polyhedron(A, b, th @ V)


def test_known_simplex():
    A, b = simplex_inequalities(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    assert in_polyhedron(A, b, np.array([0.2, 0.2]))
    assert in_polyhedron(A, b, np.array([0.5, 0.5]))
    assert not in_polyhedron(A, b, np.array([0.6, 0.6]))
    assert not in_polyhedron(A, b, np.array([-0.1, 0.5]))


def _polygon(rng, k):
    ang = np.sort(rng.uniform(0, 2 * np.pi, size=k))
    while np.any(np.diff(np.append(ang, ang[0] + 2 * np.pi)) < 0.15):   # keep vertices apart
        ang = np.sort(rng.uniform(0, 2 * np.pi, size=k))
    r = rng.uniform(1, 3)
    c = rng.normal(size=2)
    P = c + r * np.column_stack([np.cos(ang), np.sin(ang)])           # counterclockwise, convex
    A, b = [], []
    for i in range(k):
        p, q = P[i], P[(i + 1) % k]
        a = np.array([q[1] - p[1], p[0] - q[0]])                       # outward normal of edge p -> q
        A.append(a), b.append(a @ p)
    return P, np.array(A), np.array(b)


def _same_cycle(got, want):
    got = np.asarray(got, dtype=float)
    assert got.shape == want.shape, f"expected {len(want)} vertices, got {len(got)}"
    k = int(np.argmin(np.linalg.norm(got - want[0], axis=1)))
    assert np.allclose(np.roll(got, -k, axis=0), want, atol=1e-6), "vertices must be counterclockwise"


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_polygon_vertices(seed):
    rng = np.random.default_rng(seed)
    P, A, b = _polygon(rng, int(rng.integers(3, 8)))
    _same_cycle(polygon_vertices(A, b), P)
    # a redundant inequality far away and a duplicated row change nothing
    A2 = np.vstack([A, A[0] * 2.0, [[0.0, 1.0]]])
    b2 = np.concatenate([b, b[:1] * 2.0, [P[:, 1].max() + 5]])
    _same_cycle(polygon_vertices(A2, b2), P)


def test_three_lines_through_one_vertex():
    # square [0,1]^2 plus x1 + x2 <= 2, which touches only the corner (1, 1)
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [1.0, 1.0]])
    b = np.array([1.0, 0.0, 1.0, 0.0, 2.0])
    _same_cycle(polygon_vertices(A, b), np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]))


def test_known_polygon():
    _same_cycle(polygon_vertices(P_A, P_b), np.array([[0.0, 0.0], [2.0, 0.0], [3.0, 1.0], [0.0, 4.0]]))


@pytest.mark.parametrize("V", [
    np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]),
    np.array([[0.0, 0.0], [0.1, 0.3], [0.7, 2.1]]),              # collinear, but rounding makes B "invertible"
    np.array([[1.0, 1.0], [1.1, 1.3], [1.7, 3.1]]),
    np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0.1, 0.2, 0.3], [0.0, 1.0, 0.0]]),
    np.zeros((2, 2)), np.ones((3, 3)),
])
def test_simplex_rejects_bad_points(V):
    with pytest.raises(ValueError):
        simplex_inequalities(V)
