"""Tests for exercise cs05. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import ellipsoid_P, in_norm_ball, norm_p, project_onto_ball, project_onto_soc, semi_axes

TOL = 1e-9
RNG_SEEDS = range(10)


def test_known_norms():
    x = np.array([3.0, -4.0])
    assert norm_p(x, 1) == pytest.approx(7.0)
    assert norm_p(x, 2) == pytest.approx(5.0)
    assert norm_p(x, np.inf) == pytest.approx(4.0)
    assert norm_p(np.array([1.0, 1.0]), 3) == pytest.approx(2 ** (1 / 3))


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_norms_match_formula(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=int(rng.integers(1, 7))) * 3
    for p in [1, 1.5, 2, 3, 7.5]:
        assert norm_p(x, p) == pytest.approx(np.sum(np.abs(x) ** p) ** (1 / p), rel=1e-12)
    assert norm_p(x, np.inf) == pytest.approx(np.max(np.abs(x)))
    for p in [1, 2, 4, np.inf]:   # scaling a vector to norm 1 puts it on the unit ball's boundary
        assert norm_p(x / norm_p(x, p), p) == pytest.approx(1.0)


def test_norm_ball_membership():
    o = np.zeros(2)
    assert not in_norm_ball(np.array([0.6, 0.6]), o, 1.0, 1)
    assert in_norm_ball(np.array([0.6, 0.6]), o, 1.0, 2)
    assert in_norm_ball(np.array([0.9, -0.9]), o, 1.0, np.inf)
    assert in_norm_ball(np.array([4.0, 6.0]), np.array([1.0, 2.0]), 5.0, 2)        # boundary point: ||(3,4)|| = 5
    assert not in_norm_ball(np.array([4.0, 6.0]), np.array([1.0, 2.0]), 4.99, 2)


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_ball_membership_random(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 5))
    xc, r = rng.normal(size=n), float(rng.uniform(0.5, 3))
    for p in [1, 2, np.inf]:
        for x in rng.normal(size=(50, n)) * 3:
            exact = (np.linalg.norm(x - xc, ord=p if p != 2 else None) if n > 0 else 0.0)
            if abs(exact - r) > 1e-9:
                assert in_norm_ball(x, xc, r, p) == (exact <= r)


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_ellipsoid_P_matches_image_of_unit_ball(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 5))
    A = rng.normal(size=(n, n)) + 2 * np.eye(n)
    P = ellipsoid_P(A)
    assert np.allclose(P, P.T), "P must be symmetric"
    Pinv = np.linalg.inv(P)
    for u in rng.normal(size=(20, n)):
        u = u / np.linalg.norm(u)              # a point of the unit sphere ...
        v = A @ u                              # ... maps to the boundary: (x - xc) = A u
        assert v @ Pinv @ v == pytest.approx(1.0, abs=1e-8)
        assert (0.5 * v) @ Pinv @ (0.5 * v) < 1      # and the inside maps inside


def test_known_ellipsoid_P():
    assert np.allclose(ellipsoid_P(np.array([[2.0, 0.0], [1.0, 1.0]])), [[4.0, 2.0], [2.0, 2.0]])


def test_known_semi_axes():
    lengths, D = semi_axes(np.array([[5.0, 3.0], [3.0, 5.0]]))
    assert np.allclose(lengths, [np.sqrt(8), np.sqrt(2)])
    assert abs(abs(D[:, 0] @ np.array([1.0, 1.0]) / np.sqrt(2)) - 1) < 1e-9, "longest axis along (1, 1)"
    assert np.allclose(semi_axes(np.diag([9.0, 4.0, 1.0]))[0], [3.0, 2.0, 1.0])


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_semi_axes_end_on_the_boundary(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 5))
    M = rng.normal(size=(n, n))
    P = M @ M.T + 0.5 * np.eye(n)
    lengths, D = semi_axes(P)
    assert lengths.shape == (n,) and D.shape == (n, n)
    assert np.all(np.diff(lengths) <= 1e-12), "lengths must be sorted largest first"
    assert np.allclose(D.T @ D, np.eye(n), atol=1e-8), "directions must be orthonormal"
    Pinv = np.linalg.inv(P)
    for i in range(n):
        v = lengths[i] * D[:, i]                    # x - xc for the end of semi-axis i
        assert v @ Pinv @ v == pytest.approx(1.0, abs=1e-8)
    assert np.isclose(np.prod(lengths) ** 2, np.linalg.det(P))


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_ball_projection(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 5))
    xc, r = rng.normal(size=n), float(rng.uniform(0.5, 2))
    inside = xc + rng.normal(size=n) * 0.1 * r / np.sqrt(n)
    assert np.allclose(project_onto_ball(inside, xc, r), inside, atol=TOL), "points inside stay put"
    d = rng.normal(size=n)
    outside = xc + (r + 1 + rng.uniform(0, 3)) * d / np.linalg.norm(d)
    x = project_onto_ball(outside, xc, r)
    assert np.linalg.norm(x - xc) == pytest.approx(r), "an outside point lands on the sphere"
    samples = xc + rng.normal(size=(2000, n))
    samples = samples[np.linalg.norm(samples - xc, axis=1) <= r]
    assert np.all(np.linalg.norm(samples - outside, axis=1) >= np.linalg.norm(x - outside) - 1e-9)


def _check_soc_projection(x, t):
    y, s = project_onto_soc(x, t)
    y, s = np.asarray(y, dtype=float), float(s)
    p, z = np.append(y, s), np.append(x, t)
    assert np.linalg.norm(y) <= s + 1e-9, "the projection must be in the cone"
    d = p - z
    assert np.linalg.norm(d[:-1]) <= d[-1] + 1e-9, "p - z must be in the cone"
    assert abs(p @ d) <= 1e-8, "p must be orthogonal to p - z"


def test_soc_projection_cases():
    y, s = project_onto_soc(np.array([3.0, 4.0]), 1.0)
    assert np.allclose(y, [1.8, 2.4]) and s == pytest.approx(3.0)
    y, s = project_onto_soc(np.array([3.0, 4.0]), 6.0)
    assert np.allclose(y, [3.0, 4.0]) and s == pytest.approx(6.0), "points of the cone stay put"
    y, s = project_onto_soc(np.array([3.0, 4.0]), -5.0)
    assert np.allclose(y, 0) and s == pytest.approx(0.0), "points of the negative cone go to 0"
    _check_soc_projection(np.array([3.0, 4.0]), -4.0)


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_soc_projection_random(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 5))
    for _ in range(30):
        _check_soc_projection(rng.normal(size=n) * 3, float(rng.normal() * 3))


@pytest.mark.parametrize("call", [
    lambda: norm_p(np.ones(2), 0.5),
    lambda: in_norm_ball(np.ones(2), np.zeros(2), 0.0, 2),
    lambda: ellipsoid_P(np.array([[1.0, 2.0], [2.0, 4.0]])),
    lambda: ellipsoid_P(np.ones((2, 3))),
    lambda: semi_axes(np.array([[1.0, 2.0], [0.0, 1.0]])),
    lambda: semi_axes(np.array([[1.0, 0.0], [0.0, -1.0]])),
    lambda: semi_axes(np.array([[1.0, 0.0], [0.0, 0.0]])),
    lambda: project_onto_ball(np.ones(2), np.zeros(2), -1.0),
])
def test_undefined_cases_raise(call):
    with pytest.raises(ValueError):
        call()
