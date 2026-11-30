"""Tests for exercise cs03. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import closer_halfspace, distance_between_parallel, project_onto_halfspace, project_onto_hyperplane

TOL = 1e-9
RNG_SEEDS = range(10)


def orthonormal_complement(a):
    # basis of a-perp, to sample points of the hyperplane
    q, _ = np.linalg.qr(np.column_stack([a, np.eye(len(a))]))
    return q[:, 1:len(a)]


def test_known_hyperplane_projection():
    x = project_onto_hyperplane(np.array([3.0, 4.0]), 10.0, np.zeros(2))
    assert np.allclose(x, [1.2, 1.6], atol=TOL)


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_hyperplane_projection_properties(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    a, b, x0 = rng.normal(size=n), float(rng.normal()), rng.normal(size=n) * 3
    x = project_onto_hyperplane(a, b, x0)
    assert abs(a @ x - b) <= 1e-8, "projection must lie on the hyperplane"
    d = x0 - x
    assert np.linalg.norm(d - (d @ a) / (a @ a) * a) <= 1e-8, "x0 - x must be parallel to a"
    assert np.allclose(project_onto_hyperplane(a, b, x), x, atol=1e-9), "projecting twice must change nothing"
    # no sampled hyperplane point is closer
    B = orthonormal_complement(a)                       # columns span a-perp
    assert np.allclose(a @ B, 0, atol=1e-9)
    pts = x + (B @ rng.normal(size=(n - 1, 200)) * 3).T  # 200 points on the hyperplane
    assert np.all(np.linalg.norm(pts - x0, axis=1) >= np.linalg.norm(x - x0) - 1e-9)


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_halfspace_projection(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    a, b = rng.normal(size=n), float(rng.normal())
    inside = rng.normal(size=n)
    inside = inside - max(0.0, a @ inside - b + 0.5) / (a @ a) * a   # push strictly inside
    assert np.allclose(project_onto_halfspace(a, b, inside), inside, atol=TOL), "points inside stay put"
    outside = inside + (b - a @ inside + 2.0) / (a @ a) * a           # a^T outside = b + 2
    x = project_onto_halfspace(a, b, outside)
    assert abs(a @ x - b) <= 1e-8, "an outside point lands on the boundary"
    samples = rng.normal(size=(500, n)) * 4
    samples = samples[samples @ a <= b]
    assert np.all(np.linalg.norm(samples - outside, axis=1) >= np.linalg.norm(x - outside) - 1e-9)


def test_distance_between_parallel():
    assert distance_between_parallel(np.array([1.0, 2.0, 2.0]), 1.0, 7.0) == pytest.approx(2.0)
    assert distance_between_parallel(np.array([3.0, 4.0]), 5.0, 5.0) == pytest.approx(0.0)
    assert distance_between_parallel(np.array([0.0, -2.0]), 3.0, -1.0) == pytest.approx(2.0)


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_closer_halfspace_matches_distances(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 5))
    p, q = rng.normal(size=n), rng.normal(size=n)
    c, d = closer_halfspace(p, q)
    assert np.allclose(c, q - p)
    xs = rng.normal(size=(1000, n)) * 3
    closer = np.linalg.norm(xs - p, axis=1) <= np.linalg.norm(xs - q, axis=1)
    margin = np.abs(np.linalg.norm(xs - p, axis=1) - np.linalg.norm(xs - q, axis=1)) > 1e-9
    assert np.array_equal((xs @ c <= d)[margin], closer[margin])


def test_known_closer_halfspace():
    c, d = closer_halfspace(np.array([0.0, 0.0]), np.array([4.0, 2.0]))
    assert np.allclose(c, [4.0, 2.0]) and d == pytest.approx(10.0)


@pytest.mark.parametrize("call", [
    lambda: project_onto_hyperplane(np.zeros(3), 1.0, np.ones(3)),
    lambda: project_onto_halfspace(np.zeros(2), 0.0, np.ones(2)),
    lambda: distance_between_parallel(np.zeros(2), 0.0, 1.0),
    lambda: closer_halfspace(np.array([1.0, 2.0]), np.array([1.0, 2.0])),
])
def test_undefined_cases_raise(call):
    with pytest.raises(ValueError):
        call()
