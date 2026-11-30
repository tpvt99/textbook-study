"""Tests for exercise cs04. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import affine_dimension, affine_hull, in_affine_hull


@pytest.mark.parametrize("V,d", [
    ([[1.0, 2.0, 3.0]], 0),                                         # one point
    ([[0, 0, 0], [1, 1, 1], [2, 2, 2], [-3, -3, -3]], 1),             # collinear
    ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 2),                          # triangle in R^3
    ([[1, 0], [0, 1]], 1),                                           # independent vectors, but a line as points
    ([[1, 1, 1], [1, 1, 1], [2, 2, 2]], 1),                          # repeated point
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], 3),    # fills R^3
    ([[5, 5, 0, 0], [6, 5, 0, 0], [5, 6, 0, 0], [6, 6, 0, 0]], 2),   # square in R^4, offset from 0
])
def test_known_dimensions(V, d):
    assert affine_dimension(np.array(V, dtype=float)) == d


def test_hull_shapes_and_orthonormal_rows():
    V = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    A, b = affine_hull(V)
    assert A.shape == (1, 3) and b.shape == (1,)
    assert np.allclose(A @ A.T, np.eye(1))
    # the hull is the plane x1 + x2 + x3 = 1
    assert np.allclose(np.abs(A[0]), np.ones(3) / np.sqrt(3)) and np.isclose(abs(b[0]), 1 / np.sqrt(3))
    A, b = affine_hull(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float))  # d = n
    assert A.shape == (0, 3) and b.shape == (0,)


@pytest.mark.parametrize("seed", range(10))
def test_random_hulls(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    d = int(rng.integers(0, n + 1))
    base, dirs = rng.normal(size=n) * 3, rng.normal(size=(d, n))
    k = d + 1 + int(rng.integers(0, 4))
    V = base + rng.normal(size=(k, d)) @ dirs                 # k points in a d-dimensional affine set
    V[: d + 1] = base + np.vstack([np.zeros(d), np.eye(d)]) @ dirs  # make sure the hull really has dimension d
    assert affine_dimension(V) == d
    A, b = affine_hull(V)
    assert A.shape == (n - d, n) and np.allclose(A @ A.T, np.eye(n - d), atol=1e-8)
    assert np.allclose(A @ V.T - b[:, None], 0, atol=1e-7), "every v_i must satisfy A v_i = b"
    theta = rng.normal(size=k)
    theta /= theta.sum() if abs(theta.sum()) > 1e-3 else 1.0
    theta[-1] += 1 - theta.sum()                               # an affine combination (weights may be negative)
    assert in_affine_hull(V, theta @ V, tol=1e-6)
    if d < n:
        assert not in_affine_hull(V, theta @ V + 0.5 * A[0], tol=1e-6)   # pushed off along a normal


@pytest.mark.parametrize("call", [
    lambda: affine_dimension(np.zeros((0, 3))),
    lambda: affine_dimension(np.zeros(3)),
    lambda: in_affine_hull(np.eye(3), np.zeros(2)),
])
def test_bad_input_raises(call):
    with pytest.raises(ValueError):
        call()
