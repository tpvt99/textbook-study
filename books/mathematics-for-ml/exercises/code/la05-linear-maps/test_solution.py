"""Tests for exercise la05. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import compose, coordinates, looks_linear, matrix_in_bases, transformation_matrix

SEEDS = range(8)


def test_known():
    phi = lambda x: np.array([2 * x[0] - x[2], x[0] + x[1] + x[2]])
    assert np.allclose(transformation_matrix(phi, 3), [[2, 0, -1], [1, 1, 1]])
    B = np.array([[1.0, 1.0], [1.0, -1.0]])
    assert np.allclose(coordinates(B, [5.0, 1.0]), [3, 2])
    assert np.allclose(matrix_in_bases([[3.0, 1.0], [1.0, 3.0]], B, B), [[4, 0], [0, 2]])


@pytest.mark.parametrize("seed", SEEDS)
def test_transformation_matrix(seed):
    rng = np.random.default_rng(seed)
    m, n = int(rng.integers(1, 5)), int(rng.integers(1, 5))
    M = rng.normal(size=(m, n))
    A = transformation_matrix(lambda x: M @ x, n)
    assert np.shape(A) == (m, n) and np.allclose(A, M)


@pytest.mark.parametrize("seed", SEEDS)
def test_coordinates(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 5))
    B = rng.normal(size=(n, n)) + 3 * np.eye(n)
    x = rng.normal(size=n)
    a = coordinates(B, x)
    assert np.allclose(B @ a, x)


@pytest.mark.parametrize("seed", SEEDS)
def test_matrix_in_bases_by_definition(seed):
    rng = np.random.default_rng(seed)
    m, n = int(rng.integers(1, 5)), int(rng.integers(1, 5))
    A = rng.normal(size=(m, n))
    S = rng.normal(size=(n, n)) + 3 * np.eye(n)
    T = rng.normal(size=(m, m)) + 3 * np.eye(m)
    At = np.asarray(matrix_in_bases(A, S, T))
    assert At.shape == (m, n)
    for j in range(n):
        assert np.allclose(T @ At[:, j], A @ S[:, j]), "column j = T-coordinates of phi(s_j)"


@pytest.mark.parametrize("seed", SEEDS)
def test_compose(seed):
    rng = np.random.default_rng(seed)
    n, m, k = (int(t) for t in rng.integers(1, 5, size=3))
    P, Q = rng.normal(size=(m, n)), rng.normal(size=(k, m))
    x = rng.normal(size=n)
    C = compose(Q, P)
    assert np.shape(C) == (k, n) and np.allclose(C @ x, Q @ (P @ x)), "first phi, then psi"


def test_compose_order_square():
    rot = np.array([[0.0, -1.0], [1.0, 0.0]]); stretch = np.array([[2.0, 0.0], [0.0, 1.0]])
    assert np.allclose(compose(stretch, rot), [[0, -2], [1, 0]])


def test_looks_linear():
    M = np.array([[1.0, 2.0], [0.0, -1.0], [3.0, 1.0]])
    assert looks_linear(lambda x: M @ x, 2)
    assert looks_linear(lambda x: np.zeros(1), 3)
    assert not looks_linear(lambda x: x + np.array([1.0, 0.0]), 2), "a translation is affine, not linear"
    assert not looks_linear(lambda x: np.array([x[0] ** 2, x[1]]), 2)
    assert not looks_linear(lambda x: np.array([x[0] * x[1]]), 2)
    assert not looks_linear(lambda x: np.abs(x), 2)
    assert not looks_linear(lambda x: np.array([np.cbrt(x[0] ** 3 + x[1] ** 3)]), 2), "scales correctly but is not additive"
