"""Tests for exercise la01. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import classify_2x2, inverse_2x2, matmul, matvec_columns, transpose

RNG_SEEDS = range(10)


def test_known_product():
    A = np.array([[1.0, 0.0, 2.0], [-1.0, 3.0, 1.0]])
    B = np.array([[2.0, 1.0], [0.0, 1.0], [1.0, -2.0]])
    assert np.allclose(matmul(A, B), [[4.0, -3.0], [-1.0, 0.0]])
    assert matmul(B, A).shape == (3, 3), "BA is 3x3 even though AB is 2x2"


def test_not_commutative():
    A, B = np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[1.0, 0.0], [1.0, 1.0]])
    assert not np.allclose(matmul(A, B), matmul(B, A))


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_matmul_random(seed):
    rng = np.random.default_rng(seed)
    m, n, k = (int(v) for v in rng.integers(1, 6, size=3))
    A, B = rng.normal(size=(m, n)), rng.normal(size=(n, k))
    C = matmul(A, B)
    assert C.shape == (m, k)
    assert np.allclose(C, A @ B)


def test_matmul_shape_mismatch():
    with pytest.raises(ValueError):
        matmul(np.ones((2, 3)), np.ones((2, 3)))


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_matvec_columns_random(seed):
    rng = np.random.default_rng(seed)
    m, n = (int(v) for v in rng.integers(1, 6, size=2))
    A, x = rng.normal(size=(m, n)), rng.normal(size=n)
    assert np.allclose(matvec_columns(A, x), A @ x)
    with pytest.raises(ValueError):
        matvec_columns(A, np.ones(n + 1))


def test_matvec_is_column_combination():
    A = np.array([[1.0, 1.0], [1.0, -1.0]])
    assert np.allclose(matvec_columns(A, np.array([3.0, 1.0])), [4.0, 2.0])
    assert np.allclose(matvec_columns(A, np.array([1.0, 0.0])), A[:, 0]), "x = e_1 picks out the first column"


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_transpose_random(seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=tuple(int(v) for v in rng.integers(1, 6, size=2)))
    assert np.array_equal(transpose(A), A.T)
    B = rng.normal(size=(A.shape[1], 3))
    assert np.allclose(transpose(A @ B), B.T @ A.T), "(AB)^T = B^T A^T"


def test_known_inverse():
    assert np.allclose(inverse_2x2(np.array([[2.0, 1.0], [5.0, 3.0]])), [[3.0, -1.0], [-5.0, 2.0]])


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_inverse_random(seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(2, 2))
    if abs(np.linalg.det(A)) < 1e-3:
        A += np.eye(2)
    Ai = inverse_2x2(A)
    assert np.allclose(Ai @ A, np.eye(2)) and np.allclose(A @ Ai, np.eye(2))


@pytest.mark.parametrize("A", [np.array([[1.0, 2.0], [2.0, 4.0]]), np.zeros((2, 2)), np.ones((3, 3))])
def test_inverse_raises(A):
    with pytest.raises(ValueError):
        inverse_2x2(A)


@pytest.mark.parametrize("A,b,expected", [
    ([[1, 1], [1, -1]], [4, 2], "one"),
    ([[1, 2], [2, 4]], [3, 6], "infinite"),
    ([[1, 2], [2, 4]], [3, 7], "none"),
    ([[0, 0], [0, 0]], [0, 0], "infinite"),
    ([[0, 0], [0, 0]], [1, 0], "none"),
    ([[1, 0], [0, 0]], [2, 0], "infinite"),
    ([[1, 0], [0, 0]], [2, 3], "none"),
])
def test_classify(A, b, expected):
    assert classify_2x2(np.array(A, dtype=float), np.array(b, dtype=float)) == expected


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_classify_random(seed):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=2)
    A = np.vstack([u, 2.5 * u])                  # second equation is a multiple of the first
    x = rng.normal(size=2)
    assert classify_2x2(A, A @ x) == "infinite"
    assert classify_2x2(A, A @ x + np.array([0.0, 1.0])) == "none"
    assert classify_2x2(rng.normal(size=(2, 2)) + 3 * np.eye(2), rng.normal(size=2)) == "one"
