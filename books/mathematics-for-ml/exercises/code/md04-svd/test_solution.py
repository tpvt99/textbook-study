"""Tests for exercise md04. Do not edit; your code goes in solution.py."""

import inspect

import numpy as np
import pytest

import solution
from solution import complete_basis, kernel_basis, lstsq, rank, svd

SEEDS = range(8)


def _sigma(s, m, n):
    S = np.zeros((m, n))
    S[: len(s), : len(s)] = np.diag(s)
    return S


def _check_svd(A):
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    U, s, Vt = svd(A)
    assert np.shape(U) == (m, m) and np.shape(Vt) == (n, n) and np.shape(s) == (min(m, n),)
    assert np.allclose(U.T @ U, np.eye(m), atol=1e-8), "U must be orthogonal"
    assert np.allclose(Vt @ Vt.T, np.eye(n), atol=1e-8), "V must be orthogonal"
    assert (s >= 0).all() and (np.diff(s) <= 1e-12).all(), "singular values: nonnegative and decreasing"
    assert np.allclose(U @ _sigma(s, m, n) @ Vt, A, atol=1e-7), "A = U Sigma V^T"
    assert np.allclose(s, np.linalg.svd(A, compute_uv=False), atol=1e-6)


def test_complete_basis():
    src = inspect.getsource(solution)
    for bad in ("linalg.svd", "pinv", "linalg.lstsq", "matrix_rank"):
        assert bad not in src, f"build it yourself: '{bad}' is not allowed"
    Q = complete_basis(np.array([[0.6], [0.8], [0.0]]))
    assert np.shape(Q) == (3, 3) and np.allclose(Q.T @ Q, np.eye(3)) and np.allclose(Q[:, 0], [0.6, 0.8, 0])
    Q = complete_basis(np.zeros((4, 0)))
    assert np.shape(Q) == (4, 4) and np.allclose(Q.T @ Q, np.eye(4))
    rng = np.random.default_rng(1)
    for k in range(0, 5):
        B, _ = np.linalg.qr(rng.normal(size=(5, 5)))
        Q = complete_basis(B[:, :k])
        assert np.shape(Q) == (5, 5) and np.allclose(Q.T @ Q, np.eye(5)) and np.allclose(Q[:, :k], B[:, :k])


def test_examples():
    _check_svd([[1, 1], [0, 1], [1, 0]])
    U, s, Vt = svd([[1, 1], [0, 1], [1, 0]])
    assert np.allclose(s, [np.sqrt(3), 1])
    assert np.allclose(np.abs(U[:, 2]), np.ones(3) / np.sqrt(3)), "u3 completes the basis"
    _check_svd([[3, 0], [4, 5]])
    U, s, Vt = svd([[3, 0], [4, 5]])
    assert np.allclose(s ** 2, [45, 5])
    assert np.allclose(np.asarray([[3, 0], [4, 5]]) @ Vt[0], s[0] * U[:, 0]), "A v1 = sigma1 u1"
    _check_svd([[1, 0, 1], [-2, 1, 0]])
    assert np.allclose(svd([[1, 0, 1], [-2, 1, 0]])[1], [np.sqrt(6), 1])
    assert np.allclose(svd([[1, 2], [2, -2]])[1], [3, 2]), "singular values of a symmetric matrix: |eigenvalues|"
    assert np.allclose(svd([[2, -1], [1, 2]])[1], [np.sqrt(5)] * 2)
    assert np.allclose(svd([[5, 4, 0], [4, 5, 1], [0, 1, 4], [0, 0, 5]])[1], [9.1408, 6.3446, 1.0920], atol=1e-4)


@pytest.mark.parametrize("seed", SEEDS)
def test_random(seed):
    rng = np.random.default_rng(seed)
    m, n = rng.integers(1, 7, size=2)
    _check_svd(rng.normal(size=(m, n)))
    r = int(rng.integers(0, min(m, n) + 1))
    L = rng.normal(size=(m, r)) @ rng.normal(size=(r, n))                 # rank r
    _check_svd(L)
    U, s, Vt = svd(L)
    assert int(np.sum(s > 0)) == r, "zero singular values must be exactly 0"


def test_zero_and_vectors():
    _check_svd(np.zeros((3, 2)))
    _check_svd([[3.0, 4.0]])
    _check_svd([[3.0], [4.0]])
    assert np.allclose(svd([[3.0, 4.0]])[1], [5])


def test_rank():
    assert rank([[1, 0, 1], [-2, 1, 0]]) == 2 and rank(np.outer([1, 2, 3], [4, 5])) == 1 and rank(np.zeros((2, 3))) == 0
    assert rank([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == 2 and rank(np.eye(4)) == 4
    rng = np.random.default_rng(3)
    for r in range(0, 5):
        A = rng.normal(size=(6, r)) @ rng.normal(size=(r, 5))
        assert rank(A) == r


@pytest.mark.parametrize("seed", SEEDS)
def test_kernel_basis(seed):
    rng = np.random.default_rng(20 + seed)
    m, n = rng.integers(1, 7, size=2)
    r = int(rng.integers(0, min(m, n) + 1))
    A = rng.normal(size=(m, r)) @ rng.normal(size=(r, n))
    K = kernel_basis(A)
    assert np.shape(K) == (n, n - r), "dim ker A = n - rank"
    if n - r:
        assert np.allclose(A @ K, 0, atol=1e-8) and np.allclose(K.T @ K, np.eye(n - r), atol=1e-8)
    K = kernel_basis([[1, 0, 1], [-2, 1, 0]])
    assert np.shape(K) == (3, 1) and np.allclose(np.abs(K[:, 0]), np.array([1, 2, 1]) / np.sqrt(6))
    assert np.shape(kernel_basis(np.eye(3))) == (3, 0)


@pytest.mark.parametrize("seed", SEEDS)
def test_lstsq(seed):
    rng = np.random.default_rng(40 + seed)
    A, b = rng.normal(size=(7, 3)), rng.normal(size=7)                    # full column rank: the normal equation
    assert np.allclose(lstsq(A, b), np.linalg.solve(A.T @ A, A.T @ b))
    L = rng.normal(size=(6, 2)) @ rng.normal(size=(2, 4))                 # rank deficient
    c = rng.normal(size=6)
    x = lstsq(L, c)
    assert np.allclose(L.T @ (L @ x - c), 0, atol=1e-8), "the residual is orthogonal to the columns"
    assert np.allclose(x, np.linalg.pinv(L) @ c, atol=1e-8), "the shortest least-squares solution"
    W = rng.normal(size=(2, 5)); d = rng.normal(size=2)                   # wide: exact, shortest solution
    x = lstsq(W, d)
    assert np.allclose(W @ x, d) and np.allclose(x, np.linalg.pinv(W) @ d)
    t = np.array([0.0, 1.0, 2.0])
    assert np.allclose(lstsq(np.column_stack([np.ones(3), t]), [1.0, 2.0, 4.0]), [5 / 6, 1.5])
