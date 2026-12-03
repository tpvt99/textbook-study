"""Tests for exercise ag03. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import (distance_to_affine, gram_schmidt, least_squares, project, project_affine, project_line,
                      projection_matrix)

SEEDS = range(8)


def test_known_line():
    lam, p = project_line([3.0, 3.0, 0.0], [2.0, -1.0, 2.0])
    assert lam == pytest.approx(1 / 3) and np.allclose(p, [2 / 3, -1 / 3, 2 / 3])
    lam, p = project_line([2.0, 1.0, 4.0], [1.0, 0.0, 2.0])
    assert lam == pytest.approx(2.0) and np.allclose(p, [2, 0, 4])
    lam, p = project_line([1.0, 3.0], [2.0, 1.0])
    assert lam == pytest.approx(1.0) and np.allclose(p, [2, 1])
    lam, p = project_line([1.0, 3.0], [4.0, 2.0])
    assert lam == pytest.approx(0.5) and np.allclose(p, [2, 1]), "a longer b changes lambda, not the point"


def test_known_subspace():
    B = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    lam, p = project([3.0, 4.0, 4.0], B)
    assert np.allclose(lam, [2, 3]) and np.allclose(p, [2, 3, 5])
    P = projection_matrix(np.array([[2.0], [-1.0], [2.0]]))
    assert np.allclose(9 * P, [[4, -2, 4], [-2, 1, -2], [4, -2, 4]])
    assert np.allclose(projection_matrix(np.array([[1.0], [1.0]])), [[0.5, 0.5], [0.5, 0.5]])
    lam, p = project([1.0, 2.0, 3.0, 4.0], np.array([[1.0, 1, 1, 1], [1, -1, 1, -1]]).T)
    assert np.allclose(lam, [2.5, -0.5]) and np.allclose(p, [2, 3, 2, 3])


def closest_check(x, B, p, rng):
    """p is in U, the residual is orthogonal to U, and no random point of U is closer to x."""
    assert np.allclose(B.T @ (x - p), 0, atol=1e-8), "the residual must be orthogonal to every column"
    c, *_ = np.linalg.lstsq(B, p, rcond=None)
    assert np.allclose(B @ c, p, atol=1e-8), "the projection must lie in U"
    d = np.linalg.norm(x - p)
    for _ in range(200):
        u = B @ (c + rng.normal(size=B.shape[1]) * rng.choice([0.01, 1.0]))
        assert np.linalg.norm(x - u) >= d - 1e-9


@pytest.mark.parametrize("seed", SEEDS)
def test_random_lines(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    x, b = rng.normal(size=n), rng.normal(size=n) * rng.uniform(0.2, 5)
    lam, p = project_line(x, b)
    assert isinstance(lam, float) and np.allclose(p, lam * b)
    closest_check(x, b[:, None], p, rng)
    assert np.allclose(projection_matrix(b[:, None]) @ x, p)
    lam2, p2 = project_line(x, -3 * b)
    assert np.allclose(p2, p) and lam2 == pytest.approx(-lam / 3)


@pytest.mark.parametrize("seed", SEEDS)
def test_random_subspaces(seed):
    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(2, 7))
    m = int(rng.integers(1, n + 1))
    B = rng.normal(size=(n, m))
    x = rng.normal(size=n) * 3
    lam, p = project(x, B)
    assert np.allclose(B @ lam, p) and np.shape(lam) == (m,)
    closest_check(x, B, p, rng)
    P = projection_matrix(B)
    assert P.shape == (n, n) and np.allclose(P @ P, P) and np.allclose(P, P.T) and np.allclose(P @ x, p)
    assert np.isclose(np.trace(P), m), "the trace of a projection matrix is its rank, dim U"
    assert np.allclose(projection_matrix(B @ rng.normal(size=(m, m))), P), "another basis of U gives the same P"
    if m == n:
        assert np.allclose(P, np.eye(n)), "projecting onto the whole space changes nothing"


def check_gs(B, Q, tol=1e-8):
    B, Q = np.asarray(B, dtype=float), np.asarray(Q, dtype=float)
    r = np.linalg.matrix_rank(B, tol=1e-9) if B.size else 0
    assert Q.shape == (B.shape[0], r), f"expected {r} columns, got {Q.shape}"
    assert np.allclose(Q.T @ Q, np.eye(r), atol=tol), "columns must be orthonormal"
    if r:
        assert np.linalg.matrix_rank(np.hstack([B, Q]), tol=1e-9) == r, "Q must span the same space as B"
    # Gram-Schmidt order: Q's columns appear as the rank of B's leading columns grows
    k = 0
    for j in range(B.shape[1]):
        lead = np.linalg.matrix_rank(B[:, : j + 1], tol=1e-9)
        if lead > k:
            q = Q[:, k]
            assert np.linalg.matrix_rank(np.column_stack([B[:, : j + 1], q]), tol=1e-9) == lead, "column k must lie in the span of the first columns"
            assert q @ B[:, j] > 0, "Gram-Schmidt keeps the direction: <q_k, b_j> > 0"
            k = lead


def test_gram_schmidt_known():
    Q = gram_schmidt(np.array([[1.0, 1.0, 0.0], [2.0, 0.0, 1.0], [0.0, 1.0, 3.0]]).T)
    assert np.allclose(Q[:, 0], np.array([1, 1, 0]) / np.sqrt(2))
    assert np.allclose(Q[:, 1], np.array([1, -1, 1]) / np.sqrt(3))
    assert np.allclose(Q[:, 2], np.array([-1, 1, 2]) / np.sqrt(6))
    Q = gram_schmidt(np.array([[3.0, 4.0], [1.0, 0.0]]).T)
    assert np.allclose(Q, [[0.6, 0.8], [0.8, -0.6]])


@pytest.mark.parametrize("seed", SEEDS)
def test_gram_schmidt_random(seed):
    rng = np.random.default_rng(200 + seed)
    n = int(rng.integers(2, 7))
    m = int(rng.integers(1, n + 1))
    B = rng.normal(size=(n, m)) * rng.uniform(0.1, 10, size=m)
    check_gs(B, gram_schmidt(B))


def test_gram_schmidt_dependent_and_zero():
    D = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0], [1.0, 3.0, 1.0]]).T
    check_gs(D, gram_schmidt(D))
    check_gs(np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 0.0]]), gram_schmidt(np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 0.0]])))
    Z = np.array([[0.0, 1.0, 0.0, 2.0], [0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0]])   # a zero column, a repeat, a new direction
    check_gs(Z, gram_schmidt(Z))
    assert np.asarray(gram_schmidt(np.zeros((3, 2)))).shape == (3, 0)
    rng = np.random.default_rng(7)
    B = rng.normal(size=(5, 2))
    B = np.column_stack([B, B @ [2.0, -1.0], rng.normal(size=5), 1e-3 * B[:, 0]])
    check_gs(B, gram_schmidt(B))


def test_affine_known():
    assert np.allclose(project_affine([3.0, 1.0], [0.0, 2.0], [[1.0], [1.0]]), [1, 3])
    assert distance_to_affine([3.0, 1.0], [0.0, 2.0], [[1.0], [1.0]]) == pytest.approx(2 * np.sqrt(2))
    # a plane in R^3 that misses the origin, given by a dependent spanning set
    B = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0], [1.0, 3.0, 1.0]]).T
    x0 = np.array([0.0, 0.0, 5.0])
    assert np.allclose(project_affine(np.array([3.0, 1.0, 1.0]) + x0, x0, B), np.array([1.0, 2.0, 0.0]) + x0)
    assert distance_to_affine(np.array([3.0, 1.0, 1.0]) + x0, x0, B) == pytest.approx(np.sqrt(6))


@pytest.mark.parametrize("seed", SEEDS)
def test_affine_random(seed):
    rng = np.random.default_rng(300 + seed)
    n = int(rng.integers(2, 6))
    m = int(rng.integers(1, n))
    B, x0, x = rng.normal(size=(n, m)), rng.normal(size=n) * 4, rng.normal(size=n) * 4
    p = project_affine(x, x0, B)
    closest_check(x - x0, B, p - x0, rng)
    assert distance_to_affine(x, x0, B) == pytest.approx(np.linalg.norm(x - p))
    assert np.allclose(project_affine(x0 + B[:, 0], x0, B), x0 + B[:, 0]), "points of L stay put"
    assert np.allclose(project_affine(x, x0, np.zeros((n, 1))), x0), "L = {x0}: everything projects to x0"


@pytest.mark.parametrize("seed", SEEDS)
def test_least_squares(seed):
    rng = np.random.default_rng(400 + seed)
    k = int(rng.integers(1, 4))
    n = k + int(rng.integers(1, 6))
    A, y = rng.normal(size=(n, k)), rng.normal(size=n)
    c = np.asarray(least_squares(A, y), dtype=float)
    assert c.shape == (k,) and np.allclose(c, np.linalg.lstsq(A, y, rcond=None)[0])
    assert np.allclose(A.T @ (y - A @ c), 0, atol=1e-8)
    assert np.allclose(least_squares(np.ones((3, 1)), [1.0, 2.0, 6.0]), [3.0])
    t = np.array([0.0, 1.0, 2.0, 3.0])
    assert np.allclose(least_squares(np.column_stack([np.ones(4), t]), 1 + 2 * t), [1, 2]), "exact data: the fit is exact"
