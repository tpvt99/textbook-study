"""Tests for exercise la02. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import general_solution, inverse, rref

RNG_SEEDS = range(10)


def is_rref(R, pivots, tol=1e-8):
    rows = R.shape[0]
    last = -1
    for i in range(rows):
        nz = np.nonzero(np.abs(R[i]) > tol)[0]
        if len(nz) == 0:
            if any(np.any(np.abs(R[k]) > tol) for k in range(i, rows)):
                return False                       # a zero row above a nonzero row
            break
        c = nz[0]
        if c <= last or abs(R[i, c] - 1) > tol or np.sum(np.abs(R[:, c]) > tol) != 1 or c != pivots[i]:
            return False
        last = c
    return len(pivots) == len([i for i in range(rows) if np.any(np.abs(R[i]) > tol)])


def test_known_rref():
    R, piv = rref(np.array([[1.0, 2.0, 1.0, 4.0], [2.0, 5.0, 3.0, 11.0], [-1.0, 1.0, 4.0, 9.0]]))
    assert piv == [0, 1, 2]
    assert np.allclose(R, [[1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 2]])


def test_rref_does_not_modify_input():
    M = np.array([[0.0, 1.0], [2.0, 3.0]])
    keep = M.copy()
    rref(M)
    assert np.array_equal(M, keep)


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_rref_random(seed):
    rng = np.random.default_rng(seed)
    m, n = int(rng.integers(1, 6)), int(rng.integers(1, 7))
    r = int(rng.integers(0, min(m, n) + 1))
    M = rng.normal(size=(m, r)) @ rng.normal(size=(r, n)) if r else np.zeros((m, n))     # rank r on purpose
    R, piv = rref(M)
    assert is_rref(R, piv), R
    assert len(piv) == np.linalg.matrix_rank(M)
    # same row space: every row of M is a combination of the nonzero rows of R
    if len(piv):
        coef, *_ = np.linalg.lstsq(R[: len(piv)].T, M.T, rcond=None)
        assert np.allclose(R[: len(piv)].T @ coef, M.T, atol=1e-8)


def test_rref_needs_a_row_swap():
    R, piv = rref(np.array([[0.0, 1.0, 2.0], [3.0, 0.0, 6.0]]))
    assert piv == [0, 1] and np.allclose(R, [[1, 0, 2], [0, 1, 2]])


def test_known_general_solution():
    xp, N = general_solution(np.array([[1.0, 2.0, 0.0, -1.0], [0.0, 0.0, 1.0, 4.0]]), np.array([3.0, 5.0]))
    assert np.allclose(xp, [3, 0, 5, 0])
    assert N.shape == (4, 2)
    assert np.allclose(N[:, 0], [2, -1, 0, 0]) and np.allclose(N[:, 1], [-1, 0, 4, -1])


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_general_solution_random(seed):
    rng = np.random.default_rng(seed)
    m, n = int(rng.integers(1, 5)), int(rng.integers(1, 7))
    r = int(rng.integers(1, min(m, n) + 1))
    A = rng.normal(size=(m, r)) @ rng.normal(size=(r, n))
    x_true = rng.normal(size=n)
    b = A @ x_true
    out = general_solution(A, b)
    assert out is not None, "a consistent system has solutions"
    xp, N = out
    assert np.allclose(A @ xp, b, atol=1e-7)
    assert N.shape == (n, n - np.linalg.matrix_rank(A))
    assert np.allclose(A @ N, 0, atol=1e-7)
    if N.shape[1]:
        assert np.linalg.matrix_rank(N) == N.shape[1], "basis vectors must be independent"
    # every solution is xp + N lambda: x_true - xp lies in the column space of N
    d = x_true - xp
    if N.shape[1]:
        lam, *_ = np.linalg.lstsq(N, d, rcond=None)
        assert np.allclose(N @ lam, d, atol=1e-6)
    else:
        assert np.allclose(d, 0, atol=1e-7), "with no free variables the solution is unique"


@pytest.mark.parametrize("A,b", [
    ([[1, 1], [1, 1]], [1, 2]),
    ([[1, 2, 3], [2, 4, 6]], [1, 3]),
    ([[0, 0]], [1]),
])
def test_no_solution(A, b):
    assert general_solution(np.array(A, dtype=float), np.array(b, dtype=float)) is None


def test_unique_solution_has_empty_null_basis():
    xp, N = general_solution(np.array([[1.0, 3.0, 1.0], [2.0, 1.0, -1.0], [1.0, -1.0, 2.0]]), np.array([2.0, 0.0, 9.0]))
    assert np.allclose(xp, [2, -1, 3]) and N.shape == (3, 0)


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_inverse_random(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6))
    A = rng.normal(size=(n, n)) + n * np.eye(n)
    A[0, 0] = 0.0                                  # forces a row swap
    if abs(np.linalg.det(A)) < 1e-6:
        A += np.eye(n)
    assert np.allclose(inverse(A), np.linalg.inv(A), atol=1e-8)


def test_known_inverse():
    assert np.allclose(inverse(np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])), [[0, -1, 1], [-1, 0, 1], [1, 1, -1]])


@pytest.mark.parametrize("A", [[[1, 2, 3], [2, 4, 7], [1, 2, 4]], [[0, 0], [0, 0]], [[1, 2, 3], [4, 5, 6]]])
def test_inverse_raises(A):
    with pytest.raises(ValueError):
        inverse(np.array(A, dtype=float))
