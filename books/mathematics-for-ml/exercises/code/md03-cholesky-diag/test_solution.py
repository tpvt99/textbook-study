"""Tests for exercise md03. Do not edit; your code goes in solution.py."""

import inspect

import numpy as np
import pytest

import solution
from solution import cholesky, det_spd, diagonalize, is_positive_definite, power, sample_gaussian, solve_spd

SEEDS = range(8)


def _spd(rng, n):
    M = rng.normal(size=(n, n))
    return M @ M.T + 0.5 * np.eye(n)


def test_cholesky_examples():
    src = inspect.getsource(solution)
    for bad in ("linalg.cholesky", "linalg.solve", "matrix_power", "linalg.det"):
        assert bad not in src, f"do it yourself: '{bad}' is not allowed"
    assert np.allclose(cholesky([[4, 2], [2, 5]]), [[2, 0], [1, 2]])
    assert np.allclose(cholesky([[4, 2, -2], [2, 10, 2], [-2, 2, 6]]), [[2, 0, 0], [1, 3, 0], [-1, 1, 2]])
    assert np.allclose(cholesky([[9, 3], [3, 2]]), [[3, 0], [1, 1]]) and np.allclose(cholesky([[9, 6], [6, 8]]), [[3, 0], [2, 2]])
    assert np.allclose(cholesky([[2.0]]), [[np.sqrt(2)]])


@pytest.mark.parametrize("seed", SEEDS)
def test_cholesky_random(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 9))
    A = _spd(rng, n)
    before = A.copy()
    L = cholesky(A)
    assert np.shape(L) == (n, n) and np.allclose(np.triu(L, 1), 0), "L must be lower triangular"
    assert (np.diag(L) > 0).all() and np.allclose(L @ L.T, A)
    assert np.array_equal(A, before), "do not change A"
    assert np.allclose(L, np.linalg.cholesky(A))


def test_rejects():
    for A in ([[1, 2], [2, 1]], [[1, 1], [1, 1]], [[0, 0], [0, 0]], [[-1, 0], [0, 1]], [[1, 0, 0], [0, 1, 0], [0, 0, -0.5]],
              [[2, 1, 1], [1, 2, 1], [1, 1, -1]]):
        with pytest.raises(ValueError):
            cholesky(A)
        assert not is_positive_definite(A)
    for A in ([[2, 1], [0, 2]], [[4, 2], [1, 5]], np.ones((2, 3))):
        with pytest.raises(ValueError):
            cholesky(A)
        assert not is_positive_definite(A)
    assert is_positive_definite([[9, 3], [3, 2]]) and is_positive_definite(np.eye(4)) and is_positive_definite([[2, 1, 1], [1, 2, 1], [1, 1, 2]])
    rng = np.random.default_rng(9)
    for _ in range(10):
        M = rng.normal(size=(4, 4)); S = M + M.T
        assert is_positive_definite(S) == bool((np.linalg.eigvalsh(S) > 1e-12).all())


@pytest.mark.parametrize("seed", SEEDS)
def test_det_and_solve(seed):
    rng = np.random.default_rng(20 + seed)
    n = int(rng.integers(1, 8))
    A = _spd(rng, n)
    assert np.isclose(det_spd(A), np.linalg.det(A))
    b = rng.normal(size=n)
    x = solve_spd(A, b)
    assert np.shape(x) == (n,) and np.allclose(A @ x, b)
    assert np.isclose(det_spd([[4, 2, -2], [2, 10, 2], [-2, 2, 6]]), 144)
    assert np.allclose(solve_spd([[4, 2, -2], [2, 10, 2], [-2, 2, 6]], [6, 24, 8]), [1, 2, 1])


def test_sample_gaussian():
    rng = np.random.default_rng(5)
    mean, cov = np.array([1.0, -2.0, 0.5]), np.array([[4.0, 2.0, 0.0], [2.0, 5.0, -1.0], [0.0, -1.0, 1.0]])
    X = sample_gaussian(mean, cov, 200000, rng)
    assert np.shape(X) == (200000, 3)
    assert np.allclose(X.mean(axis=0), mean, atol=0.03)
    assert np.allclose(np.cov(X.T), cov, atol=0.06)
    Y = sample_gaussian([0.0, 0.0], [[1.0, 0.9], [0.9, 1.0]], 100000, np.random.default_rng(6))
    assert np.corrcoef(Y.T)[0, 1] == pytest.approx(0.9, abs=0.01)


def test_diagonalize():
    for A in ([[5, -2], [1, 2]], [[3, 1], [1, 3]], [[1, 2], [0, 3]], [[0, 2], [2, 0]], [[2, 0], [0, 2]], [[2, 1, 1], [1, 2, 1], [1, 1, 2]]):
        r = diagonalize(A)
        assert r is not None, A
        P, d = r
        assert np.isrealobj(P) and np.isrealobj(d) and np.shape(d) == (len(A),)
        assert np.allclose(P @ np.diag(d) @ np.linalg.inv(P), A)
        assert np.allclose(np.asarray(A, float) @ P, P @ np.diag(d)), "columns of P are eigenvectors, in the order of d"
    assert sorted(diagonalize([[5, -2], [1, 2]])[1]) == pytest.approx([3, 4])
    for A in ([[3, 1], [0, 3]], [[0, 1], [0, 0]], [[0, -1], [1, 0]], [[4, 1, 0], [0, 4, 1], [0, 0, 4]]):
        assert diagonalize(A) is None, A
    rng = np.random.default_rng(7)
    for _ in range(5):
        S = rng.normal(size=(4, 4)); S = S + S.T
        P, d = diagonalize(S)
        assert np.allclose(P @ np.diag(d) @ np.linalg.inv(P), S)


def test_power():
    assert np.allclose(power([[5, -2], [1, 2]], 3), [[101, -74], [37, -10]])
    assert np.allclose(power([[5, -2], [1, 2]], 0), np.eye(2)) and np.allclose(power([[5, -2], [1, 2]], 1), [[5, -2], [1, 2]])
    assert np.allclose(power([[0.9, 0.5], [0.1, 0.5]], 60), [[5 / 6, 5 / 6], [1 / 6, 1 / 6]])
    rng = np.random.default_rng(8)
    for k in range(2, 8):
        S = rng.normal(size=(3, 3)); S = (S + S.T) / 3
        want = np.eye(3)
        for _ in range(k):
            want = want @ S
        assert np.allclose(power(S, k), want)
    with pytest.raises(ValueError):
        power([[3, 1], [0, 3]], 2)
    with pytest.raises(ValueError):
        power([[0, -1], [1, 0]], 4)
