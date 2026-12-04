"""Tests for exercise md06. Do not edit; your code goes in solution.py."""

import inspect

import numpy as np
import pytest

import solution
from solution import color, complete, compress, compression_error, covariance, principal_directions, whiten

SEEDS = range(6)


def _data(seed, n=50, d=3):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)) @ rng.normal(size=(d, d)) + rng.normal(size=d)


def test_covariance():
    assert "np.cov" not in inspect.getsource(solution) and "numpy.cov" not in inspect.getsource(solution), "build it yourself: np.cov is not allowed"
    P = np.array([[-3, -1], [-1, -1], [1, 0], [3, 2]], dtype=float)
    assert np.allclose(covariance(P), [[5, 2.5], [2.5, 1.5]])
    assert np.allclose(covariance(P + [10, -3]), covariance(P)), "shifting the data doesn't change the covariance"
    for seed in SEEDS:
        X = _data(seed)
        C = sum(np.outer(x - X.mean(0), x - X.mean(0)) for x in X) / len(X)
        assert np.shape(covariance(X)) == (3, 3) and np.allclose(covariance(X), C)


def test_principal_directions():
    P = np.array([[-3, -1], [-1, -1], [1, 0], [3, 2]], dtype=float)
    lam, V = principal_directions(P)
    assert np.allclose(lam, np.array([13 + np.sqrt(149), 13 - np.sqrt(149)]) / 4)
    assert np.isclose(np.degrees(np.arctan(V[1, 0] / V[0, 0])), 27.5, atol=0.05)
    for seed in SEEDS:
        X = _data(seed)
        lam, V = principal_directions(X)
        assert (np.diff(lam) <= 1e-12).all(), "decreasing order"
        assert np.allclose(V.T @ V, np.eye(3)) and np.allclose(covariance(X) @ V, V * lam)


@pytest.mark.parametrize("seed", SEEDS)
def test_compress(seed):
    X = _data(10 + seed, n=40, d=4)
    lam, V = principal_directions(X)
    assert np.allclose(compress(X, 4), X), "k = D keeps everything"
    assert np.allclose(compress(X, 0), np.tile(X.mean(0), (40, 1))), "k = 0 keeps only the mean"
    rng = np.random.default_rng(seed)
    for k in range(0, 5):
        e = compression_error(X, k)
        assert isinstance(e, float) and np.isclose(e, len(X) * lam[k:].sum()), "lost = N times the remaining eigenvalues"
        Xc = X - X.mean(0)
        for _ in range(20):
            Q, _ = np.linalg.qr(rng.normal(size=(4, k))) if k else (np.zeros((4, 0)), None)
            assert np.sum((Xc - Xc @ Q @ Q.T) ** 2) >= e - 1e-9, "no other k-dimensional subspace loses less"
    P = np.array([[-3, -1], [-1, -1], [1, 0], [3, 2]], dtype=float)
    assert np.isclose(compression_error(P, 1), 13 - np.sqrt(149))


@pytest.mark.parametrize("seed", SEEDS)
def test_whiten_and_color(seed):
    X = _data(20 + seed)
    Z = whiten(X)
    assert np.shape(Z) == X.shape
    assert np.allclose(covariance(Z), np.eye(3)) and np.allclose(Z.mean(0), 0)
    L = np.linalg.cholesky(covariance(X))
    assert np.allclose(Z @ L.T, X - X.mean(0)), "whitening with the Cholesky factor (not another square root)"
    assert np.allclose(color(Z, X.mean(0), covariance(X)), X), "color undoes whiten"
    rng = np.random.default_rng(seed)
    S = rng.normal(size=(3, 3)); S = S @ S.T + np.eye(3)
    W = rng.normal(size=(7, 3))
    Y = color(W, [1.0, 2.0, 3.0], S)
    assert np.allclose(Y, [1, 2, 3] + W @ np.linalg.cholesky(S).T)


def test_color_example():
    assert np.allclose(color([[1.0, -1.0]], [0.0, 0.0], [[4.0, 2.0], [2.0, 2.0]]), [[2.0, 0.0]])
    assert np.allclose(color([[1.0, 1.0]], [0.0, 0.0], [[1.0, 2.0], [2.0, 13.0]]), [[1.0, 5.0]])


def _lesson_table():
    F = np.array([[2, 0], [2, 1], [1, 0], [0, 2], [1, 2], [0, 1]], dtype=float)
    G = np.array([[2, 0], [2, 1], [1, 2], [0, 2], [1, 1]], dtype=float)
    R = F @ G.T
    known = np.ones(R.shape, dtype=bool)
    holes = [(0, 3), (2, 4), (3, 0), (4, 1), (5, 2)]
    for h in holes:
        known[h] = False
    return R, known, holes


def test_complete_lesson_example():
    R, known, holes = _lesson_table()
    garbage = np.where(known, R, 99.0)                     # the unknown entries' values must be ignored
    for k, want in [(1, [2.7743, 0.9256, 2.7626, 4.4420, 1.1505]), (2, [0, 1, 0, 4, 2]), (3, [2.0998, 1, 0, 4, 2])]:
        X = complete(garbage, known, k)
        assert np.allclose(X[known], R[known]), "known entries are never changed"
        assert np.allclose([X[h] for h in holes], want, atol=1e-3), (k, [X[h] for h in holes])


@pytest.mark.parametrize("seed", SEEDS)
def test_complete_random(seed):
    rng = np.random.default_rng(30 + seed)
    m, n, r = 12, 10, 2
    R = rng.normal(size=(m, r)) @ rng.normal(size=(r, n))
    known = rng.random((m, n)) > 0.15
    X = complete(R, known, r)
    assert np.allclose(X[known], R[known])
    assert np.allclose(X, R, atol=1e-4), "a rank-2 table with 85% of its entries known is recovered"
    one = complete(R, known, 1, max_iter=3)
    assert np.allclose(one[known], R[known])
