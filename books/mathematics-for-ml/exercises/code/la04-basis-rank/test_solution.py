"""Tests for exercise la04. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import column_space_basis, intersection_basis, null_space_basis, rank, row_space_basis, solvable

RNG_SEEDS = range(10)
A0 = np.array([[1.0, 2.0, 0.0, 3.0], [2.0, 4.0, 1.0, 7.0], [3.0, 6.0, 1.0, 10.0]])
rk = np.linalg.matrix_rank


def same_span(X, Y):
    return rk(X) == rk(Y) == rk(np.hstack([X, Y]))


def random_rank(rng, m, n, r):
    return rng.normal(size=(m, r)) @ rng.normal(size=(r, n)) if r else np.zeros((m, n))


def test_known():
    assert rank(A0) == 2
    C = column_space_basis(A0)
    assert C.shape == (3, 2) and np.allclose(C, A0[:, [0, 2]]), "the pivot columns of A itself"
    assert null_space_basis(A0).shape == (4, 2)
    assert row_space_basis(A0).shape == (4, 2)


def test_column_basis_uses_the_original_columns():
    A = np.array([[1.0, 2.0], [1.0, 2.0]])            # column space: multiples of (1, 1)
    C = column_space_basis(A)
    assert C.shape == (2, 1) and abs(C[0, 0] - C[1, 0]) < 1e-12, "reduced-form columns like (1, 0) are not in the column space"


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_random_rank_and_bases(seed):
    rng = np.random.default_rng(seed)
    m, n = int(rng.integers(1, 6)), int(rng.integers(1, 7))
    r = int(rng.integers(0, min(m, n) + 1))
    A = random_rank(rng, m, n, r)
    assert rank(A) == rk(A)
    C = column_space_basis(A)
    assert C.shape == (m, rk(A))
    if rk(A):
        assert rk(C) == C.shape[1] and same_span(C, A)
        Rw = row_space_basis(A)
        assert Rw.shape == (n, rk(A)) and rk(Rw) == Rw.shape[1] and same_span(Rw, A.T)
    N = null_space_basis(A)
    assert N.shape == (n, n - rk(A))
    if N.shape[1]:
        assert np.allclose(A @ N, 0, atol=1e-8) and rk(N) == N.shape[1]


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_solvable(seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(2, 6))
    A = random_rank(rng, m, int(rng.integers(1, 6)), 1 + int(rng.integers(0, m - 1)))
    assert solvable(A, A @ rng.normal(size=A.shape[1]))
    if rk(A) < m:
        out = np.linalg.svd(A)[0][:, -1]               # orthogonal to the column space
        assert not solvable(A, out)


def test_known_solvable():
    B = np.array([[1.0, 1.0, 2.0], [2.0, 1.0, 3.0], [3.0, 2.0, 5.0]])
    assert solvable(B, np.array([1.0, 2.0, 3.0])) and not solvable(B, np.array([1.0, 2.0, 4.0]))


def test_known_intersection():
    U = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    W = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    I = intersection_basis(U, W)
    assert I.shape == (3, 1)
    v = I[:, 0]
    assert np.allclose(v / v[0], [1, 1, 2])


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_intersection_random(seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(2, 6))
    shared = rng.normal(size=(m, int(rng.integers(0, m))))       # force some common directions
    U = np.hstack([shared, rng.normal(size=(m, 1 + int(rng.integers(0, 2))))])
    W = np.hstack([shared @ rng.normal(size=(shared.shape[1],) * 2) if shared.shape[1] else shared,
                   rng.normal(size=(m, 1 + int(rng.integers(0, 2))))])
    I = intersection_basis(U, W)
    d = rk(U) + rk(W) - rk(np.hstack([U, W]))
    assert I.shape == (m, d), (I.shape, d)
    if d:
        assert rk(I) == d
        assert rk(np.hstack([U, I])) == rk(U) and rk(np.hstack([W, I])) == rk(W), "basis vectors lie in both spaces"


def test_trivial_intersection():
    U = np.array([[1.0], [0.0], [0.0]]); W = np.array([[0.0], [1.0], [0.0]])
    assert intersection_basis(U, W).shape == (3, 0)
