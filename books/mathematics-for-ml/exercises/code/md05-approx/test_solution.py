"""Tests for exercise md05. Do not edit; your code goes in solution.py."""

import inspect
import re

import numpy as np
import pytest

import solution
from solution import classify, rank_k_approx, smallest_rank, spectral_norm

SEEDS = range(8)


def _with_singular_values(s, m, n, seed):
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.normal(size=(m, m)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    S = np.zeros((m, n))
    S[: len(s), : len(s)] = np.diag(s)
    return U @ S @ V.T


def test_rank_k_examples():
    A = np.array([[3.0, 0.0], [4.0, 5.0]])
    assert np.allclose(rank_k_approx(A, 1), [[1.5, 1.5], [4.5, 4.5]])
    assert np.allclose(rank_k_approx(A, 2), A) and np.allclose(rank_k_approx(A, 5), A)
    assert np.allclose(rank_k_approx(A, 0), np.zeros((2, 2)))
    R = [[5, 4, 0], [4, 5, 1], [0, 1, 4], [0, 0, 5]]
    assert np.allclose(rank_k_approx(R, 2)[3], [-0.3058, 0.3081, 4.9620], atol=1e-4)
    assert np.shape(rank_k_approx([[1, 2, 3]], 1)) == (1, 3) and np.allclose(rank_k_approx([[1, 2, 3]], 1), [[1, 2, 3]])


@pytest.mark.parametrize("seed", SEEDS)
def test_rank_k_random(seed):
    rng = np.random.default_rng(seed)
    m, n = rng.integers(2, 8, size=2)
    A = rng.normal(size=(m, n))
    s = np.linalg.svd(A, compute_uv=False)
    for k in range(1, min(m, n)):
        Ak = rank_k_approx(A, k)
        assert np.shape(Ak) == (m, n)
        assert np.linalg.matrix_rank(Ak) == k, "A(k) has rank k"
        assert np.isclose(np.linalg.norm(A - Ak, 2), s[k]), "the error is sigma_{k+1}"
        for _ in range(30):
            B = rng.normal(size=(m, k)) @ rng.normal(size=(k, n))
            assert np.linalg.norm(A - B, 2) >= s[k] - 1e-9


def test_spectral_norm():
    src = inspect.getsource(solution.spectral_norm)
    code = "\n".join(l.split("#")[0] for l in src.splitlines())
    for bad in ("svd", "eig", "matrix_norm", "ord="):
        assert bad not in code, f"spectral_norm: compute it by power iteration, without '{bad}'"
    assert not re.search(r"norm\([^()]*,\s*2\s*\)", code), "spectral_norm: no norm(..., 2)"
    assert np.isclose(spectral_norm(np.outer([1, 2, 2], [3, 4])), 15)
    assert np.isclose(spectral_norm([[2, 0], [0, -5]]), 5)
    assert np.isclose(spectral_norm([[1, 1], [1, 1]]), 2)
    assert spectral_norm(np.zeros((3, 2))) == 0.0
    assert np.isclose(spectral_norm([[3.0, 4.0]]), 5) and np.isclose(spectral_norm([[3.0], [4.0]]), 5)
    assert np.isclose(spectral_norm([[1, -1]]), np.sqrt(2)), "a start vector in the kernel would fail here"
    for seed in SEEDS:
        rng = np.random.default_rng(100 + seed)
        m, n = rng.integers(1, 9, size=2)
        A = rng.normal(size=(m, n))
        assert np.isclose(spectral_norm(A), np.linalg.norm(A, 2), rtol=1e-8)
    T = _with_singular_values([3.0, 2.999, 1.0], 4, 3, 7)                 # nearly tied: slow convergence of x, not of the value
    assert np.isclose(spectral_norm(T), 3.0, rtol=1e-6)


def test_smallest_rank():
    A = _with_singular_values([10, 6, 3, 1], 5, 4, 1)
    assert smallest_rank(A, 0.5) == 2       # sigma_3 = 3 <= 5
    assert smallest_rank(A, 0.29) == 3
    assert smallest_rank(A, 0.05) == 4      # sigma_5 = 0
    assert smallest_rank(A, 1.0) == 0 and smallest_rank(A, 0.6) == 1
    D = np.diag([10.0, 6.0, 3.0, 1.0])     # exact singular values, so the boundary is exact
    assert smallest_rank(D, 0.3) == 2       # 3 <= 3: the boundary counts
    assert smallest_rank(D, 0.1) == 3       # 1 <= 1
    assert smallest_rank(np.zeros((2, 3)), 0.1) == 0
    assert smallest_rank([[5, 4, 0], [4, 5, 1], [0, 1, 4], [0, 0, 5]], 0.15) == 2
    L = _with_singular_values([4, 2, 0, 0], 4, 6, 2)
    assert smallest_rank(L, 1e-12) == 2     # rank 2, up to rounding


def test_classify():
    assert classify([[1, 2, 3]]) == set() and classify(np.ones((3, 2))) == set()
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert classify(rot) == {"square", "invertible", "normal", "orthogonal"}
    assert classify([[2, 1], [1, 2]]) == {"square", "invertible", "normal", "symmetric", "positive definite"}
    assert classify([[1, 2], [2, -2]]) == {"square", "invertible", "normal", "symmetric"}
    assert classify([[1, 1], [0, 1]]) == {"square", "invertible"}
    assert classify([[1, 0], [0, 0]]) == {"square", "normal", "symmetric", "diagonal"}
    assert classify([[0, 1], [0, 0]]) == {"square"}
    assert classify(np.eye(3)) == {"square", "invertible", "normal", "orthogonal", "symmetric", "positive definite", "diagonal", "identity"}
    assert classify(np.diag([2.0, 3.0])) == {"square", "invertible", "normal", "symmetric", "positive definite", "diagonal"}
    assert classify(-np.eye(2)) == {"square", "invertible", "normal", "orthogonal", "symmetric", "diagonal"}
    assert classify([[1, 2], [3, 4]]) == {"square", "invertible"}
    assert classify([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]) == {"square"}, "singular (rank 2), even if a computed determinant is a tiny nonzero number"
    assert classify([[1, 2], [2, 4]]) == {"square", "normal", "symmetric"}, "positive semidefinite is not positive definite"
    c, s = np.cos(0.3), np.sin(0.3)
    assert classify([[c, -s], [s, c]]) == {"square", "invertible", "normal", "orthogonal"}
    assert classify(np.diag([1.0, 1.0 + 1e-6])) == {"square", "invertible", "normal", "symmetric", "positive definite", "diagonal"}
