"""Tests for exercise la06. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import affine_solution, image_basis, in_affine, is_injective, is_surjective, kernel_basis

SEEDS = range(10)
rk = np.linalg.matrix_rank


def random_rank(rng, m, n, r):
    return rng.normal(size=(m, r)) @ rng.normal(size=(r, n)) if r else np.zeros((m, n))


def test_known():
    A = np.array([[1.0, 2.0, 1.0, 0.0], [2.0, 4.0, 3.0, 1.0]])
    K, I = kernel_basis(A), image_basis(A)
    assert K.shape == (4, 2) and np.allclose(A @ K, 0) and rk(K) == 2
    assert I.shape == (2, 2) and np.allclose(I, A[:, [0, 2]])
    assert not is_injective(A) and is_surjective(A)


@pytest.mark.parametrize("seed", SEEDS)
def test_rank_nullity(seed):
    rng = np.random.default_rng(seed)
    m, n = int(rng.integers(1, 6)), int(rng.integers(1, 6))
    r = int(rng.integers(0, min(m, n) + 1))
    A = random_rank(rng, m, n, r)
    K, I = kernel_basis(A), image_basis(A)
    assert K.shape == (n, n - r) and I.shape == (m, r)
    assert K.shape[1] + I.shape[1] == n, "rank-nullity"
    if K.shape[1]:
        assert np.allclose(A @ K, 0, atol=1e-8) and rk(K) == K.shape[1]
    if r:
        assert rk(I) == r and rk(np.hstack([I, A])) == r, "image basis spans the columns"
    assert is_injective(A) == (r == n)
    assert is_surjective(A) == (r == m)


def test_injective_surjective_shapes():
    assert is_injective(np.eye(3)) and is_surjective(np.eye(3))
    tall = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert is_injective(tall) and not is_surjective(tall)
    wide = tall.T
    assert not is_injective(wide) and is_surjective(wide)
    assert not is_injective(np.zeros((2, 2))) and not is_surjective(np.zeros((2, 2)))


@pytest.mark.parametrize("seed", SEEDS)
def test_affine_solution(seed):
    rng = np.random.default_rng(seed)
    m, n = int(rng.integers(1, 5)), int(rng.integers(1, 6))
    r = int(rng.integers(1, min(m, n) + 1))
    A = random_rank(rng, m, n, r)
    b = A @ rng.normal(size=n)
    out = affine_solution(A, b)
    assert out is not None
    x0, D = out
    assert np.allclose(A @ x0, b, atol=1e-8)
    assert np.shape(D) == (n, n - r)
    if D.shape[1]:
        assert np.allclose(A @ D, 0, atol=1e-8)
    if r < m:
        off = np.linalg.svd(A)[0][:, -1]
        assert affine_solution(A, b + off) is None


def test_affine_none_known():
    assert affine_solution(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([1.0, 3.0])) is None
    x0, D = affine_solution(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([1.0, 2.0]))
    assert np.isclose(x0.sum(), 1) and D.shape == (2, 1)


def test_in_affine():
    x0 = np.array([1.0, 2.0, 0.0]); D = np.array([[1.0], [-1.0], [3.0]])
    assert in_affine(np.array([3.0, 0.0, 6.0]), x0, D)
    assert in_affine(x0, x0, D)
    assert not in_affine(np.array([2.0, 1.0, 2.0]), x0, D)
    assert not in_affine(np.zeros(3), x0, D), "a line that misses 0 is not a subspace"
    P = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    assert in_affine(np.array([5.0, -3.0, 1.0]), np.array([0.0, 0.0, 1.0]), P)
    assert not in_affine(np.array([5.0, -3.0, 1.001]), np.array([0.0, 0.0, 1.0]), P)
    assert in_affine(x0, x0, np.zeros((3, 0))) and not in_affine(x0 + 0.01, x0, np.zeros((3, 0)))
