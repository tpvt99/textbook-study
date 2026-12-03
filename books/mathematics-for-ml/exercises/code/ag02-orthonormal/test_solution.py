"""Tests for exercise ag02. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import (complement_basis, function_inner, is_orthonormal, normalize, onb_coordinates,
                      orthogonal_coordinates)

SEEDS = range(8)


def spd(rng, n):
    M = rng.normal(size=(n, n))
    return M.T @ M + 0.5 * np.eye(n)


def a_orthonormal(rng, A):
    """A basis that is orthonormal for <x, y> = x^T A y: B = L^{-T} Q with A = L L^T."""
    L = np.linalg.cholesky(A)
    Q, _ = np.linalg.qr(rng.normal(size=A.shape))
    return np.linalg.solve(L.T, Q)


def test_known():
    B = np.array([[1, 2, 2], [2, 1, -2], [2, -2, 1]]).T / 3
    assert is_orthonormal(B)
    assert np.allclose(onb_coordinates(B, [0.0, 3.0, 3.0]), [4, -1, -1])
    O = np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 2.0]]).T
    assert not is_orthonormal(O)
    assert np.allclose(orthogonal_coordinates(O, [3.0, 1.0, 4.0]), [2, 2, 1])
    assert np.allclose(onb_coordinates(np.array([[0.6, -0.8], [0.8, 0.6]]), [3.0, 4.0]), [5, 0])


def test_orthonormality_rules():
    s = 1 / np.sqrt(2)
    assert is_orthonormal([[s, s], [s, -s]])
    assert not is_orthonormal([[1.0, 1.0], [1.0, -1.0]]), "orthogonal but length sqrt(2)"
    assert not is_orthonormal([[0.6, 0.8], [0.8, 0.6]]), "unit length but not orthogonal"
    assert is_orthonormal(np.eye(4)[:, [0, 2]]), "two orthonormal columns in R^4"
    assert not is_orthonormal(np.eye(2), np.diag([1.0, 3.0])), "the standard basis is not orthonormal for diag(1, 3)"
    assert is_orthonormal(np.array([[1.0, 0.0], [0.0, 1 / np.sqrt(3)]]), np.diag([1.0, 3.0]))


@pytest.mark.parametrize("seed", SEEDS)
def test_random_bases(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    x = rng.normal(size=n)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    assert is_orthonormal(Q) and np.allclose(Q @ onb_coordinates(Q, x), x)
    O = Q * rng.uniform(0.3, 4.0, size=n)                  # orthogonal columns, assorted lengths
    assert not is_orthonormal(O) and np.allclose(O @ orthogonal_coordinates(O, x), x)
    N = normalize(O)
    assert is_orthonormal(N) and np.allclose(N, Q * np.sign(np.diag(Q.T @ O)))
    A = spd(rng, n)
    BA = a_orthonormal(rng, A)
    assert is_orthonormal(BA, A) and np.allclose(BA @ onb_coordinates(BA, x, A), x)
    OA = BA * rng.uniform(0.3, 4.0, size=n)
    assert np.allclose(OA @ orthogonal_coordinates(OA, x, A), x)
    NA = normalize(OA, A)
    assert is_orthonormal(NA, A) and np.allclose(NA, BA)


def check_complement(U):
    U = np.asarray(U, dtype=float)
    D = U.shape[0]
    C = np.asarray(complement_basis(U), dtype=float)
    r = np.linalg.matrix_rank(U) if U.size else 0
    assert C.shape == (D, D - r), f"expected a {D} x {D - r} basis, got {C.shape}"
    if C.shape[1]:
        assert np.allclose(U.T @ C, 0, atol=1e-8), "every column must be orthogonal to U"
        assert np.linalg.matrix_rank(C) == D - r, "the columns must be independent"


def test_complement_known():
    C = np.asarray(complement_basis(np.array([[1.0, 1.0], [1.0, 0.0], [1.0, -1.0]])))
    assert C.shape == (3, 1) and np.allclose(np.cross(C[:, 0], [1, -2, 1]), 0)
    check_complement(np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, -1.0]]))


@pytest.mark.parametrize("seed", SEEDS)
def test_complement_random(seed):
    rng = np.random.default_rng(50 + seed)
    D = int(rng.integers(2, 7))
    k = int(rng.integers(1, D + 1))
    U = rng.normal(size=(D, k))
    if k > 1 and seed % 2:
        U[:, -1] = U[:, 0] - 2 * U[:, 1 % k]                # a dependent spanning vector
    check_complement(U)


def test_complement_edge_cases():
    check_complement(np.zeros((3, 2)))                      # U = {0}: the complement is everything
    check_complement(np.eye(3))                             # U = R^3: the complement is {0}
    check_complement(np.array([[1.0, 2.0], [2.0, 4.0], [0.0, 0.0]]))


def test_function_inner():
    assert function_inner(np.sin, np.cos, -np.pi, np.pi) == pytest.approx(0.0, abs=1e-9)
    assert function_inner(lambda t: t, np.sin, -np.pi, np.pi) == pytest.approx(2 * np.pi, rel=1e-8)
    assert function_inner(np.sin, np.sin, -np.pi, np.pi) == pytest.approx(np.pi, rel=1e-8)
    assert function_inner(np.cos, lambda t: np.cos(2 * t), -np.pi, np.pi) == pytest.approx(0.0, abs=1e-9)
    assert function_inner(lambda t: t, lambda t: t, 0.0, 1.0) == pytest.approx(1 / 3, rel=1e-12)
    assert function_inner(lambda t: t ** 2, lambda t: t, 1.0, 3.0) == pytest.approx(20.0, rel=1e-12)
    assert function_inner(np.exp, np.exp, 0.0, 1.0, n=10) == pytest.approx((np.e ** 2 - 1) / 2, rel=1e-4)
    assert function_inner(lambda t: t, lambda t: t ** 2, -1.0, 1.0) == pytest.approx(0.0, abs=1e-12)
