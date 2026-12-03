"""Tests for exercise ag01. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import angle, distance, inner, is_inner_product_matrix, is_orthogonal_matrix, norm, norm1

SEEDS = range(8)


def spd(rng, n):
    M = rng.normal(size=(n, n))
    return M.T @ M + 0.5 * np.eye(n)


def test_known_values():
    A = np.array([[2.0, 1.0], [1.0, 1.0]])
    assert inner([2.0, 1.0], [1.0, -1.0]) == pytest.approx(1.0)
    assert inner([2.0, 1.0], [1.0, -1.0], A) == pytest.approx(2.0)
    assert norm([3.0, -4.0]) == pytest.approx(5.0) and norm1([3.0, -4.0]) == pytest.approx(7.0)
    assert norm([2.0, -3.0, 6.0]) == pytest.approx(7.0) and norm1([2.0, -3.0, 6.0]) == pytest.approx(11.0)
    assert distance([2.0, 1.0], [1.0, -1.0], A) ** 2 == pytest.approx(10.0)
    assert distance([2.0, 1.0], [1.0, -1.0]) ** 2 == pytest.approx(5.0)
    assert norm([1.0, 1.0], [[1.0, -0.5], [-0.5, 1.0]]) == pytest.approx(1.0)


def test_angles_in_radians():
    assert angle([1.0, 0.0, 1.0], [0.0, 1.0, 1.0]) == pytest.approx(np.pi / 3)
    assert angle([1.0, 0.0], [-1.0, 1.0]) == pytest.approx(3 * np.pi / 4)
    assert angle([1.0, 1.0], [-1.0, 1.0]) == pytest.approx(np.pi / 2)
    assert angle([1.0, 1.0], [-1.0, 1.0], np.diag([1.0, 3.0])) == pytest.approx(np.pi / 3)
    assert angle([1.0, 1.0], [-1.0, 1.0], np.diag([2.0, 1.0])) == pytest.approx(np.arccos(-1 / 3))


@pytest.mark.parametrize("v", [[0.1, 0.2, 0.3], [1e-3, 7.0, -2.5], [3.0, 3.0, 3.0], [0.7, 0.1]])
def test_parallel_and_opposite_vectors(v):
    v = np.array(v)
    for s in (1.0, 3.0, 0.1, 7.3):
        a, b = angle(v, s * v), angle(v, -s * v)
        assert not np.isnan(a) and not np.isnan(b), "clip the cosine into [-1, 1] before arccos"
        assert a == pytest.approx(0.0, abs=1e-6) and b == pytest.approx(np.pi, abs=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_random_inner_products(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    A = spd(rng, n)
    x, y = rng.normal(size=n), rng.normal(size=n)
    assert inner(x, y, A) == pytest.approx(x @ A @ y)
    assert inner(x, y) == pytest.approx(x @ y)
    assert norm(x, A) == pytest.approx(np.sqrt(x @ A @ x))
    assert distance(x, y, A) == pytest.approx(distance(y, x, A))
    assert distance(x, y, A) == pytest.approx(np.sqrt((x - y) @ A @ (x - y)))
    assert norm1(x) == pytest.approx(np.abs(x).sum())
    w = angle(x, y, A)
    assert 0 <= w <= np.pi and np.cos(w) == pytest.approx(x @ A @ y / np.sqrt((x @ A @ x) * (y @ A @ y)))


@pytest.mark.parametrize("seed", SEEDS)
def test_inner_product_matrix_against_the_truth(seed):
    rng = np.random.default_rng(100 + seed)
    for _ in range(25):
        n = int(rng.integers(1, 5))
        M = rng.normal(size=(n, n))
        S = (M + M.T) / 2 + rng.uniform(-1, 3) * np.eye(n)
        truth = bool(np.linalg.eigvalsh(S).min() > 1e-8)
        assert is_inner_product_matrix(S) == truth, S
    assert is_inner_product_matrix(spd(rng, 4))


@pytest.mark.parametrize("A", [
    [[1.0, 1.0], [0.0, 1.0]],                       # x^T A x > 0 for x != 0, but not symmetric
    [[1.0, 2.0], [2.0, 3.0]],                       # positive diagonal, not positive definite
    [[1.0, 1.0], [1.0, 1.0]],                       # positive semidefinite, singular
    [[2.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 5.0]],
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],             # not square
])
def test_not_inner_products(A):
    assert not is_inner_product_matrix(A)


@pytest.mark.parametrize("A", [[[2.0, 1.0], [1.0, 1.0]], [[1.0, -1.0], [-1.0, 3.0]], [[9.0, 6.0], [6.0, 5.0]], [[4.0]]])
def test_inner_products(A):
    assert is_inner_product_matrix(A)


def test_orthogonal_matrices():
    s, c = np.sin(0.7), np.cos(0.7)
    for Q in ([[c, -s], [s, c]], [[1.0, 0.0], [0.0, -1.0]], [[0.0, 1.0], [1.0, 0.0]], np.eye(3)):
        assert is_orthogonal_matrix(Q)
    rng = np.random.default_rng(7)
    for n in (2, 3, 5):
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        assert is_orthogonal_matrix(Q)
    assert not is_orthogonal_matrix([[1.0, 1.0], [-1.0, 1.0]]), "orthogonal columns of length sqrt(2)"
    assert not is_orthogonal_matrix([[2.0, 0.0], [0.0, 0.5]])
    assert not is_orthogonal_matrix(np.eye(3)[:, :2]), "orthonormal columns, but not square"
