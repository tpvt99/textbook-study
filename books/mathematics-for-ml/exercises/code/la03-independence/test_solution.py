"""Tests for exercise la03. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import coefficients, dependency, is_independent, pivot_columns

RNG_SEEDS = range(10)
V = [np.array([1.0, 2.0, 1.0]), np.array([2.0, 4.0, 2.0]), np.array([0.0, 1.0, 1.0]), np.array([1.0, 3.0, 2.0])]


def test_known_pivots():
    assert list(pivot_columns(V)) == [0, 2]
    assert not is_independent(V) and is_independent([V[0], V[2]])


def test_order_matters():
    # the same vectors in another order: now the pivot columns are the first two
    assert list(pivot_columns([V[2], V[3], V[0], V[1]])) == [0, 1]


def test_zero_vector_and_repeats_make_dependent():
    assert not is_independent([np.array([1.0, 2.0]), np.zeros(2)])
    assert not is_independent([np.array([1.0, 2.0]), np.array([1.0, 2.0])])
    assert is_independent([])


def test_more_vectors_than_dimension():
    rng = np.random.default_rng(0)
    assert not is_independent(list(rng.normal(size=(4, 3))))      # 4 vectors in R^3


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_random_rank(seed):
    rng = np.random.default_rng(seed)
    n, k = int(rng.integers(2, 6)), int(rng.integers(1, 6))
    r = int(rng.integers(1, min(n, k) + 1))
    X = rng.normal(size=(n, r)) @ rng.normal(size=(r, k))
    vs = list(X.T)
    piv = list(pivot_columns(vs))
    assert len(piv) == np.linalg.matrix_rank(X)
    assert is_independent(vs) == (np.linalg.matrix_rank(X) == k)
    for j in range(k):           # j is a pivot exactly when x_j is not a combination of x_0..x_{j-1}
        grows = np.linalg.matrix_rank(X[:, : j + 1]) > (np.linalg.matrix_rank(X[:, :j]) if j else 0)
        assert (j in piv) == grows, j


def test_known_coefficients():
    xs = [np.array([1.0, 0.0, 1.0]), np.array([0.0, 1.0, 1.0]), np.array([1.0, 1.0, 0.0])]
    assert np.allclose(coefficients(xs, np.array([1.0, -1.0, 4.0])), [3, 1, -2])
    assert coefficients([np.array([1.0, 1.0]), np.array([2.0, 2.0])], np.array([1.0, 0.0])) is None


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_coefficients_random(seed):
    rng = np.random.default_rng(seed)
    n, k = int(rng.integers(2, 6)), int(rng.integers(1, 6))
    X = rng.normal(size=(n, k))
    if k > 1:
        X[:, -1] = X[:, 0] - 2 * X[:, 1 % k]        # make the last vector dependent on purpose
    vs = list(X.T)
    y = X @ rng.normal(size=k)
    lam = coefficients(vs, y)
    assert lam is not None and np.allclose(X @ lam, y, atol=1e-8)
    if np.linalg.matrix_rank(X) < n:                 # something outside the span
        out = np.linalg.svd(X)[0][:, -1]
        assert coefficients(vs, out) is None


def test_known_dependency():
    lam = dependency(V)
    assert lam is not None and np.allclose(np.column_stack(V) @ lam, 0) and np.any(np.abs(lam) > 1e-9)
    assert dependency([V[0], V[2]]) is None


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_dependency_random(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 5))
    X = rng.normal(size=(n, n + 1))                  # one more vector than the dimension: always dependent
    lam = dependency(list(X.T))
    assert lam is not None and np.any(np.abs(lam) > 1e-9) and np.allclose(X @ lam, 0, atol=1e-8)
    Q = rng.normal(size=(n, n)) + n * np.eye(n)
    assert dependency(list(Q.T)) is None
