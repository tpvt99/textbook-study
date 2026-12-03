"""Tests for lab part 1. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import agreed_prediction, determined, disagreeing_fits, perfect_fits

SEEDS = range(10)
rk = np.linalg.matrix_rank
X0 = np.array([[1.0, 1, 0, 3, 3], [0, 1, 0, 2, 1], [1, 0, 1, 2, 3]])
Y0 = np.array([2.0, 1, 2])


def data(seed):
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(2, 5)), int(rng.integers(5, 8))     # fewer data points than weights
    r = int(rng.integers(1, n + 1))
    X = rng.normal(size=(n, r)) @ rng.normal(size=(r, d))
    return rng, X, X @ rng.normal(size=d)


def test_known():
    w0, K = perfect_fits(X0, Y0)
    assert np.allclose(X0 @ w0, Y0) and K.shape == (5, 2) and np.allclose(X0 @ K, 0)
    assert determined(X0, X0[0] + X0[1]) and np.isclose(agreed_prediction(X0, Y0, X0[0] + X0[1]), 3)
    assert determined(X0, 2 * X0[2]) and np.isclose(agreed_prediction(X0, Y0, 2 * X0[2]), 4)
    e1 = np.array([1.0, 0, 0, 0, 0])
    assert not determined(X0, e1) and agreed_prediction(X0, Y0, e1) is None
    wa, wb = disagreeing_fits(X0, Y0, e1)
    assert np.allclose(X0 @ wa, Y0) and np.allclose(X0 @ wb, Y0) and abs(e1 @ wa - e1 @ wb) > 1e-6
    assert disagreeing_fits(X0, Y0, X0[0] + X0[1]) is None


@pytest.mark.parametrize("seed", SEEDS)
def test_fits(seed):
    rng, X, y = data(seed)
    out = perfect_fits(X, y)
    assert out is not None
    w0, K = out
    assert np.allclose(X @ w0, y, atol=1e-8)
    assert K.shape == (X.shape[1], X.shape[1] - rk(X)) and rk(K) == K.shape[1]
    c = rng.normal(size=K.shape[1])
    assert np.allclose(X @ (w0 + K @ c), y, atol=1e-8), "every w0 + K c is a perfect fit"


@pytest.mark.parametrize("seed", SEEDS)
def test_determined_inputs(seed):
    rng, X, y = data(seed)
    w0, K = perfect_fits(X, y)
    x_in = rng.normal(size=X.shape[0]) @ X                       # a combination of training inputs
    assert determined(X, x_in)
    p = agreed_prediction(X, y, x_in)
    assert isinstance(p, float)
    for _ in range(3):
        w = w0 + K @ rng.normal(size=K.shape[1])
        assert np.isclose(x_in @ w, p, atol=1e-7), "all perfect fits agree"
    assert disagreeing_fits(X, y, x_in) is None


@pytest.mark.parametrize("seed", SEEDS)
def test_undetermined_inputs(seed):
    rng, X, y = data(seed)
    x_out = rng.normal(size=X.shape[1])                          # generic: not in the row space
    assert not determined(X, x_out)
    assert agreed_prediction(X, y, x_out) is None
    wa, wb = disagreeing_fits(X, y, x_out)
    assert np.allclose(X @ wa, y, atol=1e-8) and np.allclose(X @ wb, y, atol=1e-8), "both are perfect fits"
    assert abs(x_out @ wa - x_out @ wb) > 1e-6, "with different predictions"


def test_no_perfect_fit():
    X = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])            # second input is twice the first...
    y = np.array([1.0, 3.0])                                     # ...but its target isn't
    assert perfect_fits(X, y) is None
    assert agreed_prediction(X, y, X[0]) is None
    assert disagreeing_fits(X, y, np.array([0.0, 0.0, 1.0])) is None


def test_collinear_features():
    X = np.array([[1.0, 2, 1], [2, 4, 0], [3, 6, 1]])            # feature 2 = 2 * feature 1
    y = np.array([4.0, 6, 10])
    w0, K = perfect_fits(X, y)
    assert K.shape == (3, 1) and np.allclose(K[:, 0] / K[0, 0], [1, -0.5, 0])
    assert not determined(X, np.array([1.0, 0, 0]))              # the weight on feature 1 alone is not pinned down
    assert determined(X, np.array([1.0, 2, 0])) and np.isclose(agreed_prediction(X, y, np.array([1.0, 2, 0])), 3)
