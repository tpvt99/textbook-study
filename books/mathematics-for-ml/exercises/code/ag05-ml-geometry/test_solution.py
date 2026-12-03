"""Tests for exercise ag05. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import (best_direction, compress, cosine_similarity, design_matrix, fit_polynomial, most_similar,
                      reconstruction_error)

SEEDS = range(8)
PTS = np.array([[-3.0, -1.0], [-1.0, -1.0], [1.0, 0.0], [3.0, 2.0]])


def test_design_matrix():
    assert np.allclose(design_matrix([0.0, 1.0, 2.0], 1), [[1, 0], [1, 1], [1, 2]])
    assert np.allclose(design_matrix([2.0, -1.0], 3), [[1, 2, 4, 8], [1, -1, 1, -1]])
    assert np.allclose(design_matrix([5.0, 7.0], 0), [[1], [1]])


def test_fit_known():
    assert np.allclose(fit_polynomial([0.0, 1.0, 2.0], [1.0, 2.0, 4.0], 1), [5 / 6, 1.5])
    assert np.allclose(fit_polynomial([0.0, 1.0, 2.0, 3.0], [1.0, 1.0, 2.0, 4.0], 1), [0.5, 1.0])
    assert np.allclose(fit_polynomial([0.0, 1.0, 2.0], [2.0, 1.0, 3.0], 1), [1.5, 0.5])
    assert np.allclose(fit_polynomial([1.0, 2.0, 3.0], [1.0, 2.0, 6.0], 0), [3.0]), "degree 0: the average"
    t = np.linspace(-1, 2, 7)
    assert np.allclose(fit_polynomial(t, 1 - 2 * t + 0.5 * t ** 2, 2), [1, -2, 0.5]), "exact data is fitted exactly"


@pytest.mark.parametrize("seed", SEEDS)
def test_fit_random(seed):
    rng = np.random.default_rng(seed)
    N = int(rng.integers(6, 15))
    t, y = rng.uniform(-2, 2, N), rng.normal(size=N) * 3
    errs = []
    for d in range(4):
        w = np.asarray(fit_polynomial(t, y, d), dtype=float)
        X = np.vander(t, d + 1, increasing=True)
        assert w.shape == (d + 1,) and np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0])
        r = y - X @ w
        assert np.allclose(X.T @ r, 0, atol=1e-8) and abs(r.sum()) < 1e-8
        errs.append(r @ r)
    assert all(e2 <= e1 + 1e-9 for e1, e2 in zip(errs, errs[1:])), "more features never increase the training error"


def test_compress_known():
    codes, rec = compress(PTS, [1.0, 1.0])
    assert np.allclose(codes, np.array([-4, -2, 1, 5]) / np.sqrt(2))
    assert np.allclose(rec, np.outer(codes, [1, 1]) / np.sqrt(2)) and np.shape(rec) == (4, 2)
    assert reconstruction_error(PTS, [1.0, 1.0]) == pytest.approx(3.0)
    assert reconstruction_error(PTS, [5.0, 0.0]) == pytest.approx(6.0), "the length of b must not matter"
    assert reconstruction_error(PTS, [0.0, -2.0]) == pytest.approx(20.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_compress_random(seed):
    rng = np.random.default_rng(100 + seed)
    N, D = int(rng.integers(3, 10)), int(rng.integers(2, 5))
    X, b = rng.normal(size=(N, D)), rng.normal(size=D) * rng.uniform(0.1, 9)
    codes, rec = compress(X, b)
    u = b / np.linalg.norm(b)
    assert np.allclose(codes, X @ u) and np.allclose(rec, np.outer(X @ u, u))
    assert np.allclose((X - rec) @ u, 0), "residuals are orthogonal to the line"
    err = reconstruction_error(X, b)
    assert isinstance(err, float) and err == pytest.approx(np.sum(X * X) - np.sum(codes ** 2)), "kept + lost = total"
    assert reconstruction_error(X, -3 * b) == pytest.approx(err)


def check_best(X):
    b = np.asarray(best_direction(X), dtype=float)
    assert b.shape == (2,) and np.isclose(np.linalg.norm(b), 1)
    e = reconstruction_error(X, b)
    for phi in np.linspace(0, np.pi, 721):
        assert e <= reconstruction_error(X, [np.cos(phi), np.sin(phi)]) + 1e-9
    return b


def test_best_direction_known():
    b = check_best(PTS)
    assert np.isclose(np.degrees(np.arctan2(b[1], b[0])) % 180, 27.504, atol=0.01)
    b = check_best(np.array([[0.0, 1.0], [0.0, -2.0], [0.1, 3.0]]))
    assert abs(b[1]) > 0.99, "data along the x2-axis"
    b = check_best(np.array([[-2.0, 0.1], [3.0, 0.0], [-1.0, -0.1]]))
    assert abs(b[0]) > 0.99, "data along the x1-axis"
    check_best(np.array([[1.0, -1.0], [-2.0, 2.0], [3.0, -3.1]]))


@pytest.mark.parametrize("seed", SEEDS)
def test_best_direction_random(seed):
    rng = np.random.default_rng(200 + seed)
    X = rng.normal(size=(int(rng.integers(3, 30)), 2)) @ rng.normal(size=(2, 2))
    check_best(X - X.mean(axis=0))


def test_cosine_similarity():
    assert cosine_similarity([1.0, 2.0, 2.0], [2.0, 2.0, 1.0]) == pytest.approx(8 / 9)
    assert cosine_similarity([2.0, 1.0, 0.0], [4.0, 2.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 3.0]) == pytest.approx(0.0, abs=1e-12)
    assert cosine_similarity([1.0, 1.0], [-2.0, -2.0]) == pytest.approx(-1.0)
    rng = np.random.default_rng(3)
    for _ in range(20):
        x, y = rng.normal(size=5), rng.normal(size=5)
        c = cosine_similarity(x, y)
        assert isinstance(c, float) and -1 - 1e-12 <= c <= 1 + 1e-12
        assert cosine_similarity(7 * x, 0.2 * y) == pytest.approx(c), "lengths don't matter"
        u, v = x / np.linalg.norm(x), y / np.linalg.norm(y)
        assert np.sum((u - v) ** 2) == pytest.approx(2 - 2 * c)


def test_most_similar():
    D = np.array([[1.0, 0.0], [3.0, 3.0], [0.0, 2.0]])
    i = most_similar([1.0, 1.0], D)
    assert isinstance(i, (int, np.integer)) and i == 1, "by cosine, not by distance (row 0 is nearest)"
    assert most_similar([0.0, 1.0], D) == 2
    assert most_similar([1.0, -0.1], D) == 0
    assert most_similar([-1.0, -1.0], np.array([[1.0, 1.0], [-5.0, -5.1], [0.0, -1.0]])) == 1, "the largest cosine, not the largest |cosine|"
