"""Tests for exercise cs07. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import compare, is_psd, project_psd, psd_2x2, sqrt_psd

RNG_SEEDS = range(10)


def rand_sym(rng, n, scale=2.0):
    M = rng.normal(size=(n, n)) * scale
    return (M + M.T) / 2


def rand_psd(rng, n, rank=None):
    M = rng.normal(size=(n, rank or n))
    return M @ M.T


def test_known_matrices():
    assert not is_psd(np.array([[1.0, 2.0], [2.0, 1.0]]))       # positive entries, but x = (1, -1) gives -2
    assert is_psd(np.array([[2.0, 1.0], [1.0, 2.0]]))
    assert is_psd(np.array([[1.0, -1.0], [-1.0, 1.0]]))         # negative entries, still PSD (eigenvalues 0, 2)
    assert is_psd(np.zeros((3, 3)))
    assert not is_psd(np.diag([1.0, -1e-3]))


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_is_psd_matches_quadratic_form(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6))
    for X in [rand_sym(rng, n), rand_psd(rng, n), rand_psd(rng, n, rank=max(1, n - 2))]:
        lam_min = np.linalg.eigvalsh(X)[0]
        if abs(lam_min) < 1e-6:
            assert is_psd(X)
            continue
        V = rng.normal(size=(n, 3000))
        assert is_psd(X) == bool(lam_min > 0)
        if not is_psd(X):                       # the eigenvector of lam_min gives a negative quadratic form
            q = np.linalg.eigh(X)[1][:, 0]
            assert q @ X @ q < 0
        else:
            assert np.all(np.einsum("in,ij,jn->n", V, X, V) >= -1e-9)


def test_psd_2x2_known():
    assert psd_2x2(4.0, 6.0, 9.0) and not psd_2x2(4.0, 6.1, 9.0)
    assert not psd_2x2(0.0, 0.0, -1.0), "x >= 0 and xz >= y^2 are not enough: z must be >= 0 too"
    assert not psd_2x2(-1.0, 0.0, 0.0)
    assert psd_2x2(0.0, 0.0, 0.0)
    assert not psd_2x2(-1.0, 0.0, -1.0), "x z >= y^2 holds here, but both diagonal entries are negative"


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_psd_2x2_matches_eigenvalues(seed):
    rng = np.random.default_rng(seed)
    for x, y, z in rng.normal(size=(500, 3)) * 2:
        lam_min = np.linalg.eigvalsh(np.array([[x, y], [y, z]]))[0]
        if abs(lam_min) > 1e-9:
            assert psd_2x2(x, y, z) == bool(lam_min > 0)


def test_compare_known():
    assert compare(np.diag([1.0, 0.0]), np.diag([0.0, 1.0])) == "neither"
    assert compare(np.eye(2), 2 * np.eye(2)) == "A<=B"
    assert compare(2 * np.eye(2), np.eye(2)) == "B<=A"
    assert compare(np.eye(3), np.eye(3)) == "equal"
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    assert compare(A, A + np.array([[1.0, -1.0], [-1.0, 1.0]])) == "A<=B"     # adding a PSD matrix


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_compare_random(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 5))
    A = rand_sym(rng, n)
    assert compare(A, A + rand_psd(rng, n) + 0.1 * np.eye(n)) == "A<=B"
    assert compare(A + rand_psd(rng, n) + 0.1 * np.eye(n), A) == "B<=A"
    D = np.diag(np.r_[1.0, -1.0, np.zeros(n - 2)])
    assert compare(A, A + D) == "neither"


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_sqrt(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6))
    for A in [rand_psd(rng, n), rand_psd(rng, n, rank=max(1, n - 1))]:
        R = sqrt_psd(A)
        assert np.allclose(R, R.T, atol=1e-9), "the square root must be symmetric"
        assert np.linalg.eigvalsh(R)[0] >= -1e-8, "the square root must be PSD"
        assert np.allclose(R @ R, A, atol=1e-8)
    assert np.allclose(sqrt_psd(np.diag([4.0, 9.0])), np.diag([2.0, 3.0]))
    with pytest.raises(ValueError):
        sqrt_psd(np.diag([1.0, -1.0]))


def _check_projection(X):
    P = project_psd(X)
    assert np.allclose(P, P.T, atol=1e-9)
    assert np.linalg.eigvalsh(P)[0] >= -1e-8, "the projection must be PSD"
    assert np.linalg.eigvalsh(P - X)[0] >= -1e-8, "P - X must be PSD"
    assert abs(np.trace(P @ (P - X))) <= 1e-7 * max(1.0, np.abs(X).max() ** 2), "tr(P (P - X)) must be 0"


def test_projection_known():
    P = project_psd(np.array([[1.0, 2.0], [2.0, 1.0]]))
    assert np.allclose(P, [[1.5, 1.5], [1.5, 1.5]])
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    assert np.allclose(project_psd(A), A), "a PSD matrix is its own projection"
    assert np.allclose(project_psd(-np.eye(3)), np.zeros((3, 3)))


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_projection_random(seed):
    rng = np.random.default_rng(seed)
    for _ in range(10):
        _check_projection(rand_sym(rng, int(rng.integers(1, 6))))


@pytest.mark.parametrize("call", [
    lambda: is_psd(np.array([[1.0, 2.0], [0.0, 1.0]])),
    lambda: is_psd(np.ones((2, 3))),
    lambda: compare(np.eye(2), np.ones((2, 3))),
])
def test_bad_input_raises(call):
    with pytest.raises(ValueError):
        call()
