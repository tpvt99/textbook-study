"""Tests for lab part 2. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import can_change, changed_outputs_basis, param_counts, untouched_inputs_basis, update

SEEDS = range(10)
rk = np.linalg.matrix_rank


def same_span(P, Q):
    return rk(P) == rk(Q) == rk(np.hstack([P, Q]))


def test_counts():
    assert tuple(param_counts(4096, 4096, 8)) == (16777216, 65536)
    assert tuple(param_counts(768, 3072, 16)) == (2359296, 61440)
    assert tuple(param_counts(3, 4, 1)) == (12, 7)


def test_known():
    B = np.array([[1.0], [2.0], [0.0]]); A = np.array([[1.0, -1.0, 0.0, 2.0]])
    D = update(B, A)
    assert np.allclose(D, [[1, -1, 0, 2], [2, -2, 0, 4], [0, 0, 0, 0]])
    C = changed_outputs_basis(B, A)
    assert C.shape == (3, 1) and np.allclose(C[:, 0] / C[0, 0], [1, 2, 0])
    U = untouched_inputs_basis(B, A)
    assert U.shape == (4, 3) and np.allclose(D @ U, 0) and rk(U) == 3
    assert can_change(B, A, np.array([-1.0, -2.0, 0.0])) and not can_change(B, A, np.array([1.0, 2.0, 1.0]))


@pytest.mark.parametrize("seed", SEEDS)
def test_random(seed):
    rng = np.random.default_rng(seed)
    m, n = int(rng.integers(3, 7)), int(rng.integers(3, 7))
    r = int(rng.integers(1, min(m, n)))
    B, A = rng.normal(size=(m, r)), rng.normal(size=(r, n))
    D = update(B, A)
    assert D.shape == (m, n) and np.allclose(D, B @ A) and rk(D) == r
    C, U = changed_outputs_basis(B, A), untouched_inputs_basis(B, A)
    assert C.shape == (m, r) and rk(C) == r and same_span(C, B), "the image is the span of B's columns"
    assert U.shape == (n, n - r) and rk(U) == n - r and np.allclose(D @ U, 0, atol=1e-8), "rank-nullity"
    kerA = np.linalg.svd(A)[2][r:].T                              # a basis of ker(A)
    assert rk(np.hstack([U, kerA])) == rk(U), "ker(A) lies inside ker(BA)"
    assert can_change(B, A, B @ rng.normal(size=r))
    assert not can_change(B, A, np.linalg.svd(B)[0][:, -1]), "a direction outside the span of B"


def test_degenerate_B():
    rng = np.random.default_rng(7)
    b = rng.normal(size=(4, 1))
    B = np.hstack([b, 2 * b, np.zeros((4, 1))])                  # r = 3 columns, but rank 1
    A = rng.normal(size=(3, 5))
    C, U = changed_outputs_basis(B, A), untouched_inputs_basis(B, A)
    assert C.shape == (4, 1), "a basis has independent columns, not all of B's"
    assert U.shape == (5, 4), "ker(BA) is bigger than ker(A) here"
    assert np.allclose(update(B, A) @ U, 0)
