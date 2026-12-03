"""Tests for exercise md01. Do not edit; your code goes in solution.py."""

import inspect
import math

import numpy as np
import pytest

import solution
from solution import char_poly2, det_gauss, det_laplace, signed_area, trace_of_product, volume

_det = np.linalg.det


def _forbidden(*args, **kwargs):
    raise AssertionError("np.linalg.det and np.linalg.slogdet are switched off in this exercise")


@pytest.fixture(autouse=True)
def _no_numpy_det(monkeypatch):
    """Switch off NumPy's determinant while a test runs (monkeypatch restores it afterwards)."""
    monkeypatch.setattr(np.linalg, "det", _forbidden)
    monkeypatch.setattr(np.linalg, "slogdet", _forbidden)


def _no_library_determinant():
    src = inspect.getsource(solution)
    for bad in ("linalg.det", "slogdet", "import det"):
        assert bad not in src, f"compute the determinant yourself (found '{bad}')"

SEEDS = range(8)
EXAMPLES = [([[1, 2, 0], [3, -1, 2], [1, 0, 4]], -24), ([[2, 0, 1], [1, 3, -1], [4, 0, 5]], 18),
            ([[1, 0, 2, 0], [3, 2, 1, 1], [0, 0, 4, 0], [2, 0, 1, 3]], 24), ([[0, 2, 1], [1, 1, 1], [2, 4, 5]], -4),
            ([[1, 2, 1], [2, 4, 3], [3, 7, 2]], -1), ([[2, 7, -1], [0, -3, 5], [0, 0, 5]], -30), ([[1, 2, 3], [3, 1, 2], [0, 0, 1]], -5),
            ([[2, 6, 1], [0, 1, 4], [-8, 0, -1]], -186), ([[4, 1], [2, 3]], 10), ([[7.0]], 7), ([[-2.5]], -2.5)]
SINGULAR = [[[1, 2], [2, 4]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[3, 5, 1], [0, 0, 2], [0, 0, 7]], [[0, 0], [0, 0]],
            [[1, 2, 3], [4, 5, 6], [1, 2, 3]], [[0, 1, 2], [0, 3, 4], [0, 5, 6]]]


@pytest.mark.parametrize("f", [det_laplace, det_gauss])
def test_examples(f):
    _no_library_determinant()
    for A, d in EXAMPLES:
        assert np.isclose(f(A), d), (f.__name__, A, d)
        assert np.isclose(f(np.array(A, dtype=float)), d)
    for A in SINGULAR:
        assert abs(f(A)) < 1e-9, (f.__name__, A)


@pytest.mark.parametrize("seed", SEEDS)
def test_laplace_random(seed):
    rng = np.random.default_rng(seed)
    for n in range(1, 7):
        A = rng.normal(size=(n, n))
        assert np.isclose(det_laplace(A), _det(A)), n
        A[0, 0] = 0.0
        assert np.isclose(det_laplace(A), _det(A)), n


@pytest.mark.parametrize("seed", SEEDS)
def test_gauss_random(seed):
    rng = np.random.default_rng(10 + seed)
    for n in (1, 2, 3, 5, 8, 13, 30):
        A = rng.normal(size=(n, n))
        if n > 1:
            A[0, 0] = 0.0                                 # a swap is needed right away
            A[2 % n, 1 % n] = 0.0
        before = A.copy()
        assert math.isclose(det_gauss(A), _det(A), rel_tol=1e-8, abs_tol=1e-10), n
        assert np.array_equal(A, before), "det_gauss must not change its input"
    I = rng.integers(-3, 4, size=(4, 4)).astype(float)
    assert np.isclose(det_gauss(I.tolist()), _det(I))


def test_gauss_needs_a_swap_later():
    A = [[1, 2, 3, 4], [2, 4, 7, 9], [0, 3, 1, 1], [1, 0, 0, 2]]        # after step 1, the second pivot is 0
    assert np.isclose(det_gauss(A), _det(np.array(A, float)))
    P = np.eye(5)[[1, 0, 2, 4, 3]]                                         # two swaps: det = +1
    assert np.isclose(det_gauss(P), 1) and np.isclose(det_gauss(np.eye(5)[[1, 0, 2, 3, 4]]), -1)


@pytest.mark.parametrize("seed", SEEDS)
def test_rules(seed):
    rng = np.random.default_rng(30 + seed)
    n = int(rng.integers(2, 6))
    A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    for f in (det_laplace, det_gauss):
        assert np.isclose(f(A @ B), f(A) * f(B))
        assert np.isclose(f(A.T), f(A))
        S = A.copy(); S[[0, n - 1]] = S[[n - 1, 0]]
        assert np.isclose(f(S), -f(A)), "a swap flips the sign"
        lam = rng.uniform(-3, 3)
        assert np.isclose(f(lam * A), lam ** n * f(A))
        C = A.copy(); C[1] += 2.5 * C[0]
        assert np.isclose(f(C), f(A)), "adding a multiple of a row changes nothing"
        T = np.triu(A)
        assert np.isclose(f(T), np.prod(np.diag(T)))


def test_area_and_volume():
    assert signed_area([2, 1], [0, 2]) == 4 and signed_area([0, 2], [2, 1]) == -4
    assert signed_area([5, 4], [3, 2]) == -2 and signed_area([1, 0], [0, 1]) == 1
    assert signed_area([2, 1], [4, 2]) == 0
    assert np.isclose(volume([2, 0, -8], [6, 1, 0], [1, 4, -1]), 186), "the book's example; det is -186"
    assert np.isclose(volume([1, 0, 0], [1, 2, 0], [1, 1, 3]), 6)
    assert np.isclose(volume([1, 2], [2, 4]), 0)
    rng = np.random.default_rng(3)
    for _ in range(10):
        V = rng.normal(size=(4, 4))
        assert np.isclose(volume(*V.T), abs(_det(V))), "the vectors are the columns"
        a, b = rng.normal(size=2), rng.normal(size=2)
        assert np.isclose(signed_area(a, b), _det(np.column_stack([a, b])))
        t = rng.uniform(0.1, 3.0)                                          # b counterclockwise from a by t < pi
        c, s = np.cos(t), np.sin(t)
        assert signed_area(a, np.array([[c, -s], [s, c]]) @ a) > 0


def test_trace_of_product():
    A, B = np.array([[1, 0, 2], [0, 1, -1]]), np.array([[3, 1], [0, 2], [1, 1]])
    assert np.isclose(trace_of_product(A, B), 6) and np.isclose(trace_of_product(B, A), 6)
    rng = np.random.default_rng(4)
    for _ in range(10):
        n, k = rng.integers(1, 7, size=2)
        A, B = rng.normal(size=(n, k)), rng.normal(size=(k, n))
        assert np.isclose(trace_of_product(A, B), np.trace(A @ B))
        assert np.isclose(trace_of_product(B, A), np.trace(A @ B))
    x, y = np.array([[1.0], [2.0], [3.0]]), np.array([[4.0, -1.0, 2.0]])
    assert np.isclose(trace_of_product(x, y), 8), "tr(x y^T) = y^T x"
    src = inspect.getsource(trace_of_product).split('"""')[-1]
    for bad in ("@", "dot", "matmul"):
        assert bad not in src, f"trace_of_product must not form the product (found '{bad}')"


def test_char_poly2():
    assert np.allclose(char_poly2([[4, 1], [2, 3]]), [10, -7, 1])
    rng = np.random.default_rng(5)
    for _ in range(10):
        A = rng.normal(size=(2, 2))
        c = char_poly2(A)
        assert len(c) == 3
        for t in rng.normal(size=4) * 3:
            assert np.isclose(c[0] + c[1] * t + c[2] * t * t, _det(A - t * np.eye(2)))
