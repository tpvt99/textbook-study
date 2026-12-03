"""Tests for exercise md02. Do not edit; your code goes in solution.py."""

import inspect

import numpy as np
import pytest

import solution
from solution import algebraic_multiplicity, eig2, eigen_check, geometric_multiplicity, is_defective, pagerank, power_iteration

SEEDS = range(8)


def test_eig2_examples():
    src = inspect.getsource(solution)
    assert "linalg.eig(" not in src and "eigh" not in src, "compute eigenvectors yourself: np.linalg.eig and eigh are not allowed"
    assert eig2([[5, -2], [1, 2]]) == pytest.approx((4, 3))
    assert eig2([[4, 1], [2, 3]]) == pytest.approx((5, 2))
    assert eig2([[1, 4], [2, 3]]) == pytest.approx((5, -1))
    assert eig2([[3, 1], [0, 3]]) == pytest.approx((3, 3))
    assert eig2([[0.5, 1], [0.5, 1]]) == pytest.approx((1.5, 0))
    for v in eig2([[2, 1], [1, 2]]):
        assert type(v) is float, "real eigenvalues as plain floats"
    z = eig2([[0, -1], [1, 0]])
    assert complex(z[0]) == pytest.approx(1j) and complex(z[1]) == pytest.approx(-1j)
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    z = eig2([[c, -s], [s, c]])
    assert abs(complex(z[0]).imag) > 0.5 and complex(z[0]) == pytest.approx(complex(c, s))


@pytest.mark.parametrize("seed", SEEDS)
def test_eig2_random(seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(2, 2)) * 3
    l1, l2 = eig2(A)
    assert complex(l1) + complex(l2) == pytest.approx(np.trace(A)) and complex(l1) * complex(l2) == pytest.approx(np.linalg.det(A))
    want = np.linalg.eigvals(A)
    assert sorted([complex(l1), complex(l2)], key=lambda z: (z.real, z.imag)) == pytest.approx(sorted(want, key=lambda z: (z.real, z.imag)))
    if abs(np.imag(want)).max() < 1e-12:
        assert l1 >= l2
    S = rng.normal(size=(2, 2))
    B = S @ np.diag([2.5, -1.5]) @ np.linalg.inv(S)
    assert eig2(B) == pytest.approx((2.5, -1.5))


def test_eigen_check():
    A = [[1, 2], [2, 1]]
    assert eigen_check(A, [1, 1]) == pytest.approx(3) and eigen_check(A, [1, -1]) == pytest.approx(-1)
    assert eigen_check(A, [-2, -2]) == pytest.approx(3)
    assert eigen_check(A, [1, 0]) is None and eigen_check(A, [0, 0]) is None
    assert eigen_check([[3, 1], [2, 2]], [1, -2]) == pytest.approx(1)
    assert eigen_check([[1, 1], [0, 2]], [1, 0]) == pytest.approx(1), "an entry of x is 0"
    assert eigen_check([[1, 1], [0, 2]], [0, 1]) is None
    assert eigen_check([[0.5, 1], [0.5, 1]], [2, -1]) == pytest.approx(0), "eigenvalue 0 counts"
    assert eigen_check(np.eye(3), [0, 0, 5.0]) == pytest.approx(1)
    rng = np.random.default_rng(1)
    for _ in range(10):
        M = rng.normal(size=(4, 4)); M = M + M.T
        w, V = np.linalg.eigh(M)
        k = int(rng.integers(4))
        assert eigen_check(M, V[:, k] * rng.uniform(0.1, 50)) == pytest.approx(w[k])
        assert eigen_check(M, V[:, 0] + V[:, 1]) is None
        assert eigen_check(M, rng.normal(size=4)) is None


def test_multiplicities():
    J = [[2, 0, 0], [0, 2, 1], [0, 0, 2]]
    assert algebraic_multiplicity(J, 2) == 3 and geometric_multiplicity(J, 2) == 2
    K = [[4, 1, 0], [0, 4, 1], [0, 0, 4]]
    assert algebraic_multiplicity(K, 4) == 3 and geometric_multiplicity(K, 4) == 1
    assert algebraic_multiplicity([[3, 1], [0, 3]], 3) == 2 and geometric_multiplicity([[3, 1], [0, 3]], 3) == 1
    assert algebraic_multiplicity(3 * np.eye(2), 3) == 2 and geometric_multiplicity(3 * np.eye(2), 3) == 2
    A = [[2, 1, 1], [1, 2, 1], [1, 1, 2]]
    assert (algebraic_multiplicity(A, 1), geometric_multiplicity(A, 1)) == (2, 2)
    assert (algebraic_multiplicity(A, 4), geometric_multiplicity(A, 4)) == (1, 1)
    assert algebraic_multiplicity(A, 2) == 0 and geometric_multiplicity(A, 2) == 0
    D = np.diag([5.0, 5.0, -1.0, 5.0])
    assert algebraic_multiplicity(D, 5) == 3 and geometric_multiplicity(D, 5) == 3 and geometric_multiplicity(D, -1) == 1
    rng = np.random.default_rng(2)
    S = rng.normal(size=(4, 4))
    for M in (np.diag([5.0, 5.0, -1.0, 5.0]), np.array([[5.0, 1, 0, 0], [0, 5, 0, 0], [0, 0, -1, 0], [0, 0, 0, 5]])):
        B = np.linalg.inv(S) @ M @ S
        assert algebraic_multiplicity(B, 5, tol=1e-4) == 3 and geometric_multiplicity(B, 5, tol=1e-8) == geometric_multiplicity(M, 5)


def test_is_defective():
    assert is_defective([[3, 1], [0, 3]]) and is_defective([[0, 1], [0, 0]])
    assert not is_defective(3 * np.eye(2)) and not is_defective([[1, 2], [0, 3]]) and not is_defective(np.zeros((2, 2)))
    assert is_defective([[2, 0, 0], [0, 2, 1], [0, 0, 2]]) and is_defective([[4, 1, 0], [0, 4, 1], [0, 0, 4]])
    assert not is_defective([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) and not is_defective(np.eye(3))
    assert is_defective([[1, 0, 0], [0, 3, 1], [0, 0, 3]]), "the repeated eigenvalue is not the first one"
    assert not is_defective([[0, -1], [1, 0]]), "complex eigenvalues, but two independent (complex) eigenvectors"
    rng = np.random.default_rng(3)
    for _ in range(5):
        M = rng.normal(size=(4, 4))
        assert not is_defective(M), "random matrices have distinct eigenvalues"
        assert not is_defective(M + M.T)


@pytest.mark.parametrize("seed", SEEDS)
def test_power_iteration(seed):
    rng = np.random.default_rng(20 + seed)
    n = int(rng.integers(2, 6))
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    top = 100.0 if seed % 2 else -7.0                              # a large and a negative dominant eigenvalue
    vals = np.concatenate([[top], rng.uniform(-0.6, 0.6, n - 1) * abs(top)])
    A = Q @ np.diag(vals) @ Q.T
    lam, x = power_iteration(A, rng.normal(size=n))
    assert np.isfinite(lam) and lam == pytest.approx(top, rel=1e-6)
    assert np.linalg.norm(x) == pytest.approx(1)
    assert abs(x @ Q[:, 0]) == pytest.approx(1, abs=1e-6), "x is the dominant eigenvector, up to sign"
    assert np.allclose(A @ x, lam * x, atol=1e-5 * abs(top))


def test_power_iteration_examples():
    lam, x = power_iteration([[2, 1, 1], [1, 2, 1], [1, 1, 2]], [1.0, 0.0, 0.0])
    assert lam == pytest.approx(4) and np.allclose(np.abs(x), 1 / np.sqrt(3))
    lam, x = power_iteration([[5, -2], [1, 2]], [1.0, 0.0])
    assert lam == pytest.approx(4, rel=1e-6) and abs(x @ np.array([2, 1]) / np.sqrt(5)) == pytest.approx(1, abs=1e-6)
    x0 = np.array([3.0, 4.0])
    power_iteration([[2, 0], [0, 1]], x0)
    assert np.array_equal(x0, [3, 4]), "do not change x0"


@pytest.mark.parametrize("seed", SEEDS)
def test_pagerank(seed):
    assert np.allclose(pagerank([[0.9, 0.5], [0.1, 0.5]]), [5 / 6, 1 / 6])
    rng = np.random.default_rng(40 + seed)
    n = int(rng.integers(3, 9))
    L = (rng.random((n, n)) < 0.5).astype(float) + np.eye(n) * 0.1     # links, with a little "stay" so it converges
    A = L / L.sum(axis=0)
    x = pagerank(A)
    assert np.shape(x) == (n,) and x.sum() == pytest.approx(1) and (x >= 0).all()
    assert np.allclose(A @ x, x, atol=1e-9)
