"""Exercise md03: Cholesky and eigendecomposition (reference solution)."""

import numpy as np


def cholesky(A):
    """Lower-triangular L with positive diagonal and A = L L^T. ValueError if A is not symmetric positive definite."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n) or not np.allclose(A, A.T):
        raise ValueError("A must be square and symmetric")
    L = np.zeros((n, n))
    for j in range(n):
        s = A[j, j] - L[j, :j] @ L[j, :j]
        if s <= 0:
            raise ValueError("A is not positive definite")
        L[j, j] = np.sqrt(s)
        for i in range(j + 1, n):
            L[i, j] = (A[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]
    return L


def is_positive_definite(A):
    """True if A is symmetric positive definite."""
    try:
        cholesky(A)
    except ValueError:
        return False
    return True


def det_spd(A):
    """det(A) for symmetric positive definite A, from its Cholesky factor."""
    return float(np.prod(np.diag(cholesky(A))) ** 2)


def solve_spd(A, b):
    """Solve A x = b for symmetric positive definite A: L y = b, then L^T x = y."""
    L = cholesky(A)
    b = np.asarray(b, dtype=float)
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    x = np.zeros(n)
    for i in reversed(range(n)):
        x[i] = (y[i] - L[i + 1:, i] @ x[i + 1:]) / L[i, i]
    return x


def sample_gaussian(mean, cov, n, rng):
    """n samples (rows) from the Gaussian with this mean and covariance: mean + L z, z standard normal."""
    mean = np.asarray(mean, dtype=float)
    L = cholesky(cov)
    Z = rng.standard_normal((n, len(mean)))
    return mean + Z @ L.T


def diagonalize(A, tol=1e-9):
    """(P, d) with A = P diag(d) P^{-1}, real; None if A has complex eigenvalues or is defective."""
    A = np.asarray(A, dtype=float)
    d, P = np.linalg.eig(A)
    if np.abs(d.imag).max() > tol or np.abs(P.imag).max() > tol:
        return None
    d, P = d.real, P.real
    if np.linalg.matrix_rank(P, tol=1e-6) < A.shape[0]:
        return None
    return P, d


def power(A, k):
    """A^k for an integer k >= 0, computed as P D^k P^{-1}. ValueError if A is not diagonalizable."""
    r = diagonalize(A)
    if r is None:
        raise ValueError("A is not diagonalizable")
    P, d = r
    return P @ np.diag(d ** k) @ np.linalg.inv(P)
