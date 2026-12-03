"""Exercise md02: eigenvalues and eigenvectors (reference solution)."""

import cmath

import numpy as np


def eig2(A):
    """The two eigenvalues of a 2 x 2 matrix, from its trace and determinant. Real ones as floats, largest first."""
    A = np.asarray(A, dtype=float)
    t = float(A[0, 0] + A[1, 1])
    d = float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])
    disc = t * t - 4 * d
    if disc >= 0:
        r = disc ** 0.5
        return ((t + r) / 2, (t - r) / 2)
    r = cmath.sqrt(disc)
    return ((t + r) / 2, (t - r) / 2)


def eigen_check(A, x, tol=1e-9):
    """The eigenvalue of x if x is an eigenvector of A, else None."""
    A, x = np.asarray(A, dtype=float), np.asarray(x, dtype=float)
    if np.linalg.norm(x) == 0:
        return None
    Ax = A @ x
    lam = float(x @ Ax / (x @ x))
    if np.linalg.norm(Ax - lam * x) <= tol * max(1.0, np.linalg.norm(Ax)):
        return lam
    return None


def geometric_multiplicity(A, lam, tol=1e-9):
    """dim ker(A - lam I)."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    return int(n - np.linalg.matrix_rank(A - lam * np.eye(n), tol=tol))


def algebraic_multiplicity(A, lam, tol=1e-6):
    """How many of the n eigenvalues (with repetition) are within tol of lam."""
    return int(np.sum(np.abs(np.linalg.eigvals(np.asarray(A, dtype=float)) - lam) <= tol))


def is_defective(A, tol=1e-6):
    """True if A has fewer than n linearly independent eigenvectors."""
    A = np.asarray(A, dtype=float)
    vals = np.linalg.eigvals(A)
    seen = []
    for v in vals:
        if any(abs(v - s) <= tol for s in seen):
            continue
        seen.append(v)
        if geometric_multiplicity(A, v, tol) < algebraic_multiplicity(A, v, tol):
            return True
    return False


def power_iteration(A, x0, iters=500):
    """(lambda, x): the dominant eigenvalue and a unit eigenvector, by repeated multiplication."""
    A = np.asarray(A, dtype=float)
    x = np.asarray(x0, dtype=float)
    x = x / np.linalg.norm(x)
    for _ in range(iters):
        x = A @ x
        x = x / np.linalg.norm(x)
    return float(x @ A @ x), x


def pagerank(A, iters=500):
    """The eigenvector with eigenvalue 1 of a column-stochastic matrix, with entries adding up to 1."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    x = np.full(n, 1.0 / n)
    for _ in range(iters):
        x = A @ x
        x = x / x.sum()
    return x
