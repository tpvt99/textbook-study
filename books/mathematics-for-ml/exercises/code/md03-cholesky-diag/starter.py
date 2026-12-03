"""Exercise md03: Cholesky and eigendecomposition."""

import numpy as np


def cholesky(A):
    """Lower-triangular L with positive diagonal and A = L L^T. ValueError if A is not symmetric positive definite."""
    raise NotImplementedError


def is_positive_definite(A):
    """True if A is symmetric positive definite."""
    raise NotImplementedError


def det_spd(A):
    """det(A) for symmetric positive definite A, from its Cholesky factor."""
    raise NotImplementedError


def solve_spd(A, b):
    """Solve A x = b for symmetric positive definite A: L y = b, then L^T x = y."""
    raise NotImplementedError


def sample_gaussian(mean, cov, n, rng):
    """n samples (rows) from the Gaussian with this mean and covariance: mean + L z, z standard normal."""
    raise NotImplementedError


def diagonalize(A, tol=1e-9):
    """(P, d) with A = P diag(d) P^{-1}, real; None if A has complex eigenvalues or is defective."""
    raise NotImplementedError


def power(A, k):
    """A^k for an integer k >= 0, computed as P D^k P^{-1}. ValueError if A is not diagonalizable."""
    raise NotImplementedError
