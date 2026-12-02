"""Exercise la02: Gaussian elimination from scratch (no np.linalg.solve / inv / pinv / lstsq)."""

import numpy as np


def rref(M, tol=1e-10):
    """(R, pivots): reduced row-echelon form of M (with partial pivoting) and the pivot column indices."""
    raise NotImplementedError


def general_solution(A, b, tol=1e-10):
    """None if Ax = b has no solution; else (xp, N): a particular solution and a null-space basis (minus-1 trick)."""
    raise NotImplementedError


def inverse(A, tol=1e-10):
    """Inverse by Gauss-Jordan on [A | I]. Raise ValueError if A is singular or not square."""
    raise NotImplementedError
