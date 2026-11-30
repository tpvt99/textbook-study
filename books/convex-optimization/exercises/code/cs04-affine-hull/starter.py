"""Exercise cs04: affine hulls and dimensions of finite point sets (NumPy only)."""

import numpy as np


def affine_dimension(V: np.ndarray) -> int:
    """Affine dimension of the rows of V (shape (k, n))."""
    raise NotImplementedError


def affine_hull(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(A, b) with aff{rows of V} = {x | A x = b}; A has shape (n - d, n) with orthonormal rows."""
    raise NotImplementedError


def in_affine_hull(V: np.ndarray, x: np.ndarray, tol: float = 1e-8) -> bool:
    """True iff ||A x - b|| <= tol for (A, b) = affine_hull(V)."""
    raise NotImplementedError
