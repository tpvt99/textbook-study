"""Exercise md04: the singular value decomposition."""

import numpy as np


def complete_basis(Q):
    """Extend the orthonormal columns of Q (m x k) to an orthogonal m x m matrix."""
    raise NotImplementedError


def svd(A, tol=1e-6):
    """Full SVD (U, s, Vt) from the eigendecomposition of A^T A: s has min(m, n) entries, largest first."""
    raise NotImplementedError


def rank(A, tol=1e-6):
    """The number of singular values above tol * sigma_1."""
    raise NotImplementedError


def kernel_basis(A, tol=1e-6):
    """An n x k matrix whose orthonormal columns span ker A."""
    raise NotImplementedError


def lstsq(A, b, tol=1e-6):
    """The least-squares solution of A x = b of smallest length: x = sum over sigma_i > 0 of (u_i^T b / sigma_i) v_i."""
    raise NotImplementedError
