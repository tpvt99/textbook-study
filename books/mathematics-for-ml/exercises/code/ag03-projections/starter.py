"""Exercise ag03: orthogonal projections, Gram-Schmidt and least squares."""

import numpy as np


def project_line(x, b):
    """(lam, p): the coordinate and the projection of x onto span[b]."""
    raise NotImplementedError


def projection_matrix(B):
    """P = B (B^T B)^{-1} B^T for a matrix B with independent columns."""
    raise NotImplementedError


def project(x, B):
    """(lam, p): solve B^T B lam = B^T x, and p = B lam."""
    raise NotImplementedError


def gram_schmidt(B, tol=1e-10):
    """Orthonormal basis (as columns) of the span of B's columns, in Gram-Schmidt order; dependent columns are skipped."""
    raise NotImplementedError


def project_affine(x, x0, B):
    """Projection of x onto the affine subspace x0 + span(columns of B)."""
    raise NotImplementedError


def distance_to_affine(x, x0, B):
    """Distance from x to the affine subspace x0 + span(columns of B)."""
    raise NotImplementedError


def least_squares(A, y):
    """Least-squares solution of A c = y: solve A^T A c = A^T y."""
    raise NotImplementedError
