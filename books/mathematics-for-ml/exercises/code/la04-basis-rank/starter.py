"""Exercise la04: bases, rank and intersections by elimination."""

import numpy as np


def rank(A, tol=1e-10):
    raise NotImplementedError


def column_space_basis(A, tol=1e-10):
    """Columns of A (not of its RREF) at the pivot positions."""
    raise NotImplementedError


def row_space_basis(A, tol=1e-10):
    """Basis of the row space, as columns: shape (n, rank)."""
    raise NotImplementedError


def null_space_basis(A, tol=1e-10):
    """Basis of {x : Ax = 0} by the minus-1 trick: shape (n, n - rank)."""
    raise NotImplementedError


def solvable(A, b, tol=1e-10):
    """Is Ax = b solvable? rank(A) == rank([A | b])."""
    raise NotImplementedError


def intersection_basis(U, W, tol=1e-10):
    """Basis (as columns) of span(columns of U) ∩ span(columns of W)."""
    raise NotImplementedError
