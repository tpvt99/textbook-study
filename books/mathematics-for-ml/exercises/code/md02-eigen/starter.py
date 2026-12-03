"""Exercise md02: eigenvalues and eigenvectors."""

import cmath

import numpy as np


def eig2(A):
    """The two eigenvalues of a 2 x 2 matrix, from its trace and determinant. Real ones as floats, largest first."""
    raise NotImplementedError


def eigen_check(A, x, tol=1e-9):
    """The eigenvalue of x if x is an eigenvector of A, else None."""
    raise NotImplementedError


def geometric_multiplicity(A, lam, tol=1e-9):
    """dim ker(A - lam I)."""
    raise NotImplementedError


def algebraic_multiplicity(A, lam, tol=1e-6):
    """How many of the n eigenvalues (with repetition) are within tol of lam."""
    raise NotImplementedError


def is_defective(A, tol=1e-6):
    """True if A has fewer than n linearly independent eigenvectors."""
    raise NotImplementedError


def power_iteration(A, x0, iters=500):
    """(lambda, x): the dominant eigenvalue and a unit eigenvector, by repeated multiplication."""
    raise NotImplementedError


def pagerank(A, iters=500):
    """The eigenvector with eigenvalue 1 of a column-stochastic matrix, with entries adding up to 1."""
    raise NotImplementedError
