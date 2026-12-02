"""Exercise la05: transformation matrices and basis change."""

import numpy as np


def transformation_matrix(phi, n):
    """Matrix of a linear phi: R^n -> R^m in the standard bases (column j = phi(e_j))."""
    raise NotImplementedError


def coordinates(B, x):
    """Coordinates of x with respect to the basis in the columns of B."""
    raise NotImplementedError


def matrix_in_bases(A, S, T):
    """Matrix of x -> A x with respect to the bases in the columns of S (domain) and T (codomain)."""
    raise NotImplementedError


def compose(A_psi, A_phi):
    """Matrix of psi ∘ phi (apply phi first)."""
    raise NotImplementedError


def looks_linear(phi, n, trials=20, seed=0):
    """Random check of phi(l x + p y) == l phi(x) + p phi(y)."""
    raise NotImplementedError
