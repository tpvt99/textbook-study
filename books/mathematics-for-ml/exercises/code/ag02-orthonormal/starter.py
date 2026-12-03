"""Exercise ag02: orthonormal bases, orthogonal complements and function inner products."""

import numpy as np


def is_orthonormal(B, A=None, tol=1e-10):
    """True if the columns of B are orthonormal for <x, y> = x^T A y."""
    raise NotImplementedError


def onb_coordinates(B, x, A=None):
    """Coordinates of x in the orthonormal basis B: alpha_i = <x, b_i>."""
    raise NotImplementedError


def orthogonal_coordinates(B, x, A=None):
    """Coordinates of x in the orthogonal basis B: alpha_i = <x, b_i> / <b_i, b_i>."""
    raise NotImplementedError


def normalize(B, A=None):
    """Each column divided by its induced norm."""
    raise NotImplementedError


def complement_basis(U, tol=1e-10):
    """Basis (as columns) of the orthogonal complement of span(columns of U), for the dot product."""
    raise NotImplementedError


def function_inner(u, v, a, b, n=1000):
    """Simpson's rule for the integral of u(x) v(x) over [a, b] with n (even) intervals."""
    raise NotImplementedError
