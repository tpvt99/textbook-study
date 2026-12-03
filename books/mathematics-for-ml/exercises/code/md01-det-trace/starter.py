"""Exercise md01: determinants and traces."""

import numpy as np


def det_laplace(A):
    """det(A) by Laplace expansion along the first row."""
    raise NotImplementedError


def det_gauss(A):
    """det(A) by Gaussian elimination with row swaps."""
    raise NotImplementedError


def signed_area(a, b):
    """det[a, b] for a, b in R^2: positive when b is counterclockwise from a."""
    raise NotImplementedError


def volume(*vectors):
    """Volume of the parallelepiped spanned by n vectors in R^n."""
    raise NotImplementedError


def trace_of_product(A, B):
    """tr(AB) without forming AB."""
    raise NotImplementedError


def char_poly2(A):
    """Coefficients (c0, c1, c2) of p_A(t) = det(A - t I) = c0 + c1 t + c2 t^2 for a 2 x 2 matrix."""
    raise NotImplementedError
