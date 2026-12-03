"""Exercise ag01: inner products, lengths and angles."""

import numpy as np


def inner(x, y, A=None):
    """x^T A y (A=None means the dot product)."""
    raise NotImplementedError


def norm(x, A=None):
    """The norm induced by the inner product: sqrt(<x, x>)."""
    raise NotImplementedError


def norm1(x):
    """The Manhattan norm: sum of |x_i|."""
    raise NotImplementedError


def distance(x, y, A=None):
    """||x - y|| in the induced norm."""
    raise NotImplementedError


def angle(x, y, A=None):
    """The angle between x and y in radians, in [0, pi]."""
    raise NotImplementedError


def is_inner_product_matrix(A, tol=1e-10):
    """True if x^T A y is an inner product: A square, symmetric and positive definite (pivot test)."""
    raise NotImplementedError


def is_orthogonal_matrix(Q, tol=1e-10):
    """True if Q is square and Q^T Q = I."""
    raise NotImplementedError
