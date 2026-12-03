"""Exercise ag05: regression, compression and similarity."""

import numpy as np


def design_matrix(t, degree):
    """Columns 1, t, t^2, ..., t^degree."""
    raise NotImplementedError


def fit_polynomial(t, y, degree):
    """Least-squares weights, constant term first, from the normal equation."""
    raise NotImplementedError


def compress(X, b):
    """(codes, reconstructions) of the rows of X projected onto the line spanned by b."""
    raise NotImplementedError


def reconstruction_error(X, b):
    """Sum of squared distances between the rows of X and their reconstructions."""
    raise NotImplementedError


def best_direction(X):
    """Unit vector b (2-D) with the smallest reconstruction error."""
    raise NotImplementedError


def cosine_similarity(x, y):
    """x^T y / (|x| |y|)."""
    raise NotImplementedError


def most_similar(q, D):
    """Index of the row of D most similar to q by cosine."""
    raise NotImplementedError
