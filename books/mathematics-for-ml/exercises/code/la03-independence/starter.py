"""Exercise la03: testing linear independence by elimination (no matrix_rank / solve / lstsq / pinv / svd)."""

import numpy as np


def pivot_columns(vectors, tol=1e-10):
    """Indices of the pivot columns of [x_1 ... x_k]."""
    raise NotImplementedError


def is_independent(vectors, tol=1e-10):
    """True exactly when every column is a pivot column (an empty list is independent)."""
    raise NotImplementedError


def coefficients(vectors, y, tol=1e-10):
    """lambda with sum(lambda_i x_i) = y, or None if y is not in the span."""
    raise NotImplementedError


def dependency(vectors, tol=1e-10):
    """A nonzero lambda with sum(lambda_i x_i) = 0, or None if the vectors are independent."""
    raise NotImplementedError
