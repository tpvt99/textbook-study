"""Lab part 2: low-rank updates dW = B A."""

import numpy as np


def param_counts(m, n, r):
    """(entries of an m x n matrix, entries of B (m x r) and A (r x n) together)."""
    raise NotImplementedError


def update(B, A):
    raise NotImplementedError


def changed_outputs_basis(B, A, tol=1e-10):
    """Basis (columns) of Im(B A)."""
    raise NotImplementedError


def untouched_inputs_basis(B, A, tol=1e-10):
    """Basis (columns) of ker(B A)."""
    raise NotImplementedError


def can_change(B, A, v, tol=1e-10):
    """Is v in Im(B A)?"""
    raise NotImplementedError
