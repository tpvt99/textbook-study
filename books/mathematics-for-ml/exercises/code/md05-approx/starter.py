"""Exercise md05: low-rank matrix approximation."""

import numpy as np


def rank_k_approx(A, k):
    """The truncated SVD: sum of the first k terms sigma_i u_i v_i^T (all terms if k >= min(m, n))."""
    raise NotImplementedError


def spectral_norm(A, tol=1e-12, max_iter=10000):
    """||A||_2 = sigma_1, by power iteration on A^T A."""
    raise NotImplementedError


def smallest_rank(A, rel_err):
    """The smallest k with ||A - A_k||_2 <= rel_err * ||A||_2, i.e. sigma_{k+1} <= rel_err * sigma_1 (sigma_{k+1} = 0 past the end)."""
    raise NotImplementedError


def classify(A, tol=1e-10):
    """The set of family-tree labels that apply to A."""
    raise NotImplementedError
