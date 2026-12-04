"""Exercise md06: covariance, whitening and low-rank completion."""

import numpy as np


def covariance(X):
    """The sample covariance (1/N) Xc^T Xc of the rows of X, where Xc is X with its mean row subtracted."""
    raise NotImplementedError


def principal_directions(X):
    """(lam, V): eigenvalues of covariance(X) in decreasing order, and the matching unit eigenvectors as columns of V."""
    raise NotImplementedError


def compress(X, k):
    """Reconstruct every row from its k coordinates along the top-k principal directions (around the mean)."""
    raise NotImplementedError


def compression_error(X, k):
    """sum_i ||x_i - reconstruction_i||^2 for compress(X, k)."""
    raise NotImplementedError


def whiten(X):
    """Z with rows z_i = L^{-1}(x_i - mean), where covariance(X) = L L^T is the Cholesky factorization."""
    raise NotImplementedError


def color(Z, mean, cov):
    """Rows y_i = mean + L z_i, where cov = L L^T is the Cholesky factorization."""
    raise NotImplementedError


def complete(R, known, k, tol=1e-10, max_iter=10000):
    """Fill the entries of R where known is False: start from the mean of the known entries, then repeat
    'replace by the rank-k approximation, put the known entries back' until the largest change is <= tol."""
    raise NotImplementedError
