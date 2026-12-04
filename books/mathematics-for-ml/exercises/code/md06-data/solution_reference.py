"""Exercise md06: covariance, whitening and low-rank completion (reference solution)."""

import numpy as np


def covariance(X):
    """The sample covariance (1/N) Xc^T Xc of the rows of X, where Xc is X with its mean row subtracted."""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    return Xc.T @ Xc / X.shape[0]


def principal_directions(X):
    """(lam, V): eigenvalues of covariance(X) in decreasing order, and the matching unit eigenvectors as columns of V."""
    lam, V = np.linalg.eigh(covariance(X))
    order = np.argsort(lam)[::-1]
    return lam[order], V[:, order]


def compress(X, k):
    """Reconstruct every row from its k coordinates along the top-k principal directions (around the mean)."""
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    _, V = principal_directions(X)
    Vk = V[:, :k]
    return mu + (X - mu) @ Vk @ Vk.T


def compression_error(X, k):
    """sum_i ||x_i - reconstruction_i||^2 for compress(X, k)."""
    X = np.asarray(X, dtype=float)
    return float(np.sum((X - compress(X, k)) ** 2))


def whiten(X):
    """Z with rows z_i = L^{-1}(x_i - mean), where covariance(X) = L L^T is the Cholesky factorization."""
    X = np.asarray(X, dtype=float)
    L = np.linalg.cholesky(covariance(X))
    return np.linalg.solve(L, (X - X.mean(axis=0)).T).T


def color(Z, mean, cov):
    """Rows y_i = mean + L z_i, where cov = L L^T is the Cholesky factorization."""
    L = np.linalg.cholesky(np.asarray(cov, dtype=float))
    return np.asarray(mean, dtype=float) + np.asarray(Z, dtype=float) @ L.T


def complete(R, known, k, tol=1e-10, max_iter=10000):
    """Fill the entries of R where known is False: start from the mean of the known entries, then repeat
    'replace by the rank-k approximation, put the known entries back' until the largest change is <= tol."""
    R = np.asarray(R, dtype=float)
    known = np.asarray(known, dtype=bool)
    X = np.where(known, R, R[known].mean())
    for _ in range(max_iter):
        U, s, Vt = np.linalg.svd(X)
        Y = np.where(known, R, (U[:, :k] * s[:k]) @ Vt[:k])
        change = np.max(np.abs(Y - X))
        X = Y
        if change <= tol:
            break
    return X
