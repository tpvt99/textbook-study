"""Exercise ag01: inner products, lengths and angles (reference solution)."""

import numpy as np


def _A(A, n):
    return np.eye(n) if A is None else np.asarray(A, dtype=float)


def inner(x, y, A=None):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return float(x @ _A(A, len(x)) @ y)


def norm(x, A=None):
    return float(np.sqrt(inner(x, x, A)))


def norm1(x):
    return float(np.sum(np.abs(np.asarray(x, dtype=float))))


def distance(x, y, A=None):
    return norm(np.asarray(x, dtype=float) - np.asarray(y, dtype=float), A)


def angle(x, y, A=None):
    c = inner(x, y, A) / (norm(x, A) * norm(y, A))
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def is_inner_product_matrix(A, tol=1e-10):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        return False
    if not np.allclose(A, A.T, atol=tol, rtol=0):
        return False
    U = A.copy()
    n = len(U)
    for k in range(n):
        if U[k, k] <= tol:
            return False
        for i in range(k + 1, n):
            U[i] -= U[i, k] / U[k, k] * U[k]
    return True


def is_orthogonal_matrix(Q, tol=1e-10):
    Q = np.asarray(Q, dtype=float)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        return False
    return bool(np.allclose(Q.T @ Q, np.eye(len(Q)), atol=tol, rtol=0))
