"""Exercise ag03: orthogonal projections, Gram-Schmidt and least squares (reference solution)."""

import numpy as np


def project_line(x, b):
    x, b = np.asarray(x, dtype=float), np.asarray(b, dtype=float)
    lam = float(b @ x / (b @ b))
    return lam, lam * b


def projection_matrix(B):
    B = np.asarray(B, dtype=float)
    return B @ np.linalg.solve(B.T @ B, B.T)


def project(x, B):
    x, B = np.asarray(x, dtype=float), np.asarray(B, dtype=float)
    lam = np.linalg.solve(B.T @ B, B.T @ x)
    return lam, B @ lam


def gram_schmidt(B, tol=1e-10):
    B = np.atleast_2d(np.asarray(B, dtype=float))
    cols = []
    for k in range(B.shape[1]):
        b = B[:, k]
        u = b.copy()
        for q in cols:
            u -= (q @ b) * q
        n = np.linalg.norm(u)
        if n > tol * max(1.0, np.linalg.norm(b)):
            cols.append(u / n)
    return np.column_stack(cols) if cols else np.zeros((B.shape[0], 0))


def project_affine(x, x0, B):
    x, x0 = np.asarray(x, dtype=float), np.asarray(x0, dtype=float)
    Q = gram_schmidt(np.asarray(B, dtype=float).reshape(len(x), -1))
    return x0 + Q @ (Q.T @ (x - x0))


def distance_to_affine(x, x0, B):
    return float(np.linalg.norm(np.asarray(x, dtype=float) - project_affine(x, x0, B)))


def least_squares(A, y):
    A, y = np.asarray(A, dtype=float), np.asarray(y, dtype=float)
    return np.linalg.solve(A.T @ A, A.T @ y)
