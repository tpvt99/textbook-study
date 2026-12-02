"""Reference solution (not shown to the learner; used by the tests' self-check)."""

import numpy as np


def matmul(A, B):
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"cannot multiply {A.shape} by {B.shape}")
    m, n, k = A.shape[0], A.shape[1], B.shape[1]
    C = np.zeros((m, k))
    for i in range(m):
        for j in range(k):
            C[i, j] = sum(A[i, l] * B[l, j] for l in range(n))
    return C


def matvec_columns(A, x):
    A, x = np.asarray(A, dtype=float), np.asarray(x, dtype=float)
    if len(x) != A.shape[1]:
        raise ValueError("x must have one entry per column of A")
    out = np.zeros(A.shape[0])
    for j in range(A.shape[1]):
        out = out + x[j] * A[:, j]
    return out


def transpose(A):
    A = np.asarray(A, dtype=float)
    B = np.zeros((A.shape[1], A.shape[0]))
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            B[j, i] = A[i, j]
    return B


def inverse_2x2(A):
    A = np.asarray(A, dtype=float)
    if A.shape != (2, 2):
        raise ValueError("A must be 2x2")
    a, b, c, d = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
    det = a * d - b * c
    if abs(det) <= 1e-12:
        raise ValueError("A is singular: ad - bc = 0")
    return np.array([[d, -b], [-c, a]]) / det


def classify_2x2(A, b):
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    if abs(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]) > 1e-12:
        return "one"
    return "none" if np.linalg.matrix_rank(np.column_stack([A, b])) > np.linalg.matrix_rank(A) else "infinite"
