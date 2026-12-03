"""Exercise md01: determinants and traces (reference solution)."""

import numpy as np


def det_laplace(A):
    """det(A) by Laplace expansion along the first row."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if n == 1:
        return float(A[0, 0])
    total = 0.0
    for j in range(n):
        minor = np.delete(A[1:], j, axis=1)
        total += (-1) ** j * A[0, j] * det_laplace(minor)
    return total


def det_gauss(A):
    """det(A) by Gaussian elimination with row swaps."""
    U = np.array(A, dtype=float)
    n = U.shape[0]
    sign = 1.0
    for k in range(n):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if U[p, k] == 0.0:
            return 0.0
        if p != k:
            U[[k, p]] = U[[p, k]]
            sign = -sign
        for i in range(k + 1, n):
            U[i] -= (U[i, k] / U[k, k]) * U[k]
    return sign * float(np.prod(np.diag(U)))


def signed_area(a, b):
    """det[a, b] for a, b in R^2: positive when b is counterclockwise from a."""
    return float(a[0] * b[1] - a[1] * b[0])


def volume(*vectors):
    """Volume of the parallelepiped spanned by n vectors in R^n."""
    return abs(det_gauss(np.column_stack(vectors)))


def trace_of_product(A, B):
    """tr(AB) without forming AB."""
    return float(np.sum(np.asarray(A) * np.asarray(B).T))


def char_poly2(A):
    """Coefficients (c0, c1, c2) of p_A(t) = det(A - t I) = c0 + c1 t + c2 t^2 for a 2 x 2 matrix."""
    A = np.asarray(A, dtype=float)
    return (float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]), float(-(A[0, 0] + A[1, 1])), 1.0)
