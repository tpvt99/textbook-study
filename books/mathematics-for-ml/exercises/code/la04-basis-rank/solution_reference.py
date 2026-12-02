"""Reference solution (not shown to the learner; used by the tests' self-check)."""

import numpy as np


def _rref(M, tol):
    R = np.array(M, dtype=float, copy=True)
    rows, cols = R.shape
    piv, r = [], 0
    for c in range(cols):
        if r == rows:
            break
        p = r + int(np.argmax(np.abs(R[r:, c])))
        if abs(R[p, c]) <= tol:
            R[r:, c] = 0.0
            continue
        R[[r, p]] = R[[p, r]]
        R[r] = R[r] / R[r, c]
        for i in range(rows):
            if i != r:
                R[i] = R[i] - R[i, c] * R[r]
        piv.append(c)
        r += 1
    return R, piv


def rank(A, tol=1e-10):
    return len(_rref(A, tol)[1])


def column_space_basis(A, tol=1e-10):
    A = np.asarray(A, dtype=float)
    return A[:, _rref(A, tol)[1]]


def row_space_basis(A, tol=1e-10):
    R, piv = _rref(A, tol)
    return R[: len(piv)].T.copy()


def null_space_basis(A, tol=1e-10):
    A = np.asarray(A, dtype=float)
    n = A.shape[1]
    R, piv = _rref(A, tol)
    free = [j for j in range(n) if j not in piv]
    N = np.zeros((n, len(free)))
    for k, j in enumerate(free):
        N[j, k] = -1.0
        for row, c in enumerate(piv):
            N[c, k] = R[row, j]
    return N


def solvable(A, b, tol=1e-10):
    A = np.asarray(A, dtype=float)
    return rank(A, tol) == rank(np.column_stack([A, np.asarray(b, dtype=float)]), tol)


def intersection_basis(U, W, tol=1e-10):
    U, W = np.asarray(U, dtype=float), np.asarray(W, dtype=float)
    N = null_space_basis(np.hstack([U, -W]), tol)
    if N.shape[1] == 0:
        return np.zeros((U.shape[0], 0))
    V = U @ N[: U.shape[1]]
    return column_space_basis(V, tol)
