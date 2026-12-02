"""Reference solution (not shown to the learner; used by the tests' self-check)."""

import numpy as np


def rref(M, tol=1e-10):
    R = np.array(M, dtype=float, copy=True)
    rows, cols = R.shape
    pivots, r = [], 0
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
        pivots.append(c)
        r += 1
    R[np.abs(R) <= tol] = 0.0
    return R, pivots


def general_solution(A, b, tol=1e-10):
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    n = A.shape[1]
    R, piv = rref(np.column_stack([A, b]), tol)
    if n in piv:
        return None
    xp = np.zeros(n)
    for row, c in enumerate(piv):
        xp[c] = R[row, n]
    free = [j for j in range(n) if j not in piv]
    N = np.zeros((n, len(free)))
    for k, j in enumerate(free):
        N[j, k] = -1.0
        for row, c in enumerate(piv):
            N[c, k] = R[row, j]
    return xp, N


def inverse(A, tol=1e-10):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    n = A.shape[0]
    R, piv = rref(np.hstack([A, np.eye(n)]), tol)
    if piv[:n] != list(range(n)):
        raise ValueError("A is singular")
    return R[:, n:]
