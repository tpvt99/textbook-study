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


def _matrix(vectors):
    return np.column_stack([np.asarray(v, dtype=float) for v in vectors])


def pivot_columns(vectors, tol=1e-10):
    if not len(vectors):
        return []
    return _rref(_matrix(vectors), tol)[1]


def is_independent(vectors, tol=1e-10):
    return len(pivot_columns(vectors, tol)) == len(vectors)


def coefficients(vectors, y, tol=1e-10):
    X = _matrix(vectors)
    k = X.shape[1]
    R, piv = _rref(np.column_stack([X, np.asarray(y, dtype=float)]), tol)
    if k in piv:
        return None
    lam = np.zeros(k)
    for row, c in enumerate(piv):
        lam[c] = R[row, k]
    return lam


def dependency(vectors, tol=1e-10):
    X = _matrix(vectors)
    R, piv = _rref(X, tol)
    free = [j for j in range(X.shape[1]) if j not in piv]
    if not free:
        return None
    j = free[0]
    lam = np.zeros(X.shape[1])
    lam[j] = -1.0
    for row, c in enumerate(piv):
        lam[c] = R[row, j]
    return lam
