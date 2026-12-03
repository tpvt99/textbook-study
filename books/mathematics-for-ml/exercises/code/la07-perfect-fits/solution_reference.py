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


def _rank(A, tol):
    return len(_rref(np.asarray(A, dtype=float), tol)[1])


def _kernel(A, tol):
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


def perfect_fits(X, y, tol=1e-10):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    d = X.shape[1]
    R, piv = _rref(np.column_stack([X, y]), tol)
    if d in piv:
        return None
    w0 = np.zeros(d)
    for row, c in enumerate(piv):
        w0[c] = R[row, d]
    return w0, _kernel(X, tol)


def determined(X, x_new, tol=1e-10):
    X = np.asarray(X, dtype=float)
    return _rank(np.vstack([X, np.asarray(x_new, dtype=float)]), tol) == _rank(X, tol)


def agreed_prediction(X, y, x_new, tol=1e-10):
    fits = perfect_fits(X, y, tol)
    if fits is None or not determined(X, x_new, tol):
        return None
    return float(np.asarray(x_new, dtype=float) @ fits[0])


def disagreeing_fits(X, y, x_new, tol=1e-10):
    fits = perfect_fits(X, y, tol)
    if fits is None or determined(X, x_new, tol):
        return None
    w0, K = fits
    x = np.asarray(x_new, dtype=float)
    k = K[:, int(np.argmax(np.abs(x @ K)))]
    return w0, w0 + k
