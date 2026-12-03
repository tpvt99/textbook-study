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


def param_counts(m, n, r):
    return m * n, r * (m + n)


def update(B, A):
    return np.asarray(B, dtype=float) @ np.asarray(A, dtype=float)


def changed_outputs_basis(B, A, tol=1e-10):
    D = update(B, A)
    return D[:, _rref(D, tol)[1]]


def untouched_inputs_basis(B, A, tol=1e-10):
    return _kernel(update(B, A), tol)


def can_change(B, A, v, tol=1e-10):
    D = update(B, A)
    return _rank(np.column_stack([D, np.asarray(v, dtype=float)]), tol) == _rank(D, tol)
