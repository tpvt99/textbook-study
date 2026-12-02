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
    return len(_rref(A, tol)[1])


def kernel_basis(A, tol=1e-10):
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


def image_basis(A, tol=1e-10):
    A = np.asarray(A, dtype=float)
    return A[:, _rref(A, tol)[1]]


def is_injective(A, tol=1e-10):
    return kernel_basis(A, tol).shape[1] == 0


def is_surjective(A, tol=1e-10):
    A = np.asarray(A, dtype=float)
    return _rank(A, tol) == A.shape[0]


def affine_solution(A, b, tol=1e-10):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = A.shape[1]
    R, piv = _rref(np.column_stack([A, b]), tol)
    if n in piv:
        return None
    x0 = np.zeros(n)
    for row, c in enumerate(piv):
        x0[c] = R[row, n]
    return x0, kernel_basis(A, tol)


def in_affine(y, x0, D, tol=1e-9):
    d = np.asarray(y, dtype=float) - np.asarray(x0, dtype=float)
    D = np.asarray(D, dtype=float).reshape(len(d), -1)
    if D.shape[1] == 0:
        return bool(np.linalg.norm(d) <= tol * max(1.0, np.linalg.norm(x0)))
    return _rank(np.column_stack([D, d]), tol) == _rank(D, tol)
