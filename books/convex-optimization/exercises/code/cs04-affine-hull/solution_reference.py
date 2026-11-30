"""Reference solution (not shown to the learner; used by the project's own test-suite)."""

import numpy as np


def _check(V):
    V = np.asarray(V, dtype=float)
    if V.ndim != 2 or V.shape[0] < 1:
        raise ValueError("V must be a 2-D array with at least one row")
    return V


def _split(V):
    V = _check(V)
    n = V.shape[1]
    D = V[1:] - V[0]
    if D.shape[0] == 0:
        return V, 0, np.eye(n)
    _, s, Vt = np.linalg.svd(D, full_matrices=True)
    tol = (s.max() if s.size else 0.0) * max(D.shape) * np.finfo(float).eps
    d = int((s > tol).sum())
    return V, d, Vt[d:]


def affine_dimension(V):
    return _split(V)[1]


def affine_hull(V):
    V, _, A = _split(V)
    return A, A @ V[0]


def in_affine_hull(V, x, tol=1e-8):
    A, b = affine_hull(V)
    x = np.asarray(x, dtype=float)
    if x.shape != (np.asarray(V).shape[1],):
        raise ValueError("x has the wrong length")
    return bool(np.linalg.norm(A @ x - b) <= tol)
