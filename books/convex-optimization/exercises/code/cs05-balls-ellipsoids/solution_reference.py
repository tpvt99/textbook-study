"""Reference solution (not shown to the learner; used by the tests' self-check)."""

import numpy as np


def norm_p(x, p):
    x = np.asarray(x, dtype=float)
    if p == np.inf:
        return float(np.max(np.abs(x))) if x.size else 0.0
    if p < 1:
        raise ValueError("p must be at least 1")
    return float(np.sum(np.abs(x) ** p) ** (1.0 / p))


def in_norm_ball(x, xc, r, p):
    if r <= 0:
        raise ValueError("r must be positive")
    return norm_p(np.asarray(x, dtype=float) - np.asarray(xc, dtype=float), p) <= r


def ellipsoid_P(A):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    if np.linalg.matrix_rank(A) < A.shape[0]:
        raise ValueError("A must be nonsingular")
    return A @ A.T


def semi_axes(P):
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1] or not np.allclose(P, P.T):
        raise ValueError("P must be symmetric")
    lam, V = np.linalg.eigh(P)
    if lam[0] <= 0:
        raise ValueError("P must be positive definite")
    order = np.argsort(lam)[::-1]
    return np.sqrt(lam[order]), V[:, order]


def project_onto_ball(x0, xc, r):
    if r <= 0:
        raise ValueError("r must be positive")
    x0, xc = np.asarray(x0, dtype=float), np.asarray(xc, dtype=float)
    d = x0 - xc
    n = np.linalg.norm(d)
    return x0.copy() if n <= r else xc + r * d / n


def project_onto_soc(x, t):
    x = np.asarray(x, dtype=float)
    s = np.linalg.norm(x)
    if s <= t:
        return x.copy(), float(t)
    if s <= -t:
        return np.zeros_like(x), 0.0
    a = (s + t) / 2
    return a * x / s, float(a)
