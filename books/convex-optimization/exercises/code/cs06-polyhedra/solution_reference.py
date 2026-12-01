"""Reference solution (not shown to the learner; used by the tests' self-check)."""

import itertools

import numpy as np


def in_polyhedron(A, b, x, C=None, d=None, tol=1e-9):
    A, b, x = np.asarray(A, dtype=float), np.asarray(b, dtype=float), np.asarray(x, dtype=float)
    if np.any(A @ x > b + tol):
        return False
    if C is not None:
        C, d = np.asarray(C, dtype=float), np.asarray(d, dtype=float)
        if np.any(np.abs(C @ x - d) > tol):
            return False
    return True


def box_inequalities(lo, hi):
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    n = len(lo)
    return np.vstack([np.eye(n), -np.eye(n)]), np.concatenate([hi, -lo])


def box_vertices(lo, hi):
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    return np.array([[hi[i] if c else lo[i] for i, c in enumerate(bits)]
                     for bits in itertools.product([0, 1], repeat=len(lo))])


def simplex_inequalities(V):
    V = np.asarray(V, dtype=float)
    if V.ndim != 2 or V.shape[0] != V.shape[1] + 1:
        raise ValueError("V must have shape (n+1, n)")
    B = (V[1:] - V[0]).T
    if np.linalg.matrix_rank(B) < B.shape[0]:
        raise ValueError("the points are not affinely independent")
    Binv = np.linalg.inv(B)
    A = np.vstack([-Binv, np.ones(B.shape[0]) @ Binv])
    b = np.concatenate([-Binv @ V[0], [1.0 + np.ones(B.shape[0]) @ Binv @ V[0]]])
    return A, b


def polygon_vertices(A, b):
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    scale = max(1.0, float(np.max(np.abs(b))))
    pts = []
    for i, j in itertools.combinations(range(len(b)), 2):
        M = A[[i, j]]
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        p = np.linalg.solve(M, b[[i, j]])
        if np.all(A @ p <= b + 1e-9 * scale) and not any(np.linalg.norm(p - q) < 1e-7 * scale for q in pts):
            pts.append(p)
    P = np.array(pts)
    c = P.mean(axis=0)
    return P[np.argsort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))]
