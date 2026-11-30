"""Reference solution (not shown to the learner; used by the project's own test-suite)."""

import numpy as np
import cvxpy as cp


def project_onto_cone(V, p):
    V = np.asarray(V, dtype=float)
    p = np.asarray(p, dtype=float)
    if V.ndim != 2 or p.ndim != 1 or V.shape[1] != p.shape[0]:
        raise ValueError(f"V must be (k, n) and p (n,); got {V.shape} and {p.shape}")
    theta = cp.Variable(V.shape[0])
    cp.Problem(cp.Minimize(cp.norm(V.T @ theta - p, 2)), [theta >= 0]).solve()
    t = np.clip(theta.value, 0, None)
    return V.T @ t, t


def in_cone(V, p, tol=1e-3):
    x, _ = project_onto_cone(V, p)
    return bool(np.linalg.norm(x - np.asarray(p, dtype=float)) <= tol)
