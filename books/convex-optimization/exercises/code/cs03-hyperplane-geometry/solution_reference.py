"""Reference solution (not shown to the learner; used by the project's own test-suite)."""

import numpy as np


def _normal(a):
    a = np.asarray(a, dtype=float)
    if not np.any(a):
        raise ValueError("a must be nonzero")
    return a


def project_onto_hyperplane(a, b, x0):
    a = _normal(a)
    x0 = np.asarray(x0, dtype=float)
    return x0 + (b - a @ x0) / (a @ a) * a


def project_onto_halfspace(a, b, x0):
    a = _normal(a)
    x0 = np.asarray(x0, dtype=float)
    return project_onto_hyperplane(a, b, x0) if a @ x0 > b else x0.copy()


def distance_between_parallel(a, b1, b2):
    a = _normal(a)
    return abs(b1 - b2) / np.linalg.norm(a)


def closer_halfspace(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if np.array_equal(p, q):
        raise ValueError("p and q must differ")
    return q - p, 0.5 * (q @ q - p @ p)
