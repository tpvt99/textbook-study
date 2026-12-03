"""Exercise ag04: rotation matrices (reference solution)."""

import numpy as np


def rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def rot3(axis, theta):
    c, s = np.cos(theta), np.sin(theta)
    if axis == 1:
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == 2:
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    if axis == 3:
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    raise ValueError("axis must be 1, 2 or 3")


def givens(n, i, j, theta):
    G = np.eye(n)
    c, s = np.cos(theta), np.sin(theta)
    G[i, i] = c
    G[j, j] = c
    G[i, j] = -s
    G[j, i] = s
    return G


def is_rotation2(R, tol=1e-10):
    R = np.asarray(R, dtype=float)
    if R.shape != (2, 2):
        return False
    if not np.allclose(R.T @ R, np.eye(2), atol=tol, rtol=0):
        return False
    return bool(abs(R[0, 0] - R[1, 1]) <= tol and abs(R[0, 1] + R[1, 0]) <= tol)


def angle_of(R):
    R = np.asarray(R, dtype=float)
    return float(np.arctan2(R[1, 0] + 0.0, R[0, 0]))   # + 0.0 turns -0.0 into 0.0, so a half turn gives pi


def givens_zero(x, i, j):
    x = np.asarray(x, dtype=float)
    if x[i] == 0 and x[j] == 0:
        return 0.0
    return float(np.arctan2(-x[j], x[i]))
