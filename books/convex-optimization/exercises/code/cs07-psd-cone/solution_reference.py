"""Reference solution (not shown to the learner; used by the tests' self-check)."""

import numpy as np


def _sym(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] != X.shape[1] or not np.allclose(X, X.T, atol=1e-10):
        raise ValueError("X must be square and symmetric")
    return X


def is_psd(X, tol=1e-9):
    X = _sym(X)
    return bool(np.linalg.eigvalsh(X)[0] >= -tol)


def psd_2x2(x, y, z, tol=1e-12):
    return bool(x >= -tol and z >= -tol and x * z - y * y >= -tol)


def compare(A, B):
    A, B = _sym(A), _sym(B)
    scale = max(1.0, float(np.abs(A).max()), float(np.abs(B).max()))
    if np.allclose(A, B, atol=1e-12 * scale):
        return "equal"
    if is_psd(B - A, tol=1e-9 * scale):
        return "A<=B"
    if is_psd(A - B, tol=1e-9 * scale):
        return "B<=A"
    return "neither"


def sqrt_psd(A):
    A = _sym(A)
    lam, Q = np.linalg.eigh(A)
    if lam[0] < -1e-9 * max(1.0, float(np.abs(lam).max())):
        raise ValueError("A must be positive semidefinite")
    return Q @ np.diag(np.sqrt(np.clip(lam, 0, None))) @ Q.T


def project_psd(X):
    X = _sym(X)
    lam, Q = np.linalg.eigh(X)
    return Q @ np.diag(np.clip(lam, 0, None)) @ Q.T
