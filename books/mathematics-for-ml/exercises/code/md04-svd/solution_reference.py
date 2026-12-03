"""Exercise md04: the singular value decomposition (reference solution)."""

import numpy as np


def complete_basis(Q):
    """Extend the orthonormal columns of Q (m x k) to an orthogonal m x m matrix."""
    Q = np.asarray(Q, dtype=float).reshape(Q.shape[0], -1)
    m = Q.shape[0]
    cols = [Q[:, i] for i in range(Q.shape[1])]
    for e in np.eye(m):
        if len(cols) == m:
            break
        w = e - sum((c @ e) * c for c in cols)
        if np.linalg.norm(w) > 1e-8:
            cols.append(w / np.linalg.norm(w))
    return np.column_stack(cols) if cols else np.zeros((m, 0))


def svd(A, tol=1e-6):
    """Full SVD (U, s, Vt) from the eigendecomposition of A^T A: s has min(m, n) entries, largest first."""
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    lam, V = np.linalg.eigh(A.T @ A)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    s = np.sqrt(np.clip(lam, 0.0, None))[: min(m, n)]
    us = []
    for i in range(min(m, n)):
        if s[i] > tol * max(1.0, s[0]):
            us.append(A @ V[:, i] / s[i])
    U = complete_basis(np.column_stack(us) if us else np.zeros((m, 0)))
    s = np.where(s > tol * max(1.0, s[0] if len(s) else 0.0), s, 0.0)
    return U, s, V.T


def rank(A, tol=1e-6):
    """The number of singular values above tol * sigma_1."""
    _, s, _ = svd(A)
    return int(np.sum(s > tol * max(1.0, s[0]))) if len(s) else 0


def kernel_basis(A, tol=1e-6):
    """An n x k matrix whose orthonormal columns span ker A."""
    A = np.asarray(A, dtype=float)
    _, s, Vt = svd(A, tol)
    r = int(np.sum(s > 0))
    return Vt[r:].T


def lstsq(A, b, tol=1e-6):
    """The least-squares solution of A x = b of smallest length: x = sum over sigma_i > 0 of (u_i^T b / sigma_i) v_i."""
    U, s, Vt = svd(A, tol)
    b = np.asarray(b, dtype=float)
    x = np.zeros(Vt.shape[1])
    for i in range(len(s)):
        if s[i] > 0:
            x += (U[:, i] @ b) / s[i] * Vt[i]
    return x
