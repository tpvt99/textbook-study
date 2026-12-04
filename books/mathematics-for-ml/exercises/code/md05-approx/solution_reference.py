"""Exercise md05: low-rank matrix approximation (reference solution)."""

import numpy as np


def rank_k_approx(A, k):
    """The truncated SVD: sum of the first k terms sigma_i u_i v_i^T (all terms if k >= min(m, n))."""
    A = np.asarray(A, dtype=float)
    U, s, Vt = np.linalg.svd(A)
    k = min(k, len(s))
    return (U[:, :k] * s[:k]) @ Vt[:k]


def spectral_norm(A, tol=1e-12, max_iter=10000):
    """||A||_2 = sigma_1, by power iteration on A^T A."""
    A = np.asarray(A, dtype=float)
    x = np.random.default_rng(0).normal(size=A.shape[1])
    x /= np.linalg.norm(x)
    sigma = 0.0
    for _ in range(max_iter):
        y = A.T @ (A @ x)
        ny = np.linalg.norm(y)
        if ny == 0.0:
            return 0.0
        x = y / ny
        new = np.linalg.norm(A @ x)
        if abs(new - sigma) <= tol * max(1.0, new):
            return float(new)
        sigma = new
    return float(sigma)


def smallest_rank(A, rel_err):
    """The smallest k with ||A - A_k||_2 <= rel_err * ||A||_2, i.e. sigma_{k+1} <= rel_err * sigma_1 (sigma_{k+1} = 0 past the end)."""
    s = np.linalg.svd(np.asarray(A, dtype=float), compute_uv=False)
    if len(s) == 0 or s[0] == 0:
        return 0
    for k in range(len(s)):
        if s[k] <= rel_err * s[0]:
            return k
    return len(s)


def classify(A, tol=1e-10):
    """The set of family-tree labels that apply to A."""
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    if m != n:
        return set()
    labels = {"square"}
    s = np.linalg.svd(A, compute_uv=False)
    close = lambda X, Y: np.allclose(X, Y, atol=tol, rtol=0)
    if s[-1] > tol * max(1.0, s[0]):
        labels.add("invertible")
    if close(A.T @ A, A @ A.T):
        labels.add("normal")
    if close(A.T @ A, np.eye(n)):
        labels.add("orthogonal")
    if close(A, A.T):
        labels.add("symmetric")
        if np.linalg.eigvalsh((A + A.T) / 2).min() > tol:
            labels.add("positive definite")
    if close(A, np.diag(np.diag(A))):
        labels.add("diagonal")
        if close(A, np.eye(n)):
            labels.add("identity")
    return labels
