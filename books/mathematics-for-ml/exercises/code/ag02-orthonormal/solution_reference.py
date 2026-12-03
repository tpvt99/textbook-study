"""Exercise ag02: orthonormal bases, orthogonal complements and function inner products (reference solution)."""

import numpy as np


def _A(A, n):
    return np.eye(n) if A is None else np.asarray(A, dtype=float)


def is_orthonormal(B, A=None, tol=1e-10):
    B = np.asarray(B, dtype=float)
    G = B.T @ _A(A, B.shape[0]) @ B
    return bool(np.allclose(G, np.eye(B.shape[1]), atol=tol, rtol=0))


def onb_coordinates(B, x, A=None):
    B, x = np.asarray(B, dtype=float), np.asarray(x, dtype=float)
    return B.T @ _A(A, len(x)) @ x


def orthogonal_coordinates(B, x, A=None):
    B, x = np.asarray(B, dtype=float), np.asarray(x, dtype=float)
    M = _A(A, len(x))
    return (B.T @ M @ x) / np.einsum("ij,ij->j", B, M @ B)


def normalize(B, A=None):
    B = np.asarray(B, dtype=float)
    M = _A(A, B.shape[0])
    return B / np.sqrt(np.einsum("ij,ij->j", B, M @ B))


def _rref(M, tol):
    R = np.array(M, dtype=float)
    rows, cols = R.shape
    piv, r = [], 0
    for c in range(cols):
        if r == rows:
            break
        p = r + int(np.argmax(np.abs(R[r:, c])))
        if abs(R[p, c]) <= tol:
            continue
        R[[r, p]] = R[[p, r]]
        R[r] /= R[r, c]
        for i in range(rows):
            if i != r:
                R[i] -= R[i, c] * R[r]
        piv.append(c)
        r += 1
    return R, piv


def complement_basis(U, tol=1e-10):
    U = np.atleast_2d(np.asarray(U, dtype=float))
    R, piv = _rref(U.T, tol)
    D = U.shape[0]
    free = [j for j in range(D) if j not in piv]
    N = np.zeros((D, len(free)))
    for k, j in enumerate(free):
        N[j, k] = 1.0
        for i, p in enumerate(piv):
            N[p, k] = -R[i, j]
    return N


def function_inner(u, v, a, b, n=1000):
    if n % 2:
        n += 1
    x = np.linspace(a, b, n + 1)
    f = np.asarray(u(x), dtype=float) * np.asarray(v(x), dtype=float)
    f = np.broadcast_to(f, x.shape)
    h = (b - a) / n
    return float(h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum()))
