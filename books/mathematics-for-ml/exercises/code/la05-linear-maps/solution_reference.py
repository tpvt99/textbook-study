"""Reference solution (not shown to the learner; used by the tests' self-check)."""

import numpy as np


def transformation_matrix(phi, n):
    return np.column_stack([np.asarray(phi(np.eye(n)[:, j]), dtype=float) for j in range(n)])


def coordinates(B, x):
    return np.linalg.solve(np.asarray(B, dtype=float), np.asarray(x, dtype=float))


def matrix_in_bases(A, S, T):
    return np.linalg.solve(np.asarray(T, dtype=float), np.asarray(A, dtype=float) @ np.asarray(S, dtype=float))


def compose(A_psi, A_phi):
    return np.asarray(A_psi, dtype=float) @ np.asarray(A_phi, dtype=float)


def looks_linear(phi, n, trials=20, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        x, y = rng.normal(size=n), rng.normal(size=n)
        lam, psi = rng.normal(size=2)
        if not np.allclose(phi(lam * x + psi * y), lam * np.asarray(phi(x)) + psi * np.asarray(phi(y))):
            return False
    return True
