"""Exercise ag05: regression, compression and similarity (reference solution)."""

import numpy as np


def design_matrix(t, degree):
    t = np.asarray(t, dtype=float)
    return np.column_stack([t ** k for k in range(degree + 1)])


def fit_polynomial(t, y, degree):
    X = design_matrix(t, degree)
    return np.linalg.solve(X.T @ X, X.T @ np.asarray(y, dtype=float))


def compress(X, b):
    X, b = np.asarray(X, dtype=float), np.asarray(b, dtype=float)
    b = b / np.linalg.norm(b)
    codes = X @ b
    return codes, np.outer(codes, b)


def reconstruction_error(X, b):
    _, rec = compress(X, b)
    return float(np.sum((np.asarray(X, dtype=float) - rec) ** 2))


def best_direction(X):
    X = np.asarray(X, dtype=float)
    S = X.T @ X
    phi = 0.5 * np.arctan2(2 * S[0, 1], S[0, 0] - S[1, 1])
    return np.array([np.cos(phi), np.sin(phi)])


def cosine_similarity(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def most_similar(q, D):
    D = np.asarray(D, dtype=float)
    return int(np.argmax([cosine_similarity(q, d) for d in D]))
