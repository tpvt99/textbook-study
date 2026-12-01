"""Exercise cs05: norm balls, ellipsoids and the second-order cone (NumPy only)."""

import numpy as np


def norm_p(x: np.ndarray, p: float) -> float:
    """||x||_p for p >= 1 (p = np.inf for the max norm). Raise ValueError if p < 1."""
    raise NotImplementedError


def in_norm_ball(x: np.ndarray, xc: np.ndarray, r: float, p: float) -> bool:
    """Is ||x - xc||_p <= r? Raise ValueError if r <= 0 (or p < 1)."""
    raise NotImplementedError


def ellipsoid_P(A: np.ndarray) -> np.ndarray:
    """P with {xc + A u : ||u||_2 <= 1} = {x : (x - xc)^T P^{-1} (x - xc) <= 1}. Raise ValueError if A is not square or singular."""
    raise NotImplementedError


def semi_axes(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lengths, directions): semi-axis lengths sqrt(eigenvalues), largest first; column i of directions is a unit vector
    along semi-axis i. Raise ValueError if P is not symmetric positive definite."""
    raise NotImplementedError


def project_onto_ball(x0: np.ndarray, xc: np.ndarray, r: float) -> np.ndarray:
    """Euclidean projection of x0 onto {x : ||x - xc||_2 <= r}. Raise ValueError if r <= 0."""
    raise NotImplementedError


def project_onto_soc(x: np.ndarray, t: float) -> tuple[np.ndarray, float]:
    """Euclidean projection of (x, t) onto the second-order cone {(y, s) : ||y||_2 <= s}. Returns (y, s)."""
    raise NotImplementedError
