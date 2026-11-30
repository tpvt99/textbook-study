"""Exercise cs03: projections onto hyperplanes and halfspaces (NumPy only)."""

import numpy as np


def project_onto_hyperplane(a: np.ndarray, b: float, x0: np.ndarray) -> np.ndarray:
    """Euclidean projection of x0 onto {x | a^T x = b}. Raise ValueError if a == 0."""
    raise NotImplementedError


def project_onto_halfspace(a: np.ndarray, b: float, x0: np.ndarray) -> np.ndarray:
    """Euclidean projection of x0 onto {x | a^T x <= b}. Raise ValueError if a == 0."""
    raise NotImplementedError


def distance_between_parallel(a: np.ndarray, b1: float, b2: float) -> float:
    """Distance between {x | a^T x = b1} and {x | a^T x = b2}. Raise ValueError if a == 0."""
    raise NotImplementedError


def closer_halfspace(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, float]:
    """(c, d) with {x | ||x - p|| <= ||x - q||} = {x | c^T x <= d}, c = q - p. Raise ValueError if p == q."""
    raise NotImplementedError
