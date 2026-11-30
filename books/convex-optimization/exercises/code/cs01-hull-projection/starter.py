"""Exercise cs01: project a point onto the convex hull of finitely many points.

Fill in the two functions. Run the tests from the website, or locally with `pytest`.
"""

import numpy as np
import cvxpy as cp


def project_onto_hull(V: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closest point to p in conv{rows of V}.

    Args:
        V: array of shape (k, n); row i is the point v_i.
        p: array of shape (n,).

    Returns:
        (x, theta): x has shape (n,), theta has shape (k,), with theta >= 0, sum(theta) == 1
        and x == V.T @ theta.

    Raises:
        ValueError: if the shapes don't match.
    """
    raise NotImplementedError("write the CVXPY problem here")


def in_hull(V: np.ndarray, p: np.ndarray, tol: float = 1e-3) -> bool:
    """True iff p is within distance tol of conv{rows of V}."""
    raise NotImplementedError
