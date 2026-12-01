"""Exercise cs06: polyhedra as inequalities and as vertices (NumPy only)."""

import numpy as np


def in_polyhedron(A, b, x, C=None, d=None, tol=1e-9) -> bool:
    """Is A x <= b componentwise (and C x = d if C is given), up to tol in every row?"""
    raise NotImplementedError


def box_inequalities(lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """(A, b) with {x : A x <= b} = {x : lo <= x <= hi}, 2n rows."""
    raise NotImplementedError


def box_vertices(lo, hi) -> np.ndarray:
    """The 2^n vertices of the box lo <= x <= hi, one per row."""
    raise NotImplementedError


def simplex_inequalities(V) -> tuple[np.ndarray, np.ndarray]:
    """(A, b) with conv{rows of V} = {x : A x <= b}. V has shape (n+1, n). Raise ValueError if not affinely independent."""
    raise NotImplementedError


def polygon_vertices(A, b) -> np.ndarray:
    """Vertices of the bounded polygon {x in R^2 : A x <= b}, no duplicates, counterclockwise. Shape (m, 2)."""
    raise NotImplementedError
