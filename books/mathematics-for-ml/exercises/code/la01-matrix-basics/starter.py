"""Exercise la01: matrices by hand (loops and indexing; no @, np.dot, .T, np.linalg.inv)."""

import numpy as np


def matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """C = AB with c_ij = sum_l a_il b_lj. Raise ValueError if A.shape[1] != B.shape[0]."""
    raise NotImplementedError


def matvec_columns(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Ax as x_1 a_1 + ... + x_n a_n (a_j = column j of A). Raise ValueError if len(x) != A.shape[1]."""
    raise NotImplementedError


def transpose(A: np.ndarray) -> np.ndarray:
    """B with b_ij = a_ji."""
    raise NotImplementedError


def inverse_2x2(A: np.ndarray) -> np.ndarray:
    """Inverse of a 2x2 matrix via (1/(ad - bc)) [[d, -b], [-c, a]]. Raise ValueError if |ad - bc| <= 1e-12 or not 2x2."""
    raise NotImplementedError


def classify_2x2(A: np.ndarray, b: np.ndarray) -> str:
    """'one', 'none' or 'infinite': how many solutions Ax = b has, for a 2x2 A."""
    raise NotImplementedError
