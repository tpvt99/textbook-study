"""Exercise cs07: working with positive semidefinite matrices (NumPy only)."""

import numpy as np


def is_psd(X, tol=1e-9) -> bool:
    """Is X positive semidefinite? Eigenvalue test with tolerance. Raise ValueError if X isn't square and symmetric."""
    raise NotImplementedError


def psd_2x2(x, y, z, tol=1e-12) -> bool:
    """Is [[x, y], [y, z]] PSD? Use x >= 0, z >= 0, x z >= y^2."""
    raise NotImplementedError


def compare(A, B) -> str:
    """'equal', 'A<=B', 'B<=A' or 'neither', in the positive semidefinite order."""
    raise NotImplementedError


def sqrt_psd(A) -> np.ndarray:
    """Symmetric square root Q diag(sqrt(lambda)) Q^T of A >= 0. Raise ValueError if A is not PSD."""
    raise NotImplementedError


def project_psd(X) -> np.ndarray:
    """The PSD matrix closest to symmetric X in the Frobenius norm."""
    raise NotImplementedError
