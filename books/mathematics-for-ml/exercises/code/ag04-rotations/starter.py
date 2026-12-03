"""Exercise ag04: rotation matrices."""

import numpy as np


def rot2(theta):
    """The 2 x 2 rotation by theta (radians), counterclockwise."""
    raise NotImplementedError


def rot3(axis, theta):
    """The 3 x 3 rotation by theta about the axis e_1, e_2 or e_3 (axis = 1, 2, 3)."""
    raise NotImplementedError


def givens(n, i, j, theta):
    """The n x n Givens rotation R_ij(theta), 0-based indices i < j."""
    raise NotImplementedError


def is_rotation2(R, tol=1e-10):
    """True if R is a 2 x 2 rotation matrix."""
    raise NotImplementedError


def angle_of(R):
    """The angle in (-pi, pi] of a 2 x 2 rotation matrix."""
    raise NotImplementedError


def givens_zero(x, i, j):
    """An angle theta with (R_ij(theta) x)_j = 0 and (R_ij(theta) x)_i >= 0."""
    raise NotImplementedError
