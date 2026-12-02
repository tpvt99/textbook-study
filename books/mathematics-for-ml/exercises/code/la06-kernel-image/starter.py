"""Exercise la06: kernel, image and affine solution sets."""

import numpy as np


def kernel_basis(A, tol=1e-10):
    raise NotImplementedError


def image_basis(A, tol=1e-10):
    raise NotImplementedError


def is_injective(A, tol=1e-10):
    raise NotImplementedError


def is_surjective(A, tol=1e-10):
    raise NotImplementedError


def affine_solution(A, b, tol=1e-10):
    """(x0, D) with A x0 = b and D a kernel basis, or None if Ax = b has no solution."""
    raise NotImplementedError


def in_affine(y, x0, D, tol=1e-9):
    """Is y in x0 + span(columns of D)?"""
    raise NotImplementedError
