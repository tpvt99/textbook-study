"""Lab part 1: many perfect fits. Rows of X are training inputs; a perfect fit solves X w = y."""

import numpy as np


def perfect_fits(X, y, tol=1e-10):
    """(w0, K): one perfect fit and a kernel basis of X, or None if X w = y has no solution."""
    raise NotImplementedError


def determined(X, x_new, tol=1e-10):
    """Do all perfect fits predict the same value at x_new? (Is x_new in the span of the rows of X?)"""
    raise NotImplementedError


def agreed_prediction(X, y, x_new, tol=1e-10):
    """The prediction every perfect fit gives at x_new, or None."""
    raise NotImplementedError


def disagreeing_fits(X, y, x_new, tol=1e-10):
    """Two perfect fits with different predictions at x_new, or None if the prediction is determined."""
    raise NotImplementedError
