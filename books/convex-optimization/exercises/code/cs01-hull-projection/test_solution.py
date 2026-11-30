"""Tests for exercise cs01. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import in_hull, project_onto_hull

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
TOL = 1e-3      # known answers
OPT_TOL = 1e-2  # optimality conditions; solvers are accurate to roughly 1e-3 here


def assert_valid_weights(V, x, theta):
    theta = np.asarray(theta, dtype=float)
    assert theta.shape == (V.shape[0],), "theta must have one weight per point"
    assert np.all(theta >= -1e-7), "weights must be non-negative"
    assert abs(theta.sum() - 1) <= 1e-6, "weights must sum to one"
    assert np.allclose(V.T @ theta, x, atol=1e-5), "x must equal V.T @ theta"


def assert_optimal(V, p, x):
    # x = proj(p) iff (p - x)^T (v_i - x) <= 0 for all i
    gaps = (V - x) @ (p - x)
    assert np.all(gaps <= OPT_TOL), f"not the closest point: max (p-x)^T(v_i-x) = {gaps.max():.2e}"


def test_inside_point_projects_to_itself():
    p = np.array([0.3, 0.6])
    x, theta = project_onto_hull(SQUARE, p)
    assert np.allclose(x, p, atol=TOL)
    assert_valid_weights(SQUARE, x, theta)


def test_outside_point_known_projection():
    p = np.array([2.0, 0.5])
    x, theta = project_onto_hull(SQUARE, p)
    assert np.allclose(x, [1.0, 0.5], atol=TOL)
    assert abs(np.linalg.norm(x - p) - 1.0) <= TOL
    assert_valid_weights(SQUARE, x, theta)


def test_vertex_is_its_own_projection():
    x, theta = project_onto_hull(SQUARE, SQUARE[3])
    assert np.allclose(x, SQUARE[3], atol=TOL)
    assert_valid_weights(SQUARE, x, theta)


@pytest.mark.parametrize("seed", range(10))
def test_random_3d_optimality(seed):
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(6, 3))
    p = rng.normal(size=3) * 4
    x, theta = project_onto_hull(V, p)
    assert_valid_weights(V, x, theta)
    assert_optimal(V, p, x)


def test_in_hull():
    assert in_hull(SQUARE, np.array([0.5, 0.5]))
    assert in_hull(SQUARE, np.array([1.0, 1.0]))
    assert not in_hull(SQUARE, np.array([1.1, 0.5]))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        project_onto_hull(SQUARE, np.array([1.0, 2.0, 3.0]))
