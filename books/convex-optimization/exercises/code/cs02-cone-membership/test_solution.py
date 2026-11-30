"""Tests for exercise cs02. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import in_cone, project_onto_cone

V2 = np.array([[1.0, 0.0], [1.0, 1.0]])
TOL = 1e-3      # known answers
OPT_TOL = 1e-2  # optimality conditions; solvers are accurate to roughly 1e-3 here


def assert_valid(V, x, theta):
    theta = np.asarray(theta, dtype=float)
    assert theta.shape == (V.shape[0],), "theta must have one weight per generator"
    assert np.all(theta >= -1e-7), "weights must be non-negative"
    assert np.allclose(V.T @ theta, x, atol=1e-5), "x must equal V.T @ theta"


def assert_optimal(V, p, x):
    r = p - x
    assert abs(r @ x) <= OPT_TOL, f"(p - x)^T x should be 0, got {r @ x:.2e}"
    assert np.all(V @ r <= OPT_TOL), f"(p - x)^T v_i should be <= 0, max is {(V @ r).max():.2e}"


def test_point_in_cone_known_weights():
    x, theta = project_onto_cone(V2, np.array([3.0, 1.0]))
    assert np.allclose(x, [3.0, 1.0], atol=TOL)
    assert np.allclose(theta, [2.0, 1.0], atol=TOL)   # unique: the generators are independent
    assert_valid(V2, x, theta)


def test_point_outside_projects_to_origin():
    p = np.array([-1.0, 1.0])
    x, theta = project_onto_cone(V2, p)
    assert np.allclose(x, [0.0, 0.0], atol=TOL)
    assert abs(np.linalg.norm(p - x) - np.sqrt(2)) <= TOL
    assert_valid(V2, x, theta)


def test_point_outside_projects_to_edge():
    # (0, 2) is above the edge through (1, 1); its projection onto that ray is (1, 1)
    x, theta = project_onto_cone(V2, np.array([0.0, 2.0]))
    assert np.allclose(x, [1.0, 1.0], atol=TOL)
    assert_valid(V2, x, theta)


def test_no_sum_constraint():
    # far along v1: a convex-hull projection would stop at (1, 0)
    x, _ = project_onto_cone(V2, np.array([10.0, 0.0]))
    assert np.allclose(x, [10.0, 0.0], atol=1e-2)


@pytest.mark.parametrize("seed", range(10))
def test_random_3d_optimality(seed):
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(4, 3))
    p = rng.normal(size=3) * 3
    x, theta = project_onto_cone(V, p)
    assert_valid(V, x, theta)
    assert_optimal(V, p, x)


def test_in_cone():
    assert in_cone(V2, np.array([3.0, 1.0]))
    assert in_cone(V2, np.array([0.0, 0.0]))
    assert not in_cone(V2, np.array([-1.0, 1.0]))
    assert not in_cone(V2, np.array([1.0, 2.0]))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        project_onto_cone(V2, np.array([1.0, 2.0, 3.0]))
