"""Tests for exercise ag04. Do not edit; your code goes in solution.py."""

import numpy as np
import pytest

from solution import angle_of, givens, givens_zero, is_rotation2, rot2, rot3

SEEDS = range(8)
E = np.eye(3)


def test_known():
    assert np.allclose(rot2(np.pi / 2), [[0, -1], [1, 0]])
    assert np.allclose(rot2(np.radians(60)) @ [2, 2], [1 - np.sqrt(3), 1 + np.sqrt(3)])
    assert np.allclose(rot2(-np.pi / 2) @ [3, 4], [4, -3])
    assert np.allclose(rot2(np.radians(30)) @ [4, 2], [2 * np.sqrt(3) - 1, 2 + np.sqrt(3)])
    assert np.allclose(rot3(2, np.pi / 2) @ E[2], E[0]), "R2 turns e3 toward e1"
    assert np.allclose(rot3(1, np.pi / 2) @ E[1], E[2]), "R1 turns e2 toward e3"
    assert np.allclose(rot3(3, np.pi / 2) @ E[0], E[1]), "R3 turns e1 toward e2"
    x = np.array([1.0, 0.0, 2.0])
    assert np.allclose(rot3(1, np.pi / 2) @ rot3(3, np.pi / 2) @ x, [0, -2, 1])
    assert np.allclose(rot3(3, np.pi / 2) @ rot3(1, np.pi / 2) @ x, [2, 1, 0])
    assert np.allclose(givens(4, 0, 2, np.pi / 2) @ [1, 2, 3, 4], [-3, 2, 1, 4])


@pytest.mark.parametrize("seed", SEEDS)
def test_rot2_properties(seed):
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(-7, 7, size=2)
    R = rot2(a)
    assert np.shape(R) == (2, 2) and np.allclose(R.T @ R, np.eye(2))
    assert np.allclose(rot2(a) @ rot2(b), rot2(a + b)) and np.allclose(rot2(a) @ rot2(b), rot2(b) @ rot2(a))
    assert np.allclose(np.linalg.inv(R), rot2(-a)) and np.allclose(R.T, rot2(-a))
    x, y = rng.normal(size=2), rng.normal(size=2)
    assert np.isclose(np.linalg.norm(R @ x - R @ y), np.linalg.norm(x - y)) and np.isclose((R @ x) @ (R @ y), x @ y)
    t = rng.uniform(0.05, 3.0)                                   # small positive angle: counterclockwise
    u = rot2(t) @ [1.0, 0.0]
    assert u[1] > 0 and np.isclose(u[0], np.cos(t))


@pytest.mark.parametrize("seed", SEEDS)
def test_rot3_properties(seed):
    rng = np.random.default_rng(20 + seed)
    a, b = rng.uniform(-7, 7, size=2)
    t = rng.uniform(0.05, 3.0)
    for k in (1, 2, 3):
        R = rot3(k, a)
        assert np.shape(R) == (3, 3) and np.allclose(R.T @ R, np.eye(3))
        assert np.allclose(R @ E[k - 1], E[k - 1]), f"R{k} must fix its axis"
        assert np.allclose(rot3(k, a) @ rot3(k, b), rot3(k, a + b))
        nxt, after = E[k % 3], E[(k + 1) % 3]                   # cyclic order: about e_k, e_next turns toward e_after
        v = rot3(k, t) @ nxt
        assert np.isclose(v @ after, np.sin(t)) and np.isclose(v @ nxt, np.cos(t)), f"R{k} turns the wrong way"
    assert np.allclose(rot3(1, a), givens(3, 1, 2, a)) and np.allclose(rot3(3, a), givens(3, 0, 1, a))
    assert np.allclose(rot3(2, a), givens(3, 0, 2, -a)), "R2(theta) = R_13(-theta)"


@pytest.mark.parametrize("seed", SEEDS)
def test_givens(seed):
    rng = np.random.default_rng(40 + seed)
    n = int(rng.integers(2, 7))
    i, j = sorted(rng.choice(n, size=2, replace=False))
    a = rng.uniform(-7, 7)
    G = givens(n, i, j, a)
    assert np.shape(G) == (n, n) and np.allclose(G.T @ G, np.eye(n))
    assert np.allclose(G[np.ix_([i, j], [i, j])], rot2(a))
    others = [k for k in range(n) if k not in (i, j)]
    assert np.allclose(G[np.ix_(others, others)], np.eye(len(others)))
    assert np.allclose(G[np.ix_(others, [i, j])], 0) and np.allclose(G[np.ix_([i, j], others)], 0)
    assert np.allclose(givens(2, 0, 1, a), rot2(a))


def test_is_rotation2():
    assert is_rotation2(np.eye(2)) and is_rotation2([[0.0, -1.0], [1.0, 0.0]]) and is_rotation2([[0.6, -0.8], [0.8, 0.6]])
    assert is_rotation2(-np.eye(2)), "a half turn"
    assert not is_rotation2([[1.0, 0.0], [0.0, -1.0]]), "reflection"
    assert not is_rotation2([[0.6, 0.8], [0.8, -0.6]]), "reflection"
    assert not is_rotation2([[0.0, 1.0], [1.0, 0.0]]), "swap = reflection"
    assert not is_rotation2([[1.0, -1.0], [1.0, 1.0]]), "rotation and stretch"
    assert not is_rotation2([[0.5, 0.0], [0.0, 0.5]]), "shrink"
    assert not is_rotation2(np.eye(3)), "not 2 x 2"
    rng = np.random.default_rng(1)
    for a in rng.uniform(-7, 7, size=20):
        assert is_rotation2(rot2(a)) and not is_rotation2(rot2(a) @ np.diag([1.0, -1.0]))


def test_angle_of():
    assert np.isclose(np.degrees(angle_of([[0.6, -0.8], [0.8, 0.6]])), 53.13010235)
    assert np.isclose(angle_of(rot2(-np.pi / 2)), -np.pi / 2), "the sign matters"
    assert np.isclose(angle_of(-np.eye(2)), np.pi), "a half turn is pi, not -pi"
    rng = np.random.default_rng(2)
    for a in rng.uniform(-np.pi + 1e-6, np.pi, size=30):
        assert np.isclose(angle_of(rot2(a)), a)
    assert np.isclose(angle_of(rot2(2 * np.pi + 1.0)), 1.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_givens_zero(seed):
    rng = np.random.default_rng(60 + seed)
    n = int(rng.integers(2, 6))
    x = rng.normal(size=n) * 3
    i, j = sorted(rng.choice(n, size=2, replace=False))
    if seed % 3 == 1:
        x[i] = -abs(x[i])
    if seed % 4 == 2:
        x[i] = 0.0
    t = givens_zero(x, i, j)
    y = givens(n, i, j, t) @ x
    assert abs(y[j]) < 1e-10 and y[i] >= 0 and np.isclose(y[i], np.hypot(x[i], x[j]))
    others = [k for k in range(n) if k not in (i, j)]
    assert np.allclose(y[others], x[others])


def test_givens_zero_known():
    y = givens(3, 0, 2, givens_zero([3.0, 1.0, 4.0], 0, 2)) @ [3.0, 1.0, 4.0]
    assert np.allclose(y, [5, 1, 0])
    assert givens_zero([0.0, 0.0], 0, 1) == 0
    y = givens(2, 0, 1, givens_zero([-2.0, 0.0], 0, 1)) @ [-2.0, 0.0]
    assert np.allclose(y, [2, 0])
