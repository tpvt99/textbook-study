# Project a point onto a convex hull

Given points $v_1, \dots, v_k \in \mathbf{R}^n$ (the rows of `V`) and a point $p$, find the point of
$\operatorname{conv}\{v_1,\dots,v_k\}$ that is closest to $p$.

By definition every point of the hull is $x = \sum_i \theta_i v_i = V^T\theta$ with $\theta \ge 0$ and
$\mathbf{1}^T\theta = 1$. So the projection solves

$$
\begin{array}{ll}
\text{minimize}   & \|V^T\theta - p\|_2 \\
\text{subject to} & \theta \succeq 0, \quad \mathbf{1}^T\theta = 1.
\end{array}
$$

## Your tasks (in `solution.py`)
1. `project_onto_hull(V, p)` returns `(x, theta)`: the closest point and a valid weight vector.
   It should raise `ValueError` if the shapes don't match (`V` is `k × n`, `p` has length `n`).
2. `in_hull(V, p, tol=1e-3)` returns `True` exactly when $p$ is within `tol` of the hull.

## How the tests check you
- Weights are a valid convex combination ($\theta \ge 0$, $\sum\theta = 1$, $x = V^T\theta$).
- Known answers: a point inside a square projects to itself, and $(2, 0.5)$ projects onto the unit square at $(1, 0.5)$.
- **Optimality, without knowing the answer:** for a point $x$ in the hull, $x$ is the Euclidean projection of $p$
  exactly when $(p - x)^T(y - x) \le 0$ for every $y$ in the hull: the angle at $x$ between $p$ and any
  point of the set is at least $90°$. Checking the points $v_i$ is enough, because every $y$ in the hull is a
  convex combination of them and the expression is linear in $y$.

## Hints
- `theta = cp.Variable(k)`, then `cp.Problem(cp.Minimize(cp.norm(V.T @ theta - p, 2)), [theta >= 0, cp.sum(theta) == 1])`.
- Solvers return tiny negative weights like `-1e-10`. It's fine to clip them and renormalise.

Run the tests from the website ("Run tests"), or download the zip and run `pytest` in the folder.
