# Rotation matrices

Angles are in **radians** (use `np.radians` to convert). Vectors are 1-D NumPy arrays.

## Your tasks (in `solution.py`)
1. `rot2(theta)`: the $2 \times 2$ rotation matrix $R(\theta)$, counterclockwise for $\theta > 0$.
2. `rot3(axis, theta)`: the rotation of $\mathbf{R}^3$ about the coordinate axis `axis` $\in \{1, 2, 3\}$ (the book's $R_1, R_2, R_3$). Counterclockwise
   means as seen from the tip of the axis looking toward the origin, so watch the signs of $R_2$.
3. `givens(n, i, j, theta)`: the $n \times n$ Givens rotation $R_{ij}(\theta)$ with **0-based** indices $0 \le i < j < n$: the identity, except
   $r_{ii} = r_{jj} = \cos\theta$, $r_{ij} = -\sin\theta$, $r_{ji} = \sin\theta$.
4. `is_rotation2(R, tol=1e-10)`: is the $2 \times 2$ matrix $R$ a rotation $R(\theta)$? That means $R^\top R = I$ **and** the pattern
   $\begin{bmatrix} c & -s \\ s & c \end{bmatrix}$. Reflections are orthogonal but not rotations.
5. `angle_of(R)`: for a rotation matrix $R = R(\theta)$, return the angle in $(-\pi, \pi]$. Hint: `np.arctan2`. A half turn must give $\pi$, not
   $-\pi$: `-np.eye(2)` contains the float `-0.0`, and `np.arctan2(-0.0, -1.0)` is $-\pi$. Adding `0.0` turns `-0.0` into `0.0`.
6. `givens_zero(x, i, j)`: return an angle $\theta$ such that $y = R_{ij}(\theta)x$ has $y_j = 0$ and $y_i \ge 0$. (Then $y_i = \sqrt{x_i^2 + x_j^2}$.) If
   $x_i = x_j = 0$, return $0$.

## How the tests check you
- Known matrices and the examples from the lesson.
- For random angles: every matrix is orthogonal, $R(\varphi)R(\theta) = R(\varphi + \theta)$, $R(\theta)^{-1} = R(-\theta)$, each axis rotation fixes its axis and turns
  the next basis vector in the cyclic order $e_1 \to e_2 \to e_3 \to e_1$ toward the one after it, and Givens rotations agree with `rot2` and `rot3` where they should.
- `is_rotation2` must reject reflections, stretched rotations and non-square input; `angle_of` must recover the angle, sign included.
- `givens_zero` is checked on random vectors and index pairs, including $x_i < 0$ and $x_i = 0$.
