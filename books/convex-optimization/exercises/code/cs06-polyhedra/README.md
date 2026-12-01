# Polyhedra two ways: inequalities and vertices

A polyhedron can be described by **inequalities** $\{x \mid Ax \preceq b,\ Cx = d\}$ or, when it is bounded, as the
**convex hull of its vertices**. Here you'll move between the two. NumPy only.

## Your tasks (in `solution.py`)
1. `in_polyhedron(A, b, x, C=None, d=None, tol=1e-9)`: is $Ax \preceq b$ (componentwise) and, if `C` is given, $Cx = d$?
   Allow a slack of `tol` in every row: $a_i^T x \le b_i + \text{tol}$ and $|c_j^T x - d_j| \le \text{tol}$.
2. `box_inequalities(lo, hi)`: `(A, b)` with $\{x \mid Ax \preceq b\} = \{x \mid lo \preceq x \preceq hi\}$, using $2n$ rows.
3. `box_vertices(lo, hi)`: all $2^n$ vertices of that box, one per row: every coordinate is either $lo_i$ or $hi_i$.
4. `simplex_inequalities(V)`: the rows of `V` are $n+1$ points $v_0, \dots, v_n \in \mathbf{R}^n$. If they are affinely
   independent, return `(A, b)` with $\operatorname{conv}\{v_0, \dots, v_n\} = \{x \mid Ax \preceq b\}$. Use the lesson's
   method: with $B = [\,v_1 - v_0\ \cdots\ v_n - v_0\,]$ (square and nonsingular), $x$ is in the simplex exactly when
   $y = B^{-1}(x - v_0)$ satisfies $y \succeq 0$ and $\mathbf{1}^T y \le 1$. Raise `ValueError` if `V` doesn't have
   shape $(n+1, n)$ or the points are not affinely independent. With floating-point numbers, dependent points often give a
   $B$ that is only *nearly* singular, so `np.linalg.inv` succeeds and returns huge, meaningless numbers: check the rank
   (`np.linalg.matrix_rank`) instead of waiting for the inversion to fail.
5. `polygon_vertices(A, b)`: for a **bounded** polyhedron in $\mathbf{R}^2$ given by $Ax \preceq b$, return its vertices as an
   array of shape $(m, 2)$, with **no duplicates**, in **counterclockwise** order (any starting vertex). A vertex is a
   point of the polyhedron where two non-parallel boundary lines $a_i^T x = b_i$ meet; check feasibility with a small tolerance.

## How the tests check you
- Membership is compared with the inequalities checked one row at a time, on random points.
- Box inequalities agree with $lo \preceq x \preceq hi$ on random points; box vertices are $2^n$ distinct corners.
- Simplex inequalities accept random convex combinations of the $v_i$ and reject points with a negative barycentric
  coordinate.
- Polygon vertices match a convex polygon built from known vertices, including with redundant inequalities and with
  three lines through one vertex (which must not produce a duplicate).
