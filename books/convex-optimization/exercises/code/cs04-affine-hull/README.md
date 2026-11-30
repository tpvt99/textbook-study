# Affine hulls and dimensions of point sets

For points $v_1, \dots, v_k \in \mathbf{R}^n$ (the rows of `V`),

$$\operatorname{aff}\{v_1, \dots, v_k\} = v_1 + \operatorname{span}\{v_2 - v_1, \dots, v_k - v_1\}.$$

So with $D$ the matrix whose rows are $v_i - v_1$ ($i \ge 2$):

- the **affine dimension** is $d = \operatorname{rank} D$;
- the affine hull is $\{x \mid A x = b\}$, where the rows of $A$ form a basis of the orthogonal complement of the row space of $D$
  ($n - d$ rows), and $b = A v_1$.

## Your tasks (in `solution.py`, NumPy only)
1. `affine_dimension(V)`: the affine dimension $d$ (an `int`). A single point has dimension $0$.
2. `affine_hull(V)`: return `(A, b)` with $\operatorname{aff}\{v_i\} = \{x \mid Ax = b\}$, where `A` has shape `(n - d, n)` with
   orthonormal rows. When $d = n$, return `A` of shape `(0, n)` and `b` of shape `(0,)`.
3. `in_affine_hull(V, x, tol=1e-8)`: `True` exactly when $\|A x - b\|_2 \le$ `tol`.

Raise `ValueError` if `V` is not a 2-D array with at least one row, or if `x` has the wrong length.

## Hints
- `np.linalg.svd(D, full_matrices=True)` gives `Vt`, whose rows are an orthonormal basis of $\mathbf{R}^n$. The first $d$ rows span the row
  space of $D$, and the remaining $n - d$ rows span its orthogonal complement.
- Count singular values above a tolerance, such as `s.max() * max(D.shape) * np.finfo(float).eps` (NumPy's `matrix_rank` default).
  Exact zero tests fail with floating point.

## How the tests check you
- Known dimensions: collinear points, a triangle in $\mathbf{R}^3$, a single point, generic points.
- **Points, not vectors:** $(1, 0)$ and $(0, 1)$ are linearly independent vectors, but as points they span a *line*. Affine dimension $1$, not $2$.
- Every $v_i$ satisfies $A v_i = b$; random affine combinations are in the hull; points pushed off it along a normal are not.
