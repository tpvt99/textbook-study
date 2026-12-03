# Projections, Gram–Schmidt and least squares

The inner product is the dot product. Subspaces are given as matrices whose **columns** span them.

## Your tasks (in `solution.py`)
1. `project_line(x, b)`: project $x$ onto the line spanned by $b \ne 0$. Return the pair `(lam, p)`: the coordinate
   $\lambda = b^\top x / b^\top b$ (a float) and the projected point $p = \lambda b$.
2. `projection_matrix(B)`: the columns of $B$ are a basis of $U$ (independent). Return $P = B(B^\top B)^{-1}B^\top$. Solve
   with `np.linalg.solve` instead of forming the inverse.
3. `project(x, B)`: the columns of $B$ are a basis of $U$. Solve the normal equation $B^\top B\lambda = B^\top x$ and return `(lam, p)`
   with $p = B\lambda$.
4. `gram_schmidt(B, tol=1e-10)`: the columns of $B$ **span** $U$; they may be dependent, and some may be $0$. Return a matrix $Q$ whose
   columns are an orthonormal basis of $U$, built by Gram–Schmidt in column order: subtract from each column its projection onto
   the vectors found so far, then normalize. If what is left has length $\le$ `tol` (times the length of the column you started from), the column
   was a combination of earlier ones: skip it. $Q$ has $\operatorname{rk}(B)$ columns, possibly $0$.
5. `project_affine(x, x0, B)`: project onto the affine subspace $L = x_0 + U$, where the columns of $B$ span $U$ (they may be dependent).
   Use $\pi_L(x) = x_0 + \pi_U(x - x_0)$. Hint: with an orthonormal basis $Q$ of $U$ from `gram_schmidt`, $\pi_U(v) = QQ^\top v$.
6. `distance_to_affine(x, x0, B)`: $d(x, L) = \|x - \pi_L(x)\|$, a float.
7. `least_squares(A, y)`: the columns of $A$ are independent. Return $\hat c$ solving $A^\top A\,\hat c = A^\top y$, the least-squares solution
   of the (usually unsolvable) system $Ac = y$.

Don't use `np.linalg.lstsq`, `np.linalg.pinv`, `np.linalg.qr` or `np.linalg.svd`: the point is to build them.

## How the tests check you
- Known answers from the lesson.
- For random lines and subspaces: the residual is orthogonal to $U$, $p$ lies in $U$, $P^2 = P$, $P^\top = P$, and no point of $U$ is closer to $x$
  than $p$ (checked against many random points of $U$).
- `gram_schmidt` must give orthonormal columns that span the same space, keep the Gram–Schmidt order (column $k$ of $Q$ lies in the span of the first
  columns of $B$ and has a positive inner product with the column it came from), and skip dependent and zero columns.
- Affine projections must lie on $L$ and leave a residual orthogonal to $U$, also when $L$ is a single point ($U = \{0\}$).
- `least_squares` is compared with an independent solver, and its residual must be orthogonal to the columns of $A$.
