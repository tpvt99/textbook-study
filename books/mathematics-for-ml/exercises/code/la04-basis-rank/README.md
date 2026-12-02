# Bases, rank and intersections

Everything here comes from elimination: copy your `rref` (exercise la02) into `solution.py`. Don't use
`np.linalg.matrix_rank`, `solve`, `lstsq`, `pinv`, `svd` or `scipy.linalg.null_space`, since the tests compare you with them.
Return bases as matrices whose **columns** are the basis vectors.

## Your tasks (in `solution.py`)
1. `rank(A, tol=1e-10)`: the number of pivots.
2. `column_space_basis(A, tol=1e-10)`: the columns **of `A` itself** at the pivot positions. Careful: the columns of the
   reduced form are *not* in general in the column space of `A`; elimination changes the columns.
3. `row_space_basis(A, tol=1e-10)`: a basis of the span of the rows of `A`, as columns (shape `(n, rank)`). The nonzero
   rows of the reduced form work: row operations don't change the row space.
4. `null_space_basis(A, tol=1e-10)`: a basis of $\{x \mid Ax = 0\}$ by the minus-1 trick, shape `(n, n - rank)`.
5. `solvable(A, b, tol=1e-10)`: is $Ax = b$ solvable? Use $\operatorname{rk}(A) = \operatorname{rk}([A \mid b])$.
6. `intersection_basis(U, W, tol=1e-10)`: the columns of `U` span one subspace and the columns of `W` another. Return a basis
   of their intersection (shape `(m, d)`, possibly `d = 0`). A vector is in both exactly when $Ua = Wc$, i.e.
   $[\,U \mid -W\,]\begin{bmatrix} a \\ c \end{bmatrix} = 0$. Take a null-space basis of $[U \mid -W]$, map each vector to $Ua$, and keep
   an independent set of those (for example with `column_space_basis`).

## How the tests check you
- `rank` matches the true rank of random matrices built with a known rank.
- Column-space and row-space bases have the right size, are independent, and span the same space as the columns or rows of `A`.
- `null_space_basis` has $n - \operatorname{rk}(A)$ independent columns with $AN = 0$.
- `solvable` is right for right-hand sides inside and outside the column space.
- The intersection has the dimension given by $\dim(U \cap W) = \dim U + \dim W - \dim(U + W)$, and every basis vector lies in both spaces.
