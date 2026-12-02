# Gaussian elimination from scratch

You'll turn the lesson's hand method into code: reduce a matrix to **reduced row-echelon form** (RREF), read off the
**general solution** of $Ax = b$ (a particular solution plus every solution of $Ax = 0$), and invert a matrix by
Gauss–Jordan elimination. NumPy arrays and loops only: no `np.linalg.solve`, `np.linalg.inv`, `np.linalg.pinv` or
`np.linalg.lstsq` (the tests compare you with them). `np.linalg.matrix_rank` isn't needed either.

## Your tasks (in `solution.py`)
1. `rref(M, tol=1e-10)`: return `(R, pivots)`: the reduced row-echelon form of `M` (a float array; don't modify the
   input) and the list of pivot column indices. Work column by column with the three elementary operations. Use
   **partial pivoting**: in each column, swap up the row (at or below the current row) whose entry has the largest
   absolute value, and treat entries with `abs(x) <= tol` as zero. Then scale the pivot row so the pivot is $1$ and
   subtract multiples of it from **every other row**, above and below.
2. `general_solution(A, b, tol=1e-10)`: if $Ax = b$ has no solution, return `None`. Otherwise return `(xp, N)`:
   a particular solution `xp` (free variables set to $0$, basic variables read off the RREF) and a matrix `N`
   whose columns are a basis of the solutions of $Ax = 0$, one column per free variable, built with the
   **minus-1 trick**: for free variable $j$, set $x_j = -1$, the other free variables to $0$, and each basic variable
   to the entry of column $j$ in its pivot row. `N` has shape `(n, number of free variables)` (possibly `(n, 0)`).
   Hint: run `rref` on the augmented matrix $[A \mid b]$. A pivot in the last column means a row $0 = c \ne 0$: no solution.
3. `inverse(A, tol=1e-10)`: reduce $[A \mid I]$; if the left half doesn't become $I$, raise `ValueError` (singular).
   Otherwise return the right half. Also raise `ValueError` for a non-square `A`.

## How the tests check you
- `rref` output really is in RREF (pivots are 1, the only nonzero in their column, staircase shape, zero rows at the
  bottom), has the right number of pivots, and solves the same system as the input.
- `general_solution`: $A x_p = b$, $AN = 0$, `N` has $n - (\text{number of pivots})$ independent columns, and every random
  solution of $Ax = b$ is $x_p + N\lambda$ for some $\lambda$. Inconsistent systems return `None`.
- `inverse` matches $A^{-1}$ on random matrices, including ones whose first entry is $0$ (so you need a row swap).
