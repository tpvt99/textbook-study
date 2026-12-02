# Testing linear independence

Turn the lesson's test into code: put the vectors into a matrix **as columns**, reduce it, and read the pivots.
Copy your `rref` from exercise la02 into `solution.py` (or write it again); don't use `np.linalg.matrix_rank`,
`solve`, `lstsq`, `pinv` or `svd` here, since the tests compare you with them.

## Your tasks (in `solution.py`)
1. `pivot_columns(vectors, tol=1e-10)`: the indices of the pivot columns of the matrix whose columns are `vectors`
   (a list of 1-D arrays of the same length). These are the vectors that are **not** a combination of the ones to their left.
2. `is_independent(vectors, tol=1e-10)`: `True` exactly when every column is a pivot column. An empty list counts as independent.
3. `coefficients(vectors, y, tol=1e-10)`: numbers $\lambda_1, \dots, \lambda_k$ with $\lambda_1 x_1 + \cdots + \lambda_k x_k = y$, or
   `None` if $y$ is not in their span. When the vectors are dependent there are many answers; any correct one passes.
   Hint: this is the system $X\lambda = y$ with $X = [x_1 \cdots x_k]$; reduce $[X \mid y]$.
4. `dependency(vectors, tol=1e-10)`: if the vectors are dependent, return a **nonzero** $\lambda$ with $\sum_i \lambda_i x_i = 0$;
   if they are independent, return `None`. Hint: the minus-1 trick on the first non-pivot column gives one.

## How the tests check you
- On random sets built to have a known rank, `pivot_columns` and `is_independent` agree with the true rank and the
  "no combination of the vectors on its left" rule.
- `coefficients` really reproduces $y$ when $y$ is in the span, and returns `None` when it isn't.
- `dependency` returns a nonzero $\lambda$ that really combines the vectors to $0$.
