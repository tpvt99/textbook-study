# Covariance, whitening and completion

Data matrices have one **row per data point**. You may use `np.linalg.eigh`, `np.linalg.cholesky`, `np.linalg.svd` and `np.linalg.solve`; **not** `np.cov` (the tests check your source).

## Your tasks (in `solution.py`)
1. `covariance(X)`: the sample covariance $C = \frac1N\sum_i (x_i - \bar x)(x_i - \bar x)^\top$, a $D \times D$ array. Note the factor $\frac1N$ (not $\frac{1}{N-1}$).
2. `principal_directions(X)`: `(lam, V)` with the eigenvalues of $C$ in **decreasing** order and the unit eigenvectors as the columns of `V`, in the same order.
   (`eigh` returns them in increasing order.)
3. `compress(X, k)`: keep $k$ coordinates per point. With $\bar x$ the mean and $V_k$ the first $k$ columns of `V`, return the reconstructions
   $\bar x + V_kV_k^\top(x_i - \bar x)$ as the rows of an $N \times D$ array.
4. `compression_error(X, k)`: $\sum_i \|x_i - \text{reconstruction}_i\|^2$, a float. (It equals $N(\lambda_{k+1} + \dots + \lambda_D)$; the tests check that.)
5. `whiten(X)`: with $C = LL^\top$ (Cholesky), the rows $z_i = L^{-1}(x_i - \bar x)$. Solve the triangular system rather than inverting $L$.
   The result has covariance exactly $I$.
6. `color(Z, mean, cov)`: with `cov` $= LL^\top$ (Cholesky), the rows $y_i = \mu + Lz_i$. Then `color(whiten(X), mean of X, covariance(X))` gives `X` back.
7. `complete(R, known, k, tol=1e-10, max_iter=10000)`: `known` is a boolean array of the shape of `R`; entries of `R` where `known` is `False` are to be predicted (ignore their values).
   Start from `R` with every unknown entry replaced by the **mean of the known entries**. Then repeat: replace the matrix by its rank-$k$ approximation (from `np.linalg.svd`),
   and put the known entries back. Stop when the largest entry change in one round is $\le$ `tol`, or after `max_iter` rounds. Return the filled matrix
   (it agrees with `R` on the known entries).

## How the tests check you
- `covariance` against independent formulas; `principal_directions` sorted, orthonormal, and $CV = V\operatorname{diag}(\lambda)$.
- `compression_error` equals $N\sum_{i > k}\lambda_i$ and is never beaten by random $k$-dimensional subspaces; `compress` reconstructs exactly for $k = D$.
- `whiten`: covariance $I$, and $x_i - \bar x = Lz_i$ with the **Cholesky** factor (so other whitening matrices are rejected); `color` undoes it.
- `complete` on the lesson's table for $k = 1, 2, 3$, on random low-rank tables, and the known entries are never changed.
