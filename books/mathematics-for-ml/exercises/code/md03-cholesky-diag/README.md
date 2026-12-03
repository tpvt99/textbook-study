# Cholesky and eigendecomposition

Matrices are 2-D NumPy arrays or nested lists (convert with `np.asarray(A, dtype=float)`). **Do not use `np.linalg.cholesky`, `np.linalg.solve`,
`np.linalg.matrix_power` or `np.linalg.det`**: the tests check your source. For the eigendecomposition you **may** use `np.linalg.eig`, `np.linalg.inv`
and `np.linalg.matrix_rank`.

## Your tasks (in `solution.py`)
1. `cholesky(A)`: the lower-triangular $L$ with positive diagonal and $A = LL^\top$. Go column by column, $j = 0, 1, \dots$:
   $l_{jj} = \sqrt{a_{jj} - \sum_{k<j} l_{jk}^2}$, then for each row $i > j$: $l_{ij} = \bigl(a_{ij} - \sum_{k<j} l_{ik}l_{jk}\bigr) / l_{jj}$.
   Raise `ValueError` if $A$ is not square and symmetric (use `np.allclose(A, A.T)`), or if a number under a square root is $\le 0$ (then $A$ is not positive definite).
2. `is_positive_definite(A)`: `True` exactly when `cholesky(A)` succeeds.
3. `det_spd(A)`: $\det A = \prod_i l_{ii}^2$.
4. `solve_spd(A, b)`: solve $Ax = b$ with the Cholesky factor: first $Ly = b$ by **forward** substitution (top to bottom), then $L^\top x = y$ by **back** substitution
   (bottom to top). Row $i$ of $L^\top$ is column $i$ of $L$.
5. `sample_gaussian(mean, cov, n, rng)`: an $n \times d$ array whose rows are samples $\mu + Lz$, where $z$ has independent standard normal entries
   (`rng.standard_normal((n, d))`) and $L$ is the Cholesky factor of `cov`. Why it works: the covariance of $Lz$ is $L\,I\,L^\top = $ `cov`. (Gaussians come in Chapter 6;
   here, just check that the sample covariance comes out right.)
6. `diagonalize(A, tol=1e-9)`: return `(P, d)` with real arrays, `P` square, `d` 1-D, and $A = P\operatorname{diag}(d)P^{-1}$. Use `np.linalg.eig`. Return `None` if any eigenvalue or eigenvector
   has an imaginary part larger than `tol` (no real diagonalization) or if `np.linalg.matrix_rank(P, tol=1e-6)` $< n$ (defective: the eigenvectors are not a basis).
7. `power(A, k)`: $A^k = P\operatorname{diag}(d^k)P^{-1}$ for an integer $k \ge 0$. Raise `ValueError` if `diagonalize` returns `None`.

## How the tests check you
- The lesson's examples, random symmetric positive definite matrices up to $8 \times 8$ ($L$ lower triangular, positive diagonal, $LL^\top = A$), and
  matrices that must be rejected: non-symmetric, indefinite, semidefinite, and ones that only fail at the last step.
- `solve_spd` and `det_spd` against reference results; `sample_gaussian` by the sample mean and covariance of many samples.
- `diagonalize` on symmetric, non-symmetric, defective and rotation matrices; `power` against repeated multiplication.
