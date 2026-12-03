# Eigenvalues and eigenvectors

Matrices are square 2-D NumPy arrays or nested lists (convert with `np.asarray(A, dtype=float)`), vectors 1-D arrays.
You may use `np.linalg.matrix_rank` and `np.linalg.eigvals` (eigenvalues only) where the task says so; **not** `np.linalg.eig`.

## Your tasks (in `solution.py`)
1. `eig2(A)`: the two eigenvalues of a $2 \times 2$ matrix, as the roots of $\lambda^2 - \operatorname{tr}(A)\lambda + \det(A)$:
   $\lambda = \frac{t \pm \sqrt{t^2 - 4d}}{2}$ with $t = \operatorname{tr}A$, $d = \det A$. Return a tuple `(larger, smaller)` of floats when $t^2 - 4d \ge 0$.
   When $t^2 - 4d < 0$ there are no real eigenvalues; return the two complex roots, `(t + r) / 2` first, where `r = cmath.sqrt(t * t - 4 * d)`.
2. `eigen_check(A, x, tol=1e-9)`: if $x$ is an eigenvector of $A$, return its eigenvalue as a float; otherwise `None`. The zero vector is never an eigenvector.
   Compute the candidate $\lambda = \dfrac{x^\top A x}{x^\top x}$ (the Rayleigh quotient: for an eigenvector it is exactly $\lambda$), then accept if
   $\|Ax - \lambda x\| \le \text{tol} \cdot \max(1, \|Ax\|)$. (Dividing entries, like `Ax[0] / x[0]`, breaks when an entry of $x$ is $0$.)
3. `geometric_multiplicity(A, lam, tol=1e-9)`: $\dim E_\lambda = n - \operatorname{rk}(A - \lambda I)$. Use `np.linalg.matrix_rank(M, tol=tol)`. Returns $0$ if `lam` is not an eigenvalue.
4. `algebraic_multiplicity(A, lam, tol=1e-6)`: how many of the $n$ eigenvalues from `np.linalg.eigvals`, counted with repetition, lie within `tol` of `lam`.
   (Repeated eigenvalues of defective matrices are computed less accurately, which is why the default `tol` is much larger than machine precision.)
5. `is_defective(A, tol=1e-6)`: `True` if some eigenvalue has a smaller geometric than algebraic multiplicity. Go through the eigenvalues from `np.linalg.eigvals`,
   skipping values within `tol` of one already checked. Pass `tol` on to both multiplicity functions.
6. `power_iteration(A, x0, iters=500)`: start from $x_0 / \|x_0\|$ and repeat `iters` times: $x \leftarrow Ax$, then $x \leftarrow x / \|x\|$. Return `(lam, x)` with
   `lam` the Rayleigh quotient $x^\top A x$ (as $\|x\| = 1$) and $x$ the final unit vector. Without the rescaling, $A^k x$ overflows or underflows.
7. `pagerank(A, iters=500)`: $A$ is column-stochastic (nonnegative entries, every column adds up to $1$). Start from the uniform vector $(1/n, \dots, 1/n)$, repeat
   $x \leftarrow Ax$ and rescale so that the **entries add up to $1$**, and return $x$.

## How the tests check you
- The lesson's examples, then random matrices compared with `np.linalg.eig`.
- `eig2` with real, repeated and complex eigenvalues, and the sum and product checks $\lambda_1 + \lambda_2 = \operatorname{tr}A$, $\lambda_1\lambda_2 = \det A$.
- `eigen_check` on eigenvectors with a zero entry, scaled eigenvectors, eigenvalue $0$, and non-eigenvectors.
- Multiplicities and defectiveness on diagonal matrices, Jordan-like blocks, and $S^{-1}AS$ (similar matrices keep both multiplicities).
- `power_iteration` on symmetric matrices with a dominant eigenvalue as large as $100$, and on matrices whose dominant eigenvalue is negative.
- `pagerank` on random link structures: $Ax = x$, $x \ge 0$, and the entries add up to $1$.
