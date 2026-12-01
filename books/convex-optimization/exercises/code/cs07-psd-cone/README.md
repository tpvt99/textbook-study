# Working with positive semidefinite matrices

Everything here is about symmetric matrices $X \in \mathbf{S}^n$. Use `np.linalg.eigh`, NumPy's eigenvalue routine for
symmetric matrices: it returns real eigenvalues in increasing order and orthonormal eigenvectors.

## Your tasks (in `solution.py`)
1. `is_psd(X, tol=1e-9)`: is $X \succeq 0$? Use the eigenvalue test: $X \succeq 0$ exactly when $\lambda_{\min}(X) \ge 0$
   (allow $\lambda_{\min} \ge -\text{tol}$ for rounding). Raise `ValueError` if `X` is not square and symmetric.
2. `psd_2x2(x, y, z, tol=1e-12)`: is $\begin{bmatrix} x & y \\ y & z \end{bmatrix} \succeq 0$? Use the lesson's test
   $x \ge 0$, $z \ge 0$, $xz \ge y^2$ (each with slack `tol`), **not** eigenvalues.
3. `compare(A, B)`: return `"equal"` if $A = B$, `"A<=B"` if $A \preceq B$ (that is, $B - A \succeq 0$), `"B<=A"` if
   $B \preceq A$, and `"neither"` otherwise. Matrix inequalities are not a total order, so `"neither"` really happens.
4. `sqrt_psd(A)`: the symmetric square root $A^{1/2} = Q\,\mathrm{diag}(\lambda_1^{1/2}, \dots, \lambda_n^{1/2})\,Q^T$ of
   $A \succeq 0$ (eigenvalues that are slightly negative from rounding count as $0$). Raise `ValueError` if $A$ is not PSD.
5. `project_psd(X)`: the PSD matrix closest to symmetric $X$ in the Frobenius norm
   $\|M\|_F = (\sum_{ij} M_{ij}^2)^{1/2}$. It is obtained by keeping the eigenvectors and replacing every negative
   eigenvalue by $0$: $Q\,\mathrm{diag}(\max(\lambda_i, 0))\,Q^T$.

## How the tests check you
- `is_psd` and `psd_2x2` are compared with each other and with $x^T X x \ge 0$ on many random vectors.
- `compare` is checked on pairs with known answers and on random pairs.
- `sqrt_psd(A)` must be symmetric and PSD, and square to $A$.
- The projection $P$ of $X$ is checked with the conditions that characterise it exactly: $P \succeq 0$, $P - X \succeq 0$, and
  $\operatorname{tr}(P(P - X)) = 0$. (These hold because the PSD cone is its own dual cone, which you'll meet in §2.6.)
