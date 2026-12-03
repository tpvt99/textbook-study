# The singular value decomposition

Matrices are 2-D NumPy arrays or nested lists (convert with `np.asarray(A, dtype=float)`). You may use `np.linalg.eigh` (eigenvalues and orthonormal eigenvectors of a
**symmetric** matrix, in **increasing** order). **Do not use `np.linalg.svd`, `np.linalg.pinv`, `np.linalg.lstsq` or `np.linalg.matrix_rank`**: the tests check your source.

## Your tasks (in `solution.py`)
1. `complete_basis(Q)`: `Q` is $m \times k$ with orthonormal columns ($k$ may be $0$). Return an orthogonal $m \times m$ matrix whose first $k$ columns are those of `Q`.
   Gram–Schmidt the standard basis vectors $e_1, e_2, \dots$ against the columns you have, keeping a vector only if what remains has length $> 10^{-8}$, until you have $m$.
2. `svd(A, tol=1e-6)`: the **full** SVD, built as in the lesson. Return `(U, s, Vt)` with $U$ ($m \times m$) and `Vt` $= V^\top$ ($n \times n$) orthogonal, and `s` the
   $\min(m, n)$ singular values, largest first, such that $A = U\Sigma V^\top$ where $\Sigma$ is $m \times n$ with `s` on its diagonal.
   - $V$: eigenvectors of $A^\top A$ from `eigh`, **re-sorted** by decreasing eigenvalue. $\sigma_i = \sqrt{\lambda_i}$ (clip tiny negative $\lambda_i$, from rounding, to $0$).
   - Treat $\sigma_i \le$ `tol` $\cdot \max(1, \sigma_1)$ as exactly $0$ (set it to `0.0` in `s`). Why `tol` is as large as $10^{-6}$: forming $A^\top A$ squares
     the matrix, so a singular value that should be $0$ comes out around $\sqrt{\varepsilon}\,\sigma_1 \approx 10^{-8}\sigma_1$ instead of $10^{-16}\sigma_1$
     ($\varepsilon$ is the machine precision). Dividing by such a fake $\sigma_i$ would give a garbage $u_i$. That is the numerical weakness the lesson mentions,
     and the reason software computes the SVD without $A^\top A$.
   - $u_i = Av_i/\sigma_i$ for the nonzero $\sigma_i$; complete with `complete_basis`.
3. `rank(A, tol=1e-6)`: the number of singular values above `tol` $\cdot \max(1, \sigma_1)$.
4. `kernel_basis(A, tol=1e-6)`: an $n \times k$ matrix (possibly $k = 0$) whose columns are an orthonormal basis of $\ker A$: the $v_i$ that belong to zero singular values,
   **including** $v_{m+1}, \dots, v_n$ when $n > m$.
5. `lstsq(A, b, tol=1e-6)`: the least-squares solution of $Ax = b$ (it minimizes $\|Ax - b\|$), and among all of them the shortest one:
   $x = \sum_{\sigma_i > 0} \frac{u_i^\top b}{\sigma_i} v_i$. For full column rank this is the solution of the normal equation from the projections lesson.

## How the tests check you
- The lesson's examples; random tall, wide, square, rank-deficient and zero matrices: $U$, $V$ orthogonal, $A = U\Sigma V^\top$, `s` sorted and $\ge 0$, matching reference singular values.
- `rank` and `kernel_basis` on matrices of known rank ($AK = 0$, $K^\top K = I$, the right number of columns).
- `lstsq` against the normal equation for full column rank, and on rank-deficient and wide systems (minimal length, residual orthogonal to the columns of $A$).
