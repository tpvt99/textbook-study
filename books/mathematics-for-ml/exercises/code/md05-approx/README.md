# Low-rank matrix approximation

Matrices are 2-D NumPy arrays or nested lists (convert with `np.asarray(A, dtype=float)`). In this exercise you **may** use `np.linalg.svd` (you built it yourself in the
previous exercise), except inside `spectral_norm`.

## Your tasks (in `solution.py`)
1. `rank_k_approx(A, k)`: the rank-$k$ approximation $\hat A(k) = \sum_{i=1}^{k} \sigma_i u_i v_i^\top$, an $m \times n$ array. For $k = 0$ it is the zero matrix;
   for $k \ge \min(m, n)$ it is $A$ itself.
2. `spectral_norm(A, tol=1e-12, max_iter=10000)`: $\|A\|_2 = \sigma_1$, computed by **power iteration** on $A^\top A$ (whose top eigenvalue is $\sigma_1^2$):
   start from a random unit vector $x$ (use `np.random.default_rng(0)` so results are reproducible), repeat $x \leftarrow A^\top A x / \|A^\top A x\|$ and return $\|Ax\|$
   once it changes by at most `tol` $\cdot \max(1, \|Ax\|)$. If $A^\top A x = 0$, return `0.0`. **Inside this function, do not use `svd`, `eig`, `eigh`, `eigvals`, `eigvalsh`
   or `norm(..., 2)` on a matrix** (the tests check its source); `np.linalg.norm` of a **vector** is fine.
3. `smallest_rank(A, rel_err)`: the smallest $k \ge 0$ with $\|A - \hat A(k)\|_2 \le$ `rel_err` $\cdot \|A\|_2$. By Eckart–Young that means $\sigma_{k+1} \le$ `rel_err` $\cdot\, \sigma_1$, where
   $\sigma_{k+1} = 0$ for $k \ge \min(m, n)$. For the zero matrix, return `0`.
4. `classify(A, tol=1e-10)`: the **set** of labels from the family tree that apply to $A$. For a non-square $A$ return the empty set. Otherwise it contains `"square"` and, when they apply,
   `"invertible"` (smallest singular value $>$ `tol` $\cdot \max(1, \sigma_1)$), `"normal"` ($A^\top A = AA^\top$), `"orthogonal"` ($A^\top A = I$), `"symmetric"`,
   `"positive definite"` (symmetric with all eigenvalues $>$ `tol`; `np.linalg.eigvalsh` is fine here), `"diagonal"` and `"identity"`.
   Compare matrices entrywise with absolute tolerance `tol` (`np.allclose(X, Y, atol=tol, rtol=0)`).

## How the tests check you
- `rank_k_approx`: the lesson's examples; on random matrices, the rank is $k$, the error is $\sigma_{k+1}$, and random rank-$k$ matrices are never closer (Eckart–Young).
- `spectral_norm` against `np.linalg.norm(A, 2)` on random, rank-1, rank-deficient, zero and nearly tied matrices.
- `smallest_rank` on matrices with known singular values, including the boundary cases.
- `classify` on one representative of every branch of the tree.
