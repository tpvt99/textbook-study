# Determinants and traces

Matrices are 2-D NumPy arrays (or nested lists: convert with `np.asarray(A, dtype=float)`). **Do not use `np.linalg.det` or `np.linalg.slogdet`**:
the tests switch them off. Return plain Python floats.

## Your tasks (in `solution.py`)
1. `det_laplace(A)`: $\det A$ by Laplace expansion along the **first row**, calling itself on the minors:
   $\det A = \sum_{j} (-1)^{1 + j} a_{1j} \det(A_{1,j})$, where $A_{1,j}$ deletes row 1 and column $j$. With 0-based indices the sign is `(-1) ** j`.
   Stop at $1 \times 1$ matrices: $\det[a] = a$. Hint: `np.delete(A[1:], j, axis=1)` is the minor.
2. `det_gauss(A)`: $\det A$ by Gaussian elimination. Reduce to upper triangular form with "row $i$ minus a multiple of row $k$" steps (no change to the
   determinant) and row swaps (each one flips the sign), then multiply the diagonal. When the pivot $u_{kk}$ is $0$, you must swap up a row $i > k$ with $u_{ik} \ne 0$.
   The usual choice is to always swap up the row with the **largest** $|u_{ik}|$, $i \ge k$ ("partial pivoting"), which keeps rounding errors small.
   If $u_{ik} = 0$ for all $i \ge k$, the matrix is singular: return $0$.
   Don't change the caller's matrix: work on a copy.
3. `signed_area(a, b)`: $\det[a, b]$ for $a, b \in \mathbf{R}^2$. Positive when $b$ lies counterclockwise from $a$.
4. `volume(*vectors)`: the volume of the parallelepiped spanned by $n$ vectors of $\mathbf{R}^n$, that is $|\det|$ of the matrix with these **columns**. Use your `det_gauss`.
5. `trace_of_product(A, B)`: $\operatorname{tr}(AB)$ for $A \in \mathbf{R}^{n \times k}$, $B \in \mathbf{R}^{k \times n}$, **without** computing $AB$.
   Use $\operatorname{tr}(AB) = \sum_i \sum_j a_{ij} b_{ji}$: one elementwise product and a sum, about $nk$ multiplications instead of $n^2k$.
6. `char_poly2(A)`: the coefficients $(c_0, c_1, c_2)$ of $p_A(\lambda) = \det(A - \lambda I) = c_0 + c_1\lambda + c_2\lambda^2$ for a $2 \times 2$ matrix.

## How the tests check you
- The lesson's examples, triangular matrices, and singular matrices (which must give exactly or nearly $0$).
- Random matrices from $1 \times 1$ to $6 \times 6$ (Laplace) and up to $30 \times 30$ (elimination), against a reference determinant, including matrices whose top-left
  entry is $0$, so that a swap is needed.
- The rules from the lesson: $\det(AB) = \det A \det B$, $\det A^\top = \det A$, swapping two rows flips the sign, and $\det(\lambda A) = \lambda^n\det A$.
- `trace_of_product` on non-square pairs in both orders, and a check that it never calls `@`, `np.dot` or `np.matmul`.
- `char_poly2`: $p_A(\lambda)$ built from your coefficients must equal $\det(A - \lambda I)$ for several $\lambda$.

The playground times both determinant methods for $n = 6, 7, 8$. Watch how much the Laplace time grows with each step of $n$.
