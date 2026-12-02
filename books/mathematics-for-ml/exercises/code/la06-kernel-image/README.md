# Kernel, image and affine solution sets

For a matrix $A \in \mathbf{R}^{m \times n}$, i.e. the linear map $x \mapsto Ax$ from $\mathbf{R}^n$ to $\mathbf{R}^m$. Reuse your la04 code
(`rank`, `column_space_basis`, `null_space_basis`, and `general_solution` from la02): copy it into `solution.py`.
Don't use `scipy.linalg.null_space`, `np.linalg.lstsq` or `pinv`. Bases are matrices whose **columns** are the basis vectors.

## Your tasks (in `solution.py`)
1. `kernel_basis(A, tol=1e-10)`: a basis of $\ker(A) = \{x \mid Ax = 0\}$, shape `(n, n - rank)`.
2. `image_basis(A, tol=1e-10)`: a basis of $\operatorname{Im}(A)$, the span of the columns, shape `(m, rank)`.
3. `is_injective(A)` and `is_surjective(A)`: use the kernel and the rank, not a loop over vectors.
4. `affine_solution(A, b, tol=1e-10)`: the solution set of $Ax = b$ as an affine subspace $x_0 + \operatorname{span}[D]$: return
   `(x0, D)` with $Ax_0 = b$ and `D` a kernel basis; return `None` when there is no solution.
5. `in_affine(y, x0, D, tol=1e-9)`: is $y \in x_0 + \operatorname{span}[\text{columns of } D]$? (Is $y - x_0$ in the span of $D$? A rank test works.)
   With `D` of shape `(n, 0)` the affine subspace is the single point $x_0$.

## How the tests check you
- Kernel and image bases are independent, have the right sizes, and satisfy $\dim\ker + \dim\operatorname{Im} = n$ (rank–nullity).
- Injective and surjective agree with the ranks, including square, wide and tall matrices.
- `affine_solution` gives a correct support point and direction, and `None` exactly when $\operatorname{rk}(A) < \operatorname{rk}([A \mid b])$.
- `in_affine` accepts points of the subspace and rejects points just off it, including the "is $0$ in it?" case.
