# Matrices by hand, then by NumPy

NumPy multiplies matrices with `A @ B`. Here you write those operations yourself from their definitions, so the
formulas stop being magic. Use loops and indexing, **not** `@`, `np.dot`, `np.matmul`, `.T`, `np.linalg.inv` or
`np.linalg.solve` (the tests compare your results with those).

## Your tasks (in `solution.py`)
1. `matmul(A, B)`: the product $C = AB$ with $c_{ij} = \sum_{l} a_{il}\, b_{lj}$. Raise `ValueError` if the
   neighbouring dimensions don't match (`A.shape[1] != B.shape[0]`).
2. `matvec_columns(A, x)`: $Ax$ computed as a **combination of the columns** of $A$: $x_1 a_1 + \cdots + x_n a_n$,
   where $a_j$ is column $j$. Raise `ValueError` if `len(x) != A.shape[1]`.
3. `transpose(A)`: the matrix $B$ with $b_{ij} = a_{ji}$.
4. `inverse_2x2(A)`: for $A = \begin{bmatrix} a & b \\ c & d \end{bmatrix}$,
   $A^{-1} = \dfrac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$. Raise `ValueError` when
   $|ad - bc| \le 10^{-12}$ (no inverse) or when `A` isn't $2 \times 2$.
5. `classify_2x2(A, b)`: for two equations in two unknowns, return `"one"`, `"none"` or `"infinite"`, the number
   of solutions of $Ax = b$.
   - If $ad - bc \ne 0$ there is exactly one solution.
   - Otherwise compare `np.linalg.matrix_rank(A)` with `np.linalg.matrix_rank` of the augmented matrix
     $[A \mid b]$ (`np.column_stack([A, b])`). Rank counts independent rows; you'll meet it properly in §2.6. If adding
     $b$ raises the rank, the equations contradict each other (`"none"`); if not, there are infinitely many solutions.

## How the tests check you
- `matmul`, `matvec_columns` and `transpose` are compared with NumPy on random matrices of many shapes.
- `inverse_2x2(A) @ A` and `A @ inverse_2x2(A)` must both be the identity.
- `classify_2x2` is checked on systems built to have each outcome, including the all-zero matrix.
