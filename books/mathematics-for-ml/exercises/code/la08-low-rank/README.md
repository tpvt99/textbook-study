# Lab part 2: low-rank updates

Fine-tuning with a low-rank update replaces a weight matrix $W \in \mathbf{R}^{m \times n}$ by $W + \Delta W$ with $\Delta W = BA$, where
$B \in \mathbf{R}^{m \times r}$ and $A \in \mathbf{R}^{r \times n}$ are learned and $r$ is small. Use your la04/la06 functions or `np.linalg.matrix_rank`;
don't use SciPy, `lstsq` or `pinv`. Bases are matrices whose **columns** are the basis vectors.

## Your tasks (in `solution.py`)
1. `param_counts(m, n, r)`: `(full, low_rank)`: the number of entries of $W$, and of $B$ and $A$ together.
2. `update(B, A)`: the matrix $\Delta W = BA$.
3. `changed_outputs_basis(B, A, tol=1e-10)`: a basis of $\operatorname{Im}(\Delta W)$: every change $\Delta W x$ to an output lies in this
   subspace. Careful: the columns of `B` span it, but they need not be independent.
4. `untouched_inputs_basis(B, A, tol=1e-10)`: a basis of $\ker(\Delta W)$, the inputs whose output doesn't change at all.
   Careful: this contains $\ker(A)$ but can be bigger.
5. `can_change(B, A, v, tol=1e-10)`: can the update move an output in the direction $v$, i.e. is $v \in \operatorname{Im}(\Delta W)$?

## How the tests check you
- Parameter counts are exact integers.
- For random $B, A$ of rank $r$: the bases have $\operatorname{rk}(\Delta W)$ and $n - \operatorname{rk}(\Delta W)$ independent columns (rank–nullity),
  the image is the span of $B$'s columns, and $\ker(A) \subseteq \ker(\Delta W)$.
- A degenerate $B$ (dependent or zero columns) checks the two "careful" notes.
- `can_change` accepts $B c$ and rejects directions outside the image.
