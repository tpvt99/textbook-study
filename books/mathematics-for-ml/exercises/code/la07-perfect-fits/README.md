# Lab part 1: many perfect fits

A linear model predicts $f(x) = x^\top w$. With training inputs as the **rows** of $X \in \mathbf{R}^{N \times D}$ and targets $y \in \mathbf{R}^N$,
a perfect fit is a solution of $Xw = y$. Use your own la04/la06 functions (copy them in) or NumPy's `np.linalg.matrix_rank`;
don't use `lstsq`, `pinv` or SciPy. All vectors are 1-D arrays; bases are matrices whose **columns** are the basis vectors.

## Your tasks (in `solution.py`)
1. `perfect_fits(X, y, tol=1e-10)`: all perfect fits as `(w0, K)`: one fit `w0` plus a basis `K` of $\ker(X)$, shape `(D, D - rank)`.
   Return `None` if no perfect fit exists.
2. `determined(X, x_new, tol=1e-10)`: do **all** perfect fits give the same prediction $x_{\text{new}}^\top w$? This holds exactly when
   $x_{\text{new}}$ is a combination of the training inputs (the rows of $X$). Test it with ranks: does adding $x_{\text{new}}$ as a row raise the rank?
3. `agreed_prediction(X, y, x_new, tol=1e-10)`: the prediction all perfect fits agree on, as a float; `None` if they don't agree
   or if there is no perfect fit.
4. `disagreeing_fits(X, y, x_new, tol=1e-10)`: when the prediction is **not** determined, return two perfect fits `(w_a, w_b)`
   whose predictions on `x_new` differ; otherwise (or without any perfect fit) return `None`.
   Hint: start from `w0` and move along a kernel basis vector `k` with $x_{\text{new}}^\top k \ne 0$; one always exists then.

## How the tests check you
- On random overparameterized data, `w0 + K c` fits perfectly for any `c`, and `K` has $D - \operatorname{rk}(X)$ independent columns.
- Inputs built from training rows are `determined` and every perfect fit agrees with `agreed_prediction`; random inputs are not.
- `disagreeing_fits` returns two genuine perfect fits whose predictions differ.
- Inconsistent data (no perfect fit) gives `None` everywhere it should.
