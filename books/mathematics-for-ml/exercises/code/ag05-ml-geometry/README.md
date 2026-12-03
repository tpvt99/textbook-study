# Regression, compression and similarity

Data matrices have one **row per data point**.

## Your tasks (in `solution.py`)
1. `design_matrix(t, degree)`: the $N \times (\text{degree} + 1)$ matrix with columns $1, t, t^2, \dots, t^{\text{degree}}$ (in that order) for the inputs $t_1, \dots, t_N$.
2. `fit_polynomial(t, y, degree)`: the least-squares weights $\hat w$ (constant term first), from the normal equation $X^\top X\hat w = X^\top y$
   with $X$ = `design_matrix(t, degree)`. Use `np.linalg.solve`, not `lstsq` or `pinv`.
3. `compress(X, b)`: project each row $x_i$ of `X` onto the line spanned by `b` (any nonzero length; normalize it first). Return `(codes, rec)`:
   the codes $\lambda_i = \hat b^\top x_i$ (shape `(N,)`) and the reconstructions $\lambda_i \hat b$ (shape `(N, D)`).
4. `reconstruction_error(X, b)`: $\sum_i \|x_i - \lambda_i \hat b\|^2$, a float.
5. `best_direction(X)`: for 2-D data (`X` is $N \times 2$), the unit vector $b$ with the **smallest** reconstruction error. By Pythagoras it maximizes
   $\sum_i (b^\top x_i)^2 = b^\top S b$ with $S = X^\top X = \begin{bmatrix} a & c \\ c & d \end{bmatrix}$. Writing $b = (\cos\varphi, \sin\varphi)$ and using double-angle formulas,
   $$b^\top S b = \tfrac{a + d}{2} + \tfrac{a - d}{2}\cos 2\varphi + c \sin 2\varphi ,$$
   which is largest when $(\cos 2\varphi, \sin 2\varphi)$ points along $(a - d, 2c)$, so $\varphi = \tfrac12\,\mathrm{atan2}(2c, a - d)$. (Either sign of $b$ is fine.)
6. `cosine_similarity(x, y)`: $x^\top y / (\|x\|\,\|y\|)$, a float.
7. `most_similar(q, D)`: the index of the row of `D` with the largest cosine similarity to `q` (an `int`).

## How the tests check you
- Polynomial fits are compared with an independent solver; residuals must be orthogonal to every column (so they sum to $0$), and exact data
  must be fitted exactly. Training error must never grow with the degree.
- Compression: codes, reconstructions and errors for known and random data; the length of `b` must not matter; kept + lost = total.
- `best_direction` must beat (or tie) every other direction on a fine grid, for random data.
- Similarity: known values, invariance to scaling, and rankings where cosine and distance disagree.
