# Orthonormal bases, complements and function inner products

Bases are matrices whose **columns** are the basis vectors. Wherever a function takes `A=None`, the inner product is
$\langle x, y\rangle = x^\top A y$, and `None` means the dot product ($A = I$).

## Your tasks (in `solution.py`)
1. `is_orthonormal(B, A=None, tol=1e-10)`: are the columns of $B$ orthonormal, i.e. $\langle b_i, b_j\rangle = 0$ for $i \ne j$ and $\langle b_i, b_i\rangle = 1$?
   In matrix form: $B^\top A B = I$. $B$ may have fewer columns than rows.
2. `onb_coordinates(B, x, A=None)`: the coordinates $\alpha_i = \langle x, b_i\rangle$ of $x$ in an orthonormal basis (no system solving).
3. `orthogonal_coordinates(B, x, A=None)`: the coordinates in an **orthogonal** basis, $\alpha_i = \langle x, b_i\rangle / \langle b_i, b_i\rangle$.
4. `normalize(B, A=None)`: divide each column by its length in the induced norm $\sqrt{\langle b_i, b_i\rangle}$.
5. `complement_basis(U, tol=1e-10)`: the columns of `U` span a subspace $U \subseteq \mathbf{R}^D$ (they may be dependent). Return a
   $D \times (D - \dim U)$ matrix whose columns are a basis of $U^\perp$ for the dot product. $U^\perp$ is the kernel of the matrix with the
   spanning vectors as **rows**, i.e. of `U.T`. Reuse your kernel code from exercise la06 (copy it in); don't use `np.linalg.svd`.
6. `function_inner(u, v, a, b, n=1000)`: approximate $\int_a^b u(x)v(x)\,dx$ with **Simpson's rule** on `n` (even) intervals of width
   $h = (b - a)/n$, with points $x_k = a + kh$:
   $$\int_a^b f \approx \frac h3\big(f(x_0) + 4f(x_1) + 2f(x_2) + 4f(x_3) + \cdots + 2f(x_{n-2}) + 4f(x_{n-1}) + f(x_n)\big).$$
   `u` and `v` are Python functions that accept NumPy arrays. Simpson's rule is exact for polynomials up to degree 3.

## How the tests check you
- Orthonormality is checked under the dot product and under other inner products; orthogonal-but-not-unit and
  unit-but-not-orthogonal sets are rejected, and tall matrices with orthonormal columns are accepted.
- Coordinates are checked by rebuilding $x = B\alpha$, for random orthonormal and orthogonal bases and other inner products.
- `normalize` must give unit vectors (in the given inner product) pointing the same way as the originals.
- `complement_basis` must return the right number of independent columns, all orthogonal to `U`, also when the spanning
  vectors are dependent, when $U = \{0\}$, and when $U$ is the whole space (then the answer has 0 columns).
- `function_inner` is compared with exact integrals: on $[-\pi, \pi]$ and on other intervals.
