# Transformation matrices and basis change

A linear map is fully described by where it sends a basis. Here you build that description and change it.
You may use `np.linalg.solve` and `np.linalg.inv` (the elimination itself was exercise la02).
Bases are matrices whose **columns** are the basis vectors.

## Your tasks (in `solution.py`)
1. `transformation_matrix(phi, n)`: `phi` is a Python function from $\mathbf{R}^n$ to some $\mathbf{R}^m$ that you are told is linear.
   Return its matrix with respect to the standard bases: column $j$ is $\Phi(e_j)$.
2. `coordinates(B, x)`: the coordinate vector $\alpha$ of $x$ with respect to the basis $B$, i.e. the solution of $B\alpha = x$.
3. `matrix_in_bases(A, S, T)`: $A$ is the matrix of $\Phi$ in the standard bases of $\mathbf{R}^n$ and $\mathbf{R}^m$. Return the matrix
   of $\Phi$ with respect to the new bases whose vectors are the columns of `S` (in $\mathbf{R}^n$) and `T` (in $\mathbf{R}^m$):
   $\tilde A = T^{-1} A S$. Check it: column $j$ must hold the $T$-coordinates of $\Phi(s_j)$.
4. `compose(A_psi, A_phi)`: the matrix of $\Psi \circ \Phi$ (first $\Phi$, then $\Psi$).
5. `looks_linear(phi, n, trials=20, seed=0)`: test $\Phi(\lambda x + \psi y) = \lambda\Phi(x) + \psi\Phi(y)$ on `trials` random
   choices of $x, y, \lambda, \psi$ (use `np.random.default_rng(seed)` and `np.allclose`). A passing test is evidence, not a proof;
   a single failure is a proof of non-linearity.

## How the tests check you
- Transformation matrices of random linear maps are recovered exactly, including non-square ones.
- `coordinates` satisfies $B\alpha = x$ for random bases.
- `matrix_in_bases` is checked column by column against its definition, not against the formula.
- `compose` matches applying the two maps one after the other.
- `looks_linear` accepts linear maps and rejects a translation, a squared entry, a product of entries, and a map that scales correctly but isn't additive.
