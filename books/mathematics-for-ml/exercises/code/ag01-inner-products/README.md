# Inner products, lengths and angles

Every inner product on $\mathbf{R}^n$ is $\langle x, y\rangle = x^\top A y$ for a symmetric, positive definite $A$. Here you build the
geometry that comes out of it. Wherever a function takes `A=None`, `None` means the dot product ($A = I$).
Use NumPy, but not `np.linalg.norm`: computing lengths yourself is the point.

## Your tasks (in `solution.py`)
1. `inner(x, y, A=None)`: $x^\top A y$.
2. `norm(x, A=None)`: the induced norm $\sqrt{\langle x, x\rangle}$.
3. `norm1(x)`: the Manhattan norm $\sum_i |x_i|$.
4. `distance(x, y, A=None)`: $\|x - y\|$ in the induced norm.
5. `angle(x, y, A=None)`: the angle $\omega \in [0, \pi]$ **in radians**, from $\cos\omega = \langle x, y\rangle / (\|x\|\,\|y\|)$.
   Rounding can push the quotient slightly outside $[-1, 1]$ (for parallel vectors, say), and `np.arccos` then returns `nan`.
   Clip it into $[-1, 1]$ first.
6. `is_inner_product_matrix(A, tol=1e-10)`: does $x^\top A y$ define an inner product? $A$ must be square and symmetric
   (up to `tol`) and positive definite. Test positive definiteness with this fact: **a symmetric matrix is positive definite exactly
   when Gaussian elimination without row swaps produces $n$ pivots that are all positive.** Stop with `False` as soon as a pivot
   is $\le$ `tol`.
7. `is_orthogonal_matrix(Q, tol=1e-10)`: is $Q$ square with $Q^\top Q = I$ (up to `tol`)?

## How the tests check you
- Known values, including the numbers from the lesson.
- `angle` returns exactly $0$ and $\pi$ for parallel and opposite vectors (no `nan`), and works in radians.
- `distance` is symmetric and equals the induced norm of $x - y$ for random positive definite $A$.
- `is_inner_product_matrix` is compared with the truth on random symmetric matrices, and must reject: a non-symmetric matrix
  whose $x^\top A x$ is always positive, a symmetric matrix with a positive diagonal that is not positive definite, a positive
  semidefinite matrix that is singular, and a non-square matrix.
- `is_orthogonal_matrix` accepts rotations, reflections, permutations and random orthogonal matrices, and rejects a matrix
  whose columns are orthogonal but not unit length, and a tall matrix with orthonormal columns (not square).
