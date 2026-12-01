# Norm balls, ellipsoids and the second-order cone

NumPy only. Every function raises `ValueError` when its input doesn't define the object.

## Your tasks (in `solution.py`)
1. `norm_p(x, p)`: the $\ell_p$-norm $\|x\|_p = (|x_1|^p + \cdots + |x_n|^p)^{1/p}$ for $p \ge 1$, and
   $\|x\|_\infty = \max_i |x_i|$ when `p == np.inf`. Raise `ValueError` for $p < 1$: then the formula is not a norm.
2. `in_norm_ball(x, xc, r, p)`: is $\|x - x_c\|_p \le r$? Raise `ValueError` if $r \le 0$.
3. `ellipsoid_P(A)`: for a square nonsingular $A$, the matrix $P$ with
   $\{x_c + Au \mid \|u\|_2 \le 1\} = \{x \mid (x - x_c)^T P^{-1} (x - x_c) \le 1\}$. (You derived it in the lesson:
   $P = AA^T$.) Raise `ValueError` if $A$ is not square or is singular.
4. `semi_axes(P)`: for symmetric positive definite $P$, return `(lengths, directions)`: the semi-axis lengths
   $\sqrt{\lambda_i}$ sorted **largest first**, and a matrix whose column $i$ is a unit vector along semi-axis $i$
   (an eigenvector of $P$). Raise `ValueError` if $P$ is not symmetric or not positive definite.
5. `project_onto_ball(x0, xc, r)`: the point of $B(x_c, r) = \{x \mid \|x - x_c\|_2 \le r\}$ closest to $x_0$
   (Euclidean distance). A point inside stays put; a point outside moves straight toward the center until it reaches
   the boundary: $x_c + r\,\dfrac{x_0 - x_c}{\|x_0 - x_c\|_2}$.
6. `project_onto_soc(x, t)`: the point of the second-order cone $K = \{(y, s) \mid \|y\|_2 \le s\}$ closest to $(x, t)$.
   With $\sigma = \|x\|_2$ it is
   - $(x, t)$ itself if $\sigma \le t$ (already in $K$);
   - $(0, 0)$ if $\sigma \le -t$;
   - otherwise $\dfrac{\sigma + t}{2}\left(\dfrac{x}{\sigma},\ 1\right)$.

   Return a tuple `(y, s)`.

## How the tests check you
- Norms are compared with direct formulas on random vectors, and the unit balls' boundary points have norm 1.
- For `ellipsoid_P`, points $x_c + Au$ with $\|u\|_2 = 1$ must give $(x - x_c)^T P^{-1}(x - x_c) = 1$.
- For `semi_axes`, the points $x_c \pm \ell_i d_i$ must lie on the ellipsoid's boundary, and the directions must be orthonormal.
- The ball projection is in the ball, and no sampled ball point is closer.
- The SOC projection $p$ of $z = (x, t)$ is checked against the conditions that characterise it exactly:
  $p \in K$, $p - z \in K$, and $p^T (p - z) = 0$. (These hold because $K$ is a closed convex cone equal to its own
  dual cone; you'll meet dual cones later in chapter 2.)
