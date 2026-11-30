# Projections onto hyperplanes and halfspaces

Hyperplanes and halfspaces have closed-form Euclidean projections (book §8.1.1, p. 398):

$$
P_{\{a^Tx = b\}}(x_0) = x_0 + \frac{b - a^T x_0}{\|a\|_2^2}\, a,
\qquad
P_{\{a^Tx \le b\}}(x_0) =
\begin{cases}
x_0 + \dfrac{b - a^T x_0}{\|a\|_2^2}\, a & a^T x_0 > b,\\[4pt]
x_0 & a^T x_0 \le b.
\end{cases}
$$

## Your tasks (in `solution.py`, NumPy only)
1. `project_onto_hyperplane(a, b, x0)`: the formula above.
2. `project_onto_halfspace(a, b, x0)`: the formula above.
3. `distance_between_parallel(a, b1, b2)`: the distance between $\{x \mid a^T x = b_1\}$ and $\{x \mid a^T x = b_2\}$, which is $|b_1 - b_2| / \|a\|_2$.
4. `closer_halfspace(p, q)`: return `(c, d)` with $\{x \mid \|x - p\|_2 \le \|x - q\|_2\} = \{x \mid c^T x \le d\}$,
   using $c = q - p$ and $d = \tfrac12(\|q\|_2^2 - \|p\|_2^2)$.

Every function must raise `ValueError` when the problem isn't defined: `a` is the zero vector (no hyperplane), or
`p == q` in `closer_halfspace` (the set is all of $\mathbf{R}^n$, not a halfspace).

## How the tests check you
- The projection lands **on** the hyperplane ($a^T x = b$), and $x_0 - x$ is a multiple of $a$, so the move is along the normal.
- Projecting twice changes nothing.
- No sampled point of the hyperplane or halfspace is closer to $x_0$ than your projection.
- `closer_halfspace` agrees with directly comparing $\|x - p\|_2$ and $\|x - q\|_2$ on random points.
