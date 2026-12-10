# LP.md — Implementation Prompts for Two LP Solvers

Two **self-contained implementation prompts**, one per solver. Each can be handed off on its
own to implement that solver. Both solvers share the same primal-dual interior-point core
(Nesterov–Todd direction, Mizuno–Todd–Ye and Mehrotra predictor-corrector, sparse normal
equations solved with Cholesky-based direct solvers) and differ only in **initialization**:

- **Prompt 1 — `FeasibleIPM`:** starts from a *given* feasible (or near-feasible) point and
  iterates to optimality.
- **Prompt 2 — `EmbeddingIPM`:** no feasible start assumed; solves a *homogeneous self-dual
  (primal-dual) embedding* (Ye–Todd–Mizuno) to find a feasible point with duality gap $\mu>0$,
  then can continue to optimality or report infeasibility/unboundedness.

They compose as a two-phase pipeline: `EmbeddingIPM` finds a feasible point with $\mu>0$,
`FeasibleIPM` drives it to optimality. Each also works standalone.

Both solvers share three central-path **neighborhoods** — narrow $N_2(\theta)$,
$\infty$-norm $N_\infty(\theta)$, and wide $N_{-\infty}(\gamma)$ (default **wide**) — an
optional **aggressive** Mehrotra boundary step, and a shared **preprocessing** step (§P).

---

# §P Preprocessing (shared, `preprocess=True` by default)

Both solvers accept `preprocess=True` (default) and `rank_tol=1e-8`. When enabled, before
iterating:

1. **Normalize** $b$ and $c$ independently to $O(1)$: `b ← b/‖b‖∞`, `c ← c/‖c‖∞` (zero norms
   guarded). This is what keeps the HSD embedding off the $\tau\to0$ ray on badly-scaled data
   (e.g. dfl001, bnl1).
2. **Equilibrate** $A$ to unit max-norm: a few (6) sweeps of row then column scaling,
   `A ← diag(r)⁻¹A`, `b ← b/r` (rows), then `A ← A diag(c)⁻¹`, `c ← c/c` (columns), tracking
   the cumulative scales.
3. **Detect and drop dependent rows** (rank detection). A cheap CHOLMOD factorization of
   $AA^\top$ decides full row rank; if it fails, a rank-revealing QR (column-pivoted QR of the
   Gram matrix $AA^\top$) selects a maximal independent set of rows (relative tolerance
   `rank_tol`). A dependent row is dropped **only if** $b$ satisfies the same row-dependency;
   otherwise $Ax=b$ is linearly infeasible and $A$ is left intact so the embedding can produce
   its Farkas certificate. Dropped rows are re-expanded with `y_i = 0` in the output.

All scale factors are recorded so the returned `x, y, s`, `mu`, and residuals are mapped back
**exactly** to the original problem's coordinates; `FeasibleIPM` scales its starting point in.
Set `preprocess=False` to skip this entirely.

---

# Prompt 1 — Implement `FeasibleIPM` (given-start primal-dual IPM)

Implement a **primal-dual interior-point solver** for a standard-form linear program, starting
from a given point $(x^0, y^0, s^0)$ with $x^0>0$, $s^0>0$ (typically feasible; the algorithm
is an infeasible-start IPM and must also reduce small residuals to zero).

## 1.1 Problem

$$ \text{(P)}\ \min_{x}\ c^\top x \ \ \text{s.t.}\ A x=b,\ x\ge 0 ;\qquad
   \text{(D)}\ \max_{y,s}\ b^\top y \ \ \text{s.t.}\ A^\top y+s=c,\ s\ge 0 . $$

$A\in\mathbb{R}^{m\times n}$, $b\in\mathbb{R}^m$, $c\in\mathbb{R}^n$; $x,s\in\mathbb{R}^n$,
$y\in\mathbb{R}^m$. (Nonnegativity is on $x\ge0$, not on $b$.)

## 1.2 Inputs (NumPy, `float64`)

| Input | Type | Meaning |
|---|---|---|
| `b` | `np.ndarray` `(m,)` | right-hand side |
| `c` | `np.ndarray` `(n,)` | cost vector |
| `A_diag` | `np.ndarray` `(n_d,)` | diagonal block: column $j$ has `A_diag[j]` at row `row0+j` (`row0` optional, default 0) |
| `A_sparse` | `scipy.sparse.csr_matrix` `(m,n_s)` | sparse block (CSR) |
| `A_dense` | `np.ndarray` `(m,n_f)` | dense block |
| `x0, s0` | `np.ndarray` `(n,)` | start, $x^0>0$, $s^0>0$ |
| `y0` | `np.ndarray` `(m,)` | dual start |

Full matrix $A=[A_d\ |\ A_s\ |\ A_f]$, $n=n_d+n_s+n_f$; vectors $x,c,s$ split the same way.
Preprocessing (§P) is applied by default; `preprocess=False` disables it.

## 1.3 Core iteration (Nesterov–Todd direction)

Given $(x,y,s)$, $x>0$, $s>0$, centering $\sigma\in[0,1]$, and $\mu=\frac{x^\top s}{n}$, define

$$ r_p = b-Ax,\qquad r_d = c-A^\top y-s,\qquad r_c = \sigma\mu\,e - Xs\,e . $$

Solve the Newton system $A\Delta x=r_p$, $A^\top\Delta y+\Delta s=r_d$,
$S\Delta x+X\Delta s=r_c$ via the **normal equations**:

$$ \big(A\,\Theta\,A^\top\big)\Delta y = r_p + A\,\Theta\,r_d - A\,S^{-1}r_c,\qquad
   \Theta=\operatorname{diag}\!\big(\tfrac{x_i}{s_i}\big)>0, $$

then $\Delta s = r_d - A^\top\Delta y$ and $\Delta x = S^{-1}r_c - \Theta\,\Delta s$. For the
nonnegative orthant this $\Theta$ **is** the Nesterov–Todd direction.

- Affine (predictor): $\sigma=0\Rightarrow r_c=-Xs\,e$.
- Centering (corrector): $\sigma=1\Rightarrow r_c=\mu e-Xs\,e$.

## 1.4 Sparse normal matrix and linear solver

With $\Theta=\operatorname{diag}(\theta_d;\theta_s;\theta_f)$ split as the columns:

$$ M = A\,\Theta\,A^\top
     = \underbrace{\operatorname{diag}(A_{\text{diag}}^2\odot\theta_d)}_{\text{diagonal}}
     + \underbrace{A_s\,\Theta_s\,A_s^\top}_{\text{sparse}}
     + \underbrace{A_f\,\Theta_f\,A_f^\top}_{\text{dense, rank}\le n_f}. $$

$M$ is SPD if $A$ has full row rank. Solve $M\Delta y=\text{rhs}$ by direct **Cholesky**, chosen
by structure: (a) $n_f=0$ → sparse Cholesky (CHOLMOD via `sksparse.cholmod`); (b) $n_f>0$, small
$m$ → assemble dense $M$, LAPACK `?potrf` (`scipy.linalg.cho_factor`); (c) $n_f>0$, large $m$ →
**product-form Cholesky** (sparse Cholesky of the diagonal+sparse part, then rank-one updates
for the dense columns). When CHOLMOD reports a non-positive pivot, add $\lambda I$ and retry,
escalating $\lambda$ through $\{0,\ 10^{-12},\ 10^{-10},\ 10^{-8}\}\times\operatorname{mean}\,
\operatorname{diag}M$; `splu` is used only as a fallback when `sksparse` is *not installed*.
Still failing after the ladder → `numerical_error`.

## 1.5 Directions (`direction="mty"` or `"mehrotra"`)

**Mizuno–Todd–Ye (MTY)** — provably polynomial, the default. Predictor ($\sigma=0$) to the
neighborhood boundary, then a centering corrector ($\sigma=1$) that returns toward the central
path. $O(\sqrt n\log(1/\varepsilon))$ iterations; the wide-neighborhood (Sturm–Zhang) variant
keeps the same $O(\sqrt n\,L)$-type bound.

**Mehrotra predictor-corrector** — higher-order practical speed. Affine predictor; trial
$\mu^{\text{aff}}$; $\sigma=(\mu^{\text{aff}}/\mu)^3$; corrector with second-order term
$r_c=\sigma\mu e-Xs\,e-\Delta X^{\text{aff}}\Delta s^{\text{aff}}\,e$, reusing the factorization.

Two step-size rules:

- **Safeguarded** (default, `aggressive=False`): take a *conservative* neighborhood step (§1.6),
  with a fallback to a centering step if the direction would leave the neighborhood (Salahí–
  Peng–Terlaky). Polynomial iteration complexity.
- **Aggressive** (`aggressive=True`): use the classic boundary step
  $\alpha=0.9995\cdot\alpha_{\max}$ (for both the affine trial step and the final step) and no
  neighborhood enforcement. Fewer iterations (≈ SeDuMi speed) but **no polynomial worst-case
  guarantee**. `aggressive` is ignored for `direction="mty"`.

## 1.6 Neighborhoods and step size

Let $\alpha_{\max}$ be the largest step keeping $x+\alpha\Delta x\ge0$ and
$s+\alpha\Delta s\ge0$. Maintain iterates in one of three central-path neighborhoods (selectable
via `neighborhood`):

- **Narrow** $N_2(\theta)=\{x>0,\ s>0:\ \|Xs\,e-\mu e\|_2\le\theta\mu\}$, $\theta\in(0,1)$.
- **Inf** $N_\infty(\theta)=\{x>0,\ s>0:\ \|Xs\,e-\mu e\|_\infty\le\theta\mu\}$, i.e.
  $(1-\theta)\mu\le x_i s_i\le(1+\theta)\mu$ — a box around the central path.
- **Wide** $N_{-\infty}(\gamma)=\{x>0,\ s>0:\ x_i s_i\ge\gamma\mu\ \forall i\}$, $\gamma\in(0,1)$
  (Sturm & Zhang, 1995) — a one-sided lower bound only; the region extends "widely" around the
  central path. **This is the default** (`neighborhood="wide"`, $\gamma=0.5$).

For the safeguarded (non-aggressive) rule, backtrack from $\alpha_{\max}$ by factor $0.5$ until
the new point lies in the chosen neighborhood. Default neighborhood parameters:
`gamma=0.5, theta_pred=0.5, theta_corr=0.25`. The wide neighborhood admits much larger steps
than the narrow 2-norm one (which can force $\alpha\ll1$ and hence many iterations); the narrow
neighborhood is the more robust choice for rank-deficient / ill-conditioned problems.

## 1.7 Stopping

Stop on any of: **optimal** ($\mu\le\varepsilon_{\text{opt}}$ and residuals
$\le\varepsilon_{\text{feas}}$, defaults $10^{-8}$; after preprocessing $b,c$ are $O(1)$ so
absolute tolerances act as relative ones); **no progress** (no duality-gap improvement for
$k$ consecutive iterations, default $k=20$); **numerical error** (factorization failure after
the regularization ladder, or NaN/Inf); **iteration limit** (default `max_iter=500`). A
*numerically-optimal* escape: if a step fails but the gap is already at tolerance and the
residuals are within a modest floor (`max(tol_feas, 1e-6)`), report `optimal` rather than
`numerical_error` (ill-conditioned tails such as dfl001 cannot reach `1e-8`).

## 1.8 API and output

```python
def feasible_ipm(A_diag, A_sparse, A_dense, b, c, x0, y0, s0, *,
                 direction="mty", neighborhood="wide",
                 tol_opt=1e-8, tol_feas=1e-8,
                 max_iter=500, row0=0,
                 gamma=0.5, theta_pred=0.5, theta_corr=0.25, no_progress_k=20,
                 preprocess=True, rank_tol=1e-8, verbose=False,
                 aggressive=False) -> IPMResult:
    ...
```
`IPMResult`: `x, y, s, mu, status`, `status ∈ {"optimal","no_progress","numerical_error",
"iter_limit"}`, iteration count, final residuals (all in original coordinates). With
`verbose=True`, print a SeDuMi-style table — `it : b'y  gap  rate  p_feas  d_feas` — one line
per iteration, in original coordinates.

## 1.9 Acceptance tests

Correct $c^\top x$ on diagonal-only, sparse-only, dense-only, and mixed instances; both
directions converge; the iterate stays in the chosen neighborhood (narrow $N_2$, inf $N_\infty$,
or wide $N_{-\infty}$) every (safeguarded) iterate; all three neighborhoods converge; the
diagonal block contributes only a diagonal term, the sparse block is factored sparsely, dense
columns use product-form Cholesky or dense LAPACK; preprocessing recovers exact
original-coordinate results; dependent-row removal makes the normal matrix SPD on rank-deficient
data; stops on no-progress and on factorization failure; never emits NaN or loops forever.

---

# Prompt 2 — Implement `EmbeddingIPM` (homogeneous self-dual / primal-dual embedding)

Implement a **primal-dual embedding solver** that finds a feasible solution with a prescribed
duality gap $\mu>0$ (and can continue to optimality) **without any feasibility assumption**.

## 2.1 Problem and inputs

Same problem (P)/(D) and the same NumPy inputs as §1.1–1.2 (`b`, `c`, `A_diag`, `A_sparse`,
`A_dense`). **No** starting point is given. Preprocessing (§P) is applied by default.

## 2.2 Homogeneous self-dual embedding (Ye–Todd–Mizuno)

Pick any $x^0>0$, $s^0>0$, $y^0$; set $\tau^0=\theta^0=\kappa^0=1$; define
$$ r_p = b\tau^0 - Ax^0,\qquad r_d = c\tau^0 - A^\top y^0 - s^0,\qquad
   r_g = c^\top x^0 - b^\top y^0 + \kappa^0,\qquad \nu = (x^0)^\top s^0 + \tau^0\kappa^0 . $$
Solve, over $x\in\mathbb{R}^n$, $y\in\mathbb{R}^m$, $\tau,\theta\in\mathbb{R}$,
$s\in\mathbb{R}^n$, $\kappa\in\mathbb{R}$:

$$ \begin{aligned}
A x - b\tau + r_p\,\theta &= 0, \\
A^\top y - c\tau + s + r_d\,\theta &= 0, \\
b^\top y - c^\top x + r_g\,\theta - \kappa &= 0, \\
x^\top s + \tau\kappa &= \nu\,\theta,
\end{aligned} \qquad x\ge0,\ \tau\ge0,\ s\ge0,\ \kappa\ge0,\qquad \min\ \nu\,\theta . $$

The system is **self-dual**, and $(x^0,y^0,s^0,\tau^0,\theta^0,\kappa^0)$ is an interior
**feasible starting point by construction** (the residuals absorb any infeasibility).
Complementarity pairs: $(x,s)$ and $(\tau,\kappa)$, with
$\mu_{\text{hsd}}=(x^\top s+\tau\kappa)/(n+1)$.

## 2.3 Core iteration (reduced normal equations)

Run the **same** MTY/Mehrotra directions, neighborhoods, and stopping as Prompt 1, but the
Newton step is computed by **reducing to the normal equations** rather than factoring the full
$(2n+m+3)$ augmented system.

The full Newton system (columns $[x,\ y,\ \tau,\ \theta,\ s,\ \kappa]$) is

$$ \begin{aligned}
A\,dx - b\,d\tau + r_p\,d\theta &= -r_1,\\
A^\top dy - c\,d\tau + ds + r_d\,d\theta &= -r_2,\\
-c^\top dx + b^\top dy + r_g\,d\theta - d\kappa &= -r_3,\\
s^\top dx + \kappa\,d\tau + x^\top ds + \tau\,d\kappa - \nu\,d\theta &= -r_4,\\
S\,dx + X\,ds &= r_{cx},\qquad \kappa\,d\tau + \tau\,d\kappa = r_{ct},
\end{aligned} $$

where $r_{cx}, r_{ct}$ are the complementarity targets. Reduce it as follows:

1. **$d\theta$ decouples** (self-duality): $d\theta = (e^\top r_{cx} + r_{ct} + r_4)/\nu$.
2. Eliminate $ds = X^{-1}(r_{cx}-S\,dx)$, $d\kappa = (r_{ct}-\kappa\,d\tau)/\tau$, and
   $dx = \Theta\,(A^\top dy - c\,d\tau + r_d\,d\theta + X^{-1}r_{cx} + r_2)$ with
   $\Theta=\operatorname{diag}(x/s)$.  (Here $r_d$ is the fixed constant from §2.2, while
   $r_1,\dots,r_4$ are the current residuals of the four embedding equations, kept $\approx0$.)
3. This leaves a $2\times2$ block system in $(dy, d\tau)$:

$$ \begin{bmatrix} M & \alpha \\ \beta^\top & \delta \end{bmatrix}
   \begin{bmatrix} dy \\ d\tau \end{bmatrix} = \begin{bmatrix} r_y \\ r_t \end{bmatrix},
   \qquad
   M = A\Theta A^\top,\ \ \alpha = -(A\Theta c + b),\ \ \beta = b - A\Theta c,\ \
   \delta = c^\top\Theta c + \kappa/\tau . $$

   Solve by a **Schur complement on $M$** (one sparse-Cholesky factorization, two solves):
   $u = M^{-1}\alpha$, $v = M^{-1}r_y$, $\sigma = \delta - \beta^\top u$,
   $d\tau = (r_t - \beta^\top v)/\sigma$, $dy = v - d\tau\,u$. Guard $\sigma$ against
   catastrophic cancellation ($\sigma$ is a sum of nonnegative terms; clamp a near-zero
   computed value to a small floor).
4. Back-substitute $dx$, $ds$, $d\kappa$.

`M` is the same sparse SPD normal matrix as §1.4, handled by the same solver (CHOLMOD +
regularization ladder), so the embedding reuses the entire sparsity strategy.

## 2.4 Extraction

When $\tau$ is bounded away from $0$: return
$$ x^* = x/\tau,\qquad y^* = y/\tau,\qquad s^* = s/\tau,\qquad
   \mu = \frac{(x/\tau)^\top(s/\tau)}{n} = \frac{x^\top s}{\tau^2 n} . $$
These satisfy $A(x/\tau)=b$ and $A^\top(y/\tau)+s/\tau=c$ up to residual $O(\theta/\tau)$
(exact as $\theta\to0$). When $\tau\to0$ with $\theta\to0$: return a **Farkas
infeasibility/unboundedness certificate** — primal infeasible if $b^\top y>0$ (a dual ray),
dual infeasible/primal unbounded if $c^\top x<0$ (a primal ray).

## 2.5 API and output

```python
def embedding_ipm(A_diag, A_sparse, A_dense, b, c, *,
                  target_mu=None,        # stop early once duality gap <= target_mu (mu > 0)
                  direction="mty", neighborhood="wide",
                  tol_opt=1e-8, tol_feas=1e-8,
                  max_iter=500, row0=0,
                  gamma=0.5, theta_pred=0.5, theta_corr=0.25, no_progress_k=20,
                  preprocess=True, rank_tol=1e-8, verbose=False,
                  aggressive=False) -> EmbeddingResult:
    ...
```
`EmbeddingResult`: extracted `x, y, s, mu, tau, theta`, plus
`status ∈ {"feasible_point","optimal","primal_infeasible","dual_infeasible","no_progress",
"numerical_error","iter_limit"}`, all in original coordinates. With `target_mu` set, stop once
the extracted point is feasible to `tol_feas` with gap $\le$ `target_mu` — the "find a feasible
point with $\mu>0$" (Phase-I) mode. Provide `to_feasible_start()` that returns a valid
$(x^0,y^0,s^0)$ for `FeasibleIPM` (small residuals allowed; `FeasibleIPM` absorbs them).
`verbose=True` prints the same SeDuMi-style per-iteration table as §1.8.

## 2.6 Acceptance tests

Recovers a feasible point with $\mu>0$ from an arbitrary start; converges to optimality when run
to the end; reports infeasibility/unboundedness on infeasible instances; the reduced Newton step
matches the full-system solve to ~1e-13 on well-posed problems; reuses the §1.4 linear-solver
strategy (CHOLMOD + regularization ladder); preprocessing recovers exact original-coordinate
results and makes the normal matrix SPD on rank-deficient data; stops on no-progress and on
factorization failure; never emits NaN or loops forever.

---

# Shared reference (normative for both prompts)

- **Neighborhoods:** narrow $N_2(\theta)=\{x>0,\ s>0:\|Xs\,e-\mu e\|_2\le\theta\mu\}$;
  inf $N_\infty(\theta)=\{x>0,\ s>0:\|Xs\,e-\mu e\|_\infty\le\theta\mu\}$;
  wide $N_{-\infty}(\gamma)=\{x>0,\ s>0:\ x_i s_i\ge\gamma\mu\}$ (Sturm & Zhang, 1995).
  $\alpha_{\max}$ = largest step keeping $x+\alpha\Delta x\ge0$, $s+\alpha\Delta s\ge0$;
  backtrack by $0.5$ until in the chosen neighborhood (safeguarded rule only). Default:
  `neighborhood="wide"`, `gamma=0.5`, `theta_pred=0.5`, `theta_corr=0.25`.
- **Linear-solver strategy** (must be honored by both): sparse Cholesky (CHOLMOD via
  `sksparse.cholmod`) when $n_f=0$; dense LAPACK `?potrf` when $m$ small or $n_f$ large;
  product-form Cholesky (Goldfarb–Scheinberg) for the sparse+dense mix when $m$ is large —
  factor $\operatorname{diag}(A_{\text{diag}}^2\odot\theta_d)+A_s\Theta_sA_s^\top$, then apply
  rank-one updates for each dense column. On a non-positive pivot, regularize with the
  $\lambda I$ ladder $\{0,10^{-12},10^{-10},10^{-8}\}\times\operatorname{mean}\operatorname{diag}
  M$; `splu` only when CHOLMOD is unavailable; else stop `numerical_error`.
- **Convergence:** the safeguarded (default) rule is conservative and neighborhood-based — MTY
  keeps its $O(\sqrt n)$ bound in all three neighborhoods, and Mehrotra (Salahí–Peng–Terlaky)
  is polynomial. The optional `aggressive=True` Mehrotra boundary step
  ($\alpha=0.9995\,\alpha_{\max}$) is a **practical-speed** mode with no polynomial guarantee;
  it is off by default.
- **Preprocessing:** normalization ($b,c$ to $O(1)$), equilibration ($A$ to unit max-norm), and
  tolerance-based dependent-row removal (rank-revealing QR of $AA^\top$, `rank_tol=1e-8`, with a
  $b$-consistency check) are performed by default; `preprocess=False` disables them.
