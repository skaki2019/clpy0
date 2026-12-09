# LP.md — Implementation Prompts for Two LP Solvers

Two **self-contained implementation prompts**, one per solver. Each can be handed off on its
own to implement that solver. Both solvers share the same primal-dual interior-point core
(Nesterov–Todd direction, Mizuno–Todd–Ye and Mehrotra predictor-corrector, conservative step
sizes (narrow/wide central-path neighborhoods) with established convergence, sparse normal
equations solved with Cholesky-based linear solvers) and differ only in **initialization**:

- **Prompt 1 — `FeasibleIPM`:** starts from a *given* feasible (or near-feasible) point and
  iterates to optimality.
- **Prompt 2 — `EmbeddingIPM`:** no feasible start assumed; solves a *homogeneous self-dual
  (primal-dual) embedding* (Ye–Todd–Mizuno) to find a feasible point with duality gap $\mu>0$,
  then can continue to optimality or report infeasibility/unboundedness.

They compose as a two-phase pipeline: `EmbeddingIPM` finds a feasible point with $\mu>0$,
`FeasibleIPM` drives it to optimality. Each also works standalone.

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

## 1.2 Inputs (NumPy, `float64`, **no preprocessing**)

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
by structure: (a) $n_f=0$ → sparse Cholesky (CHOLMOD via `sksparse.cholmod`, fall back to
`splu`, then dense for small $m$); (b) $n_f>0$, small $m$ → assemble dense $M$, LAPACK
`?potrf` (`scipy.linalg.cho_factor`); (c) $n_f>0$, large $m$ → **product-form Cholesky**
(sparse Cholesky of the diagonal+sparse part, then rank-one updates $\theta_{f,j}f_j f_j^\top$
for the dense columns) or MINRES/CG with an implicit block-wise matvec. On non-positive pivot
or failure, add $\lambda I$ ($10^{-10}\le\lambda\le10^{-8}$, scaled by $\operatorname{tr}M$),
retry once; still failing → `numerical_error`.

## 1.5 Directions (`direction="mty"` or `"mehrotra"`)

**Mizuno–Todd–Ye (MTY)** — provably polynomial, the default. From $N_2(0.25)$:
1. predictor ($\sigma=0$); take the largest step $\alpha\le\alpha_{\max}$ staying in $N_2(0.5)$;
2. corrector ($\sigma=1$) at that point; step $\alpha=1$.

Each pair returns to $N_2(0.25)$ and cuts $\mu$ by $\ge1-\delta/\sqrt{n}$
($O(\sqrt n\log(1/\varepsilon))$ iterations). A **wide-neighborhood variant** (Sturm–Zhang
predictor-corrector) uses $N_{-\infty}(\gamma)$ in place of $N_2(\cdot)$: larger predictor
steps, same $O(\sqrt n\,L)$-type bound.

**Mehrotra predictor-corrector** — higher-order practical speed. Use a **provably convergent
safeguarded variant** (Salahi–Peng–Terlaky 2007), not the original boundary-step heuristic:
affine predictor; trial $\mu^{\text{aff}}$; $\sigma=(\mu^{\text{aff}}/\mu)^3$; corrector with
second-order term $r_c=\sigma\mu e-Xs\,e-\Delta X^{\text{aff}}\Delta s^{\text{aff}}\,e$; then a
**conservative** neighborhood step (§1.6) with a **safeguard** that keeps the iterate in the
chosen neighborhood (giving the step size a positive lower bound) — clip, or fall back to a
centering step, if it would leave. The classic $\approx0.9995$ boundary step is *not* used.
This variant has polynomial iteration complexity: $O(n^2\log(1/\varepsilon))$, reducible to
$O(n\log(1/\varepsilon))$ (Salahi–Peng–Terlaky), and $O(n^{3/2}\log(1/\varepsilon))$ via the
predictor-cut variant (Salahi–Terlaky 2008).

## 1.6 Neighborhoods and conservative step size

Let $\alpha_{\max}$ be the largest step keeping $x+\alpha\Delta x\ge0$ and
$s+\alpha\Delta s\ge0$. Maintain iterates in one of two central-path neighborhoods (selectable
via `neighborhood`):

- **Narrow** $N_2(\theta)=\{x>0,\ s>0:\ \|Xs\,e-\mu e\|_2\le\theta\mu\}$, $\theta\in(0,1)$.
- **Wide** $N_{-\infty}(\gamma)=\{x>0,\ s>0:\ x_i s_i\ge\gamma\mu\ \forall i\}$, $\gamma\in(0,1)$
  (Sturm & Zhang, 1995) — a one-sided lower bound only, so products may be arbitrarily large
  above $\mu$; the region extends "widely" around the central path.

Backtrack from $\alpha_{\max}$ (factor $0.5$) until the new point lies in the chosen
neighborhood. Narrow: MTY uses $N_2(0.25)\to N_2(0.5)\to N_2(0.25)$, Mehrotra uses $N_2(0.5)$.
Wide: both use $N_{-\infty}(\gamma)$ with e.g. $\gamma=0.5$ (or $0.1$). No aggressive boundary
steps — this keeps both variants inside a **theoretically convergent** regime. The wide
neighborhood admits larger predictor steps; Sturm & Zhang show a predictor-corrector method in
this region retains the $O(\sqrt n\,L)$-type iteration bound.

## 1.7 Stopping

Stop on any of: **optimal** ($\mu\le\varepsilon_{\text{opt}}$ and residuals
$\le\varepsilon_{\text{feas}}$, relative, defaults $10^{-8}$); **no progress** (no duality-gap
improvement for $k$ consecutive iterations, default $k=20$); **numerical error** (Cholesky
failure after regularization, or NaN/Inf); **iteration limit** (default `max_iter=100`).

## 1.8 API and output

```python
def feasible_ipm(A_diag, A_sparse, A_dense, b, c, x0, y0, s0, *,
                 direction="mty", neighborhood="narrow",
                 tol_opt=1e-8, tol_feas=1e-8,
                 max_iter=100, row0=0) -> IPMResult:
    ...
```
`IPMResult`: `x, y, s, mu, status`, `status ∈ {"optimal","no_progress","numerical_error",
"iter_limit"}`, iteration count, final residuals.

## 1.9 Acceptance tests

Correct $c^\top x$ on diagonal-only, sparse-only, dense-only, and mixed instances; both
directions converge; `mty` stays in the chosen neighborhood ($N_2(\cdot)$ or
$N_{-\infty}(\cdot)$) every iterate; both narrow and wide neighborhoods converge; the diagonal
block contributes only a diagonal term, the sparse block is factored sparsely, dense columns use
product-form Cholesky or dense LAPACK; stops on no-progress and on Cholesky failure; never emits
NaN or loops forever; no preprocessing anywhere.

---

# Prompt 2 — Implement `EmbeddingIPM` (homogeneous self-dual / primal-dual embedding)

Implement a **primal-dual embedding solver** that finds a feasible solution with a prescribed
duality gap $\mu>0$ (and can continue to optimality) **without any feasibility assumption**.

## 2.1 Problem and inputs

Same problem (P)/(D) and the same NumPy inputs as §1.1–1.2 (`b`, `c`, `A_diag`, `A_sparse`,
`A_dense`). **No** starting point is given.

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

## 2.3 Core iteration

Run the **same** IPM core as Prompt 1 (§1.3–1.6) on this enlarged, skew-symmetric problem: same
NT direction $\Theta=\operatorname{diag}(x/s)$, same sparsity-aware normal equations (the extra
$\tau,\theta,\kappa$ columns/rows are appended to $A,b,c$), same MTY/Mehrotra directions, same
conservative neighborhood step (narrow or wide, §1.6), same stopping (§1.7). The normal matrix
of the embedded problem is SPD under the same conditions.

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
                  direction="mty", neighborhood="narrow",
                  tol_opt=1e-8, tol_feas=1e-8,
                  max_iter=100, row0=0) -> EmbeddingResult:
    ...
```
`EmbeddingResult`: extracted `x, y, s, mu, tau, theta`, plus
`status ∈ {"feasible_point","optimal","primal_infeasible","dual_infeasible","no_progress",
"numerical_error","iter_limit"}`. With `target_mu` set, stop once the extracted point is
feasible to `tol_feas` with gap $\le$ `target_mu` — this is the "find a feasible point with
$\mu>0$" (Phase-I) mode. Provide `to_feasible_start()` that returns a valid $(x^0,y^0,s^0)$ for
`FeasibleIPM` (small residuals allowed; `FeasibleIPM` absorbs them).

## 2.6 Acceptance tests

Recovers a feasible point with $\mu>0$ from an arbitrary start; converges to optimality when run
to the end; reports infeasibility/unboundedness on infeasible instances; `mty` stays in the chosen
neighborhood ($N_2(\cdot)$ or $N_{-\infty}(\cdot)$); reuses the sparsity/linear-solver strategy
of §1.4; stops on no-progress and on Cholesky failure; no preprocessing.

---

# Shared reference (normative for both prompts)

- **Neighborhoods:** narrow $N_2(\theta)=\{x>0,\ s>0:\|Xs\,e-\mu e\|_2\le\theta\mu\}$,
  $\theta\in(0,1)$; wide $N_{-\infty}(\gamma)=\{x>0,\ s>0:\ x_i s_i\ge\gamma\mu\}$,
  $\gamma\in(0,1)$ (Sturm & Zhang, 1995). $\alpha_{\max}$ = largest step keeping
  $x+\alpha\Delta x\ge0$, $s+\alpha\Delta s\ge0$; backtrack by $0.5$ until in the chosen
  neighborhood.
- **Linear-solver strategy** (must be honored by both): sparse Cholesky (CHOLMOD via
  `sksparse.cholmod`) when $n_f=0$; dense LAPACK `?potrf` when $m$ small or $n_f$ large;
  product-form Cholesky (Goldfarb–Scheinberg) for the sparse+dense mix when $m$ is large —
  factor $\operatorname{diag}(A_{\text{diag}}^2\odot\theta_d)+A_s\Theta_sA_s^\top$, then apply
  rank-one updates for each dense column; regularize $\lambda I$ once on failure, else stop
  `numerical_error`.
- **Convergence:** conservative, neighborhood-based steps only; MTY retains its $O(\sqrt n)$
  polynomial bound in both narrow and wide neighborhoods (Sturm–Zhang); Mehrotra is used in its
  **safeguarded variant** (Salahi–Peng–Terlaky), which keeps iterates in the neighborhood and
  has polynomial complexity — never the unsafeguarded $\approx0.9995$ boundary-step heuristic.
- **No preprocessing** is performed anywhere in either pipeline.
