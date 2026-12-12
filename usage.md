# Using `lp_solver.py`

Two primal-dual interior-point solvers for a standard-form linear program,

$$\min_x\ c^\top x \quad\text{s.t.}\quad Ax=b,\ x\ge0,$$

and its dual $\max_{y,s}\ b^\top y$ s.t. $A^\top y+s=c$, $s\ge0$, plus a layered
path-following solver for the LP with weighted log terms in the objective.

| function | what it does | starting point |
|---|---|---|
| `embedding_ipm` | homogeneous self-dual embedding (Ye–Todd–Mizuno); finds a feasible point or an optimal point, and certifies infeasibility/unboundedness | not needed |
| `feasible_ipm` | given-start predictor-corrector IPM; drives a (near-)feasible point to optimality | required (`x0, y0, s0`) |
| `logdet_ipm` | LP with log terms in the objective, $\min c^\top x-\sum_j d_j\log x_j$ s.t. $Ax=b$, $x\ge0$, by the layered long-step algorithm of Tsuchiya–Xia (2007) | not needed |

The two compose as a two-phase pipeline (§ below). Each also works standalone.

---

## Log-det LP: `logdet_ipm`

Solves the LP with weighted log terms in the objective,

$$\min_x\ c^\top x - \sum_{j} d_j\log x_j \quad\text{s.t.}\quad Ax=b,\ x\ge0,$$

the LP specialization ($N_i=1$, NT direction) of the weighted determinant
maximization problem, by the layered long-step path-following algorithm of
Tsuchiya & Xia (2007). `d` (length `n`) is the log-term weight vector aligned
with `x`/`c`: `d_j > 0` means coordinate `j` carries $d_j\log x_j$, is kept
strictly interior, and satisfies $x_js_j=d_j$ at the optimum (KKT); `d_j = 0`
means an ordinary LP coordinate with $x_js_j=0$. `d >= 0` is required (a
negative weight makes the objective nonconvex — `ValueError`); `d == 0`
reduces to the plain LP and runs the existing `embedding_ipm` → `feasible_ipm`
pipeline, so `logdet_ipm` is a drop-in for LP as well.

The algorithm runs in three phases:

1. **Phase I** — the HSD embedding finds a feasible point; since it only
   certifies feasibility near optimality, the point is then climbed back up
   the ordinary central path to $\mu=\hat c^1(1+\texttt{phase1\_margin})$,
   strictly above the largest weight.
2. **Phase II-a** — layer descent: target-following along the extended central
   path through the waypoints $\hat c^1-\delta,\ \hat c^2-\delta,\ \ldots$,
   one per *distinct* positive weight value (equal weights form one group and
   one layer), fixing one weight group per layer.
3. **Phase II-b** — the final region: a standard LP long-step IPM on the
   unweighted coordinates with the weighted ones kept at complementarity
   $d_j$. No polishing/crossover (the optimum is interior on every weighted
   coordinate). When *every* coordinate is weighted (pure log-det) the final
   region has zero width and the last group is fixed exactly at the boundary
   $\hat c^D$.

All returned quantities are in the original problem's coordinates.

```python
from lp_solver import logdet_ipm

d = np.zeros(n)          # log weights: d_j > 0 on the coordinates with log terms
d[[0, 2, 5]] = [2.0, 1.0, 0.5]
r = logdet_ipm(None, A_sparse, None, b, c, d)
assert r.status == "optimal"
print("objective:", r.objective)    # c^T x - sum(d * log x)
print("gap:", r.gap)                # x^T s - sum(d)
```

`logdet_ipm(...) -> LogdetResult` with fields:

| field | meaning |
|---|---|
| `x, y, s` | primal/dual solution (`None` when infeasible); $x>0$ on the weighted coordinates, $s_j=d_j/x_j$ there |
| `mu` | final extended normalized gap (its region's Eq (7) value, original coordinates) |
| `gap` | complementarity gap $x^\top s - \sum d$ |
| `objective` | $c^\top x - \sum_j d_j\log x_j$ |
| `status` | `"optimal"`, `"primal_infeasible"`, `"dual_infeasible"`, `"no_progress"`, `"numerical_error"`, `"iter_limit"` |
| `iterations` | Phase II iterations |
| `phase1_iterations` | embedding + ascent iterations |
| `fixed_count` | $\lvert LD^d\rvert$ of the final iterate (weights "passed") |
| `primal_res`, `dual_res` | raw residuals in original coordinates |
| `primal_rel`, `dual_rel` | DIMACS-style scaled residuals |
| `gap_rel` | $\texttt{gap}/(1+\lvert c^\top x\rvert+\lvert b^\top y\rvert+\sum d)$ |
| `mu_path` | the recovered extended gap after every Phase II step (plus the start), for tests of the layer crossing |

Parameters (on top of the usual `tol_opt, tol_feas, max_iter, row0,
preprocess, rank_tol, verbose`):

| parameter | default | meaning |
|---|---|---|
| `neighborhood` | `"wide"` | `"wide"` ($\mathcal N_{-\infty}$ with `beta`, the paper's long-step default) or `"narrow"` ($\mathcal N_2$ with `theta`) |
| `beta` | `0.5` | wide-neighborhood width (one-sided bounds $x_js_j\ge d_j-\beta\mu$, $\ge(1-\beta)\mu$) |
| `theta` | `0.25` | narrow-neighborhood width ($\lVert xs-t\rVert_2\le\theta\mu$) |
| `sigma_min` | `0.1` | centering floor in $\sigma=\operatorname{clip}(\mu_{\text{target}}/\mu, \sigma_{\min}, 1)$; the narrow neighborhood uses an internal floor of `0.5` (a 2-norm ball cannot absorb $\sigma=0.1$ long steps) |
| `phase1_margin` | `0.5` | Phase I climbs to $\mu=\hat c^1(1+\texttt{phase1\_margin})$ |
| `layer_delta` | `0.1` | layer waypoints are $\hat c^d-\delta$ with $\delta=\texttt{layer\_delta}\cdot\min_d(\hat c^d-\hat c^{d+1})$ |
| `no_progress_k` | `20` | stall iterations before `"no_progress"` |

**Notes.** With `preprocess=True` (default) the solver works in the normalized/
equilibrated coordinates and the weights interact with scaling as
$d_{\text{sc}}=d/(b_{\text{norm}}\,c_{\text{norm}})$ — the scaled problem's KKT
$x_js_j=d_{\text{sc},j}$ recovers to $x_j^{\text{orig}}s_j^{\text{orig}}=d_j$
exactly. The extended central path is piecewise: for $\mu>\hat c^1$ it is the
ordinary LP central path; as $\mu$ descends through the sorted distinct weights
the coordinates are fixed one group at a time, and once fixed their
complementarity stays at $d_j$ forever. The optimality condition is
$x_js_j=d_j$ on the weighted coordinates and $x_js_j=0$ elsewhere, with the
primal-dual gap $x^\top s-\sum_j d_j(1+\log x_js_j)\to0$.

---

## Requirements

- Python 3, `numpy`, `scipy`.
- **Optional but recommended:** `scikit-sparse` (`sksparse.cholmod`) for fast sparse
  Cholesky. Without it the solver falls back to SuperLU (`scipy.sparse.linalg.splu`), which is
  correct but noticeably slower on large problems.

```bash
pip install numpy scipy scikit-sparse
```

---

## Problem data: the column-partitioned `A`

`A` is supplied pre-split by column type: `A = [A_diag | A_sparse | A_dense]`, with
`n = n_d + n_s + n_f`. Vectors `x`, `c`, `s` are ordered the same way.

| arg | type | meaning |
|---|---|---|
| `b` | `np.ndarray` `(m,)` | right-hand side |
| `c` | `np.ndarray` `(n,)` | cost vector |
| `A_diag` | `np.ndarray` `(n_d,)` | diagonal block: column `j` has `A_diag[j]` at row `row0+j` |
| `A_sparse` | `scipy.sparse.csr_matrix` `(m, n_s)` | sparse block |
| `A_dense` | `np.ndarray` `(m, n_f)` | dense block |
| `row0` | `int` | row offset of the diagonal block (default `0`) |

Pass `None` for any empty block. (`A_dense` may also be a 1-D array for a single dense column.)

### Example

```python
import numpy as np
from scipy import sparse

b = np.array([1.0, 2.0])
c = np.array([-1.0, -2.0, 0.0])
A_sparse = sparse.csr_matrix([[1.0, 0.0, 1.0],
                              [0.0, 1.0, 1.0]])          # (2, 3)

# A = [A_diag | A_sparse | A_dense] — here everything is in the sparse block,
# so A_diag=A_dense=None.
```

There is also a convenience class, `LPData(b, c, A_diag, A_sparse, A_dense, row0=0)`, which
reassembles the full `A` (`full_sparse()`) and provides `A_matvec` / `AT_matvec`.

---

## Quick start

```python
from lp_solver import embedding_ipm

r = embedding_ipm(None, A_sparse, None, b, c)

print(r.status)                 # "optimal"
print(r.x, r.y, r.s)            # primal/dual solution
print("objective:", float(c @ r.x))
```

---

## Return values

`embedding_ipm(...) -> EmbeddingResult` with fields:

| field | meaning |
|---|---|
| `x, y, s` | extracted solution (`x = x/τ`); `None` when infeasible/unbounded |
| `mu` | duality gap of the extracted point |
| `status` | `"feasible_point"`, `"optimal"`, `"primal_infeasible"`, `"dual_infeasible"`, `"no_progress"`, `"numerical_error"`, `"iter_limit"` |
| `tau`, `theta` | embedding scalars |
| `iterations` | iterations taken |
| `primal_res`, `dual_res` | residuals (`‖b−Ax‖`, `‖c−Aᵀy−s‖`) |
| `primal_rel`, `dual_rel`, `gap_rel` | DIMACS-style residuals relative to the data scale (meaningful on badly-scaled problems) |
| `polished` | `True` when the point was crossed over to a vertex by basis identification |
| `to_feasible_start()` | returns `(x0, y0, s0)` usable by `feasible_ipm` (only for `feasible_point`/`optimal`) |

`feasible_ipm(...) -> IPMResult` with fields `x, y, s, mu, status, iterations, primal_res,
dual_res, primal_rel, dual_rel, gap_rel, polished`, where `status ∈ {"optimal",
"no_progress", "numerical_error", "iter_limit"}`.

### Status codes

| status | meaning |
|---|---|
| `optimal` | duality gap and residuals within tolerance |
| `feasible_point` | embedding only: found a feasible point with gap ≤ `target_mu` (Phase I) |
| `primal_infeasible` | embedding only: a Farkas dual ray proves the primal is infeasible |
| `dual_infeasible` | embedding only: a Farkas primal ray proves the dual is infeasible (primal unbounded) |
| `no_progress` | duality gap stopped improving for `no_progress_k` iterations |
| `numerical_error` | factorization failed after regularization, or NaN/Inf |
| `iter_limit` | reached `max_iter` |

---

## Common patterns

### 1. Solve from scratch (no feasible start)

```python
r = embedding_ipm(None, A_sparse, None, b, c)
assert r.status == "optimal"
x, y, s = r.x, r.y, r.s
```

### 2. Solve from a given feasible start

```python
r = feasible_ipm(None, A_sparse, None, b, c, x0, y0, s0)
assert r.status == "optimal"
```

### 3. Two-phase pipeline (embedding → feasible start → optimal)

```python
from lp_solver import embedding_ipm, feasible_ipm

# Phase I: find a feasible point with duality gap <= 1.0
e = embedding_ipm(None, A_sparse, None, b, c, target_mu=1.0)
assert e.status == "feasible_point"
x0, y0, s0 = e.to_feasible_start()

# Phase II: drive it to optimality
r = feasible_ipm(None, A_sparse, None, b, c, x0, y0, s0)
assert r.status == "optimal"
print("optimal value:", float(c @ r.x))
```

### 4. Phase I only (find a feasible point, stop early)

```python
e = embedding_ipm(None, A_sparse, None, b, c, target_mu=1.0)
print(e.status)   # "feasible_point"
```

### 5. Detect infeasibility / unboundedness

```python
e = embedding_ipm(None, A_sparse, None, b, c)
if e.status == "primal_infeasible":
    print("no primal solution exists; dual ray is", e.y)
elif e.status == "dual_infeasible":
    print("primal is unbounded; primal ray is", e.x)
```

### 6. Per-iteration progress (SeDuMi style)

```python
r = embedding_ipm(None, A_sparse, None, b, c, verbose=True)
```

prints a table `it : b'y  gap  rate  p_feas  d_feas`, one line per iteration, in the original
problem's coordinates.

---

## Key parameters (both functions)

| parameter | default | meaning |
|---|---|---|
| `direction` | `"mty"` | `"mty"` (Mizuno–Todd–Ye) or `"mehrotra"` (predictor-corrector) |
| `neighborhood` | `"wide"` | `"narrow"` ($N_2$), `"inf"` ($N_\infty$), or `"wide"` ($N_{-\infty}$) |
| `tol_opt`, `tol_feas` | `1e-8` | optimality / feasibility tolerances |
| `max_iter` | `500` | iteration limit |
| `preprocess` | `True` | normalize + equilibrate + remove dependent rows (§ below) |
| `rank_tol` | `1e-8` | relative tolerance for dependent-row removal |
| `aggressive` | `False` | Mehrotra only: classic `0.9995` boundary step (fewer iterations, no polynomial guarantee) |
| `adaptive` | `False` | start Mehrotra/wide, warm-restart MTY/narrow on a stall instead of `"no_progress"` |
| `polish` | `True` | crossover a converged point to a true vertex (basis identification + bounded simplex); skipped for `m > 1000` |
| `verbose` | `False` | print per-iteration progress |
| `gamma`, `theta_pred`, `theta_corr` | `0.5, 0.5, 0.25` | neighborhood widths |
| `no_progress_k` | `20` | iterations without gap improvement before `"no_progress"` |
| `row0` | `0` | diagonal-block row offset |
| `target_mu` | `None` | embedding only: stop once gap ≤ `target_mu` (Phase I) |

---

## Tuning guide

**Fewer iterations (fast, well-conditioned problems).**

```python
embedding_ipm(..., direction="mehrotra", aggressive=True)   # ≈ SeDuMi speed
# or, keeping the theoretical guarantee:
embedding_ipm(..., direction="mehrotra", neighborhood="wide")
```

**Robustness (rank-deficient / ill-conditioned problems, e.g. dfl001).**

```python
embedding_ipm(..., direction="mty", neighborhood="narrow")  # most reliable
```

The default `neighborhood="wide"` is fast but loose — on hard problems it can stall just above
the tolerance and end in `iter_limit`. The narrow 2-norm neighborhood forces tight
complementarity and reaches `"optimal"` reliably. `aggressive=True` (classic `0.9995` boundary
step) is the fastest but drops the polynomial worst-case guarantee and can be unstable on
degenerate problems.

---

## Preprocessing

`preprocess=True` (default) applies, before iterating:

1. **Normalization** of `b`, `c` to $O(1)$ (`b ← b/‖b‖∞`, `c ← c/‖c‖∞`) — this alone is what
   keeps badly-scaled problems (e.g. dfl001) from drifting down the $\tau\to0$ ray.
2. **Equilibration** of `A` to unit max-norm (row/column sweeps).
3. **Dependent-row removal** via a rank-revealing QR of $AA^\top$ (tolerance `rank_tol`), with a
   `b`-consistency check so that linearly-infeasible systems are left for the Farkas
   certificate rather than wrongly "fixed".

All scale factors are tracked, so `x, y, s, mu` and the residuals are returned **exactly in the
original coordinates** (dropped rows get `y_i = 0`). Set `preprocess=False` to disable.

---

## Tips and troubleshooting

- **`numerical_error` or slow convergence on large/real problems** — usually poor scaling or
  (near) rank deficiency. Preprocessing is on by default and handles both; on the hardest
  problems also use `direction="mty", neighborhood="narrow"`.
- **CHOLMOD "matrix not positive definite" warnings** — the normal matrix `AΘAᵀ` is singular or
  ill-conditioned (rank deficiency, or extreme `x/s` near the boundary). Harmless: the
  regularization ladder catches it. Removing dependent rows (§ preprocessing) eliminates the
  first-iteration warning; late warnings are inherent to the normal-equations approach.
- **Many iterations (hundreds)** — the *safeguarded* step rule backtracks into the neighborhood,
  which can force tiny steps (especially `mehrotra` + `narrow`). Use `neighborhood="wide"` or
  `aggressive=True` for speed.
- **`iter_limit` with a correct objective** — the gap stalled just above `1e-8`; raise
  `max_iter`, tighten the neighborhood (`"narrow"`), or relax `tol_opt`.

---

## References

The algorithms in `lp_solver.py` follow the treatments in the references below.

**Textbooks / monographs**

- S. J. Wright, *Primal-Dual Interior-Point Methods*, SIAM, Philadelphia, 1997.
- C. Roos, T. Terlaky, and J.-Ph. Vial, *Interior Point Methods for Linear Optimization*,
  2nd ed., Springer, 2006.
- Y. Nesterov and A. Nemirovskii, *Interior-Point Polynomial Algorithms in Convex Programming*,
  SIAM, Philadelphia, 1994.

**Directions and predictor-corrector**

- S. Mehrotra, "On the implementation of a primal-dual interior point method," *SIAM Journal on
  Optimization* 2(4):575–601, 1992. — the Mehrotra predictor-corrector (`direction="mehrotra"`).
- S. Mizuno, M. J. Todd, and Y. Ye, "On adaptive-step primal-dual interior-point algorithms for
  linear programming," *Mathematics of Operations Research* 18(4):964–981, 1993. — the MTY
  direction (`direction="mty"`).
- Y. E. Nesterov and M. J. Todd, "Self-scaled barriers and interior-point methods for convex
  programming," *Mathematics of Operations Research* 22(1):1–42, 1997. — the Nesterov–Todd
  scaling.
- M. J. Todd, K.-C. Toh, and R. H. Tütüncü, "On the Nesterov–Todd direction in semidefinite
  programming," *SIAM Journal on Optimization* 8(3):769–796, 1998.

**Homogeneous self-dual embedding**

- Y. Ye, M. J. Todd, and S. Mizuno, "An O(√n L)-iteration homogeneous and self-dual linear
  programming algorithm," *Mathematics of Operations Research* 19(1):53–67, 1994. — the HSD
  embedding behind `embedding_ipm`.
- X. Xu, P.-F. Hung, and Y. Ye, "A simplified homogeneous and self-dual linear programming
  algorithm and its implementation," *Annals of Operations Research* 62:151–171, 1996.
- E. D. Andersen and K. D. Andersen, "The MOSEK interior point optimizer for linear
  programming: an implementation of the homogeneous algorithm," in *High Performance
  Optimization*, pp. 197–232, Kluwer, 2000.

**Neighborhoods**

- J. F. Sturm and S. Zhang, "On a wide region of centers and primal-dual interior-point
  algorithms for linear programming," *Mathematics of Operations Research* 22(2):408–431,
  1997. — the wide $N_{-\infty}(\gamma)$ neighborhood (`neighborhood="wide"`).

**Safeguarded Mehrotra**

- M. Salahi, J. Peng, and T. Terlaky, "On Mehrotra-type predictor-corrector algorithms," *SIAM
  Journal on Optimization* 18(4):1377–1397, 2007. — the safeguarded variant used when
  `aggressive=False`.

**Log-det LP (`logdet_ipm`)**

- T. Tsuchiya and Y. Xia, "An extension of the standard polynomial-time primal-dual
  path-following algorithm to the weighted determinant maximization problem with semidefinite
  constraints," *Pacific Journal of Optimization* 3(1):165–182, 2007. — the layered long-step
  algorithm behind `logdet_ipm` (its LP specialization, $N_i=1$, NT direction).
- T. Fushiki, S. Horiuchi, and T. Tsuchiya, "A maximum likelihood approach to density
  estimation with semidefinite programming," *Neural Computation* 18(11):2777–2812, 2006. — the
  two-stage (ordinary path, then log-det path) idea that the Phase-I ascent / Phase-II descent
  follow.

**Linear algebra**

- D. Goldfarb and K. Scheinberg, "A product-form Cholesky factorization method for handling
  dense columns in interior point methods for linear programming," *Mathematical Programming*
  99(1):1–34, 2004. — the product-form Cholesky used for the dense block.

**Software**

- J. F. Sturm, "Using SeDuMi 1.02, a MATLAB toolbox for optimization over symmetric cones,"
  *Optimization Methods and Software* 11–12(1–4):625–653, 1999. — the solver whose per-iteration
  output `verbose=True` mimics.
