# LP_logdet_prompt.md — Implementation Prompt for the Log-det LP Solver

One **self-contained implementation prompt** for a solver of the LP with log terms in the
objective:

$$ \min_{x}\ c^{\top}x - \sum_{j\in LD} d_j\log x_j \quad\text{s.t.}\quad Ax=b,\ x\ge 0, $$

the LP specialization of the weighted determinant maximization problem, following the layered
path-following algorithm of Tsuchiya–Xia (2007). It is designed to be **implemented inside the
existing `lp_solver.py`** — the prompt reuses that file's data layout, Newton direction,
linear-solver strategy, preprocessing, and homogeneous self-dual embedding wholesale; the *only*
new content is the layered central path, its neighborhoods, and the three-phase driver.

**Notation fix (read first).** `LP_logdet.md` overloads `c` for both the linear cost and the log
weights, and its optimality display is garbled. Throughout this prompt:

- `c` (length `n`) = linear cost vector, as in `lp_solver.py`.
- `d` (length `n`, `d >= 0`) = **log-term weights** (the paper's $\hat c$): the objective is
  $c^{\top}x - \sum_{j}d_j\log x_j$, and `LD = {j : d_j > 0}` is the set of weighted
  coordinates. `d_j = 0` means an ordinary LP coordinate with **no** log term.
- The optimality condition is (see §1): $x_js_j = d_j$ for $j\in LD$ and $x_js_j = 0$ for
  $j\notin LD$ — this is what "Eq (5)" of the paper expresses; §2 gives the full statement.

The primary reference is the paper `LP_logdet.md` cites, whose preprint is at
<https://optimization-online.org/wp-content/uploads/2006/02/1330.pdf> (publisher version:
<http://www.ybook.co.jp/online-p/PJO/vol3/pjov3n1p165.pdf>). Equation numbers below refer to it.

---

# §1 Problem and optimality conditions

**Primal (P).** $\min_x\ c^{\top}x - \sum_{j\in LD} d_j\log x_j$ s.t. $Ax=b$, $x\ge0$; the log
barrier keeps every weighted coordinate strictly interior ($x_j\to0^{+}$ costs $+\infty$).

**Dual (D).** $\max_{y,s}\ b^{\top}y + \sum_{j\in LD} d_j\log s_j + \sum_{j\in LD} d_j$ s.t.
$A^{\top}y+s=c$, $s\ge0$. (Derivative of $-\log x$ is $-1/x$; the constant
$\sum_{j\in LD}d_j$ makes the gap vanish, mirroring the paper's $\sum\hat c_jN_j$ with $N_j=1$.)

**Optimality (KKT)** — a point $(x,y,s)$ with $x>0$, $s>0$ solves (P)–(D) iff

$$ Ax=b,\qquad A^{\top}y+s=c,\qquad x_js_j=d_j\ (j\in LD),\qquad x_js_j=0\ (j\notin LD). $$

(For weighted coordinates the stationarity $c_j - d_j/x_j - A^{\top}y = 0$ forces
$x_j>0$, hence the multiplier of $x_j\ge0$ vanishes and $s_j = d_j/x_j$.)

**Duality gap.** With feasibility, $c^{\top}x - b^{\top}y = x^{\top}s$, so the primal-dual gap is
$x^{\top}s - \sum_{j\in LD}d_j(1+\log x_js_j)$; it tends to $0$ exactly when
$x_js_j\to d_j$ ($j\in LD$) and $x_js_j\to0$ ($j\notin LD$). The solver drives the
**complementarity gap** $x^{\top}s - \sum_j d_j$ to zero (equivalently the extended gap $\mu$
of §2) and reports both the gap and the objective.

---

# §2 The extended central path, its layers, and the extended gap

Sort the **distinct positive weight values** decreasing:
$\hat c^1 > \hat c^2 > \cdots > \hat c^D$ ($D = $ number of distinct values of $\{d_j : d_j>0\}$;
equal weights form one group). Define the nested sets (paper's Eq (4))

$$ LD^d \;=\; \bigl\{j : d_j \ge \hat c^d\bigr\}, \qquad d=1,\ldots,D, $$

with the conventions $\hat c^0=\infty$, $LD^0=\emptyset$, $\hat c^{D+1}=0$,
$LD^{D+1}=\{1,\ldots,n\}$. Note $LD^D = LD$ (all weighted coordinates).

**Extended central trajectory** (paper's Eq (5)): for each $\mu\in(\hat c^{d+1},\hat c^d]$,
$d=0,\ldots,D$, the point on the path solves

$$ x_js_j = d_j\quad(j\in LD^d)\quad\text{(``fixed'' coordinates)},\qquad
   x_js_j = \mu\quad(j\notin LD^d)\quad\text{(``free'' coordinates)},\qquad Ax=b,\ A^{\top}y+s=c. $$

The path is piecewise smooth and **continuous across every layer boundary** $\mu=\hat c^d$: as
$\mu$ descends through the sorted weights, coordinates are "fixed" one distinct-value group at a
time, and once fixed their complementarity stays at $d_j$ forever. For $\mu>\hat c^1$ (the piece
$d=0$, no fixed coordinates) the path coincides with the **ordinary central path of the LP** —
this is why Phase I (§5.1) can be done by the existing HSD embedding. In the last piece
($d=D$, $\mu\in(0,\hat c^D]$) all weighted coordinates are fixed and only the unweighted ones
remain free with $x_js_j=\mu\to0$; there the iteration is essentially a standard LP self-dual IPM
with a constant shift — see §5.3.

**Subregions** (paper's Eq (6)). The feasible region splits by total complementarity. With

$$ b_d \;=\; \sum_{j\in LD^d} d_j \;+\; \hat c^d\bigl(n - |LD^d|\bigr), \qquad
   b_0=\infty,\quad b_{D+1}=\sum_{j}d_j, $$

region $d$ is $SR^d = \{(x,y,s)\text{ feasible} : b_{d+1} < x^{\top}s \le b_d\}$,
$d=0,\ldots,D$ (on the path in region $d$, $x^{\top}s = \sum_{j\in LD^d}d_j + \mu(n-|LD^d|)$,
so the $\mu$ intervals and the $x^{\top}s$ intervals match exactly; with distinct-value grouping,
$\mu=\hat c^d$ is the boundary). A point's region index is the largest $d$ with
$x^{\top}s\le b_d$ (clamped to $[0,D]$; use `np.searchsort` on the decreasing $b_d$).

**Extended normalized duality gap** (paper's Eq (7)): for a point in region $d$,

$$ \mu(x,s) \;=\; \frac{x^{\top}s - \sum_{j\in LD^d} d_j}{n - |LD^d|}, $$

piecewise smooth, **continuous across region boundaries**, equal to the path parameter on the
path, and strictly monotone along the path. In region 0 it is exactly $x^{\top}s/n$ — the same
quantity the HSD embedding reports as its duality gap. **Degenerate case** $n-|LD^D|=0$ (every
coordinate weighted): $\mu$ is undefined in region $D$; define the fallback
$\mu(x,s) := (x^{\top}s-\sum_j d_j)/n$ there (see §5.3).

Implement `_logdet_levels(d)` -> `(c_hat, LD_list, b)` and `_logdet_mu(d, xs_sum, c_hat, LD_list, b)`
as pure functions of the weight vector, so both the solver and the tests can share them.

---

# §3 Neighborhoods of the extended path

Let $d$ be the region index of $(x,s)$, $\mu=\mu(x,s)$ its extended gap, and
$t_j = d_j$ for $j\in LD^d$, $t_j=\mu$ for $j\notin LD^d$ (the region's target vector).
The neighborhoods (paper's $\mathcal N_F$ and $\mathcal N_{-\infty}$, $N_i=1$) are:

- **Narrow** $\mathcal N_2(\theta)$: $\|xs - t\|_2 \le \theta\,\mu$ — a scaled 2-norm ball
  around the current path point.
- **Wide** $\mathcal N_{-\infty}(\beta)$: one-sided lower bounds only,
  $$ x_js_j \;\ge\; d_j - \beta\mu\quad(j\in LD^d),\qquad x_js_j \;\ge\; (1-\beta)\mu\quad(j\notin LD^d). $$
  For $LD^d=\emptyset$ this is exactly the existing `wide` neighborhood with
  $\gamma=1-\beta$; the two-sided upper bounds hold automatically (paper's Prop 3), so the
  wide neighborhood is the default here too. **Default `beta=0.5`** (then $\gamma=0.5$, matching
  the Phase-I handoff from `embedding_ipm`), `theta=0.25` for narrow.

Membership of a candidate point is tested by recomputing **its own** region, $\mu$, and target —
i.e. exactly like the existing `_in_neighborhood`, but with `dev = xs - t` and the
region-dependent target.

---

# §4 The Newton step (reuse `_newton_direction` unchanged)

The scaled Newton system for the target vector $t$ (paper's Eqs (8)–(10), LP case) is

$$ A\,dx=r_p,\qquad A^{\top}dy+ds=r_d,\qquad S\,dx+X\,ds = t - xs, $$

with $r_p=b-Ax$, $r_d=c-A^{\top}y-s$ — the **same** system `lp_solver._newton_direction`
solves. The Nesterov–Todd scaling for the nonnegative orthant is exactly
$\Theta=\operatorname{diag}(x/s)$ (the paper's NT direction, condition number $G=1$), so

```python
rc = t - x*s                       # complementarity target residual
dx, dy, ds, normal = _newton_direction(data, x, y, s, rc, normal=normal)
```

is the complete log-det Newton step: normal equations `(A Θ A^T) dy = r_p + AΘr_d − A S^-1 rc`,
refined solve, and the stable back-substitutions — all existing machinery, including
`_NormalEquation`'s sparse-Cholesky / dense / product-form dispatch and the regularization
ladder. **No changes to the linear algebra are required.**

The target vector used by the algorithm at a point in region $d$ with centering $\sigma$ is
(paper's Eq (10))

$$ t_j = d_j\quad(j\in LD^d),\qquad t_j = \sigma\,\mu(x,s)\quad(j\notin LD^d). $$

---

# §5 The algorithm (three phases)

Implement one public entry point (API in §7) that runs:

1. **Phase I** (§5.1) — feasible point with $\mu>\hat c^1$ via the existing `embedding_ipm`.
2. **Phase II-a** (§5.2) — layer descent: target-following to $\mu=\hat c^1-\delta$, then
   $\hat c^2-\delta$, … — "just inside the next region" at each step, per `LP_logdet.md`.
3. **Phase II-b** (§5.3) — final region ($d=D$): ordinary IPM-like iterations to optimality.

All three use the same target-following step (§5.2.1), which is the paper's long-step
path-following algorithm with the target $\mu_{\text{target}}$ updated between phases. The paper
guarantees **$O(\sqrt n\log(1/\varepsilon)+n)$ iterations** for the NT direction (Theorem 1;
the $+n$ is the layer-crossing cost).

## 5.1 Phase I — feasible point with $\mu > \hat c^1$ (reuse `embedding_ipm`)

Call the existing `embedding_ipm` in Phase-I mode with `target_mu` set so the returned point
lies on the ordinary central path **strictly above the largest weight**:

```python
b_norm = max(abs(b)) or 1.0; c_norm = max(abs(c)) or 1.0   # same guards as _preprocess
target_mu = c_hat[0] * (1.0 + phase1_margin) / (b_norm * c_norm)   # phase1_margin=0.5
e = embedding_ipm(A_diag, A_sparse, A_dense, b, c, target_mu=target_mu, ...)
```

**Coordinate-scaling gotcha (must honor):** inside `embedding_ipm` the stop test compares the
*scaled-coordinate* gap against `target_mu`, and its returned `e.mu` is in *original*
coordinates, so the argument above divides by `b_norm*c_norm` (the `_preprocess`
normalization product; with `preprocess=False` the factor is 1). After the call, **verify**
`e.mu > c_hat[0]`; if not (possible when the gap undercuts the target), double `target_mu` and
retry, at most ~5 times, then fail `numerical_error`. Propagate
`primal_infeasible` / `dual_infeasible` statuses to the caller unchanged. The returned point
satisfies the extended wide neighborhood with $LD^d=\emptyset$ (the embedding's `wide`
neighborhood with $\gamma=0.5$ is exactly $\mathcal N_{-\infty}$ with $\beta=0.5$, $LD=\emptyset$).
Take `(x0, y0, s0) = e.to_feasible_start()`.

**Degenerate branch — no log terms** ($D=0$, i.e. `d == 0`): the problem is an ordinary LP; run
the existing two-phase pipeline (`embedding_ipm(target_mu=1.0)` then `feasible_ipm`) and return
the result reshaped as a `LogdetResult` (§7). This keeps `logdet_ipm` a drop-in for LP as well.

## 5.2 Phase II-a — layer descent (target-following to $\hat c^d - \delta$)

Work in the **preprocessed (scaled) coordinates**: call `_preprocess` exactly once (same call
the embedding makes, deterministic), obtain the scaled `(A, b, c)` and the `_Scaling` object,
scale the Phase-I start in via `scaling.scale_x/scale_y/scale_s` (exactly as `feasible_ipm`
does), and use the **scaled weights** `d_sc = d / (b_norm * c_norm)` (§6). Define the layer
target sequence

$$ \mu_1 = \hat c^1-\delta,\ \ \mu_2 = \hat c^2-\delta,\ \ \ldots,\ \
   \mu_D = \hat c^D-\delta,\qquad
   \delta = \texttt{layer\_delta}\cdot\min_{1\le d\le D-1}\bigl(\hat c^d-\hat c^{d+1}\bigr), $$

with `layer_delta=0.1` (so $\delta\in(0,\ 0.1\cdot\text{smallest gap})$, each target strictly
inside its region; for $D=1$ use $\delta=\texttt{layer\_delta}\cdot\hat c^1$). Ties are grouped
by distinct values in §2, so there are no zero-width layers. All quantities here are in scaled
coordinates — divide the original $\hat c^d,\delta$ by `b_norm*c_norm` (equivalently compute the
levels from `d_sc` directly).

### 5.2.1 One target-following iteration (the paper's long step)

Given $(x,y,s)$ in region $d$ with extended gap $\mu$ (fallback gap$/n$ when $d=D$ and
$n-|LD^d|=0$):

1. $\sigma = \operatorname{clip}(\mu_{\text{target}}/\mu,\ \texttt{sigma\_min},\ 1.0)$
   (`sigma_min=0.1`), and target $t_j = d_j$ ($j\in LD^d$), $t_j=\sigma\mu$ (free) — note the
   free coordinates target exactly $\mu_{\text{target}}$; fixed ones keep their weight.
2. Newton step via `rc = t - x*s` (§4).
3. Step size: the **largest** $\alpha\le 1$ keeping $x+\alpha dx>0$, $s+\alpha ds>0$ **and** the
   candidate inside the chosen neighborhood (§3, region/$\mu$/target of the *candidate*),
   backtracked by $\times 0.5$ — the existing `_step_to_neighborhood` pattern. Within a region,
   $\mu(\alpha)=(1-\alpha+\alpha\sigma)\mu$ (paper's Prop 5), so each step pulls the gap toward
   $\mu_{\text{target}}$; a step may also cross a region boundary (fine — the next iteration
   recomputes the region and the fixed set).
4. No-progress guard: reuse the existing `_no_progress` logic on $\mu$ (gap-floor and all);
   `no_progress_k` consecutive non-improvements → status `"no_progress"` (unless the
   `_numerically_optimal` escape applies). Reset the counter when a layer target is reached.

After each iteration, **advance the layer**: while the layer index $<D$ and
$\mu \le \hat c^{d+1}-\delta$, increment it (a large step may cross more than one layer) and set
$\mu_{\text{target}}$ to the new layer's value.

### 5.2.2 Progress output

`verbose=True` prints the existing SeDuMi-style table (reuse `_ipm_progress_header` /
`_ipm_progress_line`), titled e.g. `Log-det IPM (layer d=1, target=... )`, columns
`it : dobj  mu  rate  p_feas  d_feas` where `dobj = c^Tx - sum(d*log x)` and `mu` is the
extended gap, both recovered to original coordinates via `_recover_display`.

## 5.3 Phase II-b — the final region (ordinary-IPM behavior)

Once $\mu\le\hat c^D-\delta$, the fixed set is $LD^D=LD$ **for the remainder**: every weighted
coordinate keeps target $d_j$, free (unweighted) coordinates target $\sigma\mu$ with
$\mu_{\text{target}}=\texttt{tol\_opt}$. The iteration — same Newton system, same neighborhoods,
same machinery — is now exactly a standard LP self-dual IPM shifted by the constant target $d$
on the weighted coordinates; **do not** call `feasible_ipm` (its neighborhood/targets assume
$\mu e$), just continue the §5.2.1 loop.

- Stop when `gap = x^Ts - sum(d) <= tol_opt` **and** residuals $\le$ `tol_feas` (with the
  existing `_numerically_optimal` escape, floor `max(tol_feas, 1e-6)`); also stop on
  `no_progress_k` stalls and `max_iter` as above.
- **All-weighted problems** ($n_0 = n-|LD|=0$, e.g. pure log-det): $\mu$ falls back to
  $\texttt{gap}/n$; the wide neighborhood becomes $x_js_j \ge d_j - \beta\cdot\texttt{gap}/n$
  and the loop drives $x_js_j\to d_j$, stopping on `gap <= tol_opt`. This is the one case where
  "iterations are essentially the same as the self-dual IPM" must be read as *same iteration
  structure, shifted target*, not a literal `feasible_ipm` call.
- **No polishing/crossover**: the optimum is interior on every weighted coordinate
  ($x_js_j=d_j>0$), so basis identification of `lp_solver` does not apply; do not invoke
  `_polish`.

---

# §6 Preprocessing and coordinate recovery

Reuse `_preprocess` / `_Scaling` untouched; the log weights interact with scaling as follows
(must be implemented and tested):

- Under the preprocessing `A -> diag(r)^{-1} A diag(col)`, `b -> r*b/b_norm`,
  `c -> col*c/c_norm`, and $x_{\text{orig}} = b_{\text{norm}}\operatorname{diag}(col)\,x$,
  minimizing $c_{\text{orig}}^{\top}x_{\text{orig}}-\sum d_j\log x_{\text{orig},j}$ is equivalent
  to minimizing $c^{\top}x - \sum_j d_{\text{sc},j}\log x_j$ with
  **$d_{\text{sc}} = d/(b_{\text{norm}}\,c_{\text{norm}})$** — the scaled problem's KKT reads
  $x_js_j = d_{\text{sc},j}$, which recovers to $x_{\text{orig},j}s_{\text{orig},j}=d_j$ exactly.
  Compute `d_sc` once, and also use it (rather than `d`) for the layer levels in §5.2.
- Recover `x, y, s` with the existing `scaling.recover_x/recover_y/recover_s` (dropped rows get
  `y_i = 0` as usual; `d` is unaffected by row removal).
- Reported gaps/$\mu$ recover by the factor `b_norm*c_norm` (existing
  `scaling.recover_mu`/`recover_scale`); the **objective** is computed directly on the recovered
  $x$: `objective = c_orig @ x - sum(d * log(x))` (only over $j\in LD$; the closed form is
  `b_norm*c_norm*(c^T x - sum(d_sc * log x)) - sum(d * log(b_norm*col))`, and the two must agree
  to roundoff — a good self-test).
- Residuals and the DIMACS-style `primal_rel`, `dual_rel` come from the existing
  `_scaled_errors`; define `gap_rel = gap / (1 + |c^T x| + |b^T y| + sum(d))`.
- Validate inputs: `d` length `n`, **`d >= 0` required** — a negative weight makes the objective
  nonconvex (and typically unbounded below); raise `ValueError`. `x0`/`s0` come from Phase I
  (strictly positive by construction).

---

# §7 API and output

Add to `lp_solver.py` (all private helpers are module-level and reusable directly), update
`__all__`, and document in `usage.md`:

```python
@dataclass
class LogdetResult:
    x: np.ndarray            # primal solution (original coordinates), x > 0 on LD
    y: np.ndarray            # dual multipliers
    s: np.ndarray            # dual slacks, s_j = d_j / x_j on LD
    mu: float                # final extended gap (original coordinates)
    gap: float               # complementarity gap  x^T s - sum(d)
    objective: float         # c^T x - sum(d * log x)
    status: str              # "optimal" | "primal_infeasible" | "dual_infeasible"
                             # | "no_progress" | "numerical_error" | "iter_limit"
    iterations: int          # Phase II iterations
    phase1_iterations: int   # Phase I (embedding) iterations
    fixed_count: int         # |LD^d| of the final iterate (weights "passed")
    primal_res: float        # raw residuals (original coordinates)
    dual_res: float
    primal_rel: float        # DIMACS-style scaled residuals
    dual_rel: float
    gap_rel: float


def logdet_ipm(A_diag, A_sparse, A_dense, b, c, d, *,
               tol_opt=1e-8, tol_feas=1e-8, max_iter=500, row0=0,
               neighborhood="wide", beta=0.5, theta=0.25,
               sigma_min=0.1, phase1_margin=0.5, layer_delta=0.1,
               no_progress_k=20, preprocess=True, rank_tol=1e-8,
               verbose=False) -> LogdetResult:
    ...
```

Semantics: `A` is the usual column-partitioned matrix (`A_diag`/`A_sparse`/`A_dense`, `None` for
empty blocks); `d` is the log-weight vector aligned with `x`/`c`. `neighborhood="wide"` runs the
paper's long-step algorithm (default; $\mathcal N_{-\infty}$, `beta`); `"narrow"` uses
$\mathcal N_2$ (`theta`) with the same $\sigma$ schedule. `preprocess=True` applies the existing
normalization/equilibration/dependent-row removal (all returned quantities are in original
coordinates; with `preprocess=False` the `b_norm*c_norm` factors in §5.1/§6 are 1). The Phase-I
embedding inherits `tol_opt, tol_feas, max_iter, preprocess, rank_tol, verbose`; `max_iter`
budgets Phase II.

---

# §8 Acceptance tests (extend `test_lp.py`)

Keep the existing tests untouched and add `test_logdet_*` functions (plain asserts, run under
`python test_lp.py`):

1. **Closed form — diagonal A.** `A_diag = ones(n)` (so `x = b` uniquely), `b > 0`,
   weights `d` on a subset. Exact solution: `x = b`, `s_j = d_j / b_j` ($j\in LD$),
   `s_j = 0` ($j\notin LD$), `y_j = c_j - s_j`. Assert `status == "optimal"`, `x, y, s, gap`
   to ~1e-6, and `objective` against the closed form. Include the **all-weighted** variant
   (`d > 0` everywhere) and a **ties** variant (two equal weights, grouped into one layer).
2. **Random feasible-by-construction instances** (reuse the `_random_lp` pattern with
   `x_true > 0` so the log terms are defined at the start): random `A` across
   diag/sparse/dense/mixed splits, `b = A @ x_true`, weights `d` with 3–4 distinct values on a
   random subset. Assert `status == "optimal"` and **KKT in original coordinates**:
   `A x = b`, `A^T y + s = c` (≤ 1e-6), `x_j s_j ≈ d_j` on LD (≤ 1e-6),
   `x_j s_j ≤ 1e-6` off LD, `x > 0`, and `objective <= objective(x_true) + 1e-8`.
3. **Layer crossing.** On (2), record the extended-gap sequence (expose it, e.g. via
   `verbose` capture or an optional return field) and assert it passes each
   $\hat c^d-\delta$ target in decreasing order; final `fixed_count == |LD|`.
4. **Reduces to LP when `d == 0`.** Compare against `_linprog_ref` (HiGHS): objective and `x`
   agree to ~1e-5 on the existing afiro/bnl1-style random problems used by `test_lp.py`.
5. **Preprocessing recovery.** Badly scaled data (e.g. `c ~ 1e7`): KKT of (2) still holds in
   original coordinates, and the two objective formulas of §6 agree to roundoff.
6. **Infeasible input terminates.** `A = [[1,1],[1,1]]`, `b = [1,2]`: status is
   `"primal_infeasible"` (or one of the other well-defined terminal statuses) — never hangs.
7. **Robustness.** No NaNs; `max_iter` honored; `no_progress`/`numerical_error` paths reachable
   but not hit on well-posed instances; `verbose=True` runs without error;
   `neighborhood="narrow"` also converges on (2).
8. **Self-test of the scaled start.** Phase-I point satisfies $\mu > \hat c^1$ and the wide
   neighborhood with `LD = {}` before Phase II begins.

---

# §9 References

- T. Tsuchiya and Y. Xia, "An extension of the standard polynomial-time primal-dual
  path-following algorithm to the weighted determinant maximization problem with semidefinite
  constraints," *Pacific Journal of Optimization* 3(1):165–182, 2007. Preprint:
  <https://optimization-online.org/wp-content/uploads/2006/02/1330.pdf>. All equation numbers in
  this prompt refer to it; the implementation is its LP specialization ($N_i=1$, NT direction).
- The rest of the algorithm stack — NT direction, normal equations, sparse-Cholesky strategy,
  HSD embedding, neighborhoods, preprocessing — is inherited from `lp_solver.py` / `LP.md` and
  its references, unchanged.
- T. Fushiki, S. Horiuchi, and T. Tsuchiya, "A maximum likelihood approach to density
  estimation with semidefinite programming," *Neural Computation* 18(11):2777–2812, 2006 — the
  two-stage (ordinary path, then log-det path) idea that Phase I/II follow.
