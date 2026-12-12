# Solver improvement candidates (#1–#11)

Status of the 11 improvements proposed for `lp_solver.py`, grouped by the axis
they target. "Done" means implemented and verified against `afiro`, `bnl1`,
`dfl001` (with a HiGHS reference) and `test_lp.py`.

## Summary

| # | Axis | Improvement | Status |
|---|---|---|---|
| 1 | Performance | Reuse the CHOLMOD symbolic factorization | ✅ Done |
| 2 | Performance | Row-scaling for `M_s` (avoid `@ diags(θ)`) | ✅ Done |
| 3 | Performance | Matrix-free PCG for large `m` | ⬜ Pending (niche) |
| 4 | Performance | Warm-start the regularization ladder | ✅ Done |
| 5 | Accuracy | Iterative refinement on the Newton solve | ✅ Done |
| 6 | Accuracy | Stable `dx` back-substitution | ✅ Done |
| 7 | Accuracy | DIMACS-style scaled error measures | ✅ Done |
| 8 | Robustness | Proactive (static) regularization | ✅ Done |
| 9 | Robustness | Adaptive direction/neighborhood switching | ✅ Done |
| 10 | Robustness | Basis identification + polishing (crossover) | ✅ Done |
| 11 | Robustness | Optional `float128` final polish | 🚫 Dropped — N/A on arm64 macOS |

---

## Done

### #1 — Reuse the CHOLMOD symbolic factorization
The sparsity pattern of `M_s = A_sparse Θ A_sparseᵀ + diag(g)` is independent of
`Θ` (θ > 0 never changes which entries are nonzero), so the fill-reducing
ordering is computed once and reused for every numeric factorization.

- `_symbolic_factor(data, M_csc)` caches a `CholeskyFactor` built from the first
  (positive-definite) normal matrix.
- `_factor_sparse` reuses it via `factor.factorize(M)` each iteration, with a
  `reuse` flag that permanently falls back to a fresh `cho_factor` on the first
  failure, so a broken reuse can never corrupt the result.
- **Gotcha:** scikit-sparse **0.5.1** uses `factor.factorize` / `cho_factor`, not
  the `analyze` / `cholesky_inplace` API the code originally assumed. The first
  version was silently a no-op on 0.5.1 until this was adapted.

### #5 — Iterative refinement on the Newton solve
`_refined_solve(normal, data, theta, rhs)` computes the residual
`rhs − A Θ Aᵀ Δy` (via the cheap `A`/`Aᵀ` matvecs) and applies one correction
step reusing the already-built factorization, skipped when the first solve is
already at working precision. Wired into both `_newton_direction` and the HSD
embedding's Schur-complement solves (`u`, `v`).

### #6 — Stable `dx` back-substitution
In `_newton_direction`, `dx = rc/s − θ·ds` was replaced by `dx = (rc − x·ds)/s`.
Algebraically identical, but the old form subtracted two large, nearly-equal
numbers (`rc/s` and `θ·ds`) when `x/s` is extreme near the boundary; the new form
subtracts at the natural scale before dividing.

### #7 — DIMACS-style scaled error measures
Added `_scaled_errors(data, x, y, s)` and three fields on both result types —
`primal_rel`, `dual_rel`, `gap_rel` — in the original coordinates, relative to
the data scale:

- `p_rel   = ‖b − Ax‖ / (1 + ‖b‖)`
- `d_rel   = ‖c − Aᵀy − s‖ / (1 + ‖c‖)`
- `gap_rel = |cᵀx − bᵀy| / (1 + |cᵀx| + |bᵀy|)`

Reporting-only (the internal stopping criterion is unchanged, since
preprocessing already normalizes b/c to O(1)). On dfl001 the raw `d_res ≈ 8.8e-2`
looked like a failure, while `d_rel ≈ 2.4e-10` shows the dual is actually solved
to ~1e-9 (the raw value is inflated by `c ~ 4e7`).

### #8 — Proactive static regularization
Both `_factor_sparse` and `_factor_dense` now always factor `M + δ·I` with a base
`δ = 1e-14 · mean(diag)`, escalating through `(1e-14, 1e-12, 1e-10, 1e-8)·scale`
only if the base fails — instead of starting at λ = 0 and regularizing reactively.

- Eliminated the CHOLMOD "not positive definite" warning flood (152 KB → 0
  per-iteration warnings on dfl001).
- **Gotcha:** the first choice `δ = 1e-12·scale` *degraded* bnl1 from 8.2e-7 to
  2.8e-6, because 1e-12 perturbs factorable-but-ill-conditioned matrices. 1e-14
  is near machine-epsilon relative to the diagonal: negligible for anything
  CHOLMOD can factor, large enough to lift a numerically-singular pivot off zero.

### #9 — Adaptive direction/neighborhood switching
`adaptive=True` runs `[mehrotra/wide, mty/narrow]` as two phases; on a stall
(`no_progress_k`) it warm-restarts in the robust phase via `_center_lp` /
`_center_hsd` (pure σ = 1 centering steps into the narrow neighborhood) instead
of returning `"no_progress"`.

Also fixed the `no_progress` detector, which was dead at machine precision:
`mu_new ≥ mu_old·(1 − 1e-12)` rounds to `mu_new ≥ mu_old` once the gap reaches
~1e-16, so float noise kept resetting the counter. The new `_no_progress` adds an
absolute floor `1e-14 · mu0`, and the stall exit still honors the
`_numerically_optimal` convention.

- **Known limitation:** after switching, the gap is usually already converged, so
  the *gap*-based floor can cut phase 2 off before mty/narrow's *residual*
  improvement fully finishes (on bnl1, adaptive returns ~2.9e-7 rather than
  mty/narrow's 2.6e-7). Minor — adaptive's real value is rescuing cases where
  mehrotra *fails*, not fine-tuning an already-converged gap.

### #10 — Basis identification + polishing (crossover)
`_polish` (wired into both `feasible_ipm` and `embedding_ipm`, on by default)
crosses a converged interior point over to a true vertex:

- `_select_basis` greedily picks a maximal **linearly independent** set of
  columns ordered by the complementarity ratio `x/(x+s)` (modified Gram–Schmidt
  with DGKS reorthogonalization). The naive "top-m by score" is *not* a basis —
  on degenerate problems its columns are dependent and `A_B` is singular
  (afiro: 21/27, bnl1: 521/643 independent), which `splu` silently failed on.
- `_simplex_crossover` runs a bounded **two-phase primal simplex** (Dantzig
  entering, Bland leaving) from that basis to the true optimal BFS, since the
  ratio basis is independent but usually *infeasible* on degenerate LPs (bnl1:
  54 negative `x_B`, 116 negative `s_N`).

Measured against a HiGHS reference, polish takes the objective/residual error
from the interior point's ~1e-6 down to factorization precision:

| problem | objective error | primal residual |
|---|---|---|
| afiro | 7.3e-6 → **5.7e-14** | 5.1e-6 → **5.6e-14** |
| bnl1  | 5.7e-4 → **2.7e-11** | 3.5e-4 → **1.1e-12** |

- **Gate:** crossover is skipped for `m > 1000` (`_POLISH_MAX_M`) — it
  refactorizes the `m×m` basis every pivot and degeneracy can demand thousands
  of pivots, so on very large degenerate instances (dfl001, `m ≈ 6000`) the
  interior point is kept instead. This is the honest limit of a from-scratch
  crossover without a basis-update (LU) pivot.
- **Cost:** bnl1 polish ≈ 3.5 s vs ≈ 0.3 s solve (the simplex Phase I from the
  artificial basis is the cost; Dantzig's rule cut it ~2.5× vs Bland's).

### #2 — Row-scaling for `M_s` (avoid `@ diags(θ)`)
Replaced `(A_sparse @ sparse.diags(θ) @ A_sparse.T)` with the elementwise
column-scale `A_sparse.multiply(θ) @ A_sparse.T` — one less sparse matmul and no
formed diagonal.

- **Gotcha:** the originally-proposed idiom `A_sparse * θ[None, :]` is **not**
  elementwise in scipy ≥ 1.16 — `*` on sparse dispatches to matmul, which raises
  a dimension mismatch. `.multiply(θ)` (broadcasting a length-`n` array over the
  columns) is the correct form.

### #4 — Warm-start the regularization ladder
`LPData` keeps the last-succeeding rung (`_reg_rung` / `_reg_rung_dense`, both
`[i]` holders) and `_factor_sparse` / `_factor_dense` try it first before
falling back through the full ascending ladder, so a persistently singular
normal matrix skips re-attempting the known-failing base `δ` every iteration.

- **Largely moot after #8**, as advertised: the proactive base `δ = 1e-14`
  succeeds on afiro/bnl1/dfl001, so the rung stays `0` and results are
  bit-identical. The warm start only matters for the rare matrix that genuinely
  escalates — the higher rung is then what is needed anyway, so there is no
  accuracy cost in practice.

---

## Pending

### #3 — Matrix-free PCG for large `m`
Drop the explicit `M` and solve `M Δy = r` with PCG using the Cholesky factor as
preconditioner (SeDuMi's architecture). Only worthwhile when forming/factoring
`M` is the bottleneck — i.e. `m ≫ 50k`, not the ~6k of dfl001.

---

## Dropped

### #11 — Optional `float128` final polish
**Not applicable on this platform** — there is no 128-bit float to reach:

- `np.longdouble` is `np.float64` on arm64 macOS (8 bytes, same `eps`); `np.float128`
  does not exist.
- `__float128` is rejected by Apple clang 19.1.7, Homebrew LLVM clang 22.1.6, and
  conda clang alike — the `arm64-apple-darwin` ABI defines `long double` = `double`
  and provides no soft-float (quad) runtime, so this is a target limitation, not a
  compiler-vendor one.
- The only remaining route is pure-software arbitrary precision (`mpmath`, `decimal`),
  i.e. exactly the "full arbitrary precision" this item set out to avoid.

Revisit only if the solver moves to a platform with a real binary128 type (e.g.
ARM64 Linux, where `long double` is 128-bit but software-emulated).
