# Current status — `lp_solver.py`

## Problem coverage

| problem type | solver (entry points) | starting point | status |
|---|---|---|---|
| LP | `feasible_ipm` (given start), `embedding_ipm` (HSD) | given / not needed | ✅ committed (`838c573`) |
| LP with −log terms, $\min c^Tx − \sum d_j\log x_j$ | `logdet_ipm` (Tsuchiya–Xia layered algorithm) | not needed — Phase I: embedding + ordinary-path ascent above ĉ¹ | ✅ committed (`838c573`) |
| LP + SDP blocks (linear objective) | `feasible_ipm` (given start + `X0,S0`), `embedding_ipm` (`target_mu` / full solve / infeasibility certificates), `feasible_ipm_sdp` (default interior start) | given / not needed | ✅ implemented, **uncommitted** |
| LP with −log terms **+ SDP blocks** | `logdet_ipm` (`A_sdp`/`sdp_sizes`; log terms on the LP variables, SDP blocks ride along the extended central path at μ) | not needed — Phase I: SDP-aware embedding + ordinary-path ascent | ✅ implemented, **uncommitted** |

## Solver capabilities

| solver | directions | neighborhoods | preprocessing | SDP blocks | infeasibility certificate |
|---|---|---|---|---|---|
| `feasible_ipm` | mty, mehrotra (+adaptive, aggressive) | narrow, inf, wide | ✅ (LP only; must be off with SDP) | ✅ given start, NT direction, dense-column treatment | — |
| `embedding_ipm` | mty, mehrotra (LP) / mty only (SDP) | narrow, inf, wide | ✅ (LP only) | ✅ NT-scaled HSD, `target_mu` Phase I, extracted blocks in `e.X/e.S` | ✅ Farkas rays (incl. PSD dual-ray check) |
| `logdet_ipm` | target-following ($\sigma=\text{clip}(\mu_t/\mu,\sigma_{\min},1)$) | wide $\mathcal N_{-\infty}(\beta)$, narrow $\mathcal N_2(\theta)$ | ✅ LP only; must be off with SDP | ✅ log terms on the LP variables + linear SDP blocks (`preprocess=False`) | ✅ via the embedding |
| `feasible_ipm_sdp` | mty, mehrotra | wide, narrow | ❌ (documented) | ✅ same machinery, centering warm-up | — |

## Tests (`test_lp.py`, all passing, warnings-as-errors)

| suite | tests | validation |
|---|---|---|
| LP | 6 | HiGHS reference, existing suite untouched |
| log-det LP | 10 | closed forms (incl. all-weighted/ties), random KKT, layer crossing, coefficient spread, LP reduction vs HiGHS, preprocessing recovery |
| SDP | 12 | closed forms (identity/trace/mixed), NT-scaling identities, cvxpy/Clarabel cross-validation (~1e-7), two-phase pipeline battery 24/24, infeasible termination |
| log-det LP + SDP | 5 | closed form (incl. all-weighted LP part), cvxpy/SCS exp-cone cross-validation, layer crossing, d == 0 reduction, robustness |

## Repo state

| item | state |
|---|---|
| last commit | `56a9e5e` — SDP blocks in feasible_ipm/embedding_ipm (pushed to `origin/main`) |
| uncommitted | `lp_solver.py`, `test_lp.py`, `usage.md`, `status.md` — the log-det LP + SDP extension |
| known limitations | `mehrotra`+`wide` can stall just above tolerance (documented, same as LP); SDP solvers have no preprocessing/polish; no log-determinant terms on the SDP blocks themselves (the full weighted determinant maximization problem) |
