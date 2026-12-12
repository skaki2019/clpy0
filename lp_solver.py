"""Primal-dual interior-point solvers for linear programming.

Implements the solvers specified in ``LP.md`` and ``LP_logdet.md``:

* :func:`feasible_ipm`  -- given-start primal-dual IPM (Nesterov-Todd direction,
  Mizuno-Todd-Ye / safeguarded Mehrotra predictor-corrector, narrow or wide
  central-path neighborhood, sparse normal equations solved with Cholesky-based
  direct solvers).
* :func:`embedding_ipm` -- homogeneous self-dual (primal-dual) embedding
  (Ye-Todd-Mizuno); finds a feasible point with a prescribed duality gap mu > 0,
  then can continue to optimality or report infeasibility/unboundedness.
* :func:`logdet_ipm`    -- the LP with weighted log terms in the objective,
  ``min c^T x - sum d_j log x_j s.t. Ax = b, x >= 0``, solved by the layered
  long-step path-following algorithm of Tsuchiya & Xia (2007) specialized to
  LP (N_i = 1, NT direction): a Phase-I feasible point on the ordinary central
  path above the largest weight (via ``embedding_ipm``), layer-by-layer
  target-following along the extended central path, and a final ordinary-IPM
  phase on the unweighted coordinates.

The constraint matrix ``A`` is supplied pre-partitioned into three column blocks:
diagonal (a 1-D array of diagonal values), sparse (CSR) and dense (2-D array).
No preprocessing is performed.

Dependencies: numpy, scipy.  Optional: scikit-sparse (``sksparse``) for CHOLMOD
sparse Cholesky; otherwise ``scipy.sparse.linalg.splu`` (LU) is used as fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, qr
from scipy.sparse.linalg import splu

try:  # optional: CHOLMOD sparse Cholesky (scikit-sparse)
    import sksparse.cholmod as _cholmod
except Exception:  # pragma: no cover - only hit when sksparse is absent
    _cholmod = None

__all__ = [
    "LPData",
    "NumericalError",
    "IPMResult",
    "EmbeddingResult",
    "LogdetResult",
    "feasible_ipm",
    "embedding_ipm",
    "logdet_ipm",
]


class NumericalError(RuntimeError):
    """Raised when a factorization/solve fails and regularization cannot recover."""


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class IPMResult:
    x: np.ndarray
    y: np.ndarray
    s: np.ndarray
    mu: float
    status: str            # "optimal" | "no_progress" | "numerical_error" | "iter_limit"
    iterations: int
    primal_res: float      # raw residuals (original coordinates)
    dual_res: float
    primal_rel: float      # DIMACS-style scaled residuals (relative to data scale)
    dual_rel: float
    gap_rel: float
    polished: bool = False  # True when basis-identification crossover was applied


@dataclass
class EmbeddingResult:
    x: np.ndarray          # extracted x (= x / tau); None if infeasible/unbounded
    y: np.ndarray
    s: np.ndarray
    mu: float              # duality gap of the extracted point
    status: str            # "feasible_point" | "optimal" | "primal_infeasible"
                           # | "dual_infeasible" | "no_progress" | "numerical_error"
                           # | "iter_limit"
    iterations: int
    tau: float
    theta: float
    primal_res: float      # raw residuals (original coordinates)
    dual_res: float
    primal_rel: float      # DIMACS-style scaled residuals (relative to data scale)
    dual_rel: float
    gap_rel: float
    polished: bool = False  # True when basis-identification crossover was applied

    def to_feasible_start(self):
        """Return (x0, y0, s0) usable as the start of :func:`feasible_ipm`."""
        if self.x is None or self.status not in ("feasible_point", "optimal"):
            raise ValueError(f"no feasible point available (status={self.status!r})")
        return self.x, self.y, self.s


@dataclass
class LogdetResult:
    """Result of :func:`logdet_ipm` (all quantities in original coordinates).

    ``x`` is ``None`` when the embedding certified primal/dual infeasibility.
    ``mu`` is the extended normalized gap of the final iterate (its region's
    Eq (7) value) and ``gap = x^T s - sum(d)`` is the complementarity gap.
    ``mu_path`` records the recovered extended gap after every Phase-II step
    (plus the Phase-II start), for tests of the layer crossing.
    """

    x: np.ndarray
    y: np.ndarray
    s: np.ndarray
    mu: float
    gap: float
    objective: float
    status: str            # "optimal" | "primal_infeasible" | "dual_infeasible"
                           # | "no_progress" | "numerical_error" | "iter_limit"
    iterations: int        # Phase II iterations
    phase1_iterations: int
    fixed_count: int       # |LD^d| of the final iterate (weights "passed")
    primal_res: float      # raw residuals (original coordinates)
    dual_res: float
    primal_rel: float      # DIMACS-style scaled residuals
    dual_rel: float
    gap_rel: float
    mu_path: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Problem data (column-partitioned A)
# ---------------------------------------------------------------------------

class LPData:
    """Stores ``min c^T x  s.t.  A x = b, x >= 0`` with A split by column type.

    ``A = [A_diag | A_sparse | A_dense]``; the diagonal block is ``m x n_d`` with
    column ``j`` having value ``A_diag[j]`` at row ``row0 + j``.
    """

    def __init__(self, b, c, A_diag, A_sparse, A_dense, row0=0):
        self.b = np.asarray(b, dtype=float).ravel()
        self.c = np.asarray(c, dtype=float).ravel()
        self.m = self.b.size

        self.A_diag = (np.asarray(A_diag, dtype=float).ravel()
                       if A_diag is not None else np.zeros(0))
        self.row0 = int(row0)
        self.n_d = self.A_diag.size

        if A_sparse is None:
            self.A_sparse = sparse.csr_matrix((self.m, 0), dtype=float)
        else:
            self.A_sparse = sparse.csr_matrix(A_sparse, dtype=float)
        if self.A_sparse.shape[0] != self.m:
            raise ValueError("A_sparse must have m rows")
        self.n_s = self.A_sparse.shape[1]

        if A_dense is None:
            self.A_dense = np.empty((self.m, 0), dtype=float)
        else:
            arr = np.asarray(A_dense, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            self.A_dense = arr
        if self.A_dense.shape[0] != self.m:
            raise ValueError("A_dense must have m rows")
        self.n_f = self.A_dense.shape[1]

        self.n = self.n_d + self.n_s + self.n_f
        if self.n != self.c.size:
            raise ValueError(
                f"c has size {self.c.size} but total columns are {self.n}")
        if self.row0 + self.n_d > self.m:
            raise ValueError("diagonal block exceeds row count (row0 + n_d > m)")

        self.idx_d = slice(0, self.n_d)
        self.idx_s = slice(self.n_d, self.n_d + self.n_s)
        self.idx_f = slice(self.n_d + self.n_s, self.n)

        # CHOLMOD symbolic factorization of the normal matrix, built lazily and
        # reused across iterations (see ``_symbolic_factor``).
        self._sym_factor = None
        self._sym_ready = False
        # Last successful regularization-ladder rung (list for mutability), kept
        # across iterations so the factorization warm-starts there (see #4).
        self._reg_rung = [0]
        self._reg_rung_dense = [0]

    # -- matrix-vector products -------------------------------------------------

    def A_matvec(self, v):
        """A @ v  (v length n)."""
        v = np.asarray(v, dtype=float)
        out = np.zeros(self.m)
        if self.n_d:
            out[self.row0:self.row0 + self.n_d] += self.A_diag * v[self.idx_d]
        if self.n_s:
            out += self.A_sparse @ v[self.idx_s]
        if self.n_f:
            out += self.A_dense @ v[self.idx_f]
        return out

    def AT_matvec(self, w):
        """A^T @ w  (w length m) -> length n."""
        w = np.asarray(w, dtype=float)
        out = np.empty(self.n)
        if self.n_d:
            out[self.idx_d] = self.A_diag * w[self.row0:self.row0 + self.n_d]
        if self.n_s:
            out[self.idx_s] = self.A_sparse.T @ w
        if self.n_f:
            out[self.idx_f] = self.A_dense.T @ w
        return out

    def full_sparse(self):
        """The full ``A`` as a CSR matrix (m x n)."""
        blocks = []
        if self.n_d:
            rows = np.arange(self.row0, self.row0 + self.n_d)
            cols = np.arange(self.n_d)
            blocks.append(sparse.csr_matrix(
                (self.A_diag, (rows, cols)), shape=(self.m, self.n_d)))
        if self.n_s:
            blocks.append(self.A_sparse)
        if self.n_f:
            blocks.append(sparse.csr_matrix(self.A_dense))
        if blocks:
            return sparse.hstack(blocks, format="csr")
        return sparse.csr_matrix((self.m, self.n), dtype=float)


# ---------------------------------------------------------------------------
# Linear solvers for the SPD normal matrix
# ---------------------------------------------------------------------------

_DENSE_M = 400       # m below this: assemble dense M and use LAPACK
_WOODBURY_MAX = 64   # n_f above this: assemble dense M instead of Woodbury
_EQUIL_PASSES = 6    # row/column equilibration sweeps in the preprocessor
_AGGRESSIVE_STEP = 0.9995  # classic Mehrotra boundary-step factor


def _cholmod_factor(M_csc):
    if _cholmod is None:
        return None
    M = M_csc.tocsc()
    # scikit-sparse >= 0.4: ``cho_factor`` returns a factor with a ``.solve``
    # method (``.solve_A`` was removed); scikit-sparse < 0.4: ``cholesky``
    # returns a factor with ``.solve_A``.
    if hasattr(_cholmod, "cho_factor"):
        try:
            return _cholmod.cho_factor(M)
        except Exception:
            return None
    try:
        return _cholmod.cholesky(M)
    except Exception:
        return None


def _apply_factor(factor, B):
    if hasattr(factor, "solve_A"):          # old scikit-sparse (< 0.4) factor
        return np.asarray(factor.solve_A(B), dtype=float)
    # scikit-sparse (>= 0.4) CholeskyFactor or SuperLU
    return np.asarray(factor.solve(B), dtype=float)


def _symbolic_factor(data, M_csc):
    """Lazily cache (on ``data``) a reusable CHOLMOD factor for the normal matrix.

    ``M_s = A_sparse Theta A_sparse^T + diag(g)`` has a sparsity pattern that is
    independent of ``Theta`` (``theta > 0`` never changes which entries are
    nonzero), so the fill-reducing ordering is computed once — from the first,
    positive-definite ``M_csc`` — and every later numeric factorization reuses it
    via ``factor.factorize``.  Returns ``None`` when scikit-sparse is unavailable
    (the SuperLU fallback re-analyzes instead).
    """
    if data._sym_ready:
        return data._sym_factor
    data._sym_ready = True
    data._sym_factor = None
    if _cholmod is None or not hasattr(_cholmod, "cho_factor"):
        return None
    try:
        data._sym_factor = _cholmod.cho_factor(M_csc.tocsc())
    except Exception:
        data._sym_factor = None
    return data._sym_factor


def _factor_sparse(M_csc, sym=None, rung=None):
    """Return a callable ``B -> M^-1 B`` with regularization retry.

    ``sym`` is an optional reusable CHOLMOD factor (see :func:`_symbolic_factor`)
    whose ordering is reused for the numeric factorization via ``factorize``,
    avoiding a fresh ordering/analysis on every iteration.  On any failure the
    call falls back to the original analyze+factorize path (and stops reusing
    ``sym``), so a broken reuse can never change the result.

    ``rung`` is an optional mutable ``[i]`` holder for the last regularization
    rung that succeeded; the ladder tries it first on the next call (warm start)
    before falling back through the full ascending ladder, so a persistently
    singular normal matrix does not re-try the known-failing base each iteration.
    """
    M_csc = M_csc.tocsc()
    diag = M_csc.diagonal()
    scale = float(diag.mean()) if diag.size and diag.mean() > 0 else 1.0
    # Proactive static regularization: always factor M + delta*I with a tiny
    # delta = 1e-14 * mean(diag) (near machine epsilon relative to the diagonal),
    # so a numerically-singular normal matrix is SPD from the start and never
    # triggers CHOLMOD's "not positive definite" path, while being negligible for
    # factorable-but-ill-conditioned matrices.  Escalate only if the base fails.
    regs = (1e-14 * scale, 1e-12 * scale, 1e-10 * scale, 1e-8 * scale)
    cache = {}
    reuse = [sym is not None]

    def factor_for(reg):
        if reg not in cache:
            M = M_csc + sparse.identity(M_csc.shape[0], format="csc") * reg
            f = None
            if reuse[0] and sym is not None:
                try:
                    sym.factorize(M.tocsc())
                    f = sym
                except Exception:
                    f = None
                    reuse[0] = False
            if f is None:
                f = _cholmod_factor(M)
            if f is None and _cholmod is None:
                # CHOLMOD not installed at all -> SuperLU fallback.  (When CHOLMOD
                # is present but rejects this M as indefinite, leave f = None so the
                # regularization loop advances instead of factoring a singular M.)
                try:
                    f = splu(M.tocsc())
                except Exception:
                    f = None
            cache[reg] = f
        return cache[reg]

    def solve(B):
        B = np.asarray(B, dtype=float)
        order = list(range(len(regs)))
        if rung is not None:
            k = int(rung[0])
            if 0 <= k < len(regs):
                order.remove(k)
                order.insert(0, k)          # try last-successful rung first
        for i in order:
            f = factor_for(regs[i])
            if f is None:
                continue
            try:
                out = _apply_factor(f, B)
                if np.all(np.isfinite(out)):
                    if rung is not None:
                        rung[0] = i
                    return out
            except Exception:
                continue
        raise NumericalError("sparse normal-equation factorization/solve failed")

    return solve


def _factor_dense(M, rung=None):
    """Return a callable ``B -> M^-1 B`` (dense SPD) with regularization retry.

    ``rung`` is the warm-start holder described in :func:`_factor_sparse`.
    """
    M = np.asarray(M, dtype=float)
    M = (M + M.T) / 2.0
    diag = np.diag(M)
    scale = float(diag.mean()) if diag.size and diag.mean() > 0 else 1.0
    # Proactive static regularization (see ``_factor_sparse``).
    regs = (1e-14 * scale, 1e-12 * scale, 1e-10 * scale, 1e-8 * scale)
    cache = {}

    def factor_for(reg):
        if reg not in cache:
            M2 = M + reg * np.eye(M.shape[0])
            try:
                cache[reg] = cho_factor(M2)
            except Exception:
                cache[reg] = None
        return cache[reg]

    def solve(B):
        B = np.asarray(B, dtype=float)
        order = list(range(len(regs)))
        if rung is not None:
            k = int(rung[0])
            if 0 <= k < len(regs):
                order.remove(k)
                order.insert(0, k)
        for i in order:
            f = factor_for(regs[i])
            if f is None:
                continue
            try:
                out = cho_solve(f, B)
                if np.all(np.isfinite(out)):
                    if rung is not None:
                        rung[0] = i
                    return out
            except Exception:
                continue
        raise NumericalError("dense normal-equation factorization/solve failed")

    return solve


class _NormalEquation:
    """Solves ``(A Theta A^T) dy = rhs`` exploiting the column partition.

    * no dense columns  -> sparse Cholesky / LU on the sparse part;
    * dense, small m    -> assemble dense M, LAPACK ``?potrf``;
    * dense, large m    -> product-form (Woodbury) via the sparse factor.
    """

    def __init__(self, data, theta):
        self._data = data
        self._theta = np.asarray(theta, dtype=float)
        self._ready = False
        self._solve = None
        self._U = self._Z = self._ss = self._H_solve = None

    def _prepare(self):
        if self._ready:
            return
        data, theta = self._data, self._theta
        g = np.zeros(data.m)
        if data.n_d:
            g[data.row0:data.row0 + data.n_d] += (data.A_diag ** 2) * theta[data.idx_d]
        if data.n_s:
            # Column-scale by theta elementwise (A.multiply(theta) == A @ diag(theta))
            # instead of forming the diagonal and doing two sparse matmuls.  Note
            # ``A * theta[None, :]`` is matmul (not elementwise) in scipy >= 1.16.
            M_s = data.A_sparse.multiply(theta[data.idx_s]) @ data.A_sparse.T
        else:
            M_s = sparse.csr_matrix((data.m, data.m))
        M_s = (M_s + sparse.diags(g)).tocsc()

        if data.n_f == 0:
            self._solve = _factor_sparse(M_s, sym=_symbolic_factor(data, M_s),
                                         rung=data._reg_rung)
        elif data.m <= _DENSE_M or data.n_f > _WOODBURY_MAX:
            M = M_s.toarray() + (data.A_dense * theta[data.idx_f]) @ data.A_dense.T
            self._solve = _factor_dense(M, rung=data._reg_rung_dense)
        else:
            U = data.A_dense * np.sqrt(theta[data.idx_f])   # m x n_f
            ss = _factor_sparse(M_s, sym=_symbolic_factor(data, M_s),
                                rung=data._reg_rung)
            Z = ss(U)                                        # m x n_f
            H = np.eye(data.n_f) + U.T @ Z
            self._U, self._Z, self._ss = U, Z, ss
            self._H_solve = _factor_dense(H, rung=data._reg_rung_dense)
        self._ready = True

    def solve(self, rhs):
        self._prepare()
        if self._solve is not None:
            return self._solve(rhs)
        q = self._ss(rhs)
        w = self._H_solve(self._U.T @ q)
        return q - self._Z @ w


# ---------------------------------------------------------------------------
# Newton direction (Nesterov-Todd) for the feasible-start IPM
# ---------------------------------------------------------------------------

def _refined_solve(normal, data, theta, rhs):
    """Solve ``M dy = rhs`` (``M = A Theta A^T``) with one iterative-refinement
    step, reusing the factorization already built inside ``normal``.

    ``normal`` is a :class:`_NormalEquation`; ``theta`` is the NT scaling
    ``x/s``.  The refinement is skipped when the first solve is already at
    working precision, so well-conditioned problems pay only two extra matvecs.
    """
    dy = normal.solve(rhs)
    Mdy = data.A_matvec(theta * data.AT_matvec(dy))
    res = rhs - Mdy
    if float(np.linalg.norm(res)) > 1e-12 * (1.0 + float(np.linalg.norm(rhs))):
        dy = dy + normal.solve(res)
    return dy


def _newton_direction(data, x, y, s, rc, normal=None):
    """One NT step.  ``rc`` is the complementarity target residual
    (``sigma*mu*e - X s e`` plus an optional Mehrotra second-order term)."""
    r_p = data.b - data.A_matvec(x)
    r_d = data.c - data.AT_matvec(y) - s
    theta = x / s
    if normal is None:
        normal = _NormalEquation(data, theta)
    # rhs = r_p + A Theta r_d - A S^{-1} r_c
    rhs = r_p + data.A_matvec(theta * r_d) - data.A_matvec(rc / s)
    dy = _refined_solve(normal, data, theta, rhs)
    ds = r_d - data.AT_matvec(dy)
    # Compute dx as (rc - X ds)/s rather than rc/s - theta*ds: the latter
    # subtracts two large, nearly-equal numbers (rc/s and theta*ds) and loses
    # precision when x/s is extreme near the boundary.
    dx = (rc - x * ds) / s
    return dx, dy, ds, normal


# ---------------------------------------------------------------------------
# Neighborhoods and conservative step
# ---------------------------------------------------------------------------

@dataclass
class _Config:
    direction: str
    neighborhood: str
    tol_opt: float
    tol_feas: float
    max_iter: int
    gamma: float
    theta_pred: float
    theta_corr: float
    no_progress_k: int
    aggressive: bool = False


_MIN_STEP = 1e-14
_NO_PROGRESS_TOL = 1e-4   # require >= 0.01% gap decrease per iteration for "progress"
_GAP_FLOOR_REL = 1e-14    # gap below this fraction of its initial value is converged


def _no_progress(mu_new, mu_old, mu0):
    """True when the duality gap has stopped improving this iteration.

    Near machine precision ``mu`` oscillates by several percent in relative
    terms, so a pure ``mu_new < mu_old`` test never trips reliably (the
    ``1 - 1e-12`` factor rounds to ``1``).  Once the gap is within
    ``_GAP_FLOOR_REL`` of its initial value it is treated as converged, and any
    residual non-improvement is a genuine stall rather than rounding noise.
    """
    if mu_new <= _GAP_FLOOR_REL * mu0:
        return True
    return mu_new >= mu_old * (1.0 - _NO_PROGRESS_TOL)


def _alpha_max(v, dv):
    neg = dv < 0
    if not np.any(neg):
        return np.inf
    return float(np.min(-v[neg] / dv[neg]))


def _mu(xv, sv):
    return float(xv @ sv / xv.size)


def _in_neighborhood(xv, sv, cfg, which):
    """``which`` in {"predictor","corrector","mehrotra"}.

    ``cfg.neighborhood`` selects the central-path neighborhood:
    "narrow" -> N_2(theta), "inf" -> N_inf(theta), "wide" -> N_-inf(gamma).
    """
    mu = _mu(xv, sv)
    if cfg.neighborhood == "wide":
        return bool(np.all(xv * sv >= cfg.gamma * mu))
    theta = cfg.theta_corr if which == "corrector" else cfg.theta_pred
    dev = xv * sv - mu
    if cfg.neighborhood == "inf":
        return float(np.max(np.abs(dev))) <= theta * mu
    return float(np.linalg.norm(dev)) <= theta * mu


def _step_to_neighborhood(xv, sv, dxv, dsv, cfg, which):
    amax = min(_alpha_max(xv, dxv), _alpha_max(sv, dsv))
    a = 1.0 if not np.isfinite(amax) else min(amax, 1.0)
    while a > _MIN_STEP:
        xn = xv + a * dxv
        sn = sv + a * dsv
        if np.min(xn) <= 0.0 or np.min(sn) <= 0.0:
            a *= 0.5
            continue
        if _in_neighborhood(xn, sn, cfg, which):
            return a
        a *= 0.5
    return 0.0


# ---------------------------------------------------------------------------
# Predictor-corrector iterations (feasible-start)
# ---------------------------------------------------------------------------

def _mty_iteration(data, x, y, s, cfg):
    mu = float(x @ s / data.n)
    # predictor (affine)
    dx, dy, ds, _ = _newton_direction(data, x, y, s, -(x * s))
    alpha = _step_to_neighborhood(x, s, dx, ds, cfg, "predictor")
    if alpha <= _MIN_STEP:
        return None
    xp = x + alpha * dx
    sp = s + alpha * ds
    yp = y + alpha * dy
    # corrector (centering) at the predictor endpoint
    mup = float(xp @ sp / data.n)
    dx2, dy2, ds2, _ = _newton_direction(data, xp, yp, sp, mup - xp * sp)
    x2, s2, y2 = xp + dx2, sp + ds2, yp + dy2
    if (np.min(x2) <= 0.0 or np.min(s2) <= 0.0
            or not _in_neighborhood(x2, s2, cfg, "corrector")):
        a2 = _step_to_neighborhood(xp, sp, dx2, ds2, cfg, "corrector")
        x2, s2, y2 = xp + a2 * dx2, sp + a2 * ds2, yp + a2 * dy2
    return x2, y2, s2, mu


def _mehrotra_iteration(data, x, y, s, cfg):
    mu = float(x @ s / data.n)
    # affine predictor
    dx_aff, dy_aff, ds_aff, normal = _newton_direction(data, x, y, s, -(x * s))
    # trial mu_aff from a step toward the boundary (capped at 1)
    amax = min(_alpha_max(x, dx_aff), _alpha_max(s, ds_aff))
    if cfg.aggressive:
        a_trial = _AGGRESSIVE_STEP * amax if np.isfinite(amax) else 1.0
    else:
        a_trial = 1.0 if not np.isfinite(amax) else min(1.0, amax)
    mu_aff = float((x + a_trial * dx_aff) @ (s + a_trial * ds_aff) / data.n)
    sigma = min(max((mu_aff / mu) ** 3, 0.0), 1.0)
    # corrector with second-order term, reusing the factorization
    rc = sigma * mu - x * s - dx_aff * ds_aff
    dx, dy, ds, _ = _newton_direction(data, x, y, s, rc, normal=normal)
    if cfg.aggressive:
        # classic Mehrotra boundary step (no neighborhood enforcement)
        amax = min(_alpha_max(x, dx), _alpha_max(s, ds))
        alpha = _AGGRESSIVE_STEP * amax if np.isfinite(amax) else 1.0
    else:
        alpha = _step_to_neighborhood(x, s, dx, ds, cfg, "mehrotra")
        if alpha < _MIN_STEP:  # safeguard: fall back to a centering step
            dx, dy, ds, _ = _newton_direction(data, x, y, s, mu - x * s,
                                              normal=normal)
            alpha = _step_to_neighborhood(x, s, dx, ds, cfg, "mehrotra")
            if alpha < _MIN_STEP:
                return None
    return x + alpha * dx, y + alpha * dy, s + alpha * ds, mu


def _center_lp(data, x, y, s, cfg):
    """Center the iterate into ``cfg``'s neighborhood (pure sigma=1 steps).

    Used when adaptive mode switches from a wide to a narrow neighborhood: the
    wide-neighborhood point may lie outside the narrow one.  A full centering
    (sigma=1) Newton step pulls the point toward the central path; a few such
    steps bring it inside.  Unlike :func:`_step_to_neighborhood`, this takes a
    *forward* step (capped only by positivity), because the starting point is
    outside the neighborhood and shrinking the step would only return to it.
    """
    for _ in range(8):
        if _in_neighborhood(x, s, cfg, "corrector"):
            break
        mu = float(x @ s / data.n)
        dx, dy, ds, _ = _newton_direction(data, x, y, s, mu - x * s)
        amax = min(_alpha_max(x, dx), _alpha_max(s, ds))
        alpha = 1.0 if not np.isfinite(amax) else min(1.0, 0.99 * amax)
        if alpha <= _MIN_STEP:
            break
        x, y, s = x + alpha * dx, y + alpha * dy, s + alpha * ds
    return x, y, s


# ---------------------------------------------------------------------------
# Preprocessing (scaling / equilibration)
# ---------------------------------------------------------------------------

@dataclass
class _Scaling:
    """Recovers original-problem quantities from the scaled problem.

    Preprocessing maps ``A -> diag(row) A diag(col)``, ``b -> row*b/b_norm``,
    ``c -> col*c/c_norm`` (elementwise), and drops dependent rows.  The
    recover_*/scale_* helpers undo this exactly for ``x, y, s``, the duality
    gap ``mu`` and the objective.
    """
    b_norm: float
    c_norm: float
    row: np.ndarray          # length m' (the kept rows only)
    col: np.ndarray          # length n
    keep: np.ndarray         # None, or a boolean mask over the original m rows

    # scaled -> original
    def recover_x(self, x): return self.b_norm * self.col * x
    def recover_s(self, s): return self.c_norm * s / self.col
    def recover_mu(self, mu): return self.b_norm * self.c_norm * mu
    def recover_scale(self, val):
        """Recover an objective/gap quantity (all scale by b_norm * c_norm)."""
        return self.b_norm * self.c_norm * val
    def recover_objective(self, c_scaled, x_scaled):
        return float(c_scaled @ x_scaled) * self.b_norm * self.c_norm

    def recover_y(self, y):
        y = self.c_norm * self.row * y
        if self.keep is not None:
            full = np.zeros(self.keep.size)
            full[self.keep] = y
            y = full
        return y

    # original -> scaled (for the starting point of feasible_ipm)
    def scale_x(self, x): return x / (self.b_norm * self.col)
    def scale_s(self, s): return s * self.col / self.c_norm

    def scale_y(self, y):
        y = np.asarray(y, dtype=float)
        if self.keep is not None:
            y = y[self.keep]
        return y / (self.c_norm * self.row)


def _row_max_abs(A_d, A_s, A_f, m, n_d, n_s, n_f, row0):
    r = np.zeros(m)
    if n_d:
        r[row0:row0 + n_d] = np.abs(A_d)
    if n_s:
        r = np.maximum(r, np.abs(A_s).max(axis=1).toarray().ravel())
    if n_f:
        r = np.maximum(r, np.abs(A_f).max(axis=1))
    return r


def _col_max_abs(A_d, A_s, A_f, n_d, n_s, n_f):
    c = np.zeros(n_d + n_s + n_f)
    if n_d:
        c[:n_d] = np.abs(A_d)
    if n_s:
        c[n_d:n_d + n_s] = np.abs(A_s).max(axis=0).toarray().ravel()
    if n_f:
        c[n_d + n_s:] = np.abs(A_f).max(axis=0)
    return c


def _independent_rows(A_full, tol):
    """Boolean mask of linearly independent rows of ``A_full`` (CSR).

    Uses a rank-revealing QR with column pivoting on the Gram matrix
    ``A A^T`` (its columns are dependent exactly where the rows of ``A`` are),
    so a maximal independent set of its columns gives the independent rows.
    """
    m = A_full.shape[0]
    if m <= 1:
        return np.ones(m, dtype=bool)
    M = (A_full @ A_full.T).toarray()          # m x m Gram matrix
    R, P = qr(M, mode="r", pivoting=True)
    diag = np.abs(np.diag(R))
    if diag.size == 0:
        return np.zeros(m, dtype=bool)
    rank = int(np.sum(diag > tol * diag[0]))
    keep = np.zeros(m, dtype=bool)
    keep[P[:rank]] = True
    return keep


def _preprocess(A_diag, A_sparse, A_dense, b, c, row0=0, rank_tol=1e-8):
    """Normalize ``b``, ``c`` to O(1), equilibrate ``A``, and drop dependent rows.

    Returns ``(A_diag, A_sparse, A_dense, b, c, scaling)`` for the reduced,
    full-row-rank scaled problem.  Independent b/c normalization is what keeps
    the embedding off the tau -> 0 ray (e.g. dfl001, bnl1); equilibration tames
    the condition number; dependent-row removal makes the normal matrix
    ``A Theta A^T`` positive definite.
    """
    b = np.array(b, dtype=float).ravel()
    c = np.array(c, dtype=float).ravel()
    b_norm = float(np.max(np.abs(b))) if b.size else 1.0
    c_norm = float(np.max(np.abs(c))) if c.size else 1.0
    if b_norm == 0.0:
        b_norm = 1.0
    if c_norm == 0.0:
        c_norm = 1.0
    b = b / b_norm
    c = c / c_norm

    m = b.size
    A_d = (np.array(A_diag, dtype=float).ravel()
           if A_diag is not None else np.zeros(0))
    A_s = (sparse.csr_matrix(A_sparse, dtype=float).copy()
           if A_sparse is not None else sparse.csr_matrix((m, 0)))
    A_f = (np.array(A_dense, dtype=float)
           if A_dense is not None else np.empty((m, 0)))
    if A_f.ndim == 1:
        A_f = A_f.reshape(-1, 1)
    n_d, n_s, n_f = A_d.size, A_s.shape[1], A_f.shape[1]
    n = n_d + n_s + n_f

    row_scale = np.ones(m)
    col_scale = np.ones(n)
    for _ in range(_EQUIL_PASSES):
        r = _row_max_abs(A_d, A_s, A_f, m, n_d, n_s, n_f, row0)
        r[r == 0.0] = 1.0
        if n_d:
            A_d = A_d / r[row0:row0 + n_d]
        if n_s:
            A_s = sparse.diags(1.0 / r) @ A_s
        if n_f:
            A_f = A_f / r[:, None]
        b = b / r
        row_scale = row_scale / r

        cc = _col_max_abs(A_d, A_s, A_f, n_d, n_s, n_f)
        cc[cc == 0.0] = 1.0
        if n_d:
            A_d = A_d / cc[:n_d]
        if n_s:
            A_s = A_s @ sparse.diags(1.0 / cc[n_d:n_d + n_s])
        if n_f:
            A_f = A_f / cc[n_d + n_s:][None, :]
        c = c / cc
        col_scale = col_scale / cc

    # Detect and drop dependent rows (only when the equilibrated A is not full
    # row rank).  A cheap CHOLMOD test on A A^T short-circuits the (dense) QR.
    keep = None
    full = LPData(b, c, A_d if n_d else None,
                  A_s if n_s else None, A_f if n_f else None,
                  row0).full_sparse()
    if _cholmod_factor((full @ full.T).tocsc()) is None:
        keep = _independent_rows(full, rank_tol)
        if not np.all(keep):
            # Drop dependent rows only if they are redundant, i.e. b is
            # consistent with the row dependency.  Otherwise Ax = b is linearly
            # infeasible and the embedding should certify it (so keep A intact).
            A_red = full[keep, :].tocsr()
            b_red = b[keep]
            factor = _cholmod_factor((A_red @ A_red.T).tocsc())
            if factor is not None:
                y = np.asarray(_apply_factor(factor, b_red.reshape(-1, 1)),
                               dtype=float).ravel()
                res = float(np.linalg.norm(full @ (A_red.T @ y) - b))
                if res <= rank_tol * (1.0 + float(np.linalg.norm(b))):
                    # Redundant rows removed; fold the reduced A into a single
                    # sparse block (row removal breaks the compact diag block).
                    full = A_red
                    A_d, A_s, A_f = None, full, None
                    b = b_red
                    row_scale = row_scale[keep]
                else:
                    keep = None
            else:
                keep = None
        else:
            keep = None

    scaling = _Scaling(b_norm, c_norm, row_scale, col_scale, keep)
    if keep is not None:
        # Dependent rows were dropped: the reduced A is a single sparse block.
        return None, full.tocsr(), None, b, c, scaling
    return (A_d if n_d else None,
            A_s.tocsr() if n_s else None,
            A_f if n_f else None,
            b, c, scaling)


def _numerically_optimal(gap, p_res, d_res, tol_opt, tol_feas):
    """Accept a point as optimal when the normal equations can no longer be
    improved.  The duality gap is at tolerance and the residuals are within a
    modest floor (ill-conditioned problems such as dfl001 cannot reach
    ``tol_feas``; flagging them ``numerical_error`` would discard a correct
    answer)."""
    floor = max(tol_feas, 1e-6)
    return gap <= tol_opt and p_res <= floor and d_res <= floor


def _scaled_errors(data, x, y, s):
    """DIMACS-style scaled residuals and duality gap.

    Relative to the problem data scale, so they are meaningful on badly-scaled
    problems (e.g. dfl001, whose ``c`` ~ 1e7) where the raw residuals are not.
    Uses the 2-norm for consistency with the raw residuals.
    """
    rp = data.b - data.A_matvec(x)
    rd = data.c - data.AT_matvec(y) - s
    cx = float(data.c @ x)
    by = float(data.b @ y)
    p_rel = float(np.linalg.norm(rp) / (1.0 + np.linalg.norm(data.b)))
    d_rel = float(np.linalg.norm(rd) / (1.0 + np.linalg.norm(data.c)))
    gap_rel = float(abs(cx - by) / (1.0 + abs(cx) + abs(by)))
    return p_rel, d_rel, gap_rel


# ---------------------------------------------------------------------------
# Basis identification + polishing (crossover to a vertex)
# ---------------------------------------------------------------------------

def _select_basis(A_csc, score, tol):
    """Greedily select a maximal linearly independent set of columns of ``A_csc``.

    Columns are considered in decreasing ``score`` (complementarity basicness,
    ``x_j / (x_j + s_j)``); each is accepted only if it raises the rank, i.e. it
    is linearly independent of the columns already chosen.  Independence is
    tested with modified Gram-Schmidt plus one selective reorthogonalization
    pass (DGKS), so near-dependent columns do not corrupt the orthonormal basis.
    Returns the sorted column indices.  A naive "top-m by score" is *not* a
    basis — on degenerate problems its columns are linearly dependent and the
    basis matrix is singular (afiro: 21/27, bnl1: 521/643 independent).
    """
    m = A_csc.shape[0]
    if m == 0:
        return np.empty(0, dtype=int)

    col_norm = np.asarray(A_csc.multiply(A_csc).sum(axis=0)).ravel()
    floor = tol * float(col_norm.max()) if col_norm.size else 0.0
    order = np.argsort(-score, kind="stable")

    Q = np.zeros((m, 0))          # orthonormal basis of the selected columns
    selected = []
    eta = 0.5                      # DGKS reorthogonalization threshold
    for j in order:
        na = float(col_norm[j])
        if na <= floor:            # (near-)zero column is dependent by definition
            continue
        a = np.asarray(A_csc[:, j].toarray()).ravel()
        v = a - Q @ (Q.T @ a)
        r = float(np.linalg.norm(v))
        if r <= eta * na:          # nearly dependent: reorthogonalize once
            v = v - Q @ (Q.T @ v)
            r = float(np.linalg.norm(v))
        if r > tol * na:           # independent of everything selected so far
            Q = np.hstack([Q, (v / r)[:, None]])
            selected.append(int(j))
            if len(selected) == m:
                break
    return np.sort(np.asarray(selected, dtype=int))


_POLISH_MAX_PIVOTS = 20000    # hard bound on simplex pivots during crossover
_POLISH_MAX_M = 1000         # skip crossover above this many constraints (too slow)


def _pivot_phase(A_csc, b, c_obj, B, tol, max_pivots):
    """One primal-simplex phase (Dantzig entering, Bland leaving) to optimality.

    From a *primal-feasible* basis ``B`` (``x_B >= 0``) of the full-row-rank
    matrix ``A_csc``, minimize ``c_obj^T x`` subject to ``A x = b, x >= 0``.
    Returns ``(x, y, s, B)`` — a primal-dual optimal pair with ``x``/``s``
    complementary and non-negative to within ``tol`` — or ``None`` if the pivot
    budget runs out or a factorization fails.  Dantzig's most-negative-reduced-
    cost rule (much faster than Bland's on degenerate problems) is combined with
    Bland's ratio-tie-break on the leaving variable; the pivot budget is the
    safety net against cycling.
    """
    m, n = A_csc.shape
    A = A_csc.tocsc()
    B = list(B)

    for _ in range(max_pivots):
        try:
            lu = splu(A[:, B])
            x_B = np.asarray(lu.solve(b), dtype=float).ravel()
            y = np.asarray(lu.solve(c_obj[B], trans="T"), dtype=float).ravel()
        except Exception:
            return None
        s_full = c_obj - A.T @ y                     # reduced costs, all columns
        entering = int(np.argmin(s_full))            # Dantzig: most negative
        if s_full[entering] >= -tol:
            x = np.zeros(n)
            x[B] = np.clip(x_B, 0.0, None)
            return x, y, np.clip(s_full, 0.0, None), B

        d = np.asarray(lu.solve(A[:, entering].toarray().ravel()),
                       dtype=float).ravel()
        best = np.inf
        leave = -1
        for i in range(m):                           # ratio test + Bland tie-break
            if d[i] > tol:
                r = x_B[i] / d[i]
                if r < best - 1e-12 or (abs(r - best) <= 1e-12
                                        and B[i] < (B[leave] if leave >= 0 else n)):
                    best, leave = r, i
        if leave < 0:
            return None                              # unbounded below
        B[leave] = entering
    return None                                      # pivot budget exhausted


def _simplex_crossover(A_csc, b, c, B0, tol, max_pivots):
    """Two-phase primal simplex from a candidate basis ``B0`` to a true vertex.

    Returns ``(x, y, s)``, a primal-dual optimal pair (``x >= 0``, ``s >= 0``,
    ``x`` and ``s`` complementary) in the *given* coordinates, or ``None`` when
    the problem is infeasible/unbounded or the pivot budget is exhausted.  Rows
    with ``b_i < 0`` are flipped by ±1 first so the artificial starting basis is
    feasible; ``x`` is unchanged by the flip and ``y`` is flipped back.
    """
    m, n = A_csc.shape
    b = np.asarray(b, dtype=float).ravel()
    c = np.asarray(c, dtype=float).ravel()
    sign = np.where(b < 0.0, -1.0, 1.0)
    A_flip = (sparse.diags(sign) @ A_csc).tocsc()
    b_flip = np.abs(b)

    # Fast path: if the candidate basis is already primal-feasible, run Phase II
    # directly (no artificial variables).
    B = [int(j) for j in B0]
    try:
        x_B = np.asarray(splu(A_flip[:, B]).solve(b_flip), dtype=float).ravel()
    except Exception:
        x_B = np.full(m, -1.0)
    if np.all(x_B >= -tol):
        res = _pivot_phase(A_flip, b_flip, c, B, tol, max_pivots)
        if res is not None:
            x, y, s, _ = res
            y = sign * y
            return x, y, c - A_csc.T @ y

    # Phase I: minimize the sum of artificial variables on [A_flip | I].
    A_aug = sparse.hstack([A_flip, sparse.identity(m, format="csc")],
                          format="csc").tocsc()
    c1 = np.concatenate([np.zeros(n), np.ones(m)])
    res = _pivot_phase(A_aug, b_flip, c1, list(range(n, n + m)), tol, max_pivots)
    if res is None:
        return None
    x_aug, _, _, B = res
    if float(np.sum(x_aug[n:])) > tol * (1.0 + float(np.sum(np.abs(x_aug[:n])))):
        return None                                  # primal infeasible

    # Drive any zero-level artificials out of the basis (degenerate pivots).
    B = list(B)
    inB = set(B)
    while any(j >= n for j in B):
        i = next(k for k, j in enumerate(B) if j >= n)
        try:
            lu = splu(A_aug[:, B])
        except Exception:
            return None
        chosen = None
        for e in range(n):                           # Bland: smallest valid column
            if e in inB:
                continue
            d = np.asarray(lu.solve(A_aug[:, e].toarray().ravel()),
                           dtype=float).ravel()
            if abs(d[i]) > tol:
                chosen = e
                break
        if chosen is None:
            return None                              # rank-deficient A (unexpected)
        inB.discard(B[i])
        B[i] = chosen
        inB.add(chosen)

    # Phase II on the original (unflipped) column set.
    res = _pivot_phase(A_flip, b_flip, c, B, tol, max_pivots)
    if res is None:
        return None
    x, y, s, _ = res
    y = sign * y
    return x, y, c - A_csc.T @ y


def _polish(data, x, y, s, tol):
    """Crossover a near-optimal interior point to a true vertex.

    Identifies a candidate optimal basis from the complementarity ratio
    ``x_j / (x_j + s_j)`` (see :func:`_select_basis`), then runs a bounded
    two-phase primal simplex (:func:`_simplex_crossover`) to land exactly on an
    optimal basic feasible solution.  Returns the vertex ``(x, y, s)`` — with
    residuals at factorization precision rather than the interior point's
    ``~1e-6`` — or ``None`` when no optimal vertex is certified, in which case
    the caller keeps the interior point.
    """
    n, m = data.n, data.m
    if n == 0 or m == 0 or m > _POLISH_MAX_M:
        # Crossover refactorizes the m x m basis every pivot, so it is only
        # worthwhile for small/medium problems; on very large (degenerate)
        # instances like dfl001 the interior point is kept.
        return None

    score = x / (x + s)
    A = data.full_sparse().tocsc()
    B = _select_basis(A, score, tol)
    if B.size < m:                  # rank-deficient A: no square basis exists
        return None
    return _simplex_crossover(A, data.b, data.c, B, tol, _POLISH_MAX_PIVOTS)


def _ipm_progress_header(title, m, n, labels=None):
    """Print a SeDuMi-style progress header (column labels).

    ``labels`` optionally replaces the default six column labels (used by
    ``logdet_ipm``, whose first two value columns are the objective and the
    extended gap instead of ``b'y`` and the LP gap)."""
    print(f"\n{title}  (m={m}, n={n})")
    if labels is None:
        labels = ["it", "b'y", "gap", "rate", "p_feas", "d_feas"]
    widths = [4, 12, 11, 8, 11, 11]
    print(" " + labels[0].rjust(widths[0]) + " : " + " ".join(
        c.rjust(w) for c, w in zip(labels[1:], widths[1:])))


def _ipm_progress_line(it, dobj, gap, rate, pfeas, dfeas):
    """Print one SeDuMi-style iteration line."""
    vals = [f"{dobj:.3e}", f"{gap:.3e}",
            "-" if rate is None else f"{rate:.4f}",
            f"{pfeas:.3e}", f"{dfeas:.3e}"]
    widths = [12, 11, 8, 11, 11]
    print(" " + str(it).rjust(4) + " : " + " ".join(
        v.rjust(w) for v, w in zip(vals, widths)))


def _recover_display(scaling, odata, x_e, y_e, s_e, dobj, gap):
    """Recover ``(dobj, gap, pfeas, dfeas)`` to the original problem's scale."""
    if scaling is not None:
        x_e = scaling.recover_x(x_e)
        y_e = scaling.recover_y(y_e)
        s_e = scaling.recover_s(s_e)
        dobj = scaling.recover_scale(dobj)
        gap = scaling.recover_scale(gap)
    pfeas = float(np.linalg.norm(odata.b - odata.A_matvec(x_e)))
    dfeas = float(np.linalg.norm(odata.c - odata.AT_matvec(y_e) - s_e))
    return dobj, gap, pfeas, dfeas


# ---------------------------------------------------------------------------
# FeasibleIPM
# ---------------------------------------------------------------------------

def feasible_ipm(A_diag, A_sparse, A_dense, b, c, x0, y0, s0, *,
                 direction="mty", neighborhood="wide",
                 tol_opt=1e-8, tol_feas=1e-8, max_iter=500, row0=0,
                 gamma=0.5, theta_pred=0.5, theta_corr=0.25, no_progress_k=20,
                 preprocess=True, rank_tol=1e-8, verbose=False,
                 aggressive=False, adaptive=False, polish=True):
    """Solve ``min c^T x s.t. A x = b, x >= 0`` from a given start.

    ``direction`` in {"mty", "mehrotra"}; ``neighborhood`` in {"narrow" (N_2),
    "inf" (N_inf), "wide" (N_-inf)}.  With ``preprocess`` (default) ``b``,
    ``c`` are normalized to O(1) and ``A`` is equilibrated to unit max-norm;
    the returned ``x, y, s`` and residuals are in the original coordinates.
    With ``aggressive`` (Mehrotra only) the classic 0.9995 boundary step is
    used instead of the neighborhood backtrack, for fewer iterations (at the
    cost of the polynomial worst-case guarantee).  With ``adaptive`` the solver
    starts in the fast Mehrotra/wide regime and, on a stall, warm-restarts in
    the robust MTY/narrow regime instead of returning "no_progress".  With
    ``polish`` (default) a converged "optimal" point is crossed over to a true
    vertex by basis identification (the interior point is kept if no certified
    optimal basis is found).
    """
    x = np.asarray(x0, dtype=float).copy()
    y = np.asarray(y0, dtype=float).copy()
    s = np.asarray(s0, dtype=float).copy()

    scaling = None
    orig = None
    if preprocess:
        orig = (np.array(b, dtype=float, copy=True).ravel(),
                np.array(c, dtype=float, copy=True).ravel(),
                A_diag, A_sparse, A_dense)
        A_diag, A_sparse, A_dense, b, c, scaling = _preprocess(
            A_diag, A_sparse, A_dense, b, c, row0, rank_tol)
        x = scaling.scale_x(x)
        y = scaling.scale_y(y)
        s = scaling.scale_s(s)

    data = LPData(b, c, A_diag, A_sparse, A_dense, row0)
    if x.shape != (data.n,) or s.shape != (data.n,) or y.shape != (data.m,):
        raise ValueError("x0/s0/y0 shapes do not match problem dimensions")
    if np.min(x) <= 0.0 or np.min(s) <= 0.0:
        raise ValueError("x0 and s0 must be strictly positive")
    # original-problem data, for recovering the displayed/final residuals
    odata = (data if scaling is None
             else LPData(orig[0], orig[1], orig[2], orig[3], orig[4], row0))

    def residuals():
        return (float(np.linalg.norm(data.b - data.A_matvec(x))),
                float(np.linalg.norm(data.c - data.AT_matvec(y) - s)))

    mu = float(x @ s / data.n)
    mu0 = mu
    prev_gap = None
    status = "iter_limit"
    it = 0

    if adaptive:
        phases = [("mehrotra", "wide"), ("mty", "narrow")]
    else:
        phases = [(direction, neighborhood)]

    if verbose:
        _ipm_progress_header(
            f"Primal-dual IPM (direction={phases[0][0]}, "
            f"neighborhood={phases[0][1]})", data.m, data.n)

    for ph, (d, nb) in enumerate(phases):
        if it >= max_iter:
            break
        cfg = _Config(d, nb, tol_opt, tol_feas, max_iter,
                      gamma, theta_pred, theta_corr, no_progress_k, aggressive)
        step = _mty_iteration if d == "mty" else _mehrotra_iteration
        no_progress = 0
        if ph > 0:
            # warm-started restart: center into the narrow neighborhood first
            x, y, s = _center_lp(data, x, y, s, cfg)
            mu = float(x @ s / data.n)
            prev_gap = None
            if verbose:
                _ipm_progress_header(
                    f"Primal-dual IPM (restart direction={d}, "
                    f"neighborhood={nb})", data.m, data.n)
        while it < max_iter:
            p_res, d_res = residuals()
            if verbose:
                d_dobj, d_gap, d_p, d_d = _recover_display(
                    scaling, odata, x, y, s, float(data.b @ y), mu)
                _ipm_progress_line(it, d_dobj, d_gap,
                                   None if prev_gap is None else mu / prev_gap,
                                   d_p, d_d)
            if mu <= tol_opt and p_res <= tol_feas and d_res <= tol_feas:
                status = "optimal"
                break

            out = step(data, x, y, s, cfg)
            if out is None:
                status = ("optimal"
                          if _numerically_optimal(mu, p_res, d_res, tol_opt, tol_feas)
                          else "numerical_error")
                break
            x, y, s, mu_old = out

            mu_new = float(x @ s / data.n)
            if not np.isfinite(mu_new) or mu_new < 0.0:
                status = "numerical_error"
                break
            if _no_progress(mu_new, mu_old, mu0):
                no_progress += 1
                if no_progress >= no_progress_k:
                    if ph + 1 < len(phases):
                        break  # stall: switch to the robust phase, warm-started
                    p_res, d_res = residuals()
                    status = ("optimal"
                              if _numerically_optimal(mu_new, p_res, d_res,
                                                      tol_opt, tol_feas)
                              else "no_progress")
                    break
            else:
                no_progress = 0
            prev_gap = mu
            mu = mu_new
            it += 1
        if status != "iter_limit":
            break

    polished = False
    if polish and status == "optimal":
        pol = _polish(data, x, y, s, tol_feas)
        if pol is not None:
            x, y, s = pol
            mu = 0.0
            polished = True

    if scaling is not None:
        x = scaling.recover_x(x)
        y = scaling.recover_y(y)
        s = scaling.recover_s(s)
        mu = scaling.recover_mu(mu)
        p_res = float(np.linalg.norm(odata.b - odata.A_matvec(x)))
        d_res = float(np.linalg.norm(odata.c - odata.AT_matvec(y) - s))
    else:
        p_res, d_res = residuals()
    p_rel, d_rel, gap_rel = _scaled_errors(odata, x, y, s)

    return IPMResult(x=x, y=y, s=s, mu=mu, status=status,
                     iterations=it, primal_res=p_res, dual_res=d_res,
                     primal_rel=p_rel, dual_rel=d_rel, gap_rel=gap_rel,
                     polished=polished)


# ---------------------------------------------------------------------------
# Homogeneous self-dual embedding (Ye-Todd-Mizuno)
# ---------------------------------------------------------------------------

def _hsd_newton(data, x, y, tau, theta, s, kappa, r_p, r_d, r_g, nu, r_cx, r_ct):
    """One Newton step of the homogeneous self-dual embedding (reduced system).

    ``r_cx``/``r_ct`` are the complementarity targets for the (x, s) and
    (tau, kappa) pairs respectively (``sigma*mu*e - X s e`` and
    ``sigma*mu - tau*kappa``, plus an optional Mehrotra second-order term).

    The full (2n + m + 3) Newton system, in column order
    ``[x (n), y (m), tau, theta, s (n), kappa]``, is

        A dx - b dtau + r_p dtheta            = -r1
        A^T dy - c dtau + ds + r_d dtheta     = -r2
        -c^T dx + b^T dy + r_g dtheta - dkappa = -r3
        s^T dx + kappa dtau + x^T ds + tau dkappa - nu dtheta = -r4
        S dx + X ds                           = r_cx
        kappa dtau + tau dkappa               = r_ct

    Rather than factor that augmented matrix (dense rows/columns -> heavy
    fill), eliminate ``ds, dkappa, dx``.  ``dtheta`` decouples, and the
    remaining ``(dy, dtau)`` pair solves a 2x2 block system whose (1,1) block
    is the sparse SPD normal matrix ``M = A Theta A^T`` (``Theta = diag(x/s)``),
    which is handled by :class:`_NormalEquation` (sparse Cholesky / product
    form).  This mirrors the normal-equations strategy of ``feasible_ipm``.
    """
    n, m = data.n, data.m

    # current linear-constraint residuals (kept ~0; included for robustness)
    r1 = data.A_matvec(x) - data.b * tau + r_p * theta
    r2 = data.AT_matvec(y) - data.c * tau + s + r_d * theta
    r3 = float(data.b @ y) - float(data.c @ x) + r_g * theta - kappa
    r4 = float(x @ s) + tau * kappa - nu * theta

    # RHS of the linearized system above (rows (5)/(6) are not negated).
    R1, R2, R3, R4 = -r1, -r2, -r3, -r4
    R5, R6 = r_cx, r_ct

    th = x / s                                   # Theta = diag(x/s)

    # dtheta decouples (self-duality):  e^T R5 + R6 - nu dtheta = R4.
    dtheta = (float(np.sum(R5)) + R6 - R4) / nu

    # Reduce to  [ M       alpha ] [dy]     [ry]
    #            [ beta^T  delta ] [dtau] = [rt]
    # with  M = A Theta A^T,  alpha = -(A Theta c + b),  beta = b - A Theta c,
    #       delta = c^T Theta c + kappa/tau.
    th_c = th * data.c
    g = data.A_matvec(th_c)                     # A Theta c
    alpha = -(g + data.b)
    beta = data.b - g
    delta = float(data.c @ th_c) + kappa / tau

    R5x = R5 / x                                # X^{-1} R5
    th_R5x = th * R5x                           # Theta X^{-1} R5
    th_R2 = th * R2                             # Theta R2
    th_rd = th * r_d                            # Theta r_d
    h = data.A_matvec(th_rd)                    # A Theta r_d

    ry = R1 - data.A_matvec(th_R5x) + data.A_matvec(th_R2) - (h + r_p) * dtheta
    rt = (R3 + R6 / tau + float(data.c @ th_R5x) - float(data.c @ th_R2)
          - (r_g - float(data.c @ th_rd)) * dtheta)

    # Schur complement on M (one factorization, two solves, each refined).
    normal = _NormalEquation(data, th)
    u = _refined_solve(normal, data, th, alpha)  # M^{-1} alpha
    v = _refined_solve(normal, data, th, ry)     # M^{-1} ry
    btu = float(beta @ u)
    sigma = delta - btu
    # sigma = c^T Theta c - (A Theta c)^T M^-1 (A Theta c) + b^T M^-1 b + kappa/tau
    # is a sum of nonnegative terms, but computing it as ``delta - beta^T u``
    # cancels catastrophically when M is ill-conditioned near the boundary
    # (delta and beta^T u are both large and nearly equal).  Guard the division.
    scale = max(abs(delta), abs(btu), 1.0)
    if not np.isfinite(sigma) or abs(sigma) <= 1e-12 * scale:
        sigma = (1.0 if sigma >= 0.0 else -1.0) * 1e-12 * scale
    dtau = (rt - float(beta @ v)) / sigma
    dy = v - dtau * u

    # back-substitute the eliminated variables
    dx = th * (data.AT_matvec(dy) - data.c * dtau + r_d * dtheta + R5x - R2)
    ds = (R5 - s * dx) / x
    dkappa = (R6 - kappa * dtau) / tau

    return dx, dy, dtau, dtheta, ds, dkappa


def _center_hsd(data, x, y, tau, theta, s, kappa, r_p, r_d, r_g, nu, cfg):
    """Center the embedding iterate into ``cfg``'s neighborhood (sigma=1)."""
    n = data.n
    for _ in range(8):
        p = np.concatenate([x, [tau]])
        q = np.concatenate([s, [kappa]])
        if _in_neighborhood(p, q, cfg, "corrector"):
            break
        mu = float((x @ s + tau * kappa) / (n + 1))
        dx, dy, dtau, dtheta, ds, dkappa = _hsd_newton(
            data, x, y, tau, theta, s, kappa, r_p, r_d, r_g, nu,
            mu - x * s, mu - tau * kappa)
        dp = np.concatenate([dx, [dtau]])
        dq = np.concatenate([ds, [dkappa]])
        amax = min(_alpha_max(p, dp), _alpha_max(q, dq))
        alpha = 1.0 if not np.isfinite(amax) else min(1.0, 0.99 * amax)
        if alpha <= _MIN_STEP:
            break
        x = x + alpha * dx
        y = y + alpha * dy
        tau = tau + alpha * dtau
        theta = theta + alpha * dtheta
        s = s + alpha * ds
        kappa = kappa + alpha * dkappa
    return x, y, tau, theta, s, kappa


def embedding_ipm(A_diag, A_sparse, A_dense, b, c, *,
                  target_mu=None, direction="mty", neighborhood="wide",
                  tol_opt=1e-8, tol_feas=1e-8, max_iter=500, row0=0,
                  gamma=0.5, theta_pred=0.5, theta_corr=0.25, no_progress_k=20,
                  preprocess=True, rank_tol=1e-8, verbose=False,
                  aggressive=False, adaptive=False, polish=True):
    """Solve via the homogeneous self-dual embedding (no feasible start needed).

    With ``target_mu`` set, stop once an extracted point is feasible (to
    ``tol_feas``) with duality gap <= ``target_mu`` (Phase-I / feasible-point
    mode).  Otherwise run toward optimality or an infeasibility certificate.
    ``neighborhood`` in {"narrow" (N_2), "inf" (N_inf), "wide" (N_-inf)}.
    With ``preprocess`` (default) ``b``, ``c`` are normalized to O(1) and ``A``
    is equilibrated to unit max-norm; the returned ``x, y, s`` and residuals
    are in the original problem's coordinates.  With ``aggressive`` (Mehrotra
    only) the classic 0.9995 boundary step is used instead of the neighborhood
    backtrack.  With ``adaptive`` the solver starts in the fast Mehrotra/wide
    regime and, on a stall, warm-restarts in the robust MTY/narrow regime
    instead of returning "no_progress".  With ``polish`` (default) a converged
    "optimal" point is crossed over to a true vertex by basis identification
    (skipped in ``target_mu`` mode, which must return a strictly interior
    point for ``feasible_ipm``).
    """
    scaling = None
    orig = None
    if preprocess:
        orig = (np.array(b, dtype=float, copy=True).ravel(),
                np.array(c, dtype=float, copy=True).ravel(),
                A_diag, A_sparse, A_dense)
        A_diag, A_sparse, A_dense, b, c, scaling = _preprocess(
            A_diag, A_sparse, A_dense, b, c, row0, rank_tol)

    data = LPData(b, c, A_diag, A_sparse, A_dense, row0)
    n, m = data.n, data.m
    # original-problem data, for recovering the displayed/final residuals
    odata = (data if scaling is None
             else LPData(orig[0], orig[1], orig[2], orig[3], orig[4], row0))

    # --- interior feasible starting point (by construction) ---
    x = np.ones(n)
    s = np.ones(n)
    y = np.zeros(m)
    tau = 1.0
    theta = 1.0
    kappa = 1.0
    r_p = data.b * tau - data.A_matvec(x)
    r_d = data.c * tau - data.AT_matvec(y) - s
    r_g = float(data.c @ x) - float(data.b @ y) + kappa
    nu = float(x @ s) + tau * kappa

    def extracted_residuals():
        if tau <= 0.0:
            return np.inf, np.inf
        return (float(np.linalg.norm(data.b - data.A_matvec(x) / tau)),
                float(np.linalg.norm(data.c - data.AT_matvec(y) / tau - s / tau)))

    mu = float((x @ s + tau * kappa) / (n + 1))
    mu0 = mu
    prev_gap = None
    status = "iter_limit"
    it = 0
    tau_min = 1e-8

    if adaptive:
        phases = [("mehrotra", "wide"), ("mty", "narrow")]
    else:
        phases = [(direction, neighborhood)]
    ph = 0
    cfg = _Config(phases[0][0], phases[0][1], tol_opt, tol_feas, max_iter,
                  gamma, theta_pred, theta_corr, no_progress_k, aggressive)
    no_progress = 0

    if verbose:
        _ipm_progress_header(
            f"Homogeneous self-dual IPM (direction={phases[0][0]}, "
            f"neighborhood={phases[0][1]})", m, n)

    while it < max_iter:
        # --- termination on the extracted point ---
        p_res, d_res = extracted_residuals()
        gap = None
        if tau > tau_min:
            gap = float(x @ s / (tau * tau * n))
            if verbose:
                d_dobj, d_gap, d_p, d_d = _recover_display(
                    scaling, odata, x / tau, y / tau, s / tau,
                    float(data.b @ (y / tau)), gap)
                _ipm_progress_line(it, d_dobj, d_gap,
                                   None if prev_gap is None else gap / prev_gap,
                                   d_p, d_d)
            if (target_mu is not None and p_res <= tol_feas
                    and d_res <= tol_feas and gap <= target_mu):
                status = "feasible_point"
                break
            if gap <= tol_opt and p_res <= tol_feas and d_res <= tol_feas:
                status = "optimal"
                break
        else:
            # tau -> 0: Farkas infeasibility/unboundedness rays
            if mu <= tol_opt or theta <= tau_min:
                if float(data.b @ y) > tol_feas:      # A^T y <= 0 and b^T y > 0
                    status = "primal_infeasible"
                elif float(data.c @ x) < -tol_feas:   # A x = 0 and c^T x < 0
                    status = "dual_infeasible"
                else:
                    status = "primal_infeasible"
                break

        # --- one predictor-corrector step on the embedding ---
        p = np.concatenate([x, [tau]])
        q = np.concatenate([s, [kappa]])

        d = phases[ph][0]
        if d == "mty":
            # predictor (affine)
            dx, dy, dtau, dtheta, ds, dkappa = _hsd_newton(
                data, x, y, tau, theta, s, kappa, r_p, r_d, r_g, nu,
                -(x * s), -(tau * kappa))
            dp = np.concatenate([dx, [dtau]])
            dq = np.concatenate([ds, [dkappa]])
            alpha = _step_to_neighborhood(p, q, dp, dq, cfg, "predictor")
            if alpha <= _MIN_STEP:
                status = ("optimal"
                          if tau > tau_min and _numerically_optimal(
                              float(x @ s / (tau * tau * n)),
                              p_res, d_res, tol_opt, tol_feas)
                          else "numerical_error")
                break
            xp = x + alpha * dx
            yp = y + alpha * dy
            taup = tau + alpha * dtau
            thetap = theta + alpha * dtheta
            sp = s + alpha * ds
            kappap = kappa + alpha * dkappa
            # corrector (centering)
            mup = float((xp @ sp + taup * kappap) / (n + 1))
            dx2, dy2, dtau2, dtheta2, ds2, dkappa2 = _hsd_newton(
                data, xp, yp, taup, thetap, sp, kappap, r_p, r_d, r_g, nu,
                mup - xp * sp, mup - taup * kappap)
            pp = np.concatenate([xp, [taup]])
            qp = np.concatenate([sp, [kappap]])
            dp2 = np.concatenate([dx2, [dtau2]])
            dq2 = np.concatenate([ds2, [dkappa2]])
            x2 = xp + dx2
            y2 = yp + dy2
            tau2 = taup + dtau2
            theta2 = thetap + dtheta2
            s2 = sp + ds2
            kappa2 = kappap + dkappa2
            if (np.min(np.concatenate([x2, [tau2]])) <= 0.0
                    or np.min(np.concatenate([s2, [kappa2]])) <= 0.0
                    or not _in_neighborhood(np.concatenate([x2, [tau2]]),
                                            np.concatenate([s2, [kappa2]]),
                                            cfg, "corrector")):
                a2 = _step_to_neighborhood(pp, qp, dp2, dq2, cfg, "corrector")
                x2 = xp + a2 * dx2
                y2 = yp + a2 * dy2
                tau2 = taup + a2 * dtau2
                theta2 = thetap + a2 * dtheta2
                s2 = sp + a2 * ds2
                kappa2 = kappap + a2 * dkappa2
            mu_old = mu
            x, y, tau, theta, s, kappa = x2, y2, tau2, theta2, s2, kappa2
        else:  # mehrotra
            dxa, dya, dta, dtha, dsa, dka = _hsd_newton(
                data, x, y, tau, theta, s, kappa, r_p, r_d, r_g, nu,
                -(x * s), -(tau * kappa))
            amax = min(_alpha_max(p, np.concatenate([dxa, [dta]])),
                       _alpha_max(q, np.concatenate([dsa, [dka]])))
            if cfg.aggressive:
                a_trial = _AGGRESSIVE_STEP * amax if np.isfinite(amax) else 1.0
            else:
                a_trial = 1.0 if not np.isfinite(amax) else min(1.0, amax)
            mu_aff = float(((x + a_trial * dxa) @ (s + a_trial * dsa)
                            + (tau + a_trial * dta) * (kappa + a_trial * dka))
                           / (n + 1))
            sigma = min(max((mu_aff / mu) ** 3, 0.0), 1.0)
            # corrector with second-order terms
            r_cx = sigma * mu - x * s - dxa * dsa
            r_ct = sigma * mu - tau * kappa - dta * dka
            dx, dy, dtau, dtheta, ds, dkappa = _hsd_newton(
                data, x, y, tau, theta, s, kappa, r_p, r_d, r_g, nu, r_cx, r_ct)
            dp = np.concatenate([dx, [dtau]])
            dq = np.concatenate([ds, [dkappa]])
            if cfg.aggressive:
                amax2 = min(_alpha_max(p, dp), _alpha_max(q, dq))
                alpha = _AGGRESSIVE_STEP * amax2 if np.isfinite(amax2) else 1.0
            else:
                alpha = _step_to_neighborhood(p, q, dp, dq, cfg, "mehrotra")
                if alpha < 1e-6:  # safeguard (Salahi-Peng-Terlaky): recenter
                    dx, dy, dtau, dtheta, ds, dkappa = _hsd_newton(
                        data, x, y, tau, theta, s, kappa, r_p, r_d, r_g, nu,
                        mu - x * s, mu - tau * kappa)
                    dp = np.concatenate([dx, [dtau]])
                    dq = np.concatenate([ds, [dkappa]])
                    alpha = _step_to_neighborhood(p, q, dp, dq, cfg, "mehrotra")
                    if alpha < _MIN_STEP:
                        status = ("optimal"
                                  if tau > tau_min and _numerically_optimal(
                                      float(x @ s / (tau * tau * n)),
                                      p_res, d_res, tol_opt, tol_feas)
                                  else "numerical_error")
                        break
            mu_old = mu
            x = x + alpha * dx
            y = y + alpha * dy
            tau = tau + alpha * dtau
            theta = theta + alpha * dtheta
            s = s + alpha * ds
            kappa = kappa + alpha * dkappa

        mu_new = float((x @ s + tau * kappa) / (n + 1))
        if not np.isfinite(mu_new) or mu_new < 0.0:
            status = "numerical_error"
            break
        if _no_progress(mu_new, mu_old, mu0):
            no_progress += 1
            if no_progress >= no_progress_k:
                if ph + 1 < len(phases):
                    # stall: warm-restart in the robust regime
                    ph += 1
                    cfg = _Config(phases[ph][0], phases[ph][1], tol_opt,
                                  tol_feas, max_iter, gamma, theta_pred,
                                  theta_corr, no_progress_k, aggressive)
                    x, y, tau, theta, s, kappa = _center_hsd(
                        data, x, y, tau, theta, s, kappa, r_p, r_d, r_g, nu, cfg)
                    mu = float((x @ s + tau * kappa) / (n + 1))
                    prev_gap = None
                    no_progress = 0
                    if verbose:
                        _ipm_progress_header(
                            f"Homogeneous self-dual IPM (restart direction="
                            f"{phases[ph][0]}, neighborhood={phases[ph][1]})", m, n)
                    continue
                p_res, d_res = extracted_residuals()
                gap_check = (float(x @ s / (tau * tau * n))
                             if tau > tau_min else np.inf)
                status = ("optimal"
                          if tau > tau_min and _numerically_optimal(
                              gap_check, p_res, d_res, tol_opt, tol_feas)
                          else "no_progress")
                break
        else:
            no_progress = 0
        if gap is not None:
            prev_gap = gap
        mu = mu_new
        it += 1

    if tau > tau_min:
        p_res, d_res = extracted_residuals()
        gap = float(x @ s / (tau * tau * n))
        x_e, y_e, s_e = x / tau, y / tau, s / tau
        polished = False
        if polish and status == "optimal":
            pol = _polish(data, x_e, y_e, s_e, tol_feas)
            if pol is not None:
                x_e, y_e, s_e = pol
                gap = 0.0
                polished = True
        if scaling is not None:
            x_e = scaling.recover_x(x_e)
            y_e = scaling.recover_y(y_e)
            s_e = scaling.recover_s(s_e)
            gap = scaling.recover_mu(gap)
            p_res = float(np.linalg.norm(odata.b - odata.A_matvec(x_e)))
            d_res = float(np.linalg.norm(odata.c - odata.AT_matvec(y_e) - s_e))
        p_rel, d_rel, gap_rel = _scaled_errors(odata, x_e, y_e, s_e)
        return EmbeddingResult(x=x_e, y=y_e, s=s_e, mu=gap,
                               status=status, iterations=it, tau=tau,
                               theta=theta, primal_res=p_res, dual_res=d_res,
                               primal_rel=p_rel, dual_rel=d_rel, gap_rel=gap_rel,
                               polished=polished)
    if scaling is not None:
        mu = scaling.recover_mu(mu)
    return EmbeddingResult(x=None, y=None, s=None, mu=mu, status=status,
                           iterations=it, tau=tau, theta=theta,
                           primal_res=np.inf, dual_res=np.inf,
                           primal_rel=np.inf, dual_rel=np.inf, gap_rel=np.inf)


# ---------------------------------------------------------------------------
# Log-det LP: min c^T x - sum_j d_j log x_j  s.t.  A x = b, x >= 0
#
# Layered long-step path-following algorithm of Tsuchiya & Xia (2007),
# specialized to LP (N_i = 1, NT direction).  All machinery below is shared
# with the LP solvers above: the Newton system is exactly
# ``_newton_direction`` with the complementarity target residual
# ``rc = t - x*s``, and the layer structure lives only in the region/mu
# bookkeeping and the three-phase driver.  See LP_logdet_prompt.md.
# ---------------------------------------------------------------------------

# relative slack on waypoint/stop comparisons: a step that lands on its target
# does so to ~1 ulp (sigma = mu_t/mu rounds to 1 at the boundary), so the exact
# comparisons ``mu <= target`` / ``gap <= tol`` can miss by one ulp and freeze
# the iterate in a sigma = 1 centering loop; this slack is far below the
# solver's own tolerances and only absorbs that roundoff.
_LOGDET_SLACK = 1e-8
# step sizes below this trigger the centering safeguard (see the driver loop)
_LOGDET_ALPHA_FLOOR = 0.05


def _logdet_levels(d):
    """Levels of the weighted log-det LP for a weight vector ``d``.

    Returns ``(c_hat, LD_list, b)`` (Eqs (4)/(6) of the paper): the distinct
    positive weight values ``c_hat`` sorted decreasing, the nested fixed sets
    ``LD_list[k] = {j : d_j >= c_hat[k]}``, and the region bounds
    ``b = [inf, b_1, ..., b_D, sum(d)]`` with
    ``b_k = sum_{j in LD^k} d_j + c_hat[k] * (n - |LD^k|)`` (b_0 = inf,
    b_{D+1} = sum(d)).  Region d of a feasible point is the largest d with
    ``x^T s <= b_d``, i.e. its fixed set is ``LD^d``.
    """
    d = np.asarray(d, dtype=float).ravel()
    n = d.size
    c_hat = np.sort(np.unique(d[d > 0.0]))[::-1]
    D = c_hat.size
    LD_list = [np.flatnonzero(d >= w) for w in c_hat]
    b = np.empty(D + 2)
    b[0] = np.inf
    for k in range(D):
        idx = LD_list[k]
        b[k + 1] = float(d[idx].sum()) + c_hat[k] * (n - idx.size)
    b[D + 1] = float(d.sum())
    return c_hat, LD_list, b


def _logdet_mu(d, xs_sum, c_hat, LD_list, b):
    """Region index and extended normalized gap of a point with total
    complementarity ``x^T s = xs_sum`` (Eq (7) of the paper).

    The region is the largest ``r`` with ``xs_sum <= b_r`` (b_0 = inf).  In
    region r the fixed set is ``LD^r`` and
    ``mu = (xs_sum - sum_{j in LD^r} d_j) / (n - |LD^r|)``; in the degenerate
    final region where every coordinate is weighted (n - |LD^D| = 0) the
    fallback ``mu = (xs_sum - sum(d)) / n`` is used.
    """
    d = np.asarray(d, dtype=float).ravel()
    n = d.size
    D = c_hat.size
    if D == 0:
        return 0, (xs_sum / n if n else 0.0)
    # b[1:D+1] is decreasing; region = D - (count of b_k >= xs_sum)
    region = D - int(np.searchsorted(b[1:D + 1][::-1], xs_sum, side="left"))
    if region == 0:
        return 0, xs_sum / n
    idx = LD_list[region - 1]
    n_free = n - idx.size
    if n_free > 0:
        return region, (xs_sum - float(d[idx].sum())) / n_free
    return region, (xs_sum - float(d.sum())) / n


def _logdet_in_neighborhood(d, LD_list, x, s, region, mu,
                            neighborhood, beta, theta):
    """Whether ``(x, s)`` lies in the extended-path neighborhood of its own
    region ``region`` with extended gap ``mu`` (Sec. 3 of LP_logdet_prompt.md).

    The path target is ``t_j = d_j`` on the fixed set and ``t_j = mu`` on the
    free coordinates.  narrow -> ``||xs - t||_2 <= theta * mu``; wide ->
    one-sided lower bounds ``xs_j >= d_j - beta*mu`` (fixed) and
    ``xs_j >= (1-beta)*mu`` (free).
    """
    xs = x * s
    if neighborhood == "wide":
        lb = np.full(x.size, (1.0 - beta) * mu)
        if region > 0:
            idx = LD_list[region - 1]
            lb[idx] = d[idx] - beta * mu
        return bool(np.all(xs >= lb))
    t = np.full(x.size, mu)
    if region > 0:
        idx = LD_list[region - 1]
        t[idx] = d[idx]
    return float(np.linalg.norm(xs - t)) <= theta * mu


def _logdet_step_to_neighborhood(d, c_hat, LD_list, b, x, s, dx, ds,
                                 neighborhood, beta, theta):
    """Largest alpha <= 1 keeping the candidate strictly positive and inside
    the extended-path neighborhood, backtracked by 0.5.  Membership is tested
    by recomputing the *candidate's own* region, mu and target (the same
    pattern as :func:`_step_to_neighborhood`)."""
    amax = min(_alpha_max(x, dx), _alpha_max(s, ds))
    a = 1.0 if not np.isfinite(amax) else min(amax, 1.0)
    while a > _MIN_STEP:
        xn = x + a * dx
        sn = s + a * ds
        if np.min(xn) <= 0.0 or np.min(sn) <= 0.0:
            a *= 0.5
            continue
        region, mu = _logdet_mu(d, float(xn @ sn), c_hat, LD_list, b)
        if mu > 0.0 and _logdet_in_neighborhood(
                d, LD_list, xn, sn, region, mu, neighborhood, beta, theta):
            return a
        a *= 0.5
    return 0.0


def _logdet_center(data, d, c_hat, LD_list, b, x, y, s,
                   neighborhood, beta, theta):
    """Center the iterate into the extended-path neighborhood with sigma = 1
    steps (the analog of :func:`_center_lp`).

    Used at the Phase-I handoff: the embedding's wide neighborhood on
    ``(x, tau, s, kappa)`` only implies ``xs_j >= 0.5 * x^T s / (n + 1)`` on
    the extracted point, which is marginally looser than the extended wide
    neighborhood ``xs_j >= 0.5 * mu = 0.5 * x^T s / n`` at LD = {}.  A few
    forward centering steps (sigma = 1 keeps the gap invariant) close the
    gap.  Like :func:`_center_lp` the step is *forward* (capped only by
    positivity), because the start may be outside the neighborhood.
    """
    for _ in range(8):
        region, mu = _logdet_mu(d, float(x @ s), c_hat, LD_list, b)
        if _logdet_in_neighborhood(d, LD_list, x, s, region, mu,
                                   neighborhood, beta, theta):
            break
        t = np.full(data.n, mu)
        if region > 0:
            idx = LD_list[region - 1]
            t[idx] = d[idx]
        dx, dy, ds, _ = _newton_direction(data, x, y, s, t - x * s)
        amax = min(_alpha_max(x, dx), _alpha_max(s, ds))
        alpha = 1.0 if not np.isfinite(amax) else min(1.0, 0.99 * amax)
        if alpha <= _MIN_STEP:
            break
        x, y, s = x + alpha * dx, y + alpha * dy, s + alpha * ds
    return x, y, s


def _logdet_ascent(data, beta, x, y, s, mu_up, max_iter, verbose=False):
    """Follow the ordinary central path (LD = {}) *upward* to mu >= mu_up.

    The HSD embedding only certifies feasibility near optimality (its
    constraint residuals scale with theta -> 0), so the extracted feasible
    point typically has a gap that undercuts the largest weight.  This
    routine climbs back up the ordinary central path with target
    ``mu_up * e`` (the analog of the two-stage idea of Fushiki-Horiuchi-
    Tsuchiya: the ordinary path first, the log-det path second), keeping the
    extended wide neighborhood with LD = {} -- i.e. ``xs_j >= (1-beta) * mu``
    on the candidate's own mu -- so the handoff point lies in region 0 with
    mu > c_hat^1.  Returns ``(x, y, s, iterations, ok)``.
    """
    it = 0
    while it < max_iter:
        mu = float(x @ s / data.n)
        if mu >= mu_up * (1.0 - _LOGDET_SLACK):
            return x, y, s, it, True
        t = np.full(data.n, mu_up)
        dx, dy, ds, _ = _newton_direction(data, x, y, s, t - x * s)
        amax = min(_alpha_max(x, dx), _alpha_max(s, ds))
        a = 1.0 if not np.isfinite(amax) else min(amax, 1.0)
        while a > _MIN_STEP:
            xn = x + a * dx
            sn = s + a * ds
            if np.min(xn) <= 0.0 or np.min(sn) <= 0.0:
                a *= 0.5
                continue
            mu_n = float(xn @ sn / data.n)
            if mu_n > 0.0 and np.all(xn * sn >= (1.0 - beta) * mu_n):
                break
            a *= 0.5
        if a <= _MIN_STEP:
            return x, y, s, it, False
        x, y, s = x + a * dx, y + a * dy, s + a * ds
        it += 1
    return x, y, s, it, mu >= mu_up * (1.0 - _LOGDET_SLACK)


def logdet_ipm(A_diag, A_sparse, A_dense, b, c, d, *,
               tol_opt=1e-8, tol_feas=1e-8, max_iter=500, row0=0,
               neighborhood="wide", beta=0.5, theta=0.25,
               sigma_min=0.1, phase1_margin=0.5, layer_delta=0.1,
               no_progress_k=20, preprocess=True, rank_tol=1e-8,
               verbose=False):
    """Solve ``min c^T x - sum_j d_j log x_j  s.t.  A x = b, x >= 0``.

    The LP specialization (N_i = 1, NT direction) of the layered long-step
    path-following algorithm of Tsuchiya & Xia (2007) for weighted determinant
    maximization.  ``d`` (length ``n``) holds the log-term weights aligned
    with ``x``/``c``: ``d_j > 0`` means the coordinate carries ``d_j log x_j``
    and its optimum is interior with ``x_j s_j = d_j``; ``d_j = 0`` means an
    ordinary LP coordinate with ``x_j s_j = 0``.  ``d >= 0`` is required (a
    negative weight makes the objective nonconvex); ``d == 0`` reduces to the
    plain LP and runs the existing ``embedding_ipm -> feasible_ipm`` pipeline.

    Three phases (all in the preprocessed coordinates when ``preprocess``):

    1. Phase I: ``embedding_ipm`` in ``target_mu`` mode finds a feasible
       point.  Since the embedding only certifies feasibility near
       optimality, its gap usually undercuts the largest weight; the point is
       then climbed back up the ordinary central path to
       ``mu = c_hat^1 * (1 + phase1_margin)`` (the two-stage idea of
       Fushiki-Horiuchi-Tsuchiya).
    2. Phase II-a: target-following along the extended central path through
       the layers ``c_hat^1 - delta, c_hat^2 - delta, ...`` (one per distinct
       positive weight value), fixing one weight group per layer.
    3. Phase II-b: the final region, where the iteration is a standard LP
       long-step IPM on the unweighted coordinates with the weighted ones kept
       at complementarity ``d_j``.  No polishing/crossover: the optimum is
       interior on every weighted coordinate.

    ``neighborhood`` in {"wide" (default, N_-inf with ``beta``), "narrow"
    (N_2 with ``theta``)}; both use the sigma schedule
    ``sigma = clip(mu_target / mu, sigma_min, 1)``.  All returned quantities
    are in the original problem's coordinates.  ``max_iter`` budgets Phase II;
    the Phase-I embedding inherits ``tol_opt, tol_feas, max_iter, preprocess,
    rank_tol, verbose``.
    """
    b_orig = np.array(b, dtype=float, copy=True).ravel()
    c_orig = np.array(c, dtype=float, copy=True).ravel()
    d = np.array(d, dtype=float, copy=True).ravel()
    n = c_orig.size
    if d.size != n:
        raise ValueError(f"d has size {d.size} but c has size {n}")
    if np.any(d < 0.0):
        raise ValueError("log-term weights d must be >= 0 (a negative weight "
                         "makes the objective nonconvex)")
    if neighborhood not in ("wide", "narrow"):
        raise ValueError(f"neighborhood must be 'wide' or 'narrow', "
                         f"got {neighborhood!r}")
    if not 0.0 < sigma_min <= 1.0:
        raise ValueError("sigma_min must be in (0, 1]")
    if not 0.0 < layer_delta < 1.0:
        raise ValueError("layer_delta must be in (0, 1)")

    # normalization guards (same as _preprocess); the factor is 1 when
    # preprocessing is off
    b_norm = float(np.max(np.abs(b_orig))) if b_orig.size else 1.0
    c_norm = float(np.max(np.abs(c_orig))) if c_orig.size else 1.0
    if b_norm == 0.0:
        b_norm = 1.0
    if c_norm == 0.0:
        c_norm = 1.0
    scale_factor = b_norm * c_norm if preprocess else 1.0

    # the weights interact with preprocessing as d_sc = d / (b_norm * c_norm):
    # x_orig = b_norm * col * x turns d_j log x_orig,j into
    # d_sc,j log x_j plus a constant (Sec. 6 of LP_logdet_prompt.md)
    d_sc = d / scale_factor
    c_hat, LD_list, b_lv = _logdet_levels(d_sc)
    D = c_hat.size
    sum_d_sc = float(d_sc.sum())

    # ---- degenerate branch: no log terms -> ordinary LP ---------------------
    if D == 0:
        e = embedding_ipm(A_diag, A_sparse, A_dense, b_orig, c_orig,
                          target_mu=1.0, preprocess=preprocess,
                          rank_tol=rank_tol, tol_opt=tol_opt,
                          tol_feas=tol_feas, max_iter=max_iter,
                          verbose=verbose)
        if e.status not in ("feasible_point", "optimal"):
            return LogdetResult(x=e.x, y=e.y, s=e.s, mu=e.mu, gap=0.0,
                                objective=float("nan"), status=e.status,
                                iterations=0,
                                phase1_iterations=e.iterations, fixed_count=0,
                                primal_res=e.primal_res, dual_res=e.dual_res,
                                primal_rel=e.primal_rel, dual_rel=e.dual_rel,
                                gap_rel=e.gap_rel)
        x0, y0, s0 = e.to_feasible_start()
        r = feasible_ipm(A_diag, A_sparse, A_dense, b_orig, c_orig, x0, y0, s0,
                         preprocess=preprocess, rank_tol=rank_tol,
                         tol_opt=tol_opt, tol_feas=tol_feas,
                         max_iter=max_iter, verbose=verbose)
        return LogdetResult(x=r.x, y=r.y, s=r.s, mu=r.mu,
                            gap=float(r.x @ r.s),
                            objective=float(c_orig @ r.x), status=r.status,
                            iterations=r.iterations,
                            phase1_iterations=e.iterations, fixed_count=0,
                            primal_res=r.primal_res, dual_res=r.dual_res,
                            primal_rel=r.primal_rel, dual_rel=r.dual_rel,
                            gap_rel=r.gap_rel)

    # ---- Phase I: feasible point with mu > c_hat^1 --------------------------
    # target_mu is compared against the *scaled-coordinate* gap inside
    # embedding_ipm, whose returned e.mu is recovered to original coordinates;
    # hence the division by b_norm * c_norm here.
    target_mu = c_hat[0] * (1.0 + phase1_margin) / scale_factor
    e = embedding_ipm(A_diag, A_sparse, A_dense, b_orig, c_orig,
                      target_mu=target_mu, direction="mty",
                      neighborhood="wide", preprocess=preprocess,
                      rank_tol=rank_tol, tol_opt=tol_opt,
                      tol_feas=tol_feas, max_iter=max_iter,
                      verbose=verbose, polish=False)
    if e.status in ("primal_infeasible", "dual_infeasible"):
        return LogdetResult(x=None, y=None, s=None, mu=e.mu, gap=np.inf,
                            objective=float("nan"), status=e.status,
                            iterations=0,
                            phase1_iterations=e.iterations, fixed_count=0,
                            primal_res=np.inf, dual_res=np.inf,
                            primal_rel=np.inf, dual_rel=np.inf,
                            gap_rel=np.inf)
    if e.status not in ("feasible_point", "optimal"):
        return LogdetResult(x=e.x, y=e.y, s=e.s, mu=e.mu, gap=np.inf,
                            objective=float("nan"), status=e.status,
                            iterations=0,
                            phase1_iterations=e.iterations, fixed_count=0,
                            primal_res=e.primal_res, dual_res=e.dual_res,
                            primal_rel=e.primal_rel, dual_rel=e.dual_rel,
                            gap_rel=e.gap_rel)

    # ---- Phase II: work in the preprocessed (scaled) coordinates ------------
    orig = (b_orig, c_orig, A_diag, A_sparse, A_dense)
    if preprocess:
        A_d, A_s, A_f, b_sc, c_sc, scaling = _preprocess(
            A_diag, A_sparse, A_dense, b_orig, c_orig, row0, rank_tol)
    else:
        A_d, A_s, A_f, b_sc, c_sc = A_diag, A_sparse, A_dense, b_orig, c_orig
        scaling = None
    data = LPData(b_sc, c_sc, A_d, A_s, A_f, row0)
    odata = (data if scaling is None
             else LPData(orig[0], orig[1], orig[2], orig[3], orig[4], row0))

    x0, y0, s0 = e.to_feasible_start()
    if scaling is not None:
        x = scaling.scale_x(x0)
        y = scaling.scale_y(y0)
        s = scaling.scale_s(s0)
    else:
        x, y, s = x0.copy(), y0.copy(), s0.copy()
    if x.shape != (data.n,) or s.shape != (data.n,) or y.shape != (data.m,):
        raise ValueError("Phase-I point shapes do not match problem dimensions")
    if np.min(x) <= 0.0 or np.min(s) <= 0.0:
        raise ValueError("Phase-I point must be strictly positive")

    # The embedding's extracted point is feasible only near optimality (its
    # constraint residuals scale with theta -> 0), so its gap usually
    # undercuts c_hat^1 -- no retry with a looser target changes that.  When
    # it does, climb back up the ordinary central path to
    # mu = c_hat^1 * (1 + phase1_margin) so the layer descent starts in
    # region 0 with mu > c_hat^1.
    ascent_iters = 0
    if float(x @ s / data.n) <= c_hat[0]:
        if verbose:
            _ipm_progress_header(
                f"Log-det IPM Phase I (ascent to mu > "
                f"{c_hat[0] * (1.0 + phase1_margin):.3e})", data.m, data.n)
        x, y, s, ascent_iters, ok = _logdet_ascent(
            data, beta, x, y, s, c_hat[0] * (1.0 + phase1_margin),
            max_iter, verbose)
        if not ok:
            xs_sum = float(x @ s)
            region, mu = _logdet_mu(d_sc, xs_sum, c_hat, LD_list, b_lv)
            gap = xs_sum - sum_d_sc
            p_res, d_res = (float(np.linalg.norm(data.b - data.A_matvec(x))),
                            float(np.linalg.norm(data.c - data.AT_matvec(y) - s)))
            if scaling is not None:
                x_o = scaling.recover_x(x)
                y_o = scaling.recover_y(y)
                s_o = scaling.recover_s(s)
                gap_o = scaling.recover_scale(gap)
                mu_o = scaling.recover_mu(mu)
                p_res = float(np.linalg.norm(odata.b - odata.A_matvec(x_o)))
                d_res = float(np.linalg.norm(odata.c - odata.AT_matvec(y_o) - s_o))
            else:
                x_o, y_o, s_o = x, y, s
                gap_o, mu_o = gap, mu
            return LogdetResult(x=x_o, y=y_o, s=s_o, mu=mu_o, gap=gap_o,
                                objective=float("nan"),
                                status="numerical_error", iterations=0,
                                phase1_iterations=e.iterations + ascent_iters,
                                fixed_count=0, primal_res=p_res,
                                dual_res=d_res, primal_rel=np.inf,
                                dual_rel=np.inf, gap_rel=np.inf)

    # close the handoff gap (the embedding's wide neighborhood on
    # (x, tau, s, kappa) is marginally looser than the extended wide
    # neighborhood at LD = {}), keeping mu invariant
    x, y, s = _logdet_center(data, d_sc, c_hat, LD_list, b_lv, x, y, s,
                             neighborhood, beta, theta)

    # layer target sequence mu_d = c_hat^d - delta; delta is relative to the
    # smallest gap between distinct weights (so each target lies strictly
    # inside its region), or to c_hat^1 itself when D = 1
    if D > 1:
        delta = layer_delta * float(np.min(c_hat[:-1] - c_hat[1:]))
    else:
        delta = layer_delta * float(c_hat[0])
    # Degenerate final region: when every coordinate is weighted,
    # b_D = b_{D+1} = sum(d), so SR^D has zero width and "delta inside" it is
    # unreachable -- the last weight group is then aimed at (and fixed on)
    # the boundary c_hat^D itself.
    n_free_final = n - LD_list[-1].size
    degenerate_final = n_free_final == 0
    waypoints = [float(w) - delta for w in c_hat]
    if degenerate_final:
        waypoints[-1] = float(c_hat[-1])
    layer = 0
    mu_target = waypoints[0]
    # final region: aim the *gap* at tol_opt.  There mu = gap / n_free (the
    # free-coordinate count; all-weighted problems fall back to mu = gap / n),
    # so the final mu target is tol_opt over the same denominator -- reaching
    # it and stopping on ``gap <= tol_opt`` are then exactly the same event.
    mu_denom = n_free_final if n_free_final else n
    mu_final = tol_opt / mu_denom if mu_denom else tol_opt

    def residuals():
        return (float(np.linalg.norm(data.b - data.A_matvec(x))),
                float(np.linalg.norm(data.c - data.AT_matvec(y) - s)))

    def rec_mu(v):
        return scaling.recover_mu(v) if scaling is not None else float(v)

    # scaled-coordinate objective with the log-term scaling constant folded
    # in, so scaling.recover_scale(dobj_scaled()) is exactly the original
    # objective (Sec. 6 of LP_logdet_prompt.md)
    log_const = 0.0
    if scaling is not None:
        log_const = float(d_sc @ (np.log(scaling.b_norm) + np.log(scaling.col)))

    def dobj_scaled():
        return float(c_sc @ x) - float(d_sc @ np.log(x)) - log_const

    def header():
        if verbose:
            _ipm_progress_header(
                f"Log-det IPM (layer d={layer}, target={mu_target:.3e}, "
                f"neighborhood={neighborhood})", data.m, data.n,
                labels=["it", "dobj", "mu", "rate", "p_feas", "d_feas"])

    region, mu = _logdet_mu(d_sc, float(x @ s), c_hat, LD_list, b_lv)
    mu0 = mu
    prev_mu = None
    no_progress = 0
    status = "iter_limit"
    it = 0
    mu_path = [rec_mu(mu)]
    header()

    while it < max_iter:
        p_res, d_res = residuals()
        xs_sum = float(x @ s)
        region, mu = _logdet_mu(d_sc, xs_sum, c_hat, LD_list, b_lv)
        gap = xs_sum - sum_d_sc
        if verbose:
            d_dobj, d_mu, d_p, d_d = _recover_display(
                scaling, odata, x, y, s, dobj_scaled(), mu)
            _ipm_progress_line(it, d_dobj, d_mu,
                               None if prev_mu is None else mu / prev_mu,
                               d_p, d_d)
        # Stop only in the final phase: the gap x^T s - sum(d) vanishes at
        # every region boundary when all coordinates are weighted (the free
        # coordinates then hold exactly the not-yet-fixed weight mass), so a
        # gap-only test would accept a point one layer short of LD^D.  The
        # phase (layer) rather than the region is the right marker: in the
        # degenerate all-weighted case the final region SR^D has zero width
        # and the region can report D-1 at the boundary.
        if (layer == D and gap <= tol_opt * (1.0 + _LOGDET_SLACK)
                and p_res <= tol_feas and d_res <= tol_feas):
            status = "optimal"
            break

        # one target-following iteration (the paper's long step)
        # sigma schedule: target-following, except in the final phase within
        # a factor 1/s_min of the target, where sigma is pinned at s_min so
        # the iterate dives *through* the target (a fixed-sigma long step, as
        # in a standard LP self-dual IPM).  Approaching the final target
        # asymptotically from above would leave the gap frozen just above
        # tol_opt whenever the neighborhood caps the step below 1.  The dive
        # must not apply to the intermediate waypoints: a dive through an
        # unreachable target (the degenerate all-weighted waypoint c_hat^D at
        # the zero-width region boundary) would stall the descent.  The
        # narrow 2-norm ball cannot absorb the long sigma = 0.1 steps (the
        # landing exits the ball and the next step collapses), so it uses a
        # tighter centering floor -- sigma >= 0.5 keeps full steps inside
        # N_2(theta); a user-specified sigma_min above it is honored.
        s_min = max(sigma_min, 0.5) if neighborhood == "narrow" else sigma_min
        sigma = (s_min if layer == D and mu <= mu_target / s_min
                 else min(max(mu_target / mu, s_min), 1.0))
        t = np.full(data.n, sigma * mu)
        if layer == D:
            # final phase: LD^D is the fixed set for good (in the degenerate
            # all-weighted case the region never reaches D, so the fixed set
            # is pinned rather than read off the region)
            idx = LD_list[D - 1]
            t[idx] = d_sc[idx]
        elif region > 0:
            idx = LD_list[region - 1]
            t[idx] = d_sc[idx]
        rc = t - x * s
        try:
            dx, dy, ds, _ = _newton_direction(data, x, y, s, rc)
        except NumericalError:
            status = ("optimal"
                      if (layer == D and _numerically_optimal(
                              gap, p_res, d_res, tol_opt, tol_feas))
                      else "numerical_error")
            break
        alpha = _logdet_step_to_neighborhood(d_sc, c_hat, LD_list, b_lv,
                                             x, s, dx, ds,
                                             neighborhood, beta, theta)
        if alpha < _LOGDET_ALPHA_FLOOR:
            # Safeguard: a forward sigma = 1 (centering) step toward the path
            # target, the logdet analog of _center_lp.  The aggressive
            # sigma = sigma_min schedule has no corrector, so the iterate can
            # drift to the edge of the neighborhood (typical with the narrow
            # ball), where the backtracked target step collapses; shrinking
            # the step would only return to the current point, hence the
            # forward step capped only by positivity.
            t_c = np.full(data.n, mu)
            if layer == D:
                t_c[LD_list[D - 1]] = d_sc[LD_list[D - 1]]
            elif region > 0:
                t_c[LD_list[region - 1]] = d_sc[LD_list[region - 1]]
            try:
                dx, dy, ds, _ = _newton_direction(data, x, y, s, t_c - x * s)
            except NumericalError:
                status = ("optimal"
                          if (layer == D and _numerically_optimal(
                                  gap, p_res, d_res, tol_opt, tol_feas))
                          else "numerical_error")
                break
            amax = min(_alpha_max(x, dx), _alpha_max(s, ds))
            alpha = 1.0 if not np.isfinite(amax) else min(1.0, 0.99 * amax)
            if alpha <= _MIN_STEP:
                status = ("optimal"
                          if (layer == D and _numerically_optimal(
                                  gap, p_res, d_res, tol_opt, tol_feas))
                          else "numerical_error")
                break
        x = x + alpha * dx
        y = y + alpha * dy
        s = s + alpha * ds

        mu_old = mu
        xs_sum = float(x @ s)
        region, mu = _logdet_mu(d_sc, xs_sum, c_hat, LD_list, b_lv)
        if not np.isfinite(mu) or mu <= 0.0:
            status = "numerical_error"
            break
        mu_path.append(rec_mu(mu))

        # advance the layer: mu has reached the current waypoint (a large
        # step may cross more than one layer at once)
        advanced = False
        while layer < D and mu <= waypoints[layer] * (1.0 + _LOGDET_SLACK):
            layer += 1
            advanced = True
        if advanced:
            mu_target = waypoints[layer] if layer < D else mu_final
            mu0 = mu            # floor reference for the new phase
            prev_mu = None
            no_progress = 0
            header()

        if _no_progress(mu, mu_old, mu0):
            no_progress += 1
            if no_progress >= no_progress_k:
                p_res, d_res = residuals()
                status = ("optimal"
                          if (layer == D and _numerically_optimal(
                                  xs_sum - sum_d_sc, p_res, d_res,
                                  tol_opt, tol_feas))
                          else "no_progress")
                break
        else:
            no_progress = 0
        prev_mu = mu
        it += 1

    # ---- recover the final iterate to the original coordinates --------------
    xs_sum = float(x @ s)
    region, mu = _logdet_mu(d_sc, xs_sum, c_hat, LD_list, b_lv)
    gap = xs_sum - sum_d_sc
    fixed_count = (int(LD_list[D - 1].size) if layer == D
                   else (int(LD_list[region - 1].size) if region > 0 else 0))
    if scaling is not None:
        x_o = scaling.recover_x(x)
        y_o = scaling.recover_y(y)
        s_o = scaling.recover_s(s)
        gap_o = scaling.recover_scale(gap)
        mu_o = scaling.recover_mu(mu)
        p_res = float(np.linalg.norm(odata.b - odata.A_matvec(x_o)))
        d_res = float(np.linalg.norm(odata.c - odata.AT_matvec(y_o) - s_o))
    else:
        x_o, y_o, s_o = x, y, s
        gap_o, mu_o = gap, mu
        p_res, d_res = residuals()
    ld = d > 0.0
    if np.any(ld):
        objective = float(c_orig @ x_o) - float(d[ld] @ np.log(x_o[ld]))
    else:
        objective = float(c_orig @ x_o)
    p_rel, d_rel, _ = _scaled_errors(odata, x_o, y_o, s_o)
    gap_rel = gap_o / (1.0 + abs(float(c_orig @ x_o))
                       + abs(float(b_orig @ y_o)) + float(d.sum()))

    return LogdetResult(x=x_o, y=y_o, s=s_o, mu=mu_o, gap=gap_o,
                        objective=objective, status=status, iterations=it,
                        phase1_iterations=e.iterations + ascent_iters,
                        fixed_count=fixed_count, primal_res=p_res,
                        dual_res=d_res, primal_rel=p_rel, dual_rel=d_rel,
                        gap_rel=gap_rel, mu_path=mu_path)
