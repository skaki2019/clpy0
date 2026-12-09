"""Primal-dual interior-point solvers for linear programming.

Implements the two solvers specified in ``LP.md``:

* :func:`feasible_ipm`  -- given-start primal-dual IPM (Nesterov-Todd direction,
  Mizuno-Todd-Ye / safeguarded Mehrotra predictor-corrector, narrow or wide
  central-path neighborhood, sparse normal equations solved with Cholesky-based
  direct solvers).
* :func:`embedding_ipm` -- homogeneous self-dual (primal-dual) embedding
  (Ye-Todd-Mizuno); finds a feasible point with a prescribed duality gap mu > 0,
  then can continue to optimality or report infeasibility/unboundedness.

The constraint matrix ``A`` is supplied pre-partitioned into three column blocks:
diagonal (a 1-D array of diagonal values), sparse (CSR) and dense (2-D array).
No preprocessing is performed.

Dependencies: numpy, scipy.  Optional: scikit-sparse (``sksparse``) for CHOLMOD
sparse Cholesky; otherwise ``scipy.sparse.linalg.splu`` (LU) is used as fallback.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import splu, spsolve

try:  # optional: CHOLMOD sparse Cholesky (scikit-sparse)
    import sksparse.cholmod as _cholmod
except Exception:  # pragma: no cover - only hit when sksparse is absent
    _cholmod = None

__all__ = [
    "LPData",
    "NumericalError",
    "IPMResult",
    "EmbeddingResult",
    "feasible_ipm",
    "embedding_ipm",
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
    primal_res: float
    dual_res: float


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
    primal_res: float
    dual_res: float

    def to_feasible_start(self):
        """Return (x0, y0, s0) usable as the start of :func:`feasible_ipm`."""
        if self.x is None or self.status not in ("feasible_point", "optimal"):
            raise ValueError(f"no feasible point available (status={self.status!r})")
        return self.x, self.y, self.s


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


def _factor_sparse(M_csc):
    """Return a callable ``B -> M^-1 B`` with regularization retry."""
    M_csc = M_csc.tocsc()
    diag = M_csc.diagonal()
    scale = float(diag.mean()) if diag.size and diag.mean() > 0 else 1.0
    regs = (0.0, 1e-12 * scale, 1e-10 * scale, 1e-8 * scale)
    cache = {}

    def factor_for(reg):
        if reg not in cache:
            M = (M_csc if reg == 0.0
                 else M_csc + sparse.identity(M_csc.shape[0], format="csc") * reg)
            f = _cholmod_factor(M)
            if f is None:
                try:
                    f = splu(M.tocsc())
                except Exception:
                    f = None
            cache[reg] = f
        return cache[reg]

    def solve(B):
        B = np.asarray(B, dtype=float)
        for reg in regs:
            f = factor_for(reg)
            if f is None:
                continue
            try:
                out = _apply_factor(f, B)
                if np.all(np.isfinite(out)):
                    return out
            except Exception:
                continue
        raise NumericalError("sparse normal-equation factorization/solve failed")

    return solve


def _factor_dense(M):
    """Return a callable ``B -> M^-1 B`` (dense SPD) with regularization retry."""
    M = np.asarray(M, dtype=float)
    M = (M + M.T) / 2.0
    diag = np.diag(M)
    scale = float(diag.mean()) if diag.size and diag.mean() > 0 else 1.0
    regs = (0.0, 1e-12 * scale, 1e-10 * scale, 1e-8 * scale)
    cache = {}

    def factor_for(reg):
        if reg not in cache:
            M2 = M if reg == 0.0 else M + reg * np.eye(M.shape[0])
            try:
                cache[reg] = cho_factor(M2)
            except Exception:
                cache[reg] = None
        return cache[reg]

    def solve(B):
        B = np.asarray(B, dtype=float)
        for reg in regs:
            f = factor_for(reg)
            if f is None:
                continue
            try:
                out = cho_solve(f, B)
                if np.all(np.isfinite(out)):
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
            M_s = (data.A_sparse @ sparse.diags(theta[data.idx_s])) @ data.A_sparse.T
        else:
            M_s = sparse.csr_matrix((data.m, data.m))
        M_s = (M_s + sparse.diags(g)).tocsc()

        if data.n_f == 0:
            self._solve = _factor_sparse(M_s)
        elif data.m <= _DENSE_M or data.n_f > _WOODBURY_MAX:
            M = M_s.toarray() + (data.A_dense * theta[data.idx_f]) @ data.A_dense.T
            self._solve = _factor_dense(M)
        else:
            U = data.A_dense * np.sqrt(theta[data.idx_f])   # m x n_f
            ss = _factor_sparse(M_s)
            Z = ss(U)                                        # m x n_f
            H = np.eye(data.n_f) + U.T @ Z
            self._U, self._Z, self._ss = U, Z, ss
            self._H_solve = _factor_dense(H)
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
    dy = normal.solve(rhs)
    ds = r_d - data.AT_matvec(dy)
    dx = rc / s - theta * ds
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


_MIN_STEP = 1e-14


def _alpha_max(v, dv):
    neg = dv < 0
    if not np.any(neg):
        return np.inf
    return float(np.min(-v[neg] / dv[neg]))


def _mu(xv, sv):
    return float(xv @ sv / xv.size)


def _in_neighborhood(xv, sv, cfg, which):
    """``which`` in {"predictor","corrector","mehrotra"}."""
    mu = _mu(xv, sv)
    if cfg.neighborhood == "wide":
        return bool(np.all(xv * sv >= cfg.gamma * mu))
    theta = cfg.theta_corr if which == "corrector" else cfg.theta_pred
    return float(np.linalg.norm(xv * sv - mu)) <= theta * mu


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
    # trial mu_aff from a boundary step (capped at 1)
    amax = min(_alpha_max(x, dx_aff), _alpha_max(s, ds_aff))
    a_trial = 1.0 if not np.isfinite(amax) else min(1.0, amax)
    mu_aff = float((x + a_trial * dx_aff) @ (s + a_trial * ds_aff) / data.n)
    sigma = min(max((mu_aff / mu) ** 3, 0.0), 1.0)
    # corrector with second-order term, reusing the factorization
    rc = sigma * mu - x * s - dx_aff * ds_aff
    dx, dy, ds, _ = _newton_direction(data, x, y, s, rc, normal=normal)
    alpha = _step_to_neighborhood(x, s, dx, ds, cfg, "mehrotra")
    if alpha < _MIN_STEP:  # safeguard: fall back to a centering step
        dx, dy, ds, _ = _newton_direction(data, x, y, s, mu - x * s, normal=normal)
        alpha = _step_to_neighborhood(x, s, dx, ds, cfg, "mehrotra")
        if alpha < _MIN_STEP:
            return None
    return x + alpha * dx, y + alpha * dy, s + alpha * ds, mu


# ---------------------------------------------------------------------------
# FeasibleIPM
# ---------------------------------------------------------------------------

def feasible_ipm(A_diag, A_sparse, A_dense, b, c, x0, y0, s0, *,
                 direction="mty", neighborhood="narrow",
                 tol_opt=1e-8, tol_feas=1e-8, max_iter=100, row0=0,
                 gamma=0.5, theta_pred=0.5, theta_corr=0.25, no_progress_k=20):
    """Solve ``min c^T x s.t. A x = b, x >= 0`` from a given start.

    ``direction`` in {"mty", "mehrotra"}; ``neighborhood`` in {"narrow", "wide"}.
    """
    data = LPData(b, c, A_diag, A_sparse, A_dense, row0)
    x = np.asarray(x0, dtype=float).copy()
    y = np.asarray(y0, dtype=float).copy()
    s = np.asarray(s0, dtype=float).copy()
    if x.shape != (data.n,) or s.shape != (data.n,) or y.shape != (data.m,):
        raise ValueError("x0/s0/y0 shapes do not match problem dimensions")
    if np.min(x) <= 0.0 or np.min(s) <= 0.0:
        raise ValueError("x0 and s0 must be strictly positive")

    cfg = _Config(direction, neighborhood, tol_opt, tol_feas, max_iter,
                  gamma, theta_pred, theta_corr, no_progress_k)

    def residuals():
        return (float(np.linalg.norm(data.b - data.A_matvec(x))),
                float(np.linalg.norm(data.c - data.AT_matvec(y) - s)))

    mu = float(x @ s / data.n)
    no_progress = 0
    it = 0
    status = "iter_limit"
    while it < max_iter:
        p_res, d_res = residuals()
        if mu <= tol_opt and p_res <= tol_feas and d_res <= tol_feas:
            status = "optimal"
            break

        step = _mty_iteration if direction == "mty" else _mehrotra_iteration
        out = step(data, x, y, s, cfg)
        if out is None:
            status = "numerical_error"
            break
        x, y, s, mu_old = out

        mu_new = float(x @ s / data.n)
        if not np.isfinite(mu_new) or mu_new < 0.0:
            status = "numerical_error"
            break
        if mu_new >= mu_old * (1.0 - 1e-12):
            no_progress += 1
            if no_progress >= no_progress_k:
                status = "no_progress"
                break
        else:
            no_progress = 0
        mu = mu_new
        it += 1

    p_res, d_res = residuals()
    return IPMResult(x=x, y=y, s=s, mu=mu, status=status,
                     iterations=it, primal_res=p_res, dual_res=d_res)


# ---------------------------------------------------------------------------
# Homogeneous self-dual embedding (Ye-Todd-Mizuno)
# ---------------------------------------------------------------------------

def _hsd_newton(data, x, y, tau, theta, s, kappa, r_p, r_d, r_g, nu, r_cx, r_ct):
    """One Newton step of the homogeneous self-dual embedding (full system).

    ``r_cx``/``r_ct`` are the complementarity targets for the (x, s) and
    (tau, kappa) pairs respectively (``sigma*mu*e - X s e`` and
    ``sigma*mu - tau*kappa``, plus an optional Mehrotra second-order term).
    """
    n, m = data.n, data.m
    A = data.full_sparse()
    AT = A.T.tocsr()

    # current linear-constraint residuals (kept ~0; included for robustness)
    r1 = data.A_matvec(x) - data.b * tau + r_p * theta
    r2 = data.AT_matvec(y) - data.c * tau + s + r_d * theta
    r3 = float(data.b @ y) - float(data.c @ x) + r_g * theta - kappa
    r4 = float(x @ s) + tau * kappa - nu * theta

    def _sp(arr):
        a = np.asarray(arr, dtype=float)
        if a.ndim == 1:
            a = a.reshape(-1, 1)
        return sparse.csr_matrix(a)

    Z_mm = sparse.csr_matrix((m, m))
    Z_mn = sparse.csr_matrix((m, n))
    Z_m1 = sparse.csr_matrix((m, 1))
    Z_nn = sparse.csr_matrix((n, n))
    Z_nm = sparse.csr_matrix((n, m))
    Z_n1 = sparse.csr_matrix((n, 1))
    Z_1n = sparse.csr_matrix((1, n))
    Z_1m = sparse.csr_matrix((1, m))
    Z_11 = sparse.csr_matrix((1, 1))

    # column order: [x (n), y (m), tau (1), theta (1), s (n), kappa (1)]
    row1 = sparse.hstack([A, Z_mm, _sp(-data.b), _sp(r_p), Z_mn, Z_m1])  # (1)
    row2 = sparse.hstack([Z_nn, AT, _sp(-data.c), _sp(r_d),
                          sparse.identity(n), Z_n1])                      # (2)
    row3 = sparse.hstack([_sp(-data.c[None, :]), _sp(data.b[None, :]),
                          Z_11, _sp([[r_g]]), Z_1n, _sp([[-1.0]])])       # (3)
    row4 = sparse.hstack([_sp(s[None, :]), Z_1m, _sp([[kappa]]),
                          _sp([[-nu]]), _sp(x[None, :]), _sp([[tau]])])    # (4)
    row5 = sparse.hstack([sparse.diags(s), Z_nm, Z_n1, Z_n1,
                          sparse.diags(x), Z_n1])                         # (5)
    row6 = sparse.hstack([Z_1n, Z_1m, _sp([[kappa]]), Z_11, Z_1n,
                          _sp([[tau]])])                                  # (6)

    J = sparse.vstack([row1, row2, row3, row4, row5, row6]).tocsc()
    rhs = np.concatenate([-r1, -r2, [-r3], [-r4], r_cx, [r_ct]])

    try:
        sol = spsolve(J, rhs)
    except Exception as exc:
        raise NumericalError("HSD Newton solve failed") from exc
    if not np.all(np.isfinite(sol)):
        raise NumericalError("HSD Newton solve produced non-finite values")

    return (sol[0:n], sol[n:n + m], sol[n + m], sol[n + m + 1],
            sol[n + m + 2:n + m + 2 + n], sol[n + m + 2 + n])


def embedding_ipm(A_diag, A_sparse, A_dense, b, c, *,
                  target_mu=None, direction="mty", neighborhood="narrow",
                  tol_opt=1e-8, tol_feas=1e-8, max_iter=100, row0=0,
                  gamma=0.5, theta_pred=0.5, theta_corr=0.25, no_progress_k=20):
    """Solve via the homogeneous self-dual embedding (no feasible start needed).

    With ``target_mu`` set, stop once an extracted point is feasible (to
    ``tol_feas``) with duality gap <= ``target_mu`` (Phase-I / feasible-point
    mode).  Otherwise run toward optimality or an infeasibility certificate.
    """
    data = LPData(b, c, A_diag, A_sparse, A_dense, row0)
    n, m = data.n, data.m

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

    cfg = _Config(direction, neighborhood, tol_opt, tol_feas, max_iter,
                  gamma, theta_pred, theta_corr, no_progress_k)

    def extracted_residuals():
        if tau <= 0.0:
            return np.inf, np.inf
        return (float(np.linalg.norm(data.b - data.A_matvec(x) / tau)),
                float(np.linalg.norm(data.c - data.AT_matvec(y) / tau - s / tau)))

    mu = float((x @ s + tau * kappa) / (n + 1))
    no_progress = 0
    it = 0
    status = "iter_limit"
    tau_min = 1e-8

    while it < max_iter:
        # --- termination on the extracted point ---
        p_res, d_res = extracted_residuals()
        if tau > tau_min:
            gap = float(x @ s / (tau * tau * n))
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

        if direction == "mty":
            # predictor (affine)
            dx, dy, dtau, dtheta, ds, dkappa = _hsd_newton(
                data, x, y, tau, theta, s, kappa, r_p, r_d, r_g, nu,
                -(x * s), -(tau * kappa))
            dp = np.concatenate([dx, [dtau]])
            dq = np.concatenate([ds, [dkappa]])
            alpha = _step_to_neighborhood(p, q, dp, dq, cfg, "predictor")
            if alpha <= _MIN_STEP:
                status = "numerical_error"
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
            alpha = _step_to_neighborhood(p, q, dp, dq, cfg, "mehrotra")
            if alpha < 1e-6:  # safeguard (Salahi-Peng-Terlaky): recenter instead
                dx, dy, dtau, dtheta, ds, dkappa = _hsd_newton(
                    data, x, y, tau, theta, s, kappa, r_p, r_d, r_g, nu,
                    mu - x * s, mu - tau * kappa)
                dp = np.concatenate([dx, [dtau]])
                dq = np.concatenate([ds, [dkappa]])
                alpha = _step_to_neighborhood(p, q, dp, dq, cfg, "mehrotra")
                if alpha < _MIN_STEP:
                    status = "numerical_error"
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
        if mu_new >= mu_old * (1.0 - 1e-12):
            no_progress += 1
            if no_progress >= no_progress_k:
                status = "no_progress"
                break
        else:
            no_progress = 0
        mu = mu_new
        it += 1

    if tau > tau_min:
        p_res, d_res = extracted_residuals()
        gap = float(x @ s / (tau * tau * n))
        return EmbeddingResult(x=x / tau, y=y / tau, s=s / tau, mu=gap,
                               status=status, iterations=it, tau=tau,
                               theta=theta, primal_res=p_res, dual_res=d_res)
    return EmbeddingResult(x=None, y=None, s=None, mu=mu, status=status,
                           iterations=it, tau=tau, theta=theta,
                           primal_res=np.inf, dual_res=np.inf)
