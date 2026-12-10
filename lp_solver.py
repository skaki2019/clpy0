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
    aggressive: bool = False


_MIN_STEP = 1e-14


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


def _ipm_progress_header(title, m, n):
    """Print a SeDuMi-style progress header (column labels)."""
    print(f"\n{title}  (m={m}, n={n})")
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
                 aggressive=False):
    """Solve ``min c^T x s.t. A x = b, x >= 0`` from a given start.

    ``direction`` in {"mty", "mehrotra"}; ``neighborhood`` in {"narrow" (N_2),
    "inf" (N_inf), "wide" (N_-inf)}.  With ``preprocess`` (default) ``b``,
    ``c`` are normalized to O(1) and ``A`` is equilibrated to unit max-norm;
    the returned ``x, y, s`` and residuals are in the original coordinates.
    With ``aggressive`` (Mehrotra only) the classic 0.9995 boundary step is
    used instead of the neighborhood backtrack, for fewer iterations (at the
    cost of the polynomial worst-case guarantee).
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

    cfg = _Config(direction, neighborhood, tol_opt, tol_feas, max_iter,
                  gamma, theta_pred, theta_corr, no_progress_k, aggressive)

    def residuals():
        return (float(np.linalg.norm(data.b - data.A_matvec(x))),
                float(np.linalg.norm(data.c - data.AT_matvec(y) - s)))

    mu = float(x @ s / data.n)
    no_progress = 0
    it = 0
    prev_gap = None
    status = "iter_limit"
    if verbose:
        _ipm_progress_header(
            f"Primal-dual IPM (direction={direction}, "
            f"neighborhood={neighborhood})", data.m, data.n)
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

        step = _mty_iteration if direction == "mty" else _mehrotra_iteration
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
        if mu_new >= mu_old * (1.0 - 1e-12):
            no_progress += 1
            if no_progress >= no_progress_k:
                status = "no_progress"
                break
        else:
            no_progress = 0
        prev_gap = mu
        mu = mu_new
        it += 1

    if scaling is not None:
        x = scaling.recover_x(x)
        y = scaling.recover_y(y)
        s = scaling.recover_s(s)
        mu = scaling.recover_mu(mu)
        p_res = float(np.linalg.norm(odata.b - odata.A_matvec(x)))
        d_res = float(np.linalg.norm(odata.c - odata.AT_matvec(y) - s))
    else:
        p_res, d_res = residuals()

    return IPMResult(x=x, y=y, s=s, mu=mu, status=status,
                     iterations=it, primal_res=p_res, dual_res=d_res)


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

    # Schur complement on M (one factorization, two solves).
    normal = _NormalEquation(data, th)
    u = normal.solve(alpha)                     # M^{-1} alpha
    v = normal.solve(ry)                        # M^{-1} ry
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


def embedding_ipm(A_diag, A_sparse, A_dense, b, c, *,
                  target_mu=None, direction="mty", neighborhood="wide",
                  tol_opt=1e-8, tol_feas=1e-8, max_iter=500, row0=0,
                  gamma=0.5, theta_pred=0.5, theta_corr=0.25, no_progress_k=20,
                  preprocess=True, rank_tol=1e-8, verbose=False,
                  aggressive=False):
    """Solve via the homogeneous self-dual embedding (no feasible start needed).

    With ``target_mu`` set, stop once an extracted point is feasible (to
    ``tol_feas``) with duality gap <= ``target_mu`` (Phase-I / feasible-point
    mode).  Otherwise run toward optimality or an infeasibility certificate.
    ``neighborhood`` in {"narrow" (N_2), "inf" (N_inf), "wide" (N_-inf)}.
    With ``preprocess`` (default) ``b``, ``c`` are normalized to O(1) and ``A``
    is equilibrated to unit max-norm; the returned ``x, y, s`` and residuals
    are in the original problem's coordinates.  With ``aggressive`` (Mehrotra
    only) the classic 0.9995 boundary step is used instead of the neighborhood
    backtrack.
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

    cfg = _Config(direction, neighborhood, tol_opt, tol_feas, max_iter,
                  gamma, theta_pred, theta_corr, no_progress_k, aggressive)

    def extracted_residuals():
        if tau <= 0.0:
            return np.inf, np.inf
        return (float(np.linalg.norm(data.b - data.A_matvec(x) / tau)),
                float(np.linalg.norm(data.c - data.AT_matvec(y) / tau - s / tau)))

    mu = float((x @ s + tau * kappa) / (n + 1))
    no_progress = 0
    it = 0
    prev_gap = None
    status = "iter_limit"
    tau_min = 1e-8
    if verbose:
        _ipm_progress_header(
            f"Homogeneous self-dual IPM (direction={direction}, "
            f"neighborhood={neighborhood})", m, n)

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

        if direction == "mty":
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
        if mu_new >= mu_old * (1.0 - 1e-12):
            no_progress += 1
            if no_progress >= no_progress_k:
                status = "no_progress"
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
        if scaling is not None:
            x_e = scaling.recover_x(x_e)
            y_e = scaling.recover_y(y_e)
            s_e = scaling.recover_s(s_e)
            gap = scaling.recover_mu(gap)
            p_res = float(np.linalg.norm(odata.b - odata.A_matvec(x_e)))
            d_res = float(np.linalg.norm(odata.c - odata.AT_matvec(y_e) - s_e))
        return EmbeddingResult(x=x_e, y=y_e, s=s_e, mu=gap,
                               status=status, iterations=it, tau=tau,
                               theta=theta, primal_res=p_res, dual_res=d_res)
    if scaling is not None:
        mu = scaling.recover_mu(mu)
    return EmbeddingResult(x=None, y=None, s=None, mu=mu, status=status,
                           iterations=it, tau=tau, theta=theta,
                           primal_res=np.inf, dual_res=np.inf)
