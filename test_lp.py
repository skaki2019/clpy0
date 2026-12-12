"""Tests for lp_solver.py (plain asserts; run with `python test_lp.py`)."""

import numpy as np
from scipy import sparse, optimize

from lp_solver import (feasible_ipm, embedding_ipm, LPData, logdet_ipm,
                       feasible_ipm_sdp, _logdet_levels, _logdet_mu,
                       _logdet_center, _logdet_in_neighborhood, _preprocess,
                       _svec, _smat, _sdp_nt_scaling, _sdp_mu)
try:
    import cvxpy as _cp
except ImportError:  # pragma: no cover - SDP reference tests skipped
    _cp = None


def _linprog_ref(c, A_eq, b_eq):
    res = optimize.linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None),
                           method="highs")
    assert res.status == 0, f"linprog failed: {res.message}"
    return res.x, res.fun


def test_diagonal_only():
    # A = identity (diagonal block), so x = b uniquely.
    m = 5
    b = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    c = np.array([-2.0, 1.0, 0.5, 3.0, -1.0])
    r = feasible_ipm(A_diag=np.ones(m), A_sparse=None, A_dense=None,
                     b=b, c=c, x0=np.ones(m), y0=np.zeros(m), s0=np.ones(m))
    assert r.status == "optimal", r.status
    assert np.allclose(r.x, b, atol=1e-6)
    assert np.isclose(r.mu, 0.0, atol=1e-6)
    print("diagonal_only OK:", r.status, r.iterations, "iterations")


def _random_lp(m, n, n_d, n_s, n_f, seed, row0=0):
    rng = np.random.default_rng(seed)
    x_true = rng.uniform(0.5, 2.0, size=n)
    # positive c keeps the LP bounded below (c^T x >= 0) for these tests
    c = rng.uniform(0.5, 3.0, size=n)
    A_diag = rng.uniform(0.5, 2.0, size=n_d)
    A_sp = sparse.random(m, n_s, density=0.4, random_state=rng, format="csr")
    A_sp.data = rng.uniform(0.5, 2.0, size=A_sp.data.size)
    A_de = rng.uniform(-1.0, 1.0, size=(m, n_f))
    b = np.zeros(m)
    if n_d:
        b[row0:row0 + n_d] += A_diag * x_true[:n_d]
    if n_s:
        b += A_sp @ x_true[n_d:n_d + n_s]
    if n_f:
        b += A_de @ x_true[n_d + n_s:]
    return (A_diag, A_sp, A_de, b, c), x_true


def _test_problem(spec, seed, label):
    """Embedding (Phase I) -> feasible_ipm (Phase II), all direction/neighborhood."""
    A_diag, A_sp, A_de, b, c = spec
    d = LPData(b, c, A_diag, A_sp, A_de)
    A = d.full_sparse().toarray()
    x_ref, f_ref = _linprog_ref(c, A, b)

    # Phase I: central feasible point with mu > 0
    e = embedding_ipm(A_diag, A_sp, A_de, b, c, target_mu=1.0, direction="mty")
    assert e.status == "feasible_point", (e.status, seed)
    assert e.mu > 0.0
    assert np.linalg.norm(A @ e.x - b) <= 1e-6

    # Phase II: drive to optimality with every combination
    x0, y0, s0 = e.to_feasible_start()
    for direction in ("mty", "mehrotra"):
        for neighborhood in ("narrow", "wide"):
            r = feasible_ipm(A_diag, A_sp, A_de, b, c, x0, y0, s0,
                             direction=direction, neighborhood=neighborhood)
            assert r.status == "optimal", (r.status, seed, direction, neighborhood)
            assert np.isclose(float(c @ r.x), f_ref, atol=1e-5), (c @ r.x, f_ref)
            assert np.allclose(A @ r.x, b, atol=1e-5)
            assert np.all(r.x >= -1e-8)
    print(f"{label} OK")


def test_sparse_only():
    spec, _ = _random_lp(30, 60, 0, 60, 0, seed=0)
    _test_problem(spec, 0, "sparse_only")


def test_dense_only():
    spec, _ = _random_lp(30, 40, 0, 0, 40, seed=1)
    _test_problem(spec, 1, "dense_only")


def test_mixed():
    spec, _ = _random_lp(50, 90, 20, 40, 30, seed=2)
    _test_problem(spec, 2, "mixed (diag+sparse+dense)")


def test_embedding_full_solve():
    spec, _ = _random_lp(25, 40, 0, 40, 0, seed=4)
    A_diag, A_sp, A_de, b, c = spec
    d = LPData(b, c, A_diag, A_sp, A_de)
    A = d.full_sparse().toarray()
    x_ref, f_ref = _linprog_ref(c, A, b)
    for direction in ("mty", "mehrotra"):
        # Mehrotra's aggressive direction gets clipped by the conservative step
        # in the self-dual setting, so it needs more iterations than MTY.
        e = embedding_ipm(A_diag, A_sp, A_de, b, c, direction=direction,
                          max_iter=200)
        assert e.status == "optimal", (e.status, direction)
        assert np.isclose(float(c @ e.x), f_ref, atol=1e-5), (c @ e.x, f_ref)
        assert np.allclose(A @ e.x, b, atol=1e-5)
    print("embedding full solve OK (mty + mehrotra)")


def test_infeasible_terminates():
    # x1 + x2 = 1  and  x1 + x2 = 2  is infeasible.
    A = np.array([[1.0, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 2.0])
    c = np.array([1.0, 1.0])
    e = embedding_ipm(None, sparse.csr_matrix(A), None, b, c, max_iter=300)
    # must terminate (not hang), with some well-defined status
    assert e.status in ("primal_infeasible", "dual_infeasible",
                        "no_progress", "iter_limit", "numerical_error"), e.status
    print("infeasible_terminates OK ->", e.status)


# ---------------------------------------------------------------------------
# Log-det LP solver (logdet_ipm): min c^T x - sum d_j log x_j  s.t. Ax=b, x>=0
# ---------------------------------------------------------------------------

def _random_logdet(m, n, n_d, n_s, n_f, seed):
    """Random feasible-by-construction instance (x_true > 0 so the log terms
    are defined there) with 4 distinct positive weights on a random subset."""
    rng = np.random.default_rng(seed)
    x_true = rng.uniform(0.5, 2.0, size=n)
    c = rng.uniform(0.5, 3.0, size=n)
    A_diag = rng.uniform(0.5, 2.0, size=n_d)
    A_sp = sparse.random(m, n_s, density=0.4, random_state=rng, format="csr")
    A_sp.data = rng.uniform(0.5, 2.0, size=A_sp.data.size)
    A_de = rng.uniform(-1.0, 1.0, size=(m, n_f))
    b = np.zeros(m)
    if n_d:
        b[:n_d] += A_diag * x_true[:n_d]
    if n_s:
        b += A_sp @ x_true[n_d:n_d + n_s]
    if n_f:
        b += A_de @ x_true[n_d + n_s:]
    levels = np.array([2.0, 1.0, 0.4, 0.1])
    d = np.zeros(n)
    d[:4] = levels
    d[4:] = np.where(rng.random(n - 4) < 0.6,
                     levels[rng.integers(0, 4, size=n - 4)], 0.0)
    return (A_diag, A_sp, A_de, b, c), d, x_true


def _check_logdet_kkt(r, spec, d, atol=1e-5):
    """KKT of the log-det problem in original coordinates."""
    A_diag, A_sp, A_de, b, c = spec
    A = LPData(b, c, A_diag, A_sp, A_de).full_sparse().toarray()
    assert r.status == "optimal", r.status
    assert np.allclose(A @ r.x, b, atol=atol), np.max(np.abs(A @ r.x - b))
    assert np.allclose(c - A.T @ r.y - r.s, 0.0, atol=atol)
    ld = d > 0.0
    assert np.all(r.x > 0.0)
    assert np.allclose(r.x[ld] * r.s[ld], d[ld], atol=atol), \
        np.max(np.abs(r.x[ld] * r.s[ld] - d[ld]))
    assert np.all(r.x[~ld] * r.s[~ld] <= atol)
    assert r.fixed_count == int(ld.sum())


def test_logdet_diagonal_closed_form():
    # A = identity (diagonal block), so x = b uniquely; the exact solution is
    # x = b, s_j = d_j / b_j on LD, s_j = 0 off LD, y = c - s.
    n = 6
    b = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 2.5])
    c = np.array([-2.0, 1.0, 0.5, 3.0, -1.0, 2.0])
    d = np.zeros(n)
    d[[0, 2, 5]] = [2.0, 1.0, 0.5]       # 3 distinct weights on a subset
    r = logdet_ipm(A_diag=np.ones(n), A_sparse=None, A_dense=None, b=b, c=c, d=d)
    assert r.status == "optimal", r.status
    s_true = d / b
    assert np.allclose(r.x, b, atol=1e-6)
    assert np.allclose(r.s, s_true, atol=1e-6)
    assert np.allclose(r.y, c - s_true, atol=1e-6)
    assert abs(r.gap) <= 1e-6
    obj_true = float(c @ b) - float(d[d > 0] @ np.log(b[d > 0]))
    assert abs(r.objective - obj_true) <= 1e-6
    assert r.fixed_count == 3
    print("logdet_diagonal_closed_form OK")


def test_logdet_diagonal_all_weighted():
    # every coordinate weighted (degenerate final region: n - |LD| = 0),
    # including a tie (0.7, 0.7) that must be grouped into one layer
    n = 5
    b = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    c = np.array([-1.0, 2.0, 0.5, 1.0, -2.0])
    d = np.array([2.0, 0.7, 0.7, 1.3, 4.0])
    r = logdet_ipm(A_diag=np.ones(n), A_sparse=None, A_dense=None, b=b, c=c, d=d)
    assert r.status == "optimal", r.status
    s_true = d / b
    assert np.allclose(r.x, b, atol=1e-6)
    assert np.allclose(r.s, s_true, atol=1e-6)
    assert np.allclose(r.y, c - s_true, atol=1e-6)
    assert abs(r.gap) <= 1e-6
    obj_true = float(c @ b) - float(d @ np.log(b))
    assert abs(r.objective - obj_true) <= 1e-6
    assert r.fixed_count == n
    c_hat, LD_list, _ = _logdet_levels(d)
    assert c_hat.tolist() == [4.0, 2.0, 1.3, 0.7]   # ties grouped
    assert [len(ld) for ld in LD_list] == [1, 2, 3, 5]
    print("logdet_diagonal_all_weighted OK")


def test_logdet_random():
    # random feasible-by-construction instances across the A-block splits
    for split, seed in [((0, 60, 0), 0), ((0, 0, 40), 1), ((20, 40, 30), 2),
                        ((30, 0, 30), 3)]:
        spec, d, x_true = _random_logdet(30, sum(split), *split, seed)
        r = logdet_ipm(*spec, d)
        _check_logdet_kkt(r, spec, d)
        # objective at the returned point <= objective at the feasible x_true
        # (the primal-dual gap bounds the suboptimality)
        ld = d > 0
        obj_true = (float(spec[4] @ x_true)
                    - float(d[ld] @ np.log(x_true[ld])))
        assert r.objective <= obj_true + r.gap + 1e-10, (r.objective, obj_true)
        assert not np.any(np.isnan(r.x)) and not np.any(np.isnan(r.s))
        assert np.isfinite(r.objective)
        assert np.isfinite(r.mu) and np.isfinite(r.gap)
    print("logdet_random OK")


def test_logdet_layer_crossing():
    spec, d, x_true = _random_logdet(30, 60, 10, 20, 30, seed=11)
    r = logdet_ipm(*spec, d)
    _check_logdet_kkt(r, spec, d)
    c_hat, _, _ = _logdet_levels(d)
    delta = 0.1 * float(np.min(c_hat[:-1] - c_hat[1:]))
    path = np.array(r.mu_path)
    assert np.all(path >= 0.0)
    # the recorded extended-gap sequence passes each c_hat^d - delta target,
    # in decreasing order of d
    first = []
    for w in c_hat:
        hit = np.flatnonzero(path <= w - delta)
        assert hit.size > 0, f"never reached mu <= {w - delta}"
        first.append(int(hit[0]))
    assert first == sorted(first), first
    assert path[-1] <= c_hat[-1] - delta
    assert r.fixed_count == int((d > 0).sum())
    print("logdet_layer_crossing OK")


def test_logdet_coefficient_spread():
    # several different log coefficients spanning orders of magnitude: every
    # distinct value is one layer, and each group must end at x_j s_j = d_j
    # with its own coefficient
    rng = np.random.default_rng(99)
    # all-weighted diagonal (degenerate final region), 8 distinct weights
    n = 8
    b = rng.uniform(0.5, 3.0, size=n)
    c = rng.uniform(-2.0, 2.0, size=n)
    d = np.array([100.0, 10.0, 1.0, 0.1, 0.01, 50.0, 5.0, 0.5])
    r = logdet_ipm(A_diag=np.ones(n), A_sparse=None, A_dense=None, b=b, c=c, d=d)
    assert r.status == "optimal", r.status
    assert r.fixed_count == n
    assert np.allclose(r.x * r.s, d, atol=1e-8), np.max(np.abs(r.x * r.s - d))
    assert abs(r.gap) <= 1e-8
    # random feasible-by-construction, 5 distinct weights plus unweighted
    # coordinates; check the KKT group by group
    m, n2 = 30, 70
    x_true = rng.uniform(0.5, 2.0, size=n2)
    c2 = rng.uniform(0.5, 3.0, size=n2)
    A_sp = sparse.random(m, n2, density=0.4, random_state=rng, format="csr")
    A_sp.data = rng.uniform(0.5, 2.0, size=A_sp.data.size)
    b2 = A_sp @ x_true
    levels = np.array([50.0, 5.0, 0.5, 0.05, 0.005])
    d2 = np.zeros(n2)
    d2[:5] = levels
    d2[5:] = np.where(rng.random(n2 - 5) < 0.6,
                      levels[rng.integers(0, 5, size=n2 - 5)], 0.0)
    spec2 = (None, A_sp, None, b2, c2)
    r2 = logdet_ipm(*spec2, d2)
    _check_logdet_kkt(r2, spec2, d2)
    for w in np.sort(np.unique(d2[d2 > 0]))[::-1]:
        g = (d2 > 0) & (d2 == w)
        assert np.allclose(r2.x[g] * r2.s[g], w, atol=1e-5), \
            (w, np.max(np.abs(r2.x[g] * r2.s[g] - w)))
    r3 = logdet_ipm(*spec2, d2, neighborhood="narrow")
    _check_logdet_kkt(r3, spec2, d2)
    print("logdet_coefficient_spread OK")


def test_logdet_reduces_to_lp():
    # d == 0: logdet_ipm must reduce to the ordinary LP and match HiGHS
    spec, _ = _random_lp(30, 60, 0, 60, 0, seed=21)
    A_diag, A_sp, A_de, b, c = spec
    A = LPData(b, c, A_diag, A_sp, A_de).full_sparse().toarray()
    x_ref, f_ref = _linprog_ref(c, A, b)
    r = logdet_ipm(A_diag, A_sp, A_de, b, c, np.zeros(c.size))
    assert r.status == "optimal", r.status
    assert np.isclose(r.objective, f_ref, atol=1e-5), (r.objective, f_ref)
    assert np.allclose(r.x, x_ref, atol=1e-5)
    assert np.allclose(A @ r.x, b, atol=1e-5)
    assert np.all(r.x >= -1e-8)
    print("logdet_reduces_to_lp OK")


def test_logdet_preprocess_recovery():
    # badly scaled c with weights scaled with the data: the solution must
    # satisfy the KKT relative to the data scale in original coordinates,
    # and the two objective formulas of the prompt's Sec. 6 must agree
    rng = np.random.default_rng(5)
    m, n = 20, 30
    x_true = rng.uniform(0.5, 2.0, size=n)
    c = rng.uniform(0.5, 3.0, size=n) * 1e7
    A_sp = sparse.random(m, n, density=0.3, random_state=rng, format="csr")
    A_sp.data = rng.uniform(0.5, 2.0, size=A_sp.data.size)
    b = A_sp @ x_true
    d = np.zeros(n)
    d[::5] = rng.uniform(1e6, 1e7, size=(n + 4) // 5)
    r = logdet_ipm(None, A_sp, None, b, c, d)
    assert r.status == "optimal", r.status
    # DIMACS-style relative residuals, meaningful on badly-scaled data
    assert r.primal_rel <= 1e-6 and r.dual_rel <= 1e-6 and r.gap_rel <= 1e-6
    A = A_sp.toarray()
    assert np.allclose(A @ r.x, b, rtol=1e-6, atol=1e-6 * np.max(np.abs(b)))
    assert np.allclose(c - A.T @ r.y - r.s, 0.0, rtol=1e-6,
                       atol=1e-6 * np.max(np.abs(c)))
    ld = d > 0
    assert np.allclose(r.x[ld] * r.s[ld], d[ld], rtol=1e-6,
                       atol=1e-6 * np.max(d[ld]))
    # the direct objective and the Sec. 6 closed form agree to roundoff
    _, _, _, b2, c2, scaling = _preprocess(None, A_sp, None, b, c)
    x_sc = scaling.scale_x(r.x)
    d_sc = d / (scaling.b_norm * scaling.c_norm)
    obj_closed = (scaling.recover_scale(float(c2 @ x_sc)
                                        - float(d_sc @ np.log(x_sc)))
                  - float(d @ (np.log(scaling.b_norm) + np.log(scaling.col))))
    assert np.isclose(r.objective, obj_closed, rtol=1e-10, atol=1e-10)
    print("logdet_preprocess_recovery OK")


def test_logdet_infeasible_terminates():
    A = np.array([[1.0, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 2.0])
    c = np.array([1.0, 1.0])
    d = np.array([0.5, 0.0])
    r = logdet_ipm(None, sparse.csr_matrix(A), None, b, c, d, max_iter=300)
    # must terminate (not hang), with a well-defined terminal status
    assert r.status in ("primal_infeasible", "dual_infeasible", "no_progress",
                        "iter_limit", "numerical_error"), r.status
    print("logdet_infeasible_terminates OK ->", r.status)


def test_logdet_robustness():
    spec, d, x_true = _random_logdet(25, 45, 5, 20, 20, seed=13)
    # no NaNs, and the narrow neighborhood also converges
    r = logdet_ipm(*spec, d)
    _check_logdet_kkt(r, spec, d)
    r2 = logdet_ipm(*spec, d, neighborhood="narrow")
    _check_logdet_kkt(r2, spec, d)
    # verbose runs without error
    r3 = logdet_ipm(*spec, d, verbose=True)
    assert r3.status == "optimal"
    # max_iter budgets Phase II and is honored
    r4 = logdet_ipm(*spec, d, max_iter=2)
    assert r4.status == "iter_limit" and r4.iterations <= 2
    # negative weights are rejected
    d_bad = d.copy()
    d_bad[0] = -1.0
    try:
        logdet_ipm(*spec, d_bad)
        raise AssertionError("expected ValueError for negative weights")
    except ValueError:
        pass
    print("logdet_robustness OK")


def test_logdet_phase1_handoff():
    # the Phase-I point satisfies mu > c_hat^1 and the wide neighborhood with
    # LD = {} before the Phase-II layer descent begins
    spec, d, x_true = _random_logdet(20, 35, 0, 35, 0, seed=17)
    A_diag, A_sp, A_de, b, c = spec
    b_norm = np.max(np.abs(b))
    c_norm = np.max(np.abs(c))
    d_sc = d / (b_norm * c_norm)
    c_hat, LD_list, b_lv = _logdet_levels(d_sc)
    e = embedding_ipm(A_diag, A_sp, A_de, b, c,
                      target_mu=c_hat[0] * 1.5 / (b_norm * c_norm),
                      direction="mty")
    assert e.status == "feasible_point", e.status
    assert e.mu > 0.0
    # Phase-II start in scaled coordinates: ascent + centering put it on the
    # ordinary central path above the largest weight
    A_d2, A_s2, A_f2, b2, c2, scaling = _preprocess(A_diag, A_sp, A_de, b, c)
    data = LPData(b2, c2, A_d2, A_s2, A_f2)
    x, y, s = e.to_feasible_start()
    x = scaling.scale_x(x)
    y = scaling.scale_y(y)
    s = scaling.scale_s(s)
    # replicate the solver's Phase-I handoff (ascent then centering)
    from lp_solver import _logdet_ascent
    if float(x @ s / data.n) <= c_hat[0]:
        x, y, s, _, ok = _logdet_ascent(data, 0.5, x, y, s, 1.5 * c_hat[0], 200)
        assert ok, "Phase-I ascent failed"
    x, y, s = _logdet_center(data, d_sc, c_hat, LD_list, b_lv, x, y, s,
                             "wide", 0.5, 0.25)
    region, mu = _logdet_mu(d_sc, float(x @ s), c_hat, LD_list, b_lv)
    assert region == 0 and mu > c_hat[0]
    assert _logdet_in_neighborhood(d_sc, LD_list, x, s, region, mu,
                                   "wide", 0.5, 0.25)
    print("logdet_phase1_handoff OK")


# ---------------------------------------------------------------------------
# SDP blocks (feasible_ipm_sdp): LP + semidefinite cone blocks, NT direction
# ---------------------------------------------------------------------------

def _centered_sdp_problem(m, n_l, sizes, seed):
    """Random mixed LP + SDP instance whose default interior start
    (x = e, X = I) is feasible, with positive c and PSD C (bounded below)."""
    rng = np.random.default_rng(seed)
    c_l = rng.uniform(0.5, 3.0, size=n_l)
    A_l = sparse.random(m, n_l, density=0.4, random_state=rng, format="csr")
    A_l.data = rng.uniform(0.5, 2.0, size=A_l.data.size)
    A_sdp, C_list = [], []
    b = np.asarray(A_l @ np.ones(n_l)).ravel()
    for p in sizes:
        nk = p * (p + 1) // 2
        Ak = rng.standard_normal((m, nk))
        Ck = rng.standard_normal((p, p))
        Ck = (Ck + Ck.T) / 2
        Ck = Ck @ Ck.T + 0.5 * np.eye(p)      # PSD C
        A_sdp.append(Ak)
        C_list.append(Ck)
        b += Ak @ _svec(np.eye(p))            # X = I feasible
    c = np.concatenate([c_l] + [_svec(Ck) for Ck in C_list])
    return A_l, A_sdp, b, c, C_list


def _cvxpy_sdp_ref(m, n_l, sizes, A_l, A_sdp, b, c_l, C_list):
    x = _cp.Variable(n_l, nonneg=True)
    Xs = [_cp.Variable((p, p), PSD=True) for p in sizes]
    cons = []
    for i in range(m):
        expr = A_l[i] @ x
        for Ak, Xk in zip(A_sdp, Xs):
            expr = expr + _cp.trace(_smat(Ak[i]) @ Xk)
        cons.append(expr == b[i])
    obj = _cp.Minimize(c_l @ x + sum(_cp.trace(Ck @ Xk)
                                     for Ck, Xk in zip(C_list, Xs)))
    prob = _cp.Problem(obj, cons)
    prob.solve(solver=_cp.CLARABEL)
    return prob.value


def _sdp_objective(c, r):
    return float(c @ np.concatenate([r.x] + [_svec(Xk) for Xk in r.X]))


def test_sdp_svec_roundtrip():
    rng = np.random.default_rng(3)
    for p in (1, 2, 3, 5):
        M = rng.standard_normal((p, p))
        M = (M + M.T) / 2
        assert np.allclose(_smat(_svec(M)), M)
        N = rng.standard_normal((p, p))
        N = (N + N.T) / 2
        assert np.isclose(_svec(M) @ _svec(N), np.sum(M * N))  # isometry
    print("sdp_svec_roundtrip OK")


def test_sdp_nt_scaling_identities():
    rng = np.random.default_rng(3)
    for _ in range(4):
        M = rng.standard_normal((3, 3))
        N = rng.standard_normal((3, 3))
        X = M @ M.T + 0.5 * np.eye(3)
        S = N @ N.T + 0.5 * np.eye(3)
        W, R, V, V_inv, ev = _sdp_nt_scaling(X, S)
        assert np.allclose(W @ S @ W, X, atol=1e-9)     # NT defining relation
        assert np.allclose(W, R @ R.T, atol=1e-12)
        # the scaled point is congruent to both sides
        assert np.allclose(R.T @ S @ R, np.linalg.solve(R, X @ np.linalg.inv(R.T)),
                           atol=1e-7)
        # mu-scale spectrum: eigenvalues of X^{1/2} S X^{1/2} (= eig(S X))
        L = np.linalg.cholesky(X)
        assert np.allclose(ev, np.linalg.eigvalsh(L.T @ S @ L), atol=1e-9)
        assert np.allclose(V @ V_inv, np.eye(3), atol=1e-9)
        # at the centered pair X S = mu I, the spectrum is mu I
        mu = 0.7
        Sc = mu * np.linalg.inv(X)
        _, _, _, _, evc = _sdp_nt_scaling(X, Sc)
        assert np.allclose(evc, mu * np.ones(3), atol=1e-9)
    print("sdp_nt_scaling_identities OK")


def test_sdp_identity_closed_form():
    # pure SDP with A_k = I: X = B is forced; the solution is X = B, S = 0,
    # y = svec(C)
    p = 3
    B = np.array([[2.0, 0.3, 0.0], [0.3, 1.5, 0.2], [0.0, 0.2, 1.0]])
    C = np.array([[1.0, 0.5, -0.2], [0.5, 2.0, 0.1], [-0.2, 0.1, 0.5]])
    r = feasible_ipm_sdp(None, None, None, _svec(B), _svec(C), np.eye(6), [3])
    assert r.status == "optimal", r.status
    assert np.allclose(r.X[0], B, atol=1e-6)
    assert np.allclose(r.y, _svec(C), atol=1e-6)
    assert np.max(np.abs(r.S[0])) <= 1e-6
    assert r.mu <= 1e-7
    print("sdp_identity_closed_form OK")


def test_sdp_trace_closed_form():
    # min <diag(1,2,3), X> s.t. tr(X) = 1: X -> e1 e1^T, objective -> 1
    A1 = _svec(np.eye(3)).reshape(1, -1)
    C = np.diag([1.0, 2.0, 3.0])
    r = feasible_ipm_sdp(None, None, None, np.array([1.0]), _svec(C), A1, [3])
    assert r.status == "optimal", r.status
    X = r.X[0]
    assert abs(np.trace(X) - 1.0) <= 1e-6
    assert abs(np.sum(C * X) - 1.0) <= 1e-5
    assert np.linalg.eigvalsh(X)[0] >= -1e-7
    assert np.allclose(X[0, 0], 1.0, atol=1e-4)
    assert np.max(np.abs(X[1:, 1:])) <= 1e-4
    print("sdp_trace_closed_form OK")


def test_sdp_mixed_decoupled():
    # LP part diagonal (x = b_l forced) and SDP block identity (X = B forced):
    # x = b_l, X = B, s = 0, S = 0, y = [c_l; svec(C)]
    n_l = 4
    b_l = np.array([1.0, 2.0, 3.0, 4.0])
    c_l = np.array([-1.0, 1.0, 2.0, -0.5])
    B = np.array([[1.5, 0.2], [0.2, 0.8]])
    C = np.array([[0.5, -0.1], [-0.1, 1.0]])
    r = feasible_ipm_sdp(
        A_diag=np.ones(n_l), A_sparse=None, A_dense=None,
        b=np.concatenate([b_l, _svec(B)]),
        c=np.concatenate([c_l, _svec(C)]),
        A_sdp=np.vstack([np.zeros((n_l, 3)), np.eye(3)]), sdp_sizes=[2])
    assert r.status == "optimal", r.status
    assert np.allclose(r.x, b_l, atol=1e-6)
    assert np.allclose(r.X[0], B, atol=1e-6)
    assert np.max(np.abs(r.s)) <= 1e-6
    assert np.max(np.abs(r.S[0])) <= 1e-6
    print("sdp_mixed_decoupled OK")


def test_sdp_random_vs_cvxpy():
    if _cp is None:
        print("sdp_random_vs_cvxpy SKIPPED (cvxpy not installed)")
        return
    m, n_l, sizes = 10, 12, [2, 3]
    for seed in (0, 1, 2):
        A_l, A_sdp, b, c, C_list = _centered_sdp_problem(m, n_l, sizes, seed)
        f_ref = _cvxpy_sdp_ref(m, n_l, sizes, A_l, A_sdp, b, c[:n_l], C_list)
        r = feasible_ipm_sdp(None, A_l, None, b, c, A_sdp, sizes)
        assert r.status == "optimal", (r.status, seed)
        obj = _sdp_objective(c, r)
        assert abs(obj - f_ref) <= 1e-4, (obj, f_ref, seed)
        # KKT: Ax = b, A^T y + s = c (augmented), x s -> 0, X S -> 0, PSD
        data = LPData(b, c, None, A_l, None, A_sdp=A_sdp, sdp_sizes=sizes)
        xa = np.concatenate([r.x] + [_svec(Xk) for Xk in r.X])
        sa = np.concatenate([r.s] + [_svec(Sk) for Sk in r.S])
        assert np.linalg.norm(b - data.A_matvec(xa)) <= 1e-6
        assert np.linalg.norm(c - data.AT_matvec(r.y) - sa) <= 1e-6
        assert np.max(r.x * r.s) <= 1e-6
        for Xk, Sk in zip(r.X, r.S):
            assert np.linalg.eigvalsh(Xk)[0] >= -1e-7
            assert np.linalg.eigvalsh(Sk)[0] >= -1e-7
            L = np.linalg.cholesky(Xk)
            assert np.max(np.linalg.eigvalsh(L.T @ Sk @ L)) <= 1e-6
    print("sdp_random_vs_cvxpy OK")


def test_sdp_robustness():
    m, n_l, sizes = 10, 12, [2, 3]
    A_l, A_sdp, b, c, C_list = _centered_sdp_problem(m, n_l, sizes, 5)
    # mehrotra / narrow also converges on the centered-feasible instance
    r = feasible_ipm_sdp(None, A_l, None, b, c, A_sdp, sizes,
                         direction="mehrotra", neighborhood="narrow")
    assert r.status == "optimal", r.status
    # multi-block instance
    A_l2, A_sdp2, b2, c2, C2 = _centered_sdp_problem(12, 8, [2, 2, 4], 6)
    r2 = feasible_ipm_sdp(None, A_l2, None, b2, c2, A_sdp2, [2, 2, 4])
    assert r2.status == "optimal", r2.status
    assert len(r2.X) == 3 and all(Xk.shape == (p, p)
                                  for Xk, p in zip(r2.X, [2, 2, 4]))
    # no NaNs; verbose runs without error
    assert not np.any(np.isnan(r.x)) and not np.any(np.isnan(r.X[0]))
    r3 = feasible_ipm_sdp(None, A_l, None, b, c, A_sdp, sizes, verbose=True)
    assert r3.status == "optimal"
    # max_iter honored
    r4 = feasible_ipm_sdp(None, A_l, None, b, c, A_sdp, sizes, max_iter=2)
    assert r4.iterations <= 2 and r4.status in ("optimal", "iter_limit")
    # input validation
    try:
        feasible_ipm_sdp(None, A_l, None, b, c, A_sdp, [2, 4])  # size mismatch
        raise AssertionError("expected ValueError for bad sdp_sizes")
    except ValueError:
        pass
    print("sdp_robustness OK")


def test_sdp_embedding_feasible_point():
    # embedding_ipm with SDP blocks in target_mu mode: a feasible point with
    # a positive gap, extracted with small residuals and PSD blocks
    m, n_l, sizes = 10, 12, [2, 3]
    A_l, A_sdp, b, c, C_list = _centered_sdp_problem(m, n_l, sizes, 0)
    e = embedding_ipm(None, A_l, None, b, c, target_mu=1.0, preprocess=False,
                      A_sdp=A_sdp, sdp_sizes=sizes)
    assert e.status == "feasible_point", e.status
    assert e.mu >= 0.0
    data = LPData(b, c, None, A_l, None, A_sdp=A_sdp, sdp_sizes=sizes)
    xa = np.concatenate([e.x] + [_svec(Xk) for Xk in e.X])
    sa = np.concatenate([e.s] + [_svec(Sk) for Sk in e.S])
    assert np.linalg.norm(b - data.A_matvec(xa)) <= 1e-5
    assert np.linalg.norm(c - data.AT_matvec(e.y) - sa) <= 1e-5
    assert len(e.X) == 2 and len(e.S) == 2
    for Xk, Sk, p in zip(e.X, e.S, sizes):
        assert Xk.shape == (p, p) and Sk.shape == (p, p)
        assert np.linalg.eigvalsh(Xk)[0] >= -1e-8
        assert np.linalg.eigvalsh(Sk)[0] >= -1e-8
    print("sdp_embedding_feasible_point OK")


def test_sdp_two_phase_pipeline():
    if _cp is None:
        print("sdp_two_phase_pipeline SKIPPED (cvxpy not installed)")
        return
    # embedding (Phase I) -> feasible_ipm with SDP blocks (Phase II), the
    # conic analog of the LP two-phase pipeline
    m, n_l, sizes = 10, 12, [2, 3]
    A_l, A_sdp, b, c, C_list = _centered_sdp_problem(m, n_l, sizes, 0)
    f_ref = _cvxpy_sdp_ref(m, n_l, sizes, A_l, A_sdp, b, c[:n_l], C_list)
    e = embedding_ipm(None, A_l, None, b, c, target_mu=1.0, preprocess=False,
                      A_sdp=A_sdp, sdp_sizes=sizes)
    assert e.status == "feasible_point", e.status
    r = feasible_ipm(None, A_l, None, b, c, e.x, e.y, e.s, preprocess=False,
                     A_sdp=A_sdp, sdp_sizes=sizes, X0=e.X, S0=e.S)
    assert r.status == "optimal", r.status
    obj = _sdp_objective(c, r)
    assert abs(obj - f_ref) <= 1e-4, (obj, f_ref)
    # the embedding alone also drives to optimality
    e2 = embedding_ipm(None, A_l, None, b, c, preprocess=False,
                       A_sdp=A_sdp, sdp_sizes=sizes)
    assert e2.status == "optimal", e2.status
    xa = np.concatenate([e2.x] + [_svec(Xk) for Xk in e2.X])
    assert abs(float(c @ xa) - f_ref) <= 1e-4
    print("sdp_two_phase_pipeline OK")


def test_sdp_embedding_closed_form():
    # pure SDP with A_k = I through the embedding: the feasible point has
    # X = B and y = svec(C)
    p = 3
    B = np.array([[2.0, 0.3, 0.0], [0.3, 1.5, 0.2], [0.0, 0.2, 1.0]])
    C = np.array([[1.0, 0.5, -0.2], [0.5, 2.0, 0.1], [-0.2, 0.1, 0.5]])
    e = embedding_ipm(None, None, None, _svec(B), _svec(C), target_mu=1.0,
                      preprocess=False, A_sdp=np.eye(6), sdp_sizes=[3])
    assert e.status == "feasible_point", e.status
    assert np.allclose(e.X[0], B, atol=1e-5)
    assert np.allclose(e.y, _svec(C), atol=1e-5)
    assert np.max(np.abs(e.S[0])) <= 1e-5
    print("sdp_embedding_closed_form OK")


def test_sdp_embedding_infeasible():
    # contradictory rows terminate with a well-defined status (never hangs)
    A_l = sparse.csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))
    A_sdp = [np.zeros((2, 3))]
    b = np.array([1.0, 2.0])
    c = np.concatenate([np.ones(2), _svec(np.eye(2))])
    e = embedding_ipm(None, A_l, None, b, c, preprocess=False,
                      A_sdp=A_sdp, sdp_sizes=[2], max_iter=300)
    assert e.status in ("primal_infeasible", "dual_infeasible", "no_progress",
                        "iter_limit", "numerical_error"), e.status
    print("sdp_embedding_infeasible OK ->", e.status)


def test_sdp_embedding_validation():
    A_l = sparse.csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))
    A_sdp = [np.zeros((2, 3))]
    b = np.array([1.0, 2.0])
    c = np.concatenate([np.ones(2), _svec(np.eye(2))])
    # preprocessing is not defined on the svec'd columns
    try:
        embedding_ipm(None, A_l, None, b, c, preprocess=True,
                      A_sdp=A_sdp, sdp_sizes=[2])
        raise AssertionError("expected ValueError for preprocess=True")
    except ValueError:
        pass
    # only mty is implemented for the SDP embedding
    try:
        embedding_ipm(None, A_l, None, b, c, direction="mehrotra",
                      A_sdp=A_sdp, sdp_sizes=[2])
        raise AssertionError("expected ValueError for direction='mehrotra'")
    except ValueError:
        pass
    # feasible_ipm with SDP blocks requires the SDP start
    try:
        feasible_ipm(None, A_l, None, b, c, np.ones(2), np.zeros(2),
                     np.ones(2), A_sdp=A_sdp, sdp_sizes=[2])
        raise AssertionError("expected ValueError for missing X0/S0")
    except ValueError:
        pass
    print("sdp_embedding_validation OK")


# ---------------------------------------------------------------------------
# Log-det LP (log terms on the LP variables) with SDP blocks
# ---------------------------------------------------------------------------

def _random_logdet_sdp(m, n_l, sizes, seed):
    """Random feasible-by-construction instance: x_true > 0 (log terms
    defined), X_true = I + Q Q^T PSD (Gram), 4 distinct weight levels."""
    rng = np.random.default_rng(seed)
    x_true = rng.uniform(0.5, 2.0, size=n_l)
    c_l = rng.uniform(0.5, 3.0, size=n_l)
    A_l = sparse.random(m, n_l, density=0.4, random_state=rng, format="csr")
    A_l.data = rng.uniform(0.5, 2.0, size=A_l.data.size)
    A_sdp, C_list, X_true = [], [], []
    b = np.asarray(A_l @ x_true).ravel()
    for p in sizes:
        nk = p * (p + 1) // 2
        Ak = rng.standard_normal((m, nk))
        Ck = rng.standard_normal((p, p))
        Ck = (Ck + Ck.T) / 2
        Ck = Ck @ Ck.T + 0.5 * np.eye(p)      # PSD C
        Q = rng.standard_normal((p, p))
        Xk = np.eye(p) + Q @ Q.T              # Gram: PSD by construction
        A_sdp.append(Ak)
        C_list.append(Ck)
        X_true.append(Xk)
        b += Ak @ _svec(Xk)
    levels = np.array([2.0, 1.0, 0.4, 0.1])
    d = np.zeros(n_l)
    d[:4] = levels
    d[4:] = np.where(rng.random(n_l - 4) < 0.6,
                     levels[rng.integers(0, 4, size=n_l - 4)], 0.0)
    c = np.concatenate([c_l] + [_svec(Ck) for Ck in C_list])
    return A_l, A_sdp, b, c, d, x_true, X_true, C_list


def _cvxpy_logdet_sdp_ref(m, n_l, sizes, A_l, A_sdp, b, c_l, C_list, d):
    x = _cp.Variable(n_l, nonneg=True)
    Xs = [_cp.Variable((p, p), PSD=True) for p in sizes]
    cons = []
    for i in range(m):
        expr = A_l[i] @ x
        for Ak, Xk in zip(A_sdp, Xs):
            expr = expr + _cp.trace(_smat(Ak[i]) @ Xk)
        cons.append(expr == b[i])
    obj = _cp.Minimize(
        c_l @ x
        + sum(_cp.trace(Ck @ Xk) for Ck, Xk in zip(C_list, Xs))
        + (-d[d > 0] @ _cp.log(x[d > 0]) if np.any(d > 0) else 0.0))
    prob = _cp.Problem(obj, cons)
    prob.solve(solver=_cp.SCS, eps=1e-9)
    return prob.value


def _check_logdet_sdp_kkt(r, A_l, A_sdp, b, c, d, sizes):
    assert r.status == "optimal", r.status
    data = LPData(b, c, None, A_l, None, A_sdp=A_sdp, sdp_sizes=sizes)
    xa = np.concatenate([r.x] + [_svec(Xk) for Xk in r.X])
    sa = np.concatenate([r.s] + [_svec(Sk) for Sk in r.S])
    assert np.linalg.norm(b - data.A_matvec(xa)) <= 1e-5
    assert np.linalg.norm(c - data.AT_matvec(r.y) - sa) <= 1e-5
    ld = d > 0
    assert np.all(r.x > 0.0)
    assert np.allclose(r.x[ld] * r.s[ld], d[ld], atol=1e-5)
    assert np.all(r.x[~ld] * r.s[~ld] <= 1e-5)
    for Xk, Sk in zip(r.X, r.S):
        assert np.linalg.eigvalsh(Xk)[0] >= -1e-7
        assert np.linalg.eigvalsh(Sk)[0] >= -1e-7
        _, _, _, _, ev = _sdp_nt_scaling(Xk, Sk)
        assert np.max(ev) <= 1e-5, np.max(ev)
    assert r.fixed_count == int(ld.sum())


def test_logdet_sdp_closed_form():
    # x = b_l forced (diagonal block) and X = B forced (SDP block [0; I]):
    # x = b_l, s_j = d_j / b_l,j on LD else 0, X = B, S = 0, y = [c_l - s; svec(C)]
    n_l = 5
    b_l = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    c_l = np.array([-1.0, 1.0, 0.5, 2.0, -0.5])
    d = np.zeros(n_l)
    d[[0, 2, 4]] = [2.0, 1.0, 0.5]
    B = np.array([[1.5, 0.2], [0.2, 0.8]])
    C = np.array([[0.5, -0.1], [-0.1, 1.0]])
    A_sdp = np.vstack([np.zeros((n_l, 3)), np.eye(3)])
    b = np.concatenate([b_l, _svec(B)])
    c = np.concatenate([c_l, _svec(C)])
    r = logdet_ipm(A_diag=np.ones(n_l), A_sparse=None, A_dense=None, b=b, c=c,
                   d=d, A_sdp=A_sdp, sdp_sizes=[2], preprocess=False)
    assert r.status == "optimal", r.status
    s_true = d / b_l
    assert np.allclose(r.x, b_l, atol=1e-6)
    assert np.allclose(r.s, s_true, atol=1e-6)
    assert np.allclose(r.X[0], B, atol=1e-6)
    assert np.max(np.abs(r.S[0])) <= 1e-6
    assert np.allclose(r.y[:n_l], c_l - s_true, atol=1e-6)
    assert np.allclose(r.y[n_l:], _svec(C), atol=1e-6)
    assert abs(r.gap) <= 1e-6
    obj_true = (float(c_l @ b_l) - float(d[d > 0] @ np.log(b_l[d > 0]))
                + float(np.sum(C * B)))
    assert abs(r.objective - obj_true) <= 1e-6
    # all-weighted LP part + SDP blocks: the SDP blocks keep the final region
    # non-degenerate and the solver must still converge
    d_all = np.array([2.0, 0.7, 0.7, 1.3, 4.0])
    r2 = logdet_ipm(A_diag=np.ones(n_l), A_sparse=None, A_dense=None, b=b, c=c,
                    d=d_all, A_sdp=A_sdp, sdp_sizes=[2], preprocess=False)
    assert r2.status == "optimal", r2.status
    assert r2.fixed_count == n_l
    assert np.allclose(r2.s, d_all / b_l, atol=1e-6)
    assert np.allclose(r2.X[0], B, atol=1e-6)
    print("logdet_sdp_closed_form OK")


def test_logdet_sdp_random_vs_cvxpy():
    if _cp is None:
        print("logdet_sdp_random_vs_cvxpy SKIPPED (cvxpy not installed)")
        return
    for seed in (0, 1):
        A_l, A_sdp, b, c, d, x_true, X_true, C_list = \
            _random_logdet_sdp(12, 10, [2, 3], seed)
        f_ref = _cvxpy_logdet_sdp_ref(12, 10, [2, 3], A_l, A_sdp, b, c[:10],
                                      C_list, d)
        r = logdet_ipm(None, A_l, None, b, c, d, A_sdp=A_sdp, sdp_sizes=[2, 3],
                       preprocess=False)
        _check_logdet_sdp_kkt(r, A_l, A_sdp, b, c, d, [2, 3])
        assert abs(r.objective - f_ref) <= 1e-4, (r.objective, f_ref)
        ld = d > 0
        obj_xtrue = (float(c[:10] @ x_true)
                     - float(d[ld] @ np.log(x_true[ld]))
                     + sum(float(np.sum(Ck * Xk))
                           for Ck, Xk in zip(C_list, X_true)))
        assert r.objective <= obj_xtrue + r.gap + 1e-8
        # narrow also converges
        r2 = logdet_ipm(None, A_l, None, b, c, d, A_sdp=A_sdp,
                        sdp_sizes=[2, 3], preprocess=False,
                        neighborhood="narrow")
        _check_logdet_sdp_kkt(r2, A_l, A_sdp, b, c, d, [2, 3])
        assert abs(r2.objective - f_ref) <= 1e-4
    print("logdet_sdp_random_vs_cvxpy OK")


def test_logdet_sdp_layer_crossing():
    A_l, A_sdp, b, c, d, x_true, X_true, C_list = \
        _random_logdet_sdp(12, 10, [2, 3], 2)
    r = logdet_ipm(None, A_l, None, b, c, d, A_sdp=A_sdp, sdp_sizes=[2, 3],
                   preprocess=False)
    _check_logdet_sdp_kkt(r, A_l, A_sdp, b, c, d, [2, 3])
    c_hat, _, _ = _logdet_levels(d)
    delta = 0.1 * float(np.min(c_hat[:-1] - c_hat[1:]))
    path = np.array(r.mu_path)
    first = []
    for w in c_hat:
        hit = np.flatnonzero(path <= w - delta)
        assert hit.size > 0, f"never reached mu <= {w - delta}"
        first.append(int(hit[0]))
    assert first == sorted(first), first
    assert path[-1] <= c_hat[-1] - delta
    print("logdet_sdp_layer_crossing OK")


def test_logdet_sdp_reduces_to_plain():
    # d == 0: the layered solver reduces to the plain LP + SDP pipeline
    if _cp is None:
        print("logdet_sdp_reduces_to_plain SKIPPED (cvxpy not installed)")
        return
    A_l, A_sdp, b, c, d, x_true, X_true, C_list = \
        _random_logdet_sdp(12, 10, [2, 3], 6)
    f_ref = _cvxpy_logdet_sdp_ref(12, 10, [2, 3], A_l, A_sdp, b, c[:10],
                                  C_list, np.zeros(10))
    r = logdet_ipm(None, A_l, None, b, c, np.zeros(10), A_sdp=A_sdp,
                   sdp_sizes=[2, 3], preprocess=False)
    assert r.status == "optimal", r.status
    assert abs(r.objective - f_ref) <= 1e-4, (r.objective, f_ref)
    print("logdet_sdp_reduces_to_plain OK")


def test_logdet_sdp_robustness():
    A_l, A_sdp, b, c, d, x_true, X_true, C_list = \
        _random_logdet_sdp(12, 10, [2, 3], 5)
    r = logdet_ipm(None, A_l, None, b, c, d, A_sdp=A_sdp, sdp_sizes=[2, 3],
                   preprocess=False)
    _check_logdet_sdp_kkt(r, A_l, A_sdp, b, c, d, [2, 3])
    # no NaNs, finite objective, verbose runs
    assert not np.any(np.isnan(r.x)) and not np.any(np.isnan(r.X[0]))
    assert np.isfinite(r.objective)
    r2 = logdet_ipm(None, A_l, None, b, c, d, A_sdp=A_sdp, sdp_sizes=[2, 3],
                    preprocess=False, verbose=True)
    assert r2.status == "optimal"
    # max_iter honored
    r3 = logdet_ipm(None, A_l, None, b, c, d, A_sdp=A_sdp, sdp_sizes=[2, 3],
                    preprocess=False, max_iter=2)
    assert r3.iterations <= 2
    # preprocessing is not supported with SDP blocks
    try:
        logdet_ipm(None, A_l, None, b, c, d, A_sdp=A_sdp, sdp_sizes=[2, 3])
        raise AssertionError("expected ValueError for preprocess=True")
    except ValueError:
        pass
    # d must match the LP part only
    try:
        logdet_ipm(None, A_l, None, b, c, np.zeros(c.size), A_sdp=A_sdp,
                   sdp_sizes=[2, 3], preprocess=False)
        raise AssertionError("expected ValueError for d sized n")
    except ValueError:
        pass
    print("logdet_sdp_robustness OK")


if __name__ == "__main__":
    test_diagonal_only()
    test_sparse_only()
    test_dense_only()
    test_mixed()
    test_embedding_full_solve()
    test_infeasible_terminates()
    test_logdet_diagonal_closed_form()
    test_logdet_diagonal_all_weighted()
    test_logdet_random()
    test_logdet_layer_crossing()
    test_logdet_coefficient_spread()
    test_logdet_reduces_to_lp()
    test_logdet_preprocess_recovery()
    test_logdet_infeasible_terminates()
    test_logdet_robustness()
    test_logdet_phase1_handoff()
    test_sdp_svec_roundtrip()
    test_sdp_nt_scaling_identities()
    test_sdp_identity_closed_form()
    test_sdp_trace_closed_form()
    test_sdp_mixed_decoupled()
    test_sdp_random_vs_cvxpy()
    test_sdp_robustness()
    test_sdp_embedding_feasible_point()
    test_sdp_two_phase_pipeline()
    test_sdp_embedding_closed_form()
    test_sdp_embedding_infeasible()
    test_sdp_embedding_validation()
    test_logdet_sdp_closed_form()
    test_logdet_sdp_random_vs_cvxpy()
    test_logdet_sdp_layer_crossing()
    test_logdet_sdp_reduces_to_plain()
    test_logdet_sdp_robustness()
    print("\nAll tests passed.")
