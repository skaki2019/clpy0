"""Tests for lp_solver.py (plain asserts; run with `python test_lp.py`)."""

import numpy as np
from scipy import sparse, optimize

from lp_solver import (feasible_ipm, embedding_ipm, LPData, logdet_ipm,
                       _logdet_levels, _logdet_mu, _logdet_center,
                       _logdet_in_neighborhood, _preprocess)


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
    print("\nAll tests passed.")
