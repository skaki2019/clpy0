"""Tests for lp_solver.py (plain asserts; run with `python test_lp.py`)."""

import numpy as np
from scipy import sparse, optimize

from lp_solver import feasible_ipm, embedding_ipm, LPData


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


if __name__ == "__main__":
    test_diagonal_only()
    test_sparse_only()
    test_dense_only()
    test_mixed()
    test_embedding_full_solve()
    test_infeasible_terminates()
    print("\nAll tests passed.")
