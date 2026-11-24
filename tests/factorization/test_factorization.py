import numpy as np
import pytest

from conftest import assert_non_increasing, make_planted
from MotifCompendium.analysis.factorization.factorization import (
    SimplexFactorization,
    init_basis,
    reconstruction_error,
    solve_basis,
    solve_basis_nonneg,
    solve_weights,
)


def test_weights_are_on_the_simplex(planted):
    X, _, _ = planted
    m = SimplexFactorization(3, random_state=0).fit(X)
    A = m.weights_
    assert A.shape == (X.shape[0], 3)
    assert (A >= -1e-12).all()
    np.testing.assert_allclose(A.sum(axis=1), 1.0, atol=1e-10)


def test_recovers_planted_factorization():
    """Signed planted data needs the signed basis (see the non-negative
    counterpart below, which covers the shipped default)."""
    X, A_true, B_true = make_planted(N=120, M=3, D=50, seed=3)
    m = SimplexFactorization(3, n_restarts=4, max_iter=500, random_state=0,
                             nonneg_basis=False).fit(X)
    assert m.result_.r2 > 0.999
    # the fitted hull should reproduce the data, not necessarily the same order
    np.testing.assert_allclose(m.weights_ @ m.components_, X, atol=1e-3)


def test_objective_is_monotone_non_increasing(planted):
    X, _, _ = planted
    m = SimplexFactorization(4, max_iter=100, n_restarts=1, random_state=1).fit(X)
    h = np.asarray(m.history_)
    assert h.size > 1
    # respawning a dead component may bump the curve; the tracked best never rises
    best = np.minimum.accumulate(h)
    assert np.all(np.diff(best) <= 1e-12)
    # the loop tracks the objective with a cancellation-prone shortcut, the
    # reported value is recomputed directly -- they agree up to that difference
    assert m.reconstruction_error_ == pytest.approx(best[-1], rel=1e-6,
                                                    abs=1e-8 * float(np.sum(X**2)))


def test_reconstruction_error_matches_direct_computation(planted):
    X, _, _ = planted
    m = SimplexFactorization(3, random_state=0).fit(X)
    direct = float(np.sum((X - m.weights_ @ m.components_) ** 2))
    sq = float(np.sum(X**2))
    # reconstruction_error() uses the O(N M^2) expansion, so it carries
    # cancellation error relative to ||X||^2 ...
    assert reconstruction_error(m.weights_, m.components_, X=X) == pytest.approx(
        direct, rel=1e-6, abs=1e-9 * sq
    )
    # ... while the reported error is the literal residual norm.
    assert m.reconstruction_error_ == pytest.approx(direct, rel=1e-12)


def test_error_decreases_with_more_components(planted):
    X, _, _ = planted
    errs = [
        SimplexFactorization(M, n_restarts=3, random_state=0).fit(X).reconstruction_error_
        for M in (1, 2, 3, 4)
    ]
    assert_non_increasing(errs, np.sum(X**2))


def test_M1_basis_is_the_column_mean(planted):
    X, _, _ = planted
    m = SimplexFactorization(1, random_state=0, nonneg_basis=False).fit(X)
    np.testing.assert_allclose(m.components_[0], X.mean(axis=0), atol=1e-8)


def test_solve_weights_matches_scipy_slsqp(rng):
    scipy_opt = pytest.importorskip("scipy.optimize")
    B = rng.standard_normal((3, 12))
    X = rng.standard_normal((5, 12))
    A, info = solve_weights(X, B, max_iter=5000, tol=1e-14)
    for i in range(X.shape[0]):
        f = lambda a: float(np.sum((X[i] - a @ B) ** 2))
        res = scipy_opt.minimize(
            f, np.full(3, 1 / 3), method="SLSQP", bounds=[(0, 1)] * 3,
            constraints=[{"type": "eq", "fun": lambda a: a.sum() - 1}],
            options={"maxiter": 500, "ftol": 1e-14},
        )
        assert f(A[i]) <= res.fun + 1e-8


def test_solve_weights_is_exact_for_interior_solutions(rng):
    """When the unconstrained solution is interior, it must be reproduced."""
    B = rng.standard_normal((3, 20))
    A_true = rng.dirichlet(np.full(3, 5.0), size=40)   # well inside the simplex
    X = A_true @ B
    A, _ = solve_weights(X, B, max_iter=20000, tol=1e-16)
    np.testing.assert_allclose(A, A_true, atol=1e-4)


def test_solve_basis_matches_lstsq(rng):
    A = rng.dirichlet(np.ones(3), size=40)
    X = rng.standard_normal((40, 15))
    B = solve_basis(A, X)
    B_ref, *_ = np.linalg.lstsq(A, X, rcond=None)
    np.testing.assert_allclose(B, B_ref, atol=1e-8)


def test_solve_basis_handles_rank_deficient_weights(rng):
    A = rng.dirichlet(np.ones(3), size=30)
    A[:, 2] = 0.0                      # dead component
    A /= A.sum(axis=1, keepdims=True)
    X = rng.standard_normal((30, 8))
    B = solve_basis(A, X)
    assert np.isfinite(B).all()
    np.testing.assert_allclose(B[2], 0.0, atol=1e-8)


def test_transform_reproduces_training_weights(planted):
    X, _, _ = planted
    m = SimplexFactorization(3, n_restarts=3, random_state=0).fit(X)
    A2 = m.transform(X)
    err1 = float(np.sum((X - m.weights_ @ m.components_) ** 2))
    err2 = float(np.sum((X - A2 @ m.components_) ** 2))
    assert_non_increasing([err1, err2], np.sum(X**2))
    np.testing.assert_allclose(A2.sum(axis=1), 1.0, atol=1e-10)


@pytest.mark.parametrize("init", ["furthest_sum", "kmeans", "random_rows", "svd"])
def test_all_inits_run_and_fit(planted, init):
    X, _, _ = planted
    B0 = init_basis(X, 3, init, np.random.default_rng(0))
    assert B0.shape == (3, X.shape[1])
    assert np.isfinite(B0).all()
    m = SimplexFactorization(3, init=init, random_state=0, max_iter=200,
                             nonneg_basis=False).fit(X)
    assert m.result_.r2 > 0.9


def test_handles_more_components_than_examples():
    X, _, _ = make_planted(N=3, M=2, D=10, seed=5)
    m = SimplexFactorization(5, random_state=0).fit(X)
    assert m.weights_.shape == (3, 5)
    np.testing.assert_allclose(m.weights_.sum(axis=1), 1.0, atol=1e-10)


def test_zero_matrix_is_handled():
    X = np.zeros((7, 9))
    m = SimplexFactorization(2, random_state=0).fit(X)
    assert m.reconstruction_error_ == pytest.approx(0.0, abs=1e-12)
    assert m.result_.r2 == pytest.approx(1.0)


def test_reproducible_with_random_state(planted):
    X, _, _ = planted
    a = SimplexFactorization(3, n_restarts=2, random_state=42).fit(X)
    b = SimplexFactorization(3, n_restarts=2, random_state=42).fit(X)
    np.testing.assert_allclose(a.weights_, b.weights_)
    np.testing.assert_allclose(a.components_, b.components_)


def test_scale_cannot_be_absorbed_without_row_scaling():
    """Documents why row scaling exists: simplex weights cannot rescale a row."""
    rg = np.random.default_rng(0)
    b = rg.standard_normal(30)
    X = np.outer(np.array([1.0, 10.0, 100.0]), b)     # same shape, 100x magnitudes
    raw = SimplexFactorization(1, random_state=0, nonneg_basis=False).fit(X).result_.r2
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    scaled = SimplexFactorization(1, random_state=0,
                                  nonneg_basis=False).fit(Xn).result_.r2
    assert scaled > 0.999 > raw


def test_cheap_error_identity_matches_direct(rng):
    """The O(MD) objective shortcut used in the outer loop must be exact."""
    from MotifCompendium.analysis.factorization.factorization import _error_from_atx

    A = rng.dirichlet(np.ones(3), size=25)
    X = rng.standard_normal((25, 14))
    B, AtX = solve_basis(A, X, return_atx=True)
    sq = float(np.sum(X * X))
    assert _error_from_atx(sq, B, AtX) == pytest.approx(
        float(np.sum((X - A @ B) ** 2)), rel=1e-6, abs=1e-8 * sq
    )


# --------------------------------------------------------------------------- #
# non-negative basis (the default, matching the 8-channel encoding)
# --------------------------------------------------------------------------- #
def test_nonneg_basis_matches_scipy_nnls(rng):
    """The batched projected-gradient B-step equals exact per-column NNLS."""
    nnls = pytest.importorskip("scipy.optimize").nnls
    A = rng.dirichlet(np.ones(3), size=40)
    X = np.maximum(rng.standard_normal((40, 12)), 0.0)
    B = solve_basis_nonneg(A, X, max_iter=20000, tol=1e-16)
    ref = np.stack([nnls(A, X[:, j])[0] for j in range(X.shape[1])], axis=1)
    assert (B >= 0).all()
    np.testing.assert_allclose(B, ref, atol=1e-5)
    assert float(np.sum((X - A @ B) ** 2)) <= float(np.sum((X - A @ ref) ** 2)) + 1e-8


def test_nonneg_basis_is_the_default_and_is_guaranteed(rng):
    X = np.maximum(rng.standard_normal((30, 24)), 0.0)      # non-negative data
    m = SimplexFactorization(3, n_restarts=2, random_state=0).fit(X)
    assert m.nonneg_basis is True
    assert m.components_.min() >= 0.0
    # A >= 0 and B >= 0 => the reconstruction is non-negative like the data
    assert (m.weights_ @ m.components_).min() >= -1e-12


def test_signed_basis_still_available(rng):
    X = rng.standard_normal((30, 20))                       # genuinely signed
    signed = SimplexFactorization(3, nonneg_basis=False, random_state=0).fit(X)
    assert signed.components_.min() < 0.0
    # and it fits signed data better than a non-negative basis can
    nonneg = SimplexFactorization(3, nonneg_basis=True, random_state=0).fit(X)
    assert signed.reconstruction_error_ <= nonneg.reconstruction_error_ + 1e-9


def test_nonneg_basis_costs_little_on_nonnegative_data(rng):
    """On X >= 0 the constraint is nearly free -- it is the right prior."""
    X = np.maximum(rng.standard_normal((60, 40)), 0.0)
    free = SimplexFactorization(4, nonneg_basis=False, n_restarts=2, random_state=0).fit(X)
    cons = SimplexFactorization(4, nonneg_basis=True, n_restarts=2, random_state=0).fit(X)
    assert cons.result_.r2 > free.result_.r2 - 0.05
    assert cons.components_.min() >= 0.0


def test_nonneg_fit_objective_is_monotone(rng):
    X = np.maximum(rng.standard_normal((40, 30)), 0.0)
    m = SimplexFactorization(3, n_restarts=1, max_iter=80, random_state=1).fit(X)
    best = np.minimum.accumulate(np.asarray(m.history_))
    assert np.all(np.diff(best) <= 1e-12)


def test_recovers_a_planted_nonnegative_factorization():
    """The shipped default: X >= 0 built from a non-negative basis."""
    rg = np.random.default_rng(5)
    B_true = rg.random((3, 40))
    A_true = rg.dirichlet(np.full(3, 0.3), size=120)
    A_true[:3] = np.eye(3)
    X = A_true @ B_true
    m = SimplexFactorization(3, n_restarts=4, max_iter=500, random_state=0).fit(X)
    assert m.components_.min() >= 0.0
    assert m.result_.r2 > 0.999
    np.testing.assert_allclose(m.weights_ @ m.components_, X, atol=1e-3)
