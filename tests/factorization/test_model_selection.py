import numpy as np
import pytest

from conftest import assert_non_increasing, make_planted
from MotifCompendium.analysis.factorization.model_selection import (
    choose_by_penalty,
    alpha_path,
    max_pairwise_cosine,
    resolve_alpha,
    select_many,
    select_n_components,
    sweep_components,
)


def test_sweep_error_is_non_increasing_in_M(planted):
    X, _, _ = planted
    entries = sweep_components(X, range(1, 6), n_restarts=2, random_state=0)
    errs = [e.error for e in entries]
    assert [e.n_components for e in entries] == [1, 2, 3, 4, 5]
    assert_non_increasing(errs, np.sum(X**2))
    assert all(0.0 <= e.r2 <= 1.0 + 1e-9 for e in entries)


def test_zero_penalty_picks_the_largest_M(planted):
    X, _, _ = planted
    entries = sweep_components(X, range(1, 5), n_restarts=1, random_state=0)
    assert choose_by_penalty(entries, 0.0).n_components == 4


def test_huge_penalty_picks_M1(planted):
    X, _, _ = planted
    entries = sweep_components(X, range(1, 5), n_restarts=1, random_state=0)
    assert choose_by_penalty(entries, 1e12).n_components == 1


def test_penalty_recovers_the_planted_rank():
    """Noiseless rank-3 data: any alpha between the last real gain and the
    first spurious one must select M = 3."""
    X, _, _ = make_planted(N=150, M=3, D=60, seed=11)
    sel = select_n_components(
        X, max_components=6, alpha=1e-4, n_restarts=4, max_iter=500,
        random_state=0, nonneg_basis=False,     # signed planted data
    )
    assert sel.n_components == 3
    assert sel.best.r2 > 0.999


def test_objective_equals_error_plus_alpha_M(planted):
    X, _, _ = planted
    sel = select_n_components(X, max_components=4, alpha=0.02, n_restarts=1, random_state=0)
    assert sel.alpha == pytest.approx(0.02)                       # relative
    assert sel.alpha_abs == pytest.approx(0.02 * sel.sq_norm_X)   # what is applied
    for row, e in zip(sel.table(), sel.entries):
        assert row["objective"] == pytest.approx(e.error + sel.alpha_abs * e.n_components)
        assert row["penalty"] == pytest.approx(sel.alpha_abs * e.n_components)
    assert sum(r["selected"] for r in sel.table()) == 1
    assert sel.objective == pytest.approx(min(r["objective"] for r in sel.table()))


def test_resolve_alpha_is_relative_to_the_total_sum_of_squares():
    assert resolve_alpha(200.0, 0.01) == pytest.approx(2.0)
    assert resolve_alpha(200.0, 0.5) == pytest.approx(100.0)
    assert resolve_alpha(0.0, 0.5) == pytest.approx(0.0)
    assert resolve_alpha(200.0, 0.0) == pytest.approx(0.0)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            resolve_alpha(1.0, bad)


def test_alpha_path_is_monotone_in_alpha(planted):
    X, _, _ = planted
    entries = sweep_components(X, range(1, 6), n_restarts=1, random_state=0)
    sq = float(np.sum(X**2))
    path = alpha_path(entries, np.logspace(-6, 0.5, 12), sq)
    ms = [p["n_components"] for p in path]
    assert all(ms[i + 1] <= ms[i] for i in range(len(ms) - 1))
    assert ms[0] >= ms[-1]
    assert path[0]["alpha_abs"] == pytest.approx(path[0]["alpha"] * sq)


def test_warm_start_is_no_worse(planted):
    X, _, _ = planted
    cold = sweep_components(X, [1, 2, 3, 4], warm_start=False, n_restarts=2, random_state=0)
    warm = sweep_components(X, [1, 2, 3, 4], warm_start=True, n_restarts=2, random_state=0)
    sq = float(np.sum(X**2))
    for c, w in zip(cold, warm):
        assert_non_increasing([c.error, w.error], sq)


def test_m_values_capped_by_n_examples():
    X, _, _ = make_planted(N=4, M=2, D=10, seed=2)
    sel = select_n_components(X, max_components=9, alpha=0.01, random_state=0)
    assert max(e.n_components for e in sel.entries) == 4


def test_bcv_block_basis_matches_the_model_constraint(rng):
    """The held-out-column B-step must use the same constraint as the fit,
    otherwise bi-cross-validation grants the held-out block more freedom than
    the model has and reads optimistic."""
    from MotifCompendium.analysis.factorization.alpha_selection import _block_basis
    from MotifCompendium.analysis.factorization.factorization import solve_basis

    A = rng.dirichlet(np.ones(3), size=30)
    X = np.maximum(rng.standard_normal((30, 14)), 0.0)
    free = _block_basis(A, X, nonneg=False)
    cons = _block_basis(A, X, nonneg=True)
    np.testing.assert_allclose(free, solve_basis(A, X), atol=1e-10)
    assert free.min() < 0.0          # unconstrained genuinely goes negative here
    assert cons.min() >= 0.0
    # constraining can only raise the training error on the block it fits
    assert np.sum((X - A @ cons) ** 2) >= np.sum((X - A @ free) ** 2) - 1e-9


def test_bcv_defaults_to_the_non_negative_block_basis(rng, monkeypatch):
    """bi_cross_validate_components picks the constrained solver by default."""
    import MotifCompendium.analysis.factorization.alpha_selection as alpha_mod

    seen: list[bool] = []
    real = alpha_mod._block_basis

    def spy(A, X, nonneg=True):
        seen.append(nonneg)
        return real(A, X, nonneg=nonneg)

    monkeypatch.setattr(alpha_mod, "_block_basis", spy)
    X = np.maximum(rng.standard_normal((24, 16)), 0.0)
    alpha_mod.bi_cross_validate_components(
        X, [2], n_channels=4, n_row_folds=2, n_col_folds=2, n_restarts=1
    )
    assert seen and all(seen)
    seen.clear()
    alpha_mod.bi_cross_validate_components(
        X, [2], n_channels=4, n_row_folds=2, n_col_folds=2, n_restarts=1,
        nonneg_basis=False,
    )
    assert seen and not any(seen)


def test_position_folds_keep_every_channel_of_a_position_together():
    from MotifCompendium.analysis.factorization.alpha_selection import _position_blocks

    L, C = 13, 8
    folds = _position_blocks(C * L, C, 4, np.random.default_rng(0))
    assert sorted(np.concatenate(folds).tolist()) == list(range(C * L))
    for cols in folds:
        positions, channels = cols % L, cols // L
        for p in np.unique(positions):
            # all 8 sign-split channels of the position, and nothing else of it
            assert sorted(channels[positions == p].tolist()) == list(range(C))
    with pytest.raises(ValueError):
        _position_blocks(C * L + 1, C, 4, np.random.default_rng(0))


def test_cli_alpha_folds_on_the_models_channels(synth_h5, monkeypatch):
    """The alpha command bi-cross-validates the 8-channel matrix, so it must
    split positions into 8 channels -- not the input file's 4 (the bug fixed
    on 2026-10-14 cut every position in half)."""
    import MotifCompendium.analysis.factorization.alpha_selection as alpha_mod
    from MotifCompendium.analysis.factorization.cli import main

    seen = {}
    real = alpha_mod.recommend_alpha

    def spy(X, **kw):
        seen["n_channels"], seen["D"] = kw["n_channels"], X.shape[1]
        return real(X, **kw)

    monkeypatch.setattr(alpha_mod, "recommend_alpha", spy)
    assert main(["alpha", "-i", synth_h5, "-H", "counts", "--max-components", "2",
                 "--n-restarts", "1", "--quiet"]) == 0
    assert seen["n_channels"] == 8 and seen["D"] == 8 * 25


def test_cli_alpha_skips_a_ccre_too_small_to_fold(tmp_path, capsys):
    """With 2 experiments every row fold leaves 1 training row, so bi-CV has
    nothing to hold out at any M; the command skips it instead of aborting."""
    from conftest import write_synth_h5
    from MotifCompendium.analysis.factorization.cli import main

    tiny = write_synth_h5(str(tmp_path / "EHTINY.h5"), ccre="EHTINY", N=2)
    assert main(["alpha", "-i", tiny, "-H", "counts", "--max-components", "2",
                 "--n-restarts", "1", "--min-score", "0", "--min-peak-score", "0"]) == 0
    assert "SKIPPED: EHTINY:counts_raw_shap" in capsys.readouterr().out


def test_bcv_reports_nan_where_no_block_is_held_out():
    """With N = 6 and 4 row folds, every fold leaves <= 5 training rows, so at
    M = 5 nothing is held out: that M must read as unknown, not as R^2 = 1."""
    from MotifCompendium.analysis.factorization.alpha_selection import bi_cross_validate_components

    X, _, _ = make_planted(N=6, M=2, D=16, seed=0)
    rows = {r["n_components"]: r for r in bi_cross_validate_components(
        np.abs(X), [1, 2, 5], n_channels=4, n_row_folds=4, n_col_folds=2, n_restarts=1)}
    assert rows[5]["n_blocks"] == 0
    assert np.isnan(rows[5]["cv_error"]) and np.isnan(rows[5]["cv_r2"])
    assert rows[1]["n_blocks"] > 0 and np.isfinite(rows[1]["cv_r2"])


def test_max_pairwise_cosine():
    assert max_pairwise_cosine(np.eye(3)) == 0.0
    assert max_pairwise_cosine(np.ones((1, 4))) == 0.0                 # one vector
    assert max_pairwise_cosine(np.array([[1.0, 0], [1, 1]])) == pytest.approx(2 ** -0.5)
    assert max_pairwise_cosine(np.array([[1.0, 2], [2, 4], [0, 1]])) == pytest.approx(1.0)
    assert max_pairwise_cosine(np.array([[0.0, 0], [1, 1]])) == 0.0    # zero row


def _look_alikes(seed=3):
    """Nonnegative rank-3 data whose basis has two near-copies (cosine ~0.95)."""
    rg = np.random.default_rng(seed)
    b0 = rg.uniform(0, 1, 50)
    B = np.vstack([b0, b0 + 0.35 * rg.uniform(0, 1, 50) * (rg.random(50) < 0.3), rg.uniform(0, 1, 50) ** 4])
    A = rg.dirichlet(np.full(3, 0.3), size=80)
    A[:3] = np.eye(3)
    return A @ B


SEL = dict(max_components=4, alpha=1e-6, n_restarts=2, max_iter=500, random_state=0)


def test_similarity_rule_steps_M_down_to_the_sweeps_own_solution():
    X = _look_alikes()
    plain = select_n_components(X, **SEL)
    assert plain.n_components == 3                      # alpha alone keeps all three
    cos3 = plain.best.max_pairwise_cos
    assert cos3 > 0.9                                   # the planted near-copies
    stepped = select_n_components(X, min_similarity=cos3 - 0.01, **SEL)
    assert stepped.n_components == 2 and stepped.n_components_alpha == 3
    assert stepped.best.max_pairwise_cos < cos3 - 0.01
    # no refitting: the chosen model is the sweep's own M = 2 entry
    by_M = {e.n_components: e for e in stepped.entries}
    assert stepped.best is by_M[2] and stepped.alpha_choice is by_M[3]
    rows = stepped.table()
    assert [r["n_components"] for r in rows if r["selected"]] == [2]
    assert [r["n_components"] for r in rows if r["alpha_choice"]] == [3]
    assert rows[2]["max_pairwise_cos"] == pytest.approx(by_M[3].max_pairwise_cos)
    # a threshold above the pair's similarity, or none, keeps the alpha choice;
    # at exactly the pair's similarity the pair counts as too similar
    for t in (None, min(cos3 + 0.01, 1.0)):
        assert select_n_components(X, min_similarity=t, **SEL).n_components == 3
    assert select_n_components(X, min_similarity=cos3, **SEL).n_components == 2
    # 0: no pair of nonnegative basis vectors is below it, so M = 1
    assert select_n_components(X, min_similarity=0.0, **SEL).n_components == 1


def test_similarity_rule_in_alpha_path_and_batched_selection():
    X = _look_alikes()
    sel = select_n_components(X, min_similarity=0.9, **SEL)
    path = alpha_path(sel.entries, [1e-6, 1e6], sel.sq_norm_X, min_similarity=0.9)
    assert [r["n_components"] for r in path] == [sel.n_components, 1]
    (batched,) = select_many([X], min_similarity=0.9, **SEL)
    assert batched.n_components == sel.n_components
    assert batched.n_components_alpha == sel.n_components_alpha


def test_min_similarity_must_be_a_cosine():
    X = _look_alikes()
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="min_similarity"):
            select_n_components(X, min_similarity=bad, **SEL)
        with pytest.raises(ValueError, match="min_similarity"):
            select_many([X], min_similarity=bad, **SEL)

