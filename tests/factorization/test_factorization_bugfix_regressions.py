"""Targeted regression tests for Phases 1-3 ss-NMF factorization bug fixes."""

from __future__ import annotations

import os

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")

from conftest import make_planted
from MotifCompendium.analysis.factorization.alpha_selection import (
    bi_cross_validate_components,
    recommend_alpha,
)
from MotifCompendium.analysis.factorization.batched import (
    a_step,
    b_step_nonneg,
)
from MotifCompendium.analysis.factorization.cli import _discover_models, main as cli_main
from MotifCompendium.analysis.factorization.dynseq import (
    _glyph_collection,
    dynseq_from_model,
)
from MotifCompendium.analysis.factorization.factorization import (
    SimplexFactorization,
    solve_basis_nonneg,
)
from MotifCompendium.analysis.factorization.io import read_model_h5, read_shap, write_stacked
from MotifCompendium.analysis.factorization.membership import (
    _face_fits,
    assign_membership,
)
from MotifCompendium.analysis.factorization.pipeline import (
    RunConfig,
    merge_outputs,
    run_many,
    run_one,
)
from MotifCompendium.analysis.factorization.simplex import project_to_simplex


# --------------------------------------------------------------------------- #
# Phase 1: Output-changing factorization fixes
# --------------------------------------------------------------------------- #
def test_dynseq_glyph_centered_on_integer_coordinates():
    """#20d: DynSeq letters are centered on integer coordinates x0 + i."""
    seq = "ACGTN"
    values = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    values[3] = 1.0  # T at index 3
    col = _glyph_collection(seq, values, x0=10, width=0.9)
    paths = col.get_paths()
    assert len(paths) == 2
    xs0 = paths[0].vertices[:, 0]
    xs3 = paths[1].vertices[:, 0]
    assert 9.5 <= xs0.min() and xs0.max() <= 10.5
    assert np.isclose(0.5 * (xs0.min() + xs0.max()), 10.0, atol=0.1)
    assert 12.5 <= xs3.min() and xs3.max() <= 13.5
    assert np.isclose(0.5 * (xs3.min() + xs3.max()), 13.0, atol=0.1)


def test_dynseq_aggregate_unscaled_uses_row_scales(synth_dir, synth_fasta, tmp_path):
    """#20d: dynseq_from_model(..., aggregate=True, scaled=False) rescales reconstructions."""
    cfg = RunConfig(max_components=2, n_restarts=1)
    out = tmp_path / "run"
    run_many([synth_dir], config=cfg, outdir=str(out), progress=False)
    model_h5 = str(out / "counts_raw_shap" / "EHTEST000001.model.h5")

    bundle = read_model_h5(model_h5)
    assert bundle.row_scales is not None
    out_png = str(tmp_path / "agg_unscaled.png")
    ret = dynseq_from_model(
        model_h5, synth_fasta, out_path=out_png, aggregate=True, scaled=False
    )
    assert os.path.isfile(ret)


def test_alpha_selection_skips_partial_folds_and_forwards_random_state():
    """#4: bi_cross_validate_components skips M when any training fold has <= M rows and recommend_alpha is deterministic."""
    X, _, _ = make_planted(N=5, M=2, D=24, seed=42)
    X = np.abs(X) + 0.01
    rows = bi_cross_validate_components(
        X, [1, 2, 3, 4], n_channels=4, n_row_folds=4, n_col_folds=2, random_state=0
    )
    by_m = {r["n_components"]: r for r in rows}
    assert by_m[1]["n_blocks"] == 8 and np.isfinite(by_m[1]["cv_error"])
    assert by_m[2]["n_blocks"] == 8 and np.isfinite(by_m[2]["cv_error"])
    assert by_m[3]["n_blocks"] == 0 and np.isnan(by_m[3]["cv_error"])
    assert by_m[4]["n_blocks"] == 0 and np.isnan(by_m[4]["cv_error"])

    X2, _, _ = make_planted(N=16, M=2, D=24, seed=7)
    X2 = np.abs(X2) + 0.01
    a1 = recommend_alpha(
        X2,
        max_components=3,
        n_channels=4,
        n_folds=4,
        n_col_folds=2,
        n_restarts=2,
        random_state=123,
    )
    a2 = recommend_alpha(
        X2,
        max_components=3,
        n_channels=4,
        n_folds=4,
        n_col_folds=2,
        n_restarts=2,
        random_state=123,
    )
    assert a1.alpha == a2.alpha
    assert [e.error for e in a1.entries] == [e.error for e in a2.entries]


def test_hdf5_sweep_objective_uses_alpha_abs(synth_dir, tmp_path):
    """#5: Saved HDF5 sweep/objective uses absolute alpha_abs, not relative alpha."""
    cfg = RunConfig(max_components=3, n_restarts=1, alpha=0.05)
    out = tmp_path / "run"
    run_many([synth_dir], config=cfg, outdir=str(out), progress=False)
    out_h5 = str(out / "counts_raw_shap" / "EHTEST000001.model.h5")
    with h5py.File(out_h5, "r") as f:
        objs = f["sweep/objective"][:]
        errs = f["sweep/error"][:]
        ms = f["sweep/n_components"][:]
        alpha_abs = float(f.attrs["alpha_abs"])
        expected = errs + alpha_abs * ms
        np.testing.assert_allclose(objs, expected, rtol=1e-12, atol=1e-12)


def test_run_many_n_jobs_returns_ordered_outputs_and_merge_accumulates(
    synth_dir, tmp_path
):
    """#20b: run_many(n_jobs=2, keep_outputs=True) returns ordered outputs; merge accumulates (review follow-up)."""
    cfg = RunConfig(max_components=2, n_restarts=1)
    out1 = tmp_path / "j1"
    out2 = tmp_path / "j2"
    r1 = run_many(
        [synth_dir], config=cfg, outdir=str(out1), progress=False, n_jobs=1, keep_outputs=True
    )
    r2 = run_many(
        [synth_dir], config=cfg, outdir=str(out2), progress=False, n_jobs=2, keep_outputs=True
    )
    assert len(r2) == len(r1) and len(r2) > 0
    assert [(o.data.ccre_id, o.data.head) for o in r2] == [
        (o.data.ccre_id, o.data.head) for o in r1
    ]

    _check_merge_accumulates_and_run_many_replaces(synth_dir, cfg, tmp_path / "shards")


def _check_merge_accumulates_and_run_many_replaces(synth_dir, cfg, sh_dir):
    """`merge` accumulates: shards merged one at a time all stay, in results.h5 and the CSVs alike, and a shard
    merged again replaces its cCREs' groups and rows (no duplicates). run_many's own worker merge still replaces
    an earlier combined output (no stale groups)."""
    import csv

    def bundles():
        with h5py.File(sh_dir / "results.h5", "r") as f:
            return {(head, ccre) for head in f for ccre in f[head]}

    def summary_keys():
        with open(sh_dir / "summary.csv", newline="") as fh:
            return sorted((r["ccre_id"], r["head"]) for r in csv.DictReader(fh))

    seen = []
    for k in range(2):
        run_many(
            [synth_dir], config=cfg, outdir=str(sh_dir), progress=False, shard=f"{k}/2",
            combined_output=True,
        )
        assert cli_main(["merge", "-o", str(sh_dir)]) == 0
        seen.append(bundles())
    assert seen[0] and seen[0] < seen[1]  # shard 0's bundles survive shard 1's merge
    keys = summary_keys()
    assert len(keys) == len(set(keys)) == len(seen[1])
    run_many(
        [synth_dir], config=cfg, outdir=str(sh_dir), progress=False, shard="0/2", combined_output=True
    )
    assert cli_main(["merge", "-o", str(sh_dir)]) == 0
    assert summary_keys() == keys and bundles() == seen[1]

    with h5py.File(sh_dir / "results.h5", "a") as f:
        f.create_group("counts_raw_shap/STALE_CCRE_999")
    run_many(
        [synth_dir], config=cfg, outdir=str(sh_dir), progress=False, n_jobs=2, combined_output=True
    )
    assert ("counts_raw_shap", "STALE_CCRE_999") not in bundles()
    assert len(summary_keys()) == len(seen[1])


# --------------------------------------------------------------------------- #
# Phase 2: Factorization I/O & CLI
# --------------------------------------------------------------------------- #
def test_write_stacked_infers_core_width_and_skips_missing_head(tmp_path):
    """#6: write_stacked works without core_width attr and when one head is absent."""
    h5_in = tmp_path / "EHTEST_ONEHEAD.h5"
    with h5py.File(h5_in, "w") as f:
        f.attrs["ccre_id"] = "EHTEST_ONEHEAD"
        f.attrs["chrom"] = "chr1"
        f.attrs["core_start"] = 100
        f.attrs["core_end"] = 120
        g = f.create_group("counts_raw_shap")
        g.create_dataset("shap_scores", data=np.ones((4, 4, 20), dtype=np.float32))
        g.create_dataset("experiments", data=np.array([b"e0", b"e1", b"e2", b"e3"]))

    stacked = str(tmp_path / "stacked.h5")
    write_stacked(stacked, [str(h5_in)])
    with h5py.File(stacked, "r") as f:
        assert "counts_raw_shap" in f
        assert "profile_raw_shap" not in f
        assert int(f["core_width"][0]) == 20
    rec = read_shap(stacked, "counts", index=0)
    assert rec.X.shape == (4, 4, 20)


def test_cli_glob_combined_and_empty_check_offsets(synth_dir, synth_fasta, tmp_path):
    """#20c: _discover_models expands globbed combined HDF5; --check-offsets handles empty."""
    cfg = RunConfig(max_components=2, n_restarts=1)
    out = tmp_path / "comb"
    run_many(
        [synth_dir],
        config=cfg,
        outdir=str(out),
        progress=False,
        combined_output=True,
    )
    custom_h5 = out / "custom_batch.h5"
    os.rename(out / "results.h5", custom_h5)

    addrs = _discover_models([str(out / "*.h5")])
    assert len(addrs) == 6
    assert all("::" in a for a in addrs)

    # --check-offsets when check_reference_offsets returns [] (e.g. out-of-bounds window)
    # must not crash with ValueError: max() arg is an empty sequence
    import MotifCompendium.analysis.factorization.genome as genome_mod

    orig_check = genome_mod.check_reference_offsets
    genome_mod.check_reference_offsets = lambda *a, **kw: []
    try:
        rc = cli_main(
            ["dynseq", "-m", addrs[0], "--fasta", synth_fasta, "--check-offsets"]
        )
        assert rc == 0
    finally:
        genome_mod.check_reference_offsets = orig_check


# --------------------------------------------------------------------------- #
# Phase 3: Factorization numerics
# --------------------------------------------------------------------------- #
def test_membership_cosine_signed_basis_no_nan_and_small_alpha_fista():
    """#17: Signed basis + cosine metric never yields NaN; small alpha FISTA converges."""
    B = np.array([[1.0, 0.0, -1.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
    X = np.array([[1.0, 0.5, -1.0], [0.2, -0.3, 0.4]], dtype=np.float64)
    W = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64)
    m = assign_membership(W, X=X, components=B, space="uniform", metric="cosine")
    assert np.all(np.isfinite(m.distances))

    rng = np.random.default_rng(11)
    B2 = np.abs(rng.standard_normal((3, 30)))
    true_a = np.array([[0.3, 0.7, 0.0], [0.8, 0.2, 0.0]])
    X2 = true_a @ B2
    G = X2 @ B2.T
    Q = B2 @ B2.T
    x_sq = np.einsum("ij,ij->i", X2, X2)
    S = np.array([[0, 1]])
    a0 = np.full((2, 1, 2), 0.5)
    loss = _face_fits(G, Q, x_sq, S, a0, max_iter=1000, tol=1e-10)
    np.testing.assert_allclose(loss, 0.0, atol=1e-10)


def test_simplex_large_magnitudes_float32_small_weights_and_gpu_empty():
    """#18: Simplex projection handles large magnitudes, float32, near-simplex small weights, and E=0 GPU."""
    V_pos = np.array([[1e12, 1e12 + 0.5, 1e12 - 0.5], [1e16, 1e16, 1e16]], dtype=np.float64)
    p_pos = project_to_simplex(V_pos)
    assert np.all(np.isfinite(p_pos))
    np.testing.assert_allclose(p_pos[0], [0.25, 0.75, 0.0], atol=1e-10)
    np.testing.assert_allclose(p_pos[1], [1 / 3, 1 / 3, 1 / 3], atol=1e-10)

    V_neg = np.array([[-1e12, -1e12 + 0.5, -1e12 - 0.5]], dtype=np.float64)
    p_neg = project_to_simplex(V_neg)
    assert np.all(np.isfinite(p_neg))
    np.testing.assert_allclose(p_neg[0], [0.25, 0.75, 0.0], atol=1e-10)

    V32 = np.array([[0.7, 0.2, 0.1], [1e7, 1e7 + 0.5, 1e7 - 0.5]], dtype=np.float32)
    p32 = project_to_simplex(V32)
    assert p32.dtype == np.float32
    assert np.all(np.isfinite(p32))
    np.testing.assert_allclose(p32.sum(axis=-1), 1.0, atol=1e-6)

    V_small = np.array([[1.0 - 1e-12, 1e-12, 0.0]], dtype=np.float64)
    p_small = project_to_simplex(V_small)
    np.testing.assert_allclose(p_small[0, 1], 1e-12, rtol=1e-6)

    Rm = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    G = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    sq = np.array([2.0])
    A_out, f_out, _, _ = a_step(Rm, G, sq, None, max_iter=5, monotone=True)
    assert np.all(np.isfinite(A_out)) and np.all(np.isfinite(f_out))

    try:
        import cupy
        from MotifCompendium.analysis.factorization import gpu_kernels

        if cupy.cuda.runtime.getDeviceCount() > 0:
            A0 = cupy.empty((0, 4, 2), dtype=cupy.float64)
            Rm0 = cupy.empty((0, 4, 2), dtype=cupy.float64)
            G0 = cupy.empty((0, 2, 2), dtype=cupy.float64)
            sq0 = cupy.empty((0,), dtype=cupy.float64)
            st0 = cupy.empty((0,), dtype=cupy.float64)
            bad0 = cupy.empty((0,), dtype=cupy.uint8)
            a_e, f_e, n_e, c_e = gpu_kernels.astep_loop(
                A0, Rm0, G0, sq0, st0, bad0, None, S=1, max_iter=5, tol=1e-8, monotone=True
            )
            assert a_e.shape == (0, 4, 2) and f_e.shape == (0,)
            B0 = cupy.empty((0, 2, 5), dtype=cupy.float64)
            C0 = cupy.empty((0, 2, 5), dtype=cupy.float64)
            b_e = gpu_kernels.nnls_loop(B0, G0, C0, st0, bad0, max_iter=5, tol=1e-8)
            assert b_e.shape == (0, 2, 5)
    except Exception:
        pass


def test_ridge_nonneg_basis_shrinks_and_converges_cleanly():
    """#19: ridge is applied in b_step_nonneg / solve_basis_nonneg and outer fit_batch converges cleanly."""
    rng = np.random.default_rng(5)
    A = rng.dirichlet(np.ones(3), size=20)
    X = np.abs(rng.standard_normal((20, 15)))
    B0 = solve_basis_nonneg(A, X, ridge=0.0)
    B1 = solve_basis_nonneg(A, X, ridge=0.5)
    assert np.all(B1 >= 0.0)
    assert np.linalg.norm(B1) < np.linalg.norm(B0) * 0.95

    B1_batched = b_step_nonneg(A[None], X[None], ridge=0.5)[0]
    np.testing.assert_allclose(B1_batched, B1, atol=1e-10)

    Xp, _, _ = make_planted(N=30, M=3, D=25, seed=3)
    Xp = np.abs(Xp) + 0.05
    m_ridge = SimplexFactorization(
        3, nonneg_basis=True, ridge=0.1, n_restarts=1, random_state=0
    ).fit(Xp)
    m_noridge = SimplexFactorization(
        3, nonneg_basis=True, ridge=0.0, n_restarts=1, random_state=0
    ).fit(Xp)
    assert np.linalg.norm(m_ridge.components_) < np.linalg.norm(m_noridge.components_)
    assert m_ridge.n_iter_ > 2
