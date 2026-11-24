import csv
import os

import h5py
import numpy as np
import pytest

from MotifCompendium.analysis.factorization.io import (
    HEADS,
    apply_row_scaling,
    discover_h5,
    read_shap,
    resolve_head,
)
from MotifCompendium.analysis.factorization.channels import shap_4_to_8
from MotifCompendium.analysis.factorization.pipeline import (
    RunConfig,
    membership_rows,
    run_many,
    run_one,
    save_run,
)


def test_resolve_head_aliases():
    assert resolve_head("profile") == "profile_raw_shap"
    assert resolve_head("counts") == "counts_raw_shap"
    assert resolve_head("counts_raw_shap") == "counts_raw_shap"
    with pytest.raises(ValueError):
        resolve_head("both")


def test_read_shap_shapes_and_metadata(synth_h5):
    for head in HEADS:
        d = read_shap(synth_h5, head)
        assert d.X.shape == (12, 4, 25)
        assert d.n_examples == 12 and d.n_channels == 4 and d.length == 25
        assert d.ccre_id == "EHTEST000001"
        assert d.head == head
        assert d.attrs["chrom"] == "chr1"
        assert d.attrs["core_width"] == 25
        assert len(d.experiments) == 12 and d.experiments[0] == "ENCSR000000"


def test_flatten_unflatten_roundtrip(synth_h5):
    d = read_shap(synth_h5, "profile")
    F = d.flatten()
    assert F.shape == (12, 100)
    np.testing.assert_allclose(d.unflatten(F), d.X)
    # channel-major layout: feature index == channel * L + position
    np.testing.assert_allclose(F[3, 2 * 25 + 7], d.X[3, 2, 7])


def test_discover_h5(synth_h5, tmp_path):
    assert discover_h5([str(tmp_path)]) == [synth_h5]
    assert discover_h5([synth_h5]) == [synth_h5]
    assert discover_h5([str(tmp_path / "*.h5")]) == [synth_h5]
    with pytest.raises(FileNotFoundError):
        discover_h5([str(tmp_path / "missing.h5")])


@pytest.mark.parametrize("method", ["none", "l2", "l1", "max_abs", "global_rms"])
def test_row_scaling_is_invertible(rng, method):
    X = rng.standard_normal((10, 8)) * np.logspace(0, 3, 10)[:, None]
    Xs, s = apply_row_scaling(X, method)
    assert s.shape == (10,)
    np.testing.assert_allclose(Xs * s[:, None], X, atol=1e-12)
    if method == "l2":
        np.testing.assert_allclose(np.linalg.norm(Xs, axis=1), 1.0, atol=1e-12)
    if method == "l1":
        np.testing.assert_allclose(np.abs(Xs).sum(axis=1), 1.0, atol=1e-12)
    if method == "max_abs":
        np.testing.assert_allclose(np.abs(Xs).max(axis=1), 1.0, atol=1e-12)
    if method == "none":
        np.testing.assert_allclose(s, 1.0)
    if method == "global_rms":
        assert np.allclose(s, s[0])


def test_row_scaling_handles_zero_rows():
    X = np.zeros((3, 5))
    X[1] = 1.0
    Xs, s = apply_row_scaling(X, "l2")
    assert np.isfinite(Xs).all()
    np.testing.assert_allclose(s[0], 1.0)


def test_row_scaling_rejects_unknown_method(rng):
    with pytest.raises(ValueError):
        apply_row_scaling(rng.standard_normal((3, 3)), "zscore")


def test_run_one_end_to_end(synth_h5):
    d = read_shap(synth_h5, "counts")
    cfg = RunConfig(max_components=4, alpha=0.01, n_restarts=2, verbose=False,
                    min_score=0.0, min_peak_score=0.0)   # thresholds tested below
    out = run_one(d, cfg)
    m = out.metrics
    assert 1 <= m["n_components"] <= 4
    assert m["n_examples"] == 12
    assert m["n_channels"] == 4 and m["n_model_channels"] == 8
    assert m["n_features"] == 8 * 25          # the model works on (8, L)
    assert 0.0 <= m["r2"] <= 1.0
    assert m["n_clusters"] <= min(12, 2 ** m["n_components"] - 1)
    assert out.weights.shape == (12, m["n_components"])
    assert out.components.shape == (m["n_components"], 8 * 25)
    np.testing.assert_allclose(out.weights.sum(axis=1), 1.0, atol=1e-10)
    # planted rank-2 data with l2 row scaling should be reconstructed well
    assert m["r2"] > 0.95
    assert set(out.memberships) == {"weights", "uniform", "subsets"}


def test_metrics_are_self_consistent(synth_h5):
    d = read_shap(synth_h5, "profile")
    out = run_one(d, RunConfig(max_components=3, n_restarts=1))
    X = out.X_scaled
    recon = out.weights @ out.components
    err = float(np.sum((X - recon) ** 2))
    assert out.metrics["error"] == pytest.approx(err, rel=1e-7)
    assert out.metrics["r2"] == pytest.approx(1 - err / np.sum(X**2), rel=1e-7)
    # original-unit error is the row-rescaled version, measured against the
    # matrix actually fitted (8-channel, masked, low-peak rows dropped)
    err_raw = float(np.sum((out.prep.X_raw - recon * out.scales[:, None]) ** 2))
    assert out.metrics["error_original_units"] == pytest.approx(err_raw, rel=1e-7)
    assert out.metrics["penalized_objective"] == pytest.approx(
        err + out.metrics["alpha_abs"] * out.metrics["n_components"], rel=1e-7
    )


def test_membership_rows_shape(synth_h5):
    d = read_shap(synth_h5, "counts")
    out = run_one(d, RunConfig(max_components=3, n_restarts=1))
    rows = membership_rows(out)
    assert len(rows) == out.metrics["n_examples"]
    M = out.metrics["n_components"]
    assert all(f"w{k}" in rows[0] for k in range(M))
    assert sum(rows[0][f"w{k}"] for k in range(M)) == pytest.approx(1.0)
    assert rows[0]["experiment"] in set(map(str, out.experiments))
    assert rows[0]["membership"] in out.memberships["weights"].reference_names


def test_save_run_writes_readable_bundle(synth_h5, tmp_path):
    d = read_shap(synth_h5, "counts")
    out = run_one(d, RunConfig(max_components=3, n_restarts=1))
    paths = save_run(out, str(tmp_path / "results"))
    for p in paths.values():
        assert os.path.getsize(p) > 0
    M = out.metrics["n_components"]
    n = out.metrics["n_examples"]
    with h5py.File(paths["h5"], "r") as f:
        assert f["weights"].shape == (n, M)
        assert f["basis"].shape == (M, 8, 25)          # model channels
        assert f["basis_signed4"].shape == (M, 4, 25)  # signed view for plots
        assert f["reconstruction"].shape == (n, 8, 25)
        assert f["row_scales"].shape == (n,)
        assert f.attrs["ccre_id"] == "EHTEST000001"
        assert f.attrs["head"] == "counts_raw_shap"
        assert f.attrs["n_components"] == M
        assert f["sweep/n_components"].shape[0] >= 1
        for space in ("weights", "uniform", "subsets"):
            g = f[f"membership_{space}"]
            assert g["labels"].shape == (n,)
            assert g["references"].shape[1] == M
            assert g["distances"].shape == (n, 2**M - 1)
            assert len(g["label_names"]) == n
        exps = [e.decode() if isinstance(e, bytes) else e for e in f["experiments"][:]]
        assert exps == [str(e) for e in out.experiments]
        np.testing.assert_allclose(f["weights"][:], out.weights, atol=1e-12)


def test_run_many_writes_summary(synth_h5, tmp_path):
    outdir = str(tmp_path / "run")
    outs = run_many(
        [synth_h5], heads=["profile", "counts"],
        config=RunConfig(max_components=3, n_restarts=1), outdir=outdir, progress=False,
    )
    assert len(outs) == 2
    assert {o.data.head for o in outs} == set(HEADS)
    assert os.path.exists(os.path.join(outdir, "summary.csv"))
    assert os.path.exists(os.path.join(outdir, "run_config.json"))
    with open(os.path.join(outdir, "summary.csv")) as fh:
        lines = fh.read().strip().split("\n")
    assert len(lines) == 3
    assert "ccre_id" in lines[0] and "n_clusters" in lines[0]


def test_row_scaling_none_still_runs(synth_h5):
    d = read_shap(synth_h5, "counts")
    out = run_one(d, RunConfig(max_components=3, n_restarts=1, row_scaling="none"))
    np.testing.assert_allclose(out.scales, 1.0)
    assert out.metrics["r2_original_units"] == pytest.approx(out.metrics["r2"], rel=1e-9)


@pytest.mark.slow
def test_real_data_smoke(real_h5):
    d = read_shap(real_h5, "profile")
    assert d.X.shape[1] == 4
    out = run_one(d, RunConfig(max_components=3, n_restarts=1))
    assert 1 <= out.metrics["n_components"] <= 3
    assert out.metrics["r2"] > 0.0
    assert out.metrics["n_clusters"] >= 1


def test_alpha_is_relative_to_the_data_scale(synth_h5):
    """alpha is a fraction of ||X||_F^2, so it transfers across data scales."""
    d = read_shap(synth_h5, "counts")
    out = run_one(d, RunConfig(max_components=3, n_restarts=1, alpha=0.05))
    assert out.metrics["alpha"] == pytest.approx(0.05)
    assert out.metrics["alpha_abs"] == pytest.approx(0.05 * out.metrics["sq_norm_X"])
    # a penalty larger than the whole signal can never pay for a basis vector
    big = run_one(d, RunConfig(max_components=3, n_restarts=1, alpha=10.0))
    assert big.metrics["n_components"] == 1


def test_bad_membership_space_is_rejected(synth_h5):
    d = read_shap(synth_h5, "counts")
    with pytest.raises(ValueError):
        run_one(d, RunConfig(membership_space="both"))


def test_alpha_path_output_is_monotone(synth_h5):
    from MotifCompendium.analysis.factorization.pipeline import alpha_path_rows

    d = read_shap(synth_h5, "counts")
    out = run_one(d, RunConfig(max_components=4, n_restarts=1))
    rows = alpha_path_rows(out)
    ms = [r["n_components"] for r in rows]
    assert len(rows) >= 5
    assert all(ms[i + 1] <= ms[i] for i in range(len(ms) - 1))
    assert all(r["ccre_id"] == "EHTEST000001" for r in rows)
    # the run's own alpha is on the grid and marked
    assert sum(r["used_in_this_run"] for r in rows) == 1


def test_run_many_callback_and_light_mode(synth_h5, tmp_path):
    """on_run fires per run; keep_outputs=False still writes summary.csv."""
    seen = []
    outdir = str(tmp_path / "light")
    outs = run_many(
        [synth_h5], heads=["profile", "counts"],
        config=RunConfig(max_components=2, n_restarts=1), outdir=outdir,
        progress=False, on_run=lambda o: seen.append((o.data.head, o.metrics["r2"])),
        keep_outputs=False,
    )
    assert outs == []
    assert len(seen) == 2 and {g for g, _ in seen} == set(HEADS)
    with open(os.path.join(outdir, "summary.csv")) as fh:
        assert len(fh.read().strip().split("\n")) == 3


def test_alpha_path_grid_values_are_exact(synth_h5):
    from MotifCompendium.analysis.factorization.pipeline import ALPHA_GRID, alpha_path_rows

    d = read_shap(synth_h5, "counts")
    out = run_one(d, RunConfig(max_components=3, n_restarts=1))
    rows = alpha_path_rows(out)
    # every grid value appears exactly as written (no alpha/||X||^2 round-trip
    # drift), alongside the run's own operating point
    assert set(ALPHA_GRID) <= {r["alpha"] for r in rows}
    assert [r["alpha"] for r in rows] == sorted(r["alpha"] for r in rows)
    used = [r for r in rows if r["used_in_this_run"]]
    assert len(used) == 1
    assert used[0]["alpha"] == pytest.approx(out.metrics["alpha"])
    assert used[0]["n_components"] == out.metrics["n_components"]


def test_alpha_attributes_are_written(synth_h5, tmp_path):
    d = read_shap(synth_h5, "counts")
    out = run_one(d, RunConfig(max_components=2, n_restarts=1, alpha=0.05))
    paths = save_run(out, str(tmp_path / "res"))
    with h5py.File(paths["h5"], "r") as f:
        assert f.attrs["alpha"] == pytest.approx(0.05)
        assert f.attrs["alpha_abs"] == pytest.approx(0.05 * f.attrs["sq_norm_X"])
        assert f.attrs["head"] == "counts_raw_shap"
        assert f.attrs["membership_space"] == "subsets"
        assert f["sweep"].attrs["alpha"] == pytest.approx(0.05)


# --------------------------------------------------------------------------- #
# noise masking (min_score) and low-peak exclusion (min_peak_score)
# --------------------------------------------------------------------------- #
def test_prepare_matrix_masks_below_min_score(synth_h5):
    from MotifCompendium.analysis.factorization.pipeline import prepare_matrix

    d = read_shap(synth_h5, "counts")
    prep = prepare_matrix(d, row_scaling="none", min_score=0.01, min_peak_score=0.0)
    assert prep.n_kept == d.n_examples                 # nothing excluded
    nz = prep.X_raw[prep.X_raw > 0]
    assert nz.size and nz.min() >= 0.01                # nothing below survives
    assert (prep.X_raw >= 0).all()                     # 8-channel stays non-negative
    # the fraction reported matches what was actually zeroed
    raw8 = shap_4_to_8(d.X).reshape(d.n_examples, -1)
    expect = float(((raw8 > 0) & (raw8 < 0.01)).sum() / raw8.size)
    assert prep.frac_entries_masked == pytest.approx(expect)


def test_prepare_matrix_keeps_values_at_the_threshold(rng, tmp_path, synth_h5):
    """The cut is strict: exactly min_score survives."""
    from MotifCompendium.analysis.factorization.pipeline import prepare_matrix

    d = read_shap(synth_h5, "counts")
    d.X[:] = 0.0
    d.X[0, 0, 0] = 0.01            # exactly at the threshold
    d.X[0, 1, 1] = 0.009999        # just below
    prep = prepare_matrix(d, row_scaling="none", min_score=0.01, min_peak_score=0.0)
    assert prep.X_raw.max() == pytest.approx(0.01)
    assert (prep.X_raw > 0).sum() == 1


def test_min_score_is_applied_before_normalisation(synth_h5):
    """Masking on raw values, then scaling -- not the other way round."""
    from MotifCompendium.analysis.factorization.pipeline import prepare_matrix

    d = read_shap(synth_h5, "counts")
    prep = prepare_matrix(d, row_scaling="l2", min_score=0.01, min_peak_score=0.0)
    # scales are the norms of the *masked* rows, so rescaling reproduces X_raw
    np.testing.assert_allclose(prep.X * prep.scales[:, None], prep.X_raw, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(prep.X, axis=1), 1.0, atol=1e-12)


def test_min_peak_score_excludes_whole_experiments(synth_h5):
    from MotifCompendium.analysis.factorization.pipeline import prepare_matrix

    d = read_shap(synth_h5, "counts")
    raw8 = shap_4_to_8(d.X).reshape(d.n_examples, -1)
    peaks = raw8.max(axis=1)
    cut = float(np.median(peaks))
    prep = prepare_matrix(d, row_scaling="l2", min_score=0.0, min_peak_score=cut)
    expect = np.flatnonzero(peaks >= cut)
    np.testing.assert_array_equal(prep.kept, expect)
    np.testing.assert_array_equal(prep.excluded, np.flatnonzero(peaks < cut))
    assert prep.n_kept == expect.size < d.n_examples
    assert list(prep.experiments) == [str(d.experiments[i]) for i in expect]


def test_min_peak_score_uses_raw_peaks_not_masked_ones(synth_h5):
    """Exclusion is decided on the unmasked values, so the two knobs are
    independent whenever min_score <= min_peak_score."""
    from MotifCompendium.analysis.factorization.pipeline import prepare_matrix

    d = read_shap(synth_h5, "counts")
    peaks = shap_4_to_8(d.X).reshape(d.n_examples, -1).max(axis=1)
    cut = float(np.median(peaks))
    a = prepare_matrix(d, min_score=0.0, min_peak_score=cut)
    b = prepare_matrix(d, min_score=cut * 0.5, min_peak_score=cut)
    np.testing.assert_array_equal(a.kept, b.kept)


def test_all_experiments_excluded_raises(synth_h5):
    from MotifCompendium.analysis.factorization.pipeline import AllExperimentsExcluded, prepare_matrix

    d = read_shap(synth_h5, "counts")
    with pytest.raises(AllExperimentsExcluded, match="min_peak_score"):
        prepare_matrix(d, min_peak_score=1e9)


def test_thresholds_disabled_by_zero(synth_h5):
    from MotifCompendium.analysis.factorization.pipeline import prepare_matrix

    d = read_shap(synth_h5, "counts")
    prep = prepare_matrix(d, row_scaling="none", min_score=0.0, min_peak_score=0.0)
    raw8 = shap_4_to_8(d.X).reshape(d.n_examples, -1)
    np.testing.assert_allclose(prep.X_raw, raw8, atol=1e-12)
    assert prep.n_kept == d.n_examples and prep.frac_entries_masked == 0.0
    with pytest.raises(ValueError):
        prepare_matrix(d, min_score=-1.0)


def test_run_one_reports_and_applies_the_thresholds(synth_h5):
    d = read_shap(synth_h5, "counts")
    peaks = shap_4_to_8(d.X).reshape(d.n_examples, -1).max(axis=1)
    cut = float(np.median(peaks))
    out = run_one(d, RunConfig(max_components=2, n_restarts=1,
                               min_score=0.0, min_peak_score=cut))
    m = out.metrics
    assert m["n_examples_input"] == d.n_examples
    assert m["n_examples"] < d.n_examples
    assert m["n_excluded_low_peak"] == d.n_examples - m["n_examples"]
    assert m["min_peak_score"] == pytest.approx(cut)
    # weights, memberships and the experiment list all describe the kept rows
    assert out.weights.shape[0] == m["n_examples"]
    assert len(out.experiments) == m["n_examples"]
    assert len(membership_rows(out)) == m["n_examples"]


def test_excluded_experiments_are_recorded_in_the_bundle(synth_h5, tmp_path):
    d = read_shap(synth_h5, "counts")
    peaks = shap_4_to_8(d.X).reshape(d.n_examples, -1).max(axis=1)
    out = run_one(d, RunConfig(max_components=2, n_restarts=1, min_score=0.0,
                               min_peak_score=float(np.median(peaks))))
    paths = save_run(out, str(tmp_path / "res"))
    with h5py.File(paths["h5"], "r") as f:
        kept = [e.decode() if isinstance(e, bytes) else e for e in f["experiments"][:]]
        dropped = [
            e.decode() if isinstance(e, bytes) else e
            for e in f["excluded_experiments"][:]
        ]
        assert kept == [str(e) for e in out.experiments]
        assert len(dropped) == out.metrics["n_excluded_low_peak"]
        assert not set(kept) & set(dropped)
        assert f["weights"].shape[0] == len(kept)


def test_run_many_skips_heads_with_no_surviving_experiments(synth_h5, tmp_path):
    outdir = str(tmp_path / "skip")
    outs = run_many([synth_h5], config=RunConfig(max_components=2, n_restarts=1,
                                                 min_peak_score=1e9),
                    outdir=outdir, progress=False)
    assert outs == []                                  # both heads skipped
    with open(os.path.join(outdir, "skipped.csv")) as fh:
        rows = fh.read().strip().split("\n")
    assert len(rows) == 3                              # header + both heads
    assert "min_peak_score" in rows[0]


def test_csv_tables_keep_columns_only_later_rows_have(tmp_path):
    """Greedy annotation gives cCREs different numbers of match columns; no
    table may drop the extra ones (combined CSVs widen their header)."""
    from MotifCompendium.analysis.factorization.io import write_csv
    from MotifCompendium.analysis.factorization.pipeline import CombinedWriter

    rows = [{"basis": "B0", "match_name0": "CTCF"},
            {"basis": "B1", "match_name0": "GATA", "match_name1": "SP"}]
    write_csv(str(tmp_path / "t.csv"), rows)
    got = list(csv.DictReader(open(tmp_path / "t.csv")))
    assert got[1]["match_name1"] == "SP" and got[0]["match_name1"] == ""

    w = CombinedWriter(str(tmp_path / "comb"), RunConfig(max_components=2))
    w._write("basis_annotation", rows[:1])
    w._write("basis_annotation", rows[1:])
    w._write("basis_annotation", [{"basis": "B2", "match_name0": "NFKB"}])
    w.close()
    with open(tmp_path / "comb" / "basis_annotation.csv", newline="") as fh:
        rd = csv.DictReader(fh)
        got = list(rd)
    assert rd.fieldnames == ["basis", "match_name0", "match_name1"]
    assert [(r["basis"], r["match_name0"], r["match_name1"]) for r in got] == [
        ("B0", "CTCF", ""), ("B1", "GATA", "SP"), ("B2", "NFKB", "")]


def test_min_similarity_in_the_pipeline(synth_h5, tmp_path):
    from MotifCompendium.analysis.factorization.cli import build_parser

    d = read_shap(synth_h5, "counts")
    plain = run_one(d, RunConfig(max_components=3, n_restarts=1, min_similarity=None))
    assert plain.metrics["n_components"] >= 2
    assert plain.metrics["n_components_alpha"] == plain.metrics["n_components"]
    assert plain.metrics["min_similarity"] is None
    out = run_one(d, RunConfig(max_components=3, n_restarts=1, min_similarity=0.0))
    assert out.metrics["n_components"] == 1
    assert out.metrics["n_components_alpha"] == plain.metrics["n_components"]
    assert out.metrics["max_pairwise_cos"] == 0.0
    paths = save_run(out, str(tmp_path / "res"))
    rows = list(csv.DictReader(open(paths["sweep_csv"])))
    assert {"max_pairwise_cos", "alpha_choice"} <= set(rows[0])
    assert [r["n_components"] for r in rows if r["selected"] == "True"] == ["1"]
    path = list(csv.DictReader(open(paths["alpha_path_csv"])))
    assert all(r["n_components"] == "1" for r in path)    # the rule applies at every alpha
    p = build_parser()
    assert p.parse_args(["run", "-i", synth_h5, "--min-similarity", "0.9"]).min_similarity == 0.9
    assert p.parse_args(["run", "-i", synth_h5]).min_similarity == 0.95          # default
    assert p.parse_args(["run", "-i", synth_h5, "--min-similarity", "none"]).min_similarity is None
    with pytest.raises(SystemExit):
        p.parse_args(["run", "-i", synth_h5, "--min-similarity", "1.2"])


def test_subset_memberships_and_cleanups_in_the_pipeline(synth_h5, tmp_path):
    from MotifCompendium.analysis.factorization.cli import build_parser

    d = read_shap(synth_h5, "counts")
    out = run_one(d, RunConfig(max_components=3, n_restarts=1))
    assert out.config.membership_space == "subsets"
    rows = membership_rows(out)
    assert all(r["membership"] == r["membership_subsets_space"] for r in rows)
    assert "membership_before_cleanup" not in rows[0]
    assert out.metrics["membership_cleanup"] == "none"
    cfg = RunConfig(max_components=3, n_restarts=1, membership_cleanup="kmeans+merge",
                    min_similarity=0.999)
    clean = run_one(d, cfg)
    mem = clean.memberships["subsets"]
    assert mem.cleanup == "kmeans+merge" and mem.initial_labels is not None
    assert clean.metrics["membership_changed_by_cleanup"] == int(np.sum(mem.labels != mem.initial_labels))
    paths = save_run(clean, str(tmp_path / "res"))
    rows = list(csv.DictReader(open(paths["membership_csv"])))
    assert "membership_before_cleanup" in rows[0]
    with h5py.File(paths["h5"]) as f:
        assert f["membership_subsets"].attrs["cleanup"] == "kmeans+merge"
        assert "initial_labels" in f["membership_subsets"]
    for bad in (dict(membership_cleanup="merge", min_similarity=None),   # nothing to merge at
                dict(membership_cleanup="kmeans", membership_space="uniform"),
                dict(membership_cleanup="other")):
        with pytest.raises(ValueError):
            run_one(d, RunConfig(max_components=2, n_restarts=1, **bad))
    a = build_parser().parse_args(["run", "-i", synth_h5, "--membership-cleanup", "kmeans",
                                   "--membership-kmeans-threshold", "0.1"])
    assert a.membership_cleanup == "kmeans" and a.membership_kmeans_threshold == 0.1

