import os

import numpy as np
import pytest

from conftest import write_fasta
from MotifCompendium.analysis.factorization.dynseq import (
    BASE_COLORS,
    pearson_r2,
    projection_scale,
    MEMBERSHIP_COLORS,
    OTHER_COLOR,
    _membership_palette,
    aggregate_tracks,
    dynseq_from_model,
    dynseq_values,
    region_from_attrs,
    select_tracks,
)
from MotifCompendium.analysis.factorization.genome import (
    IndexedFasta,
    check_reference_offsets,
    one_hot,
    sequence_to_indices,
    summarize_offset_check,
)
from MotifCompendium.analysis.factorization.io import read_shap
from MotifCompendium.analysis.factorization.pipeline import RunConfig, run_one, save_run


# --------------------------------------------------------------------------- #
# indexed FASTA
# --------------------------------------------------------------------------- #
def test_fasta_fetch_matches_source(tmp_path):
    rg = np.random.default_rng(0)
    seq = "".join(rg.choice(list("ACGT"), size=523))
    path = write_fasta(str(tmp_path / "r.fa"), {"chr7": seq}, line_width=60)
    with IndexedFasta(path) as fa:
        assert fa.chrom_length("chr7") == 523
        assert fa.fetch("chr7", 0, 523) == seq
        # slices that start/end mid-line and span line boundaries
        for start, end in [(0, 1), (59, 61), (58, 122), (7, 200), (500, 523)]:
            assert fa.fetch("chr7", start, end) == seq[start:end], (start, end)
        assert fa.fetch("chr7", 10, 10) == ""


def test_fasta_lowercase_is_uppercased(tmp_path):
    path = write_fasta(str(tmp_path / "r.fa"), {"chr1": "acgtACGTnnnn"}, line_width=4)
    with IndexedFasta(path) as fa:
        assert fa.fetch("chr1", 0, 12) == "ACGTACGTNNNN"
        assert fa.fetch("chr1", 0, 4, upper=False) == "acgt"


def test_fasta_chrom_aliasing_and_errors(tmp_path):
    path = write_fasta(str(tmp_path / "r.fa"), {"chr1": "ACGT" * 10})
    with IndexedFasta(path) as fa:
        assert fa.resolve_chrom("1") == "chr1"      # accepts the un-prefixed name
        with pytest.raises(KeyError):
            fa.fetch("chrZ", 0, 4)
        with pytest.raises(ValueError):
            fa.fetch("chr1", 0, 10_000)             # past the end
        with pytest.raises(ValueError):
            fa.fetch("chr1", -1, 4)


def test_missing_index_is_a_clear_error(tmp_path):
    path = write_fasta(str(tmp_path / "r.fa"), {"chr1": "ACGT" * 10})
    os.remove(path + ".fai")
    with pytest.raises(FileNotFoundError, match="samtools faidx"):
        IndexedFasta(path)


def test_sequence_encoders():
    np.testing.assert_array_equal(sequence_to_indices("ACGTNa"), [0, 1, 2, 3, -1, 0])
    oh = one_hot("ACGTN")
    assert oh.shape == (4, 5)
    np.testing.assert_array_equal(oh.sum(axis=0), [1, 1, 1, 1, 0])
    assert oh[2, 2] == 1.0


# --------------------------------------------------------------------------- #
# values
# --------------------------------------------------------------------------- #
def test_dynseq_values_projected_picks_the_reference_base(rng):
    X = rng.standard_normal((3, 4, 6))
    seq = "ACGTAC"
    v = dynseq_values(X, seq, "projected")
    assert v.shape == (3, 6)
    for p, base in enumerate(seq):
        np.testing.assert_allclose(v[:, p], X[:, "ACGT".index(base), p])


def test_dynseq_values_mean_centered_and_sum(rng):
    X = rng.standard_normal((2, 4, 5))
    seq = "GGCTA"
    proj = dynseq_values(X, seq, "projected")
    np.testing.assert_allclose(
        dynseq_values(X, seq, "mean_centered"), proj - X.mean(axis=1), atol=1e-12
    )
    np.testing.assert_allclose(dynseq_values(X, seq, "sum"), X.sum(axis=1), atol=1e-12)


def test_dynseq_values_ambiguous_bases_are_zero(rng):
    X = rng.standard_normal((2, 4, 4)) + 5.0
    v = dynseq_values(X, "ANGT", "projected")
    np.testing.assert_allclose(v[:, 1], 0.0)
    assert np.all(v[:, [0, 2, 3]] != 0.0)


def test_dynseq_values_rejects_length_mismatch(rng):
    with pytest.raises(ValueError):
        dynseq_values(rng.standard_normal((2, 4, 5)), "ACGT", "projected")
    with pytest.raises(ValueError):
        dynseq_values(rng.standard_normal((2, 4, 5)), "ACGTA", "nope")


# --------------------------------------------------------------------------- #
# track selection
# --------------------------------------------------------------------------- #
def test_select_tracks_takes_representatives_per_cluster():
    labels = ["B0", "B0", "B0", "B1", "B1", "B0+B1"]
    exps = [f"E{i}" for i in range(6)]
    dist = np.array([0.9, 0.1, 0.5, 0.7, 0.2, 0.0])
    sel = select_tracks(labels, exps, distances=dist, per_cluster=2, max_tracks=10)
    # largest cluster first; within a cluster, closest to its reference first
    assert list(sel.names) == ["E1", "E2", "E4", "E3", "E5"]
    assert list(sel.labels) == ["B0", "B0", "B1", "B1", "B0+B1"]
    assert sel.n_total == 6


def test_select_tracks_respects_max_tracks():
    labels = ["A"] * 5 + ["B"] * 5
    exps = [f"E{i}" for i in range(10)]
    sel = select_tracks(labels, exps, per_cluster=None, max_tracks=3)
    assert sel.rows.size == 3
    assert set(sel.labels) == {"A"}


def test_select_tracks_explicit_experiments():
    labels = ["A", "B", "A"]
    exps = ["X", "Y", "Z"]
    sel = select_tracks(labels, exps, only_experiments=["Z", "Y"])
    assert set(sel.names) == {"Y", "Z"}
    assert list(sel.labels) == sorted(sel.labels)     # grouped by membership
    with pytest.raises(KeyError):
        select_tracks(labels, exps, only_experiments=["nope"])


def test_aggregate_tracks_means_and_order(rng):
    X = rng.standard_normal((6, 4, 5))
    labels = ["A", "B", "A", "A", "B", "C"]
    means, sel = aggregate_tracks(X, labels)
    assert means.shape == (3, 4, 5)
    assert list(sel.labels) == ["A", "B", "C"]
    assert list(sel.counts) == [3, 2, 1]
    np.testing.assert_allclose(means[0], X[[0, 2, 3]].mean(axis=0))
    assert sel.aggregated and "n=3" in sel.names[0]


# --------------------------------------------------------------------------- #
# palette
# --------------------------------------------------------------------------- #
def test_membership_palette_is_fixed_order_and_folds_extras():
    labels = [f"C{i}" for i in range(10)]
    mapping, order = _membership_palette(labels)
    assert order == labels
    assert [mapping[c] for c in labels[:8]] == list(MEMBERSHIP_COLORS)
    assert mapping["C8"] == OTHER_COLOR and mapping["C9"] == OTHER_COLOR


def test_membership_palette_is_stable_per_label():
    mapping, _ = _membership_palette(["B1", "B0", "B1", "B2"])
    assert mapping["B1"] == MEMBERSHIP_COLORS[0]     # first seen -> first slot
    assert mapping["B0"] == MEMBERSHIP_COLORS[1]
    assert len(set(BASE_COLORS.values())) == 4


# --------------------------------------------------------------------------- #
# region + end to end
# --------------------------------------------------------------------------- #
def test_region_from_attrs(synth_h5):
    d = read_shap(synth_h5, "counts")
    assert region_from_attrs(d.attrs) == ("chr1", 1000, 1025)
    with pytest.raises(KeyError):
        region_from_attrs({"chrom": "chr1"})


def _fit_and_save(synth_h5, tmp_path, head="counts"):
    d = read_shap(synth_h5, head)
    out = run_one(d, RunConfig(max_components=3, n_restarts=1))
    return save_run(out, str(tmp_path / "res"))


def test_dynseq_from_model_writes_a_figure(synth_h5, synth_fasta, tmp_path):
    paths = _fit_and_save(synth_h5, tmp_path)
    png = dynseq_from_model(
        paths["h5"], synth_fasta, out_path=str(tmp_path / "fig.png"),
        input_h5=synth_h5, per_cluster=2, max_tracks=6,
    )
    assert os.path.getsize(png) > 5000


@pytest.mark.parametrize("kwargs", [
    {"color_by": "base"},
    {"aggregate": True},
    {"reconstruct": False},
    {"show_basis": False},
    {"scaled": True, "shared_scale": True},
    {"glyph": "bars"},
    {"value_mode": "sum"},
    {"value_mode": "mean_centered", "flip_negative": False},
    {"xlim": (5, 20)},
])
def test_dynseq_variants_render(synth_h5, synth_fasta, tmp_path, kwargs):
    paths = _fit_and_save(synth_h5, tmp_path)
    png = dynseq_from_model(
        paths["h5"], synth_fasta, out_path=str(tmp_path / "v.png"),
        input_h5=synth_h5, max_tracks=6, **kwargs,
    )
    assert os.path.getsize(png) > 3000


def test_dynseq_default_output_path_next_to_model(synth_h5, synth_fasta, tmp_path):
    paths = _fit_and_save(synth_h5, tmp_path)
    png = dynseq_from_model(paths["h5"], synth_fasta, input_h5=synth_h5, max_tracks=4)
    assert png.endswith("EHTEST000001.dynseq.png")
    assert os.path.dirname(png) == os.path.dirname(os.path.abspath(paths["h5"]))


def test_dynseq_detects_a_wrong_reference_region(synth_h5, synth_fasta, tmp_path):
    """A FASTA whose chr1 is shorter than the modelled window must not be used."""
    short = write_fasta(str(tmp_path / "short.fa"), {"chr1": "ACGT" * 100})
    paths = _fit_and_save(synth_h5, tmp_path)
    with pytest.raises(ValueError, match="outside"):
        dynseq_from_model(paths["h5"], short, input_h5=synth_h5,
                          out_path=str(tmp_path / "x.png"))


def test_dynseq_reads_the_locus_from_the_source_file(synth_h5, synth_fasta, tmp_path):
    """The source HDF5's chrom/core_start/core_end are what get drawn."""
    import h5py

    paths = _fit_and_save(synth_h5, tmp_path)
    with h5py.File(synth_h5, "r+") as f:
        f.attrs["core_start"] = 1100          # move the window, keep the width
        f.attrs["core_end"] = 1125
    with pytest.raises(ValueError, match="locus mismatch"):
        dynseq_from_model(paths["h5"], synth_fasta, input_h5=synth_h5,
                          out_path=str(tmp_path / "y.png"))


def test_check_reference_offsets_finds_the_true_alignment(tmp_path):
    """Attributions built to favour a known sequence must peak at shift 0."""
    rg = np.random.default_rng(3)
    genome = "".join(rg.choice(list("ACGT"), size=800))
    path = write_fasta(str(tmp_path / "g.fa"), {"chr1": genome})
    start, end = 200, 300
    window = genome[start:end]
    X = rg.standard_normal((5, 4, end - start)) * 0.1
    idx = sequence_to_indices(window)
    X[:, idx, np.arange(idx.size)] += 1.0          # reference base carries signal
    with IndexedFasta(path) as fa:
        rows = check_reference_offsets(X, fa, "chr1", start, end)
    best = max(rows, key=lambda r: r["ref_is_argmax_top"])
    assert best["shift"] == 0
    assert best["ref_is_argmax_top"] > 0.9
    assert best["ref_is_argmax"] > 0.9
    assert best["mean_projected"] > max(
        r["mean_projected"] for r in rows if r["shift"] != 0
    )


def test_check_reference_offsets_validates_arguments(tmp_path, rng):
    path = write_fasta(str(tmp_path / "g.fa"), {"chr1": "ACGT" * 100})
    with IndexedFasta(path) as fa:
        with pytest.raises(ValueError):
            check_reference_offsets(rng.standard_normal((2, 4)), fa, "chr1", 0, 4)
        with pytest.raises(ValueError):
            check_reference_offsets(
                rng.standard_normal((2, 4, 4)), fa, "chr1", 0, 4, top_quantile=0.0
            )


def test_offset_verdicts():
    rows = [
        {"shift": -1, "ref_is_argmax_top": 0.20, "ref_is_argmax": 0.2, "mean_projected": 0},
        {"shift": 0, "ref_is_argmax_top": 0.70, "ref_is_argmax": 0.4, "mean_projected": 0},
        {"shift": 1, "ref_is_argmax_top": 0.19, "ref_is_argmax": 0.2, "mean_projected": 0},
    ]
    assert summarize_offset_check(rows)[0] == "aligned"

    # a real misalignment: another shift is both strong and clearly ahead
    bad = [dict(r) for r in rows]
    bad[1]["ref_is_argmax_top"] = 0.20
    bad[2]["ref_is_argmax_top"] = 0.75
    verdict, msg = summarize_offset_check(bad)
    assert verdict == "misaligned" and "may be misaligned" in msg

    # no shift clears chance -> "no signal", NOT a misalignment claim
    flat = [dict(r) for r in rows]
    for r, v in zip(flat, (0.23, 0.12, 0.20)):
        r["ref_is_argmax_top"] = v
    verdict, msg = summarize_offset_check(flat)
    assert verdict == "no_signal" and "not itself a coordinate problem" in msg

    # a hair ahead of shift 0 is consistent with shift 0
    close = [dict(r) for r in rows]
    close[1]["ref_is_argmax_top"] = 0.68
    close[2]["ref_is_argmax_top"] = 0.70
    assert summarize_offset_check(close)[0] == "weak"

    assert summarize_offset_check([])[0] == "no_signal"


# --------------------------------------------------------------------------- #
# Pearson r^2 and the reconstruction variant
# --------------------------------------------------------------------------- #
def test_pearson_r2_matches_numpy(rng):
    a = rng.standard_normal((5, 4, 20))
    b = rng.standard_normal((5, 4, 20))
    got = pearson_r2(a, b)
    for i in range(5):
        expect = np.corrcoef(a[i].ravel(), b[i].ravel())[0, 1] ** 2
        assert got[i] == pytest.approx(expect)


def test_pearson_r2_edge_cases(rng):
    a = rng.standard_normal((3, 4, 10))
    np.testing.assert_allclose(pearson_r2(a, a), 1.0, atol=1e-12)
    np.testing.assert_allclose(pearson_r2(a, -a), 1.0, atol=1e-12)     # sign-free
    np.testing.assert_allclose(pearson_r2(a, 7.5 * a), 1.0, atol=1e-12)  # scale-free
    flat = np.zeros((2, 4, 10))
    np.testing.assert_allclose(pearson_r2(flat, a[:2]), 0.0)
    with pytest.raises(ValueError):
        pearson_r2(a, rng.standard_normal((3, 4, 11)))


def test_reconstruction_rows_are_on_by_default(synth_h5, synth_fasta, tmp_path):
    paths = _fit_and_save(synth_h5, tmp_path)
    with_recon = dynseq_from_model(
        paths["h5"], synth_fasta, input_h5=synth_h5, max_tracks=4,
        out_path=str(tmp_path / "with.png"),
    )
    without = dynseq_from_model(
        paths["h5"], synth_fasta, input_h5=synth_h5, max_tracks=4,
        reconstruct=False, out_path=str(tmp_path / "without.png"),
    )
    # the default figure has twice the track rows, so it is meaningfully bigger
    assert os.path.getsize(with_recon) > os.path.getsize(without)


def test_basis_rows_are_on_by_default(synth_h5, synth_fasta, tmp_path):
    paths = _fit_and_save(synth_h5, tmp_path)
    with_basis = dynseq_from_model(
        paths["h5"], synth_fasta, input_h5=synth_h5, max_tracks=3,
        out_path=str(tmp_path / "wb.png"),
    )
    without = dynseq_from_model(
        paths["h5"], synth_fasta, input_h5=synth_h5, max_tracks=3,
        show_basis=False, out_path=str(tmp_path / "nb.png"),
    )
    assert os.path.getsize(with_basis) > os.path.getsize(without)


def test_basis_shape_is_validated(rng, tmp_path):
    from MotifCompendium.analysis.factorization.dynseq import plot_dynseq_tracks

    X = rng.standard_normal((2, 4, 12))
    kw = dict(out_path=str(tmp_path / "b.png"), names=["a", "b"],
              memberships=["m", "m"], chrom="chr1", start=0)
    with pytest.raises(ValueError, match="basis"):
        plot_dynseq_tracks(X, "ACGT" * 3, basis=rng.standard_normal((3, 4, 11)), **kw)
    with pytest.raises(ValueError, match="basis"):
        plot_dynseq_tracks(X, "ACGT" * 3, basis=rng.standard_normal((3, 12)), **kw)


def test_default_filenames(synth_h5, synth_fasta, tmp_path):
    """Only two names exist: the track figure and the membership-mean figure."""
    paths = _fit_and_save(synth_h5, tmp_path)
    png = dynseq_from_model(paths["h5"], synth_fasta, input_h5=synth_h5,
                            max_tracks=3)
    assert png.endswith("EHTEST000001.dynseq.png")
    agg = dynseq_from_model(paths["h5"], synth_fasta, input_h5=synth_h5,
                            aggregate=True)
    assert agg.endswith("EHTEST000001.dynseq_mean.png")


def test_plot_dynseq_tracks_rejects_mismatched_reconstruction(rng, tmp_path):
    from MotifCompendium.analysis.factorization.dynseq import plot_dynseq_tracks

    X = rng.standard_normal((2, 4, 12))
    with pytest.raises(ValueError, match="reconstruction"):
        plot_dynseq_tracks(
            X, "ACGT" * 3, out_path=str(tmp_path / "x.png"),
            names=["a", "b"], memberships=["m", "m"], chrom="chr1", start=0,
            reconstruction=rng.standard_normal((2, 4, 11)),
        )


def test_r2_labels_are_drawn(synth_h5, synth_fasta, tmp_path):
    """The membership/r^2 column is rendered as figure text."""
    import matplotlib.pyplot as plt

    from MotifCompendium.analysis.factorization.dynseq import plot_dynseq_tracks

    rg = np.random.default_rng(0)
    X = rg.standard_normal((2, 4, 12))
    out = plot_dynseq_tracks(
        X, "ACGTACGTACGT", out_path=str(tmp_path / "r2.png"),
        names=["e1", "e2"], memberships=["B0", "B0+B1"], chrom="chr1", start=100,
        r2=[0.42, 0.99],
    )
    assert os.path.getsize(out) > 3000
    plt.close("all")


# --------------------------------------------------------------------------- #
# raw units + least-squares rescaling of the reconstruction
# --------------------------------------------------------------------------- #
def test_projection_scale_recovers_a_known_factor(rng):
    x = rng.standard_normal((4, 4, 15))
    np.testing.assert_allclose(projection_scale(7.5 * x, x), 7.5, rtol=1e-12)
    np.testing.assert_allclose(projection_scale(-2.0 * x, x), -2.0, rtol=1e-12)
    np.testing.assert_allclose(projection_scale(x, x), 1.0, rtol=1e-12)


def test_projection_scale_edge_cases(rng):
    x = rng.standard_normal((2, 4, 8))
    # a degenerate (all-zero) reconstruction cannot be scaled into anything
    np.testing.assert_allclose(projection_scale(x, np.zeros_like(x)), 0.0)
    # orthogonal signals project to zero
    a = np.ones((1, 1, 4))
    b = np.array([[[1.0, -1.0, 1.0, -1.0]]])
    np.testing.assert_allclose(projection_scale(a, b), 0.0, atol=1e-12)
    with pytest.raises(ValueError):
        projection_scale(x, rng.standard_normal((2, 4, 9)))


def test_projection_scale_is_the_least_squares_optimum(rng):
    """No other scalar fits the observed track better."""
    x = rng.standard_normal((3, 4, 20))
    r = 0.4 * x + 0.3 * rng.standard_normal((3, 4, 20))
    s = projection_scale(x, r)
    for i in range(3):
        best = float(np.sum((x[i] - s[i] * r[i]) ** 2))
        for other in (s[i] * 0.5, s[i] * 1.5, s[i] + 0.3, s[i] - 0.3):
            assert best <= float(np.sum((x[i] - other * r[i]) ** 2)) + 1e-12


def test_projection_scale_beats_row_norm_scaling(synth_h5, tmp_path):
    """On real fitted output, the LS factor fits better than ||x|| ever does."""
    from MotifCompendium.analysis.factorization.io import read_model_h5

    paths = _fit_and_save(synth_h5, tmp_path)
    bundle = read_model_h5(paths["h5"])
    d = read_shap(synth_h5, "counts")
    from MotifCompendium.analysis.factorization.channels import shap_8_to_4_signed

    # the fit may have dropped low-peak experiments; line the source up by name
    idx = {str(e): i for i, e in enumerate(d.experiments)}
    rows = [idx[str(e)] for e in bundle.experiments]
    X = d.X[rows]
    recon = (bundle.weights @ bundle.basis.reshape(bundle.n_components, -1))
    recon = shap_8_to_4_signed(recon.reshape(-1, 8, d.length))
    ls = projection_scale(X, recon)
    by_norm = bundle.row_scales
    err_ls = ((X - ls[:, None, None] * recon) ** 2).sum(axis=(1, 2))
    err_norm = ((X - by_norm[:, None, None] * recon) ** 2).sum(axis=(1, 2))
    assert np.all(err_ls <= err_norm + 1e-12)


def test_aggregate_tracks_default_to_raw_units(synth_h5, synth_fasta, tmp_path):
    """Averaged tracks are raw input SHAP unless --scaled is asked for."""
    paths = _fit_and_save(synth_h5, tmp_path)
    raw = dynseq_from_model(paths["h5"], synth_fasta, input_h5=synth_h5,
                            aggregate=True, out_path=str(tmp_path / "raw.png"))
    norm = dynseq_from_model(paths["h5"], synth_fasta, input_h5=synth_h5,
                             aggregate=True, scaled=True,
                             out_path=str(tmp_path / "norm.png"))
    # the synthetic rows span 1.5 decades of norm, so raw and normalised means
    # are visibly different figures
    assert os.path.getsize(raw) != os.path.getsize(norm)


def test_tracks_are_unmasked_by_default(synth_h5, synth_fasta, tmp_path):
    """Observed tracks show the raw file contents; --mask-tracks shows the
    masked values the fit was given, and the two figures differ."""
    d = read_shap(synth_h5, "counts")
    out = run_one(d, RunConfig(max_components=2, n_restarts=1,
                               min_score=float(np.abs(d.X).max()) * 0.5,
                               min_peak_score=0.0))
    paths = save_run(out, str(tmp_path / "res"))
    raw = dynseq_from_model(paths["h5"], synth_fasta, input_h5=synth_h5,
                            max_tracks=3, out_path=str(tmp_path / "raw.png"))
    masked = dynseq_from_model(paths["h5"], synth_fasta, input_h5=synth_h5,
                               max_tracks=3, mask_tracks=True,
                               out_path=str(tmp_path / "masked.png"))
    # a mask at half the maximum removes most letters, so the figures differ
    assert os.path.getsize(raw) != os.path.getsize(masked)
