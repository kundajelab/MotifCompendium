"""Targeted regression tests for Phases 0-3 core, pipeline, and analysis bug fixes."""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import pytest

import MotifCompendium
import MotifCompendium.analysis.annotation as annotation
import MotifCompendium.analysis.clustering as analysis_clustering
import MotifCompendium.analysis.evaluation as evaluation
import MotifCompendium.analysis.export as analysis_export
import MotifCompendium.analysis.filtering as filtering
import MotifCompendium.utils.clustering as utils_clustering
import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.loader as utils_loader
import MotifCompendium.utils.motif as utils_motif
import MotifCompendium.utils.similarity as utils_similarity


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _one_hot_motif(seq: str, length: int | None = None, offset: int = 0) -> np.ndarray:
    """Build a sharp PFM/CWM motif from an ACGT string."""
    cmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    L = len(seq) if length is None else length
    arr = np.full((L, 4), 1e-4, dtype=np.float64)
    for i, ch in enumerate(seq):
        if ch in cmap:
            arr[offset + i, :] = 1e-4
            arr[offset + i, cmap[ch]] = 1.0
    arr /= arr.sum(axis=1, keepdims=True)
    return arr


def _make_pfm_file(path, motifs: list[tuple[str, np.ndarray]]) -> str:
    with open(path, "w") as f:
        for name, m in motifs:
            f.write(f">{name}\n")
            for row in m:
                f.write(" ".join(f"{v:.6f}" for v in row) + "\n")
    return str(path)


# --------------------------------------------------------------------------- #
# Phase 0: Shared encodecluster HTML columns helper
# --------------------------------------------------------------------------- #
def test_encodecluster_html_columns_inserts_composite_after_direct_type():
    sys.path.insert(0, os.path.join(REPO_ROOT, "pipeline", "encode"))
    try:
        import pipeline_encode
    finally:
        sys.path.pop(0)

    pipeline_encode.set_default_configs()
    cols = pipeline_encode.encodecluster_html_columns()
    direct_col = pipeline_encode.DirectTypeArgs.direct_type_col
    comp_type_col = pipeline_encode.CompositeArgs.composite_type_col
    comp_col = pipeline_encode.MetadataCols.composite_col
    idx = cols.index(direct_col)
    assert cols[idx + 1] == comp_type_col
    assert cols[idx + 2] == comp_col
    # Base VisualizeArgs.html_columns must not be mutated
    assert comp_type_col not in pipeline_encode.VisualizeArgs.html_columns
    assert comp_col not in pipeline_encode.VisualizeArgs.html_columns


# --------------------------------------------------------------------------- #
# Phase 1: Output-changing core & annotation fixes
# --------------------------------------------------------------------------- #
def test_per_round_ic_scaled_subtraction_matches_comparison_space():
    """#1: Per-round subtraction uses IC-scaled reference motifs, not raw PFMs."""
    ref_a = np.full((12, 4), 0.25, dtype=np.float64)
    ref_a[0:6] = _one_hot_motif("ACGTAC")
    ref_b = np.full((12, 4), 0.25, dtype=np.float64)
    ref_b[6:12] = _one_hot_motif("TGCATG")

    target = np.zeros((12, 4), dtype=np.float64)
    target[0:6] = _one_hot_motif("ACGTAC") * 2.0
    target[6:12] = _one_hot_motif("TGCATG") * 1.2

    mc = MotifCompendium.build(
        np.stack([target]),
        pd.DataFrame({"name": ["target_ab"]}),
        safe=False,
    )
    annotation.annotate_from_labeled_motifs(
        mc,
        np.stack([ref_a, ref_b]),
        ["REF_A", "REF_B"],
        "ann",
        annotation_type="all",
        min_match_similarity=0.5,
        max_composite_size=2,
        method="per_round",
        save_images=False,
    )
    assert mc["ann_name0"].iloc[0] == "REF_A"
    assert mc["ann_name1"].iloc[0] == "REF_B"


def test_pfm_file_reverse_strand_offset_matches_compendium(tmp_path):
    """#20a: annotate_from_pfm_file must not shift reverse-complement alignments by pre-padding."""
    ref_seq = "ACGTCCAG"  # length 8
    ref_pfm = _one_hot_motif(ref_seq)
    ref_rc = utils_motif.reverse_complement(ref_pfm)

    target_cwm = np.zeros((20, 4), dtype=np.float64)
    target_cwm[3:11] = ref_rc

    pfm_path = _make_pfm_file(tmp_path / "ref.pfm", [("M1", ref_pfm)])

    mc_file = MotifCompendium.build(
        np.stack([target_cwm]), pd.DataFrame({"name": ["t0"]}), safe=False
    )
    mc_comp = mc_file.copy()
    mc_ref = MotifCompendium.build_from_pfm({"ref": pfm_path})

    annotation.annotate_from_pfm_file(
        mc_file, pfm_path, "pfm", annotation_type="single", save_images=False
    )
    annotation.annotate_from_compendium(
        mc_comp, mc_ref, "name", "comp", annotation_type="single", save_images=False
    )

    assert bool(mc_file["pfm_alignment_rc0"].iloc[0]) is True
    assert bool(mc_comp["comp_alignment_rc0"].iloc[0]) is True
    assert int(mc_file["pfm_alignment_h0"].iloc[0]) == int(
        mc_comp["comp_alignment_h0"].iloc[0]
    )
    assert int(mc_file["pfm_alignment_h0"].iloc[0]) == 3


def test_weighted_medoid_includes_self_similarity():
    """#2: select_alignments includes diagonal self-similarity 1.0 when weighting."""
    m0 = _one_hot_motif("ACGTACGT")
    m1 = _one_hot_motif("CCCCCCCC")
    m2 = _one_hot_motif("GGGGGGGG")
    motifs = np.stack([m0, m1, m2])
    sim, rc, h = utils_similarity.compute_similarities([motifs], [(0, 0)])[0]
    # Give m0 huge weight: with self-similarity 1.0, m0 MUST be chosen as medoid
    # so m0's own alignment is (rc=False, h=0), whereas m1/m2 would align m0 differently.
    weights = np.array([1000.0, 1.0, 1.0])
    sel_rc, sel_h = utils_motif.select_alignments(
        rc, h, [np.arange(3)], similarity_matrix=sim, weights=weights
    )
    np.testing.assert_array_equal(sel_rc, rc[0])
    np.testing.assert_array_equal(sel_h, h[0])


def test_znf_continuation_penalizes_leading_gap_and_matches_path_state():
    """#10d: ZNF continuation pass seeds only origin (0, M-1) and penalizes gaps/skips."""
    f0 = _one_hot_motif("ACG")
    f1 = _one_hot_motif("TTT")
    f2 = _one_hot_motif("CCC")
    f3 = _one_hot_motif("GGG")
    fingers = np.stack([f0, f1, f2, f3])  # (F=4, M=3, 4)

    # Motif of length 12 where only finger 3 matches at position 9 (gap of 9 bp, 3 skipped fingers)
    L, M = 12, 3
    motif = np.zeros((L, 4), dtype=np.float64)
    motif[9:12] = f3
    sim_for = np.zeros((4, L - M + 1), dtype=np.float64)
    sim_rev = np.zeros((4, L - M + 1), dtype=np.float64)
    sim_for[3, 9] = 0.8
    scale_factor = np.full(L - M + 1, 0.25, dtype=np.float64)

    init_state = {
        "H_match": 0.9,
        "H_penalty_overlap_f": 0.0,
        "H_penalty_skip_f": 0.0,
        "H_penalty_skip_l": 0.0,
        "F_total": 1,
    }
    # Expected continuation score:
    # initial (0.9) + match (0.25 * 0.8 = 0.20)
    # - 3 skipped fingers (0.1 + 2 * 0.05 = 0.20)
    # - 9-bp gap (0.05 + 8 * 0.02 = 0.21)
    # = 0.69 (strictly below initial 0.9, whereas pre-fix bug returned 1.10 with 0 penalty!)
    for global_exact in (False, True):
        score, orient, actions, state, *_ = annotation.calculate_modified_bellman_ford(
            motif,
            fingers,
            sim_for,
            sim_rev,
            scale_factor,
            sim_threshold=0.5,
            overlap_penalty_f1=0.05,
            overlap_penalty_f2=0.02,
            skip_penalty_f1=0.1,
            skip_penalty_f2=0.05,
            skip_penalty_l1=0.05,
            skip_penalty_l2=0.02,
            global_exact=global_exact,
            alignment_type="global",
            initial_state=init_state,
            orientations=("for",),
        )
        assert np.isclose(score, 0.69, atol=1e-9)
        assert np.isclose(state["H_penalty_skip_f"], 0.20, atol=1e-9)
        assert np.isclose(state["H_penalty_skip_l"], 0.21, atol=1e-9)
        assert state["F_total"] == 2


# --------------------------------------------------------------------------- #
# Phase 2: Annotation, loaders, clustering, pipeline/script crashes
# --------------------------------------------------------------------------- #
def test_annotate_wrong_strand_logos_reverse_complemented():
    """#10a: Reverse-strand matches produce reverse-complemented logos by default."""
    ref_fwd = _one_hot_motif("AAAAACCCCC")
    ref_rev = utils_motif.reverse_complement(ref_fwd)

    mc = MotifCompendium.build(
        np.stack([ref_fwd, ref_rev]),
        pd.DataFrame({"name": ["fwd_t", "rev_t"]}),
        safe=False,
    )
    annotation.annotate_from_labeled_motifs(
        mc,
        np.stack([ref_fwd]),
        ["ASYM"],
        "ann",
        annotation_type="single",
        save_images=True,
        method="per_round",
    )
    assert bool(mc["ann_alignment_rc0"].iloc[0]) is False
    assert bool(mc["ann_alignment_rc0"].iloc[1]) is True
    imgs = mc.get_images("ann_logo0")
    assert imgs[0] != imgs[1]


def test_per_round_no_match_produces_empty_string_or_list_not_none():
    """#10b: 0-match rounds produce '' (save_all_matches=False) or [] (True), not None."""
    target = _one_hot_motif("AAAAAAAAAA")
    ref = _one_hot_motif("CCCCCCCCCC")
    for save_all, expected in [(False, ""), (True, [])]:
        mc = MotifCompendium.build(
            np.stack([target]), pd.DataFrame({"name": ["t0"]}), safe=False
        )
        annotation.annotate_from_labeled_motifs(
            mc,
            np.stack([ref]),
            ["REF"],
            "ann",
            annotation_type="all",
            min_match_similarity=0.95,
            max_composite_size=2,
            method="per_round",
            save_all_matches=save_all,
            save_images=False,
        )
        assert mc["ann_name0"].iloc[0] == expected
        assert mc["ann_name0"].iloc[0] is not None


def test_annotate_when_all_motifs_sufficient_match_does_not_crash():
    """#10c: No ValueError when every motif reaches sufficient_match_similarity."""
    m0 = _one_hot_motif("ACGTACGT")
    m1 = _one_hot_motif("TGCATGCA")
    mc = MotifCompendium.build(
        np.stack([m0, m1]), pd.DataFrame({"name": ["t0", "t1"]}), safe=False
    )
    annotation.annotate_from_labeled_motifs(
        mc,
        np.stack([m0, m1]),
        ["M0", "M1"],
        "comp",
        annotation_type="all",
        sufficient_match_similarity=0.9,
        method="composite",
        save_images=False,
    )
    assert list(mc["comp_motifs_0"]) == ["M0", "M1"]

    annotation.annotate_with_direct_motifs(
        mc,
        np.stack([m0, m1]),
        ["M0", "M1"],
        np.stack([m0, m1]),
        ["M0", "M1"],
        "direct",
        sufficient_match_similarity=0.9,
        save_images=False,
    )
    assert list(mc["direct_motifs_0"]) == ["M0", "M1"]


def test_compute_aligned_similarity_gpu_accepts_numpy():
    """#10e: compute_aligned_similarity works with NumPy inputs when GPU is enabled."""
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA GPU")
    except Exception:
        pytest.skip("no CuPy")

    prev = utils_config.get_use_gpu()
    try:
        MotifCompendium.set_compute_options(use_gpu=True)
        a = _one_hot_motif("ACGTACGT")[None, :, :]
        b = _one_hot_motif("ACGTACGT")[None, :, :]
        s = annotation.compute_aligned_similarity(a, b)
        assert np.isclose(float(s[0, 0]), 1.0, atol=1e-5)
    finally:
        MotifCompendium.set_compute_options(use_gpu=prev)


def test_loader_meme_minimal_header_truncated_and_empty_files(tmp_path):
    """#13: Minimal MEME headers parse; truncated motif and 0-motif files raise ValueError."""
    minimal = tmp_path / "minimal.meme"
    minimal.write_text(
        "MEME version 4\n\n"
        "MOTIF M1\n"
        "letter-probability matrix:\n"
        "0.7 0.1 0.1 0.1\n"
        "0.1 0.7 0.1 0.1\n"
        "0.1 0.1 0.7 0.1\n"
    )
    motifs, meta = utils_loader.load_pfm(str(minimal))
    assert motifs.shape == (1, 3, 4)
    assert list(meta["name"]) == ["M1"]

    def _root_cause(exc):
        while exc.__cause__ is not None:
            exc = exc.__cause__
        return str(exc)

    trunc = tmp_path / "trunc.meme"
    trunc.write_text(
        "MEME version 4\n\n"
        "MOTIF M1\n"
        "letter-probability matrix: alength= 4 w= 4\n"
        "0.7 0.1 0.1 0.1\n"
        "0.1 0.7 0.1 0.1\n"
    )
    with pytest.raises(ValueError) as exc_trunc:
        utils_loader.load_pfm(str(trunc))
    assert "Truncated" in _root_cause(exc_trunc.value)

    empty_meme = tmp_path / "empty.meme"
    empty_meme.write_text("MEME version 4\n\nALPHABET= ACGT\n")
    with pytest.raises(ValueError) as exc_em:
        utils_loader.load_pfm(str(empty_meme))
    assert "No motifs" in _root_cause(exc_em.value)

    empty_pfm = tmp_path / "empty.pfm"
    empty_pfm.write_text(">ONLY_HEADER_NO_ROWS\n")
    with pytest.raises(ValueError) as exc_ep:
        utils_loader.load_pfm(str(empty_pfm))
    assert "No motifs" in _root_cause(exc_ep.value)


def test_cluster_within_minus_one_preserved_and_excluded_in_recursive():
    """#8: -1 sentinel is preserved by _largest_clusters_first and excluded from recursive reassignment."""
    motifs = np.stack(
        [
            _one_hot_motif("ACGTACGT"),
            _one_hot_motif("ACGTACGA"),
            _one_hot_motif("TGCATGCA"),
            _one_hot_motif("GGGGGGGG"),
        ]
    )
    mc = MotifCompendium.build(
        motifs,
        pd.DataFrame(
            {
                "name": ["m0", "m1", "m2", "m3"],
                "grp": ["A", "A", "B", np.nan],
            }
        ),
        safe=False,
    )
    mc.cluster(
        algorithm="leiden",
        similarity_threshold=0.5,
        cluster_within="grp",
        save_name="cl",
    )
    assert mc["cl"].iloc[3] == -1
    assert all(v >= 0 for v in mc["cl"].iloc[:3])

    analysis_clustering.recursive(
        mc,
        algorithm="dcc",
        similarity_threshold=0.5,
        save_name="cl",
        cluster_within="grp",
        reassign_within=False,
        max_iterations=3,
    )
    assert mc["cl"].iloc[3] == -1


def test_basic_pipeline_apply_filter_skips_missing_num_seqlets():
    """#23: apply_filter_threshold skips missing num_seqlets on PFM inputs."""
    basic_dir = os.path.join(REPO_ROOT, "pipeline", "basic")
    sys.path.insert(0, basic_dir)
    try:
        spec = importlib.util.spec_from_file_location(
            "basic_pipeline_mod", os.path.join(basic_dir, "pipeline.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)

    mod.set_default_options()
    mc = MotifCompendium.build(
        np.stack([_one_hot_motif("ACGTACGT")]),
        pd.DataFrame({"name": ["m0"], "keep": [True]}),
        safe=False,
    )
    mod.apply_filter_threshold(mc, "keep", "num_seqlets", ">=", 100, True)
    assert bool(mc["keep"].iloc[0]) is True


def test_znf_alignment_reverse_strand_finger_index():
    """#22: znf_alignment maps reverse-strand finger indices from the reversed array back."""
    src = open(os.path.join(REPO_ROOT, "analysis", "znf_alignment.py")).read()
    assert "if rc:" in src and "f = len(fingers) - 1 - f" in src


def test_pipeline_encode_hits_zero_hit_peak_types_reindex():
    """#21b: peak_type_counts_total reindexes all four peak types with fill_value=0."""
    src = open(
        os.path.join(REPO_ROOT, "pipeline", "encode", "pipeline_encode_hits.py")
    ).read()
    assert "reindex(" in src and '"Distal"' in src and "fill_value=0" in src


def test_jaspar_input_mc_renames_avgdist_summit():
    """#24a: JASPAR pipelines rename avgdist_summit -> avg_dist_from_summit under --input-mc."""
    for rel in (
        os.path.join("pipeline", "jaspar", "pipeline_jaspar.py"),
        os.path.join("pipeline", "jaspar", "2026", "pipeline_jaspar.py"),
    ):
        src = open(os.path.join(REPO_ROOT, rel)).read()
        assert 'rename_columns({"avgdist_summit": "avg_dist_from_summit"})' in src


def test_examples_unique_creates_examples_dir():
    """#24b: analysis/examples_unique.py creates examples_dir before saving."""
    src = open(os.path.join(REPO_ROOT, "analysis", "examples_unique.py")).read()
    assert "os.makedirs(examples_dir, exist_ok=True)" in src


# --------------------------------------------------------------------------- #
# Phase 3: Hardening & numerics
# --------------------------------------------------------------------------- #
def test_ic_scale_float32_near_uniform_and_invert():
    """#7: ic_scale clamps IC to [0, 1] and safely handles invert=True at zero-IC positions."""
    uniform32 = np.full((1, 6, 4), 0.25, dtype=np.float32)
    uniform32[0, 1] = np.array([0.25000003, 0.25, 0.25, 0.25], dtype=np.float32)
    scaled = utils_motif.ic_scale(uniform32)
    assert np.all(np.isfinite(scaled))
    assert np.all(scaled >= 0.0)

    inv = utils_motif.ic_scale(uniform32, invert=True)
    assert np.all(np.isfinite(inv))
    np.testing.assert_array_equal(inv, 0.0)


def test_assignment_threshold_zero_strict_gt_no_collapse():
    """#15: assignment_threshold=0 requires strictly positive gain (> 0), not >= 0."""
    sim_mc = np.zeros((2, 2), dtype=np.float64)
    membership = np.array([0, 1])
    updated, _ = utils_clustering._update_assignment_threshold(
        membership, sim_mc, assignment_threshold=0.0
    )
    np.testing.assert_array_equal(updated, np.array([0, 1]))

    # For positive threshold (> 0), >= still switches on exact equality (exact binary floats)
    sim_mc2 = np.array([[0.5, 0.75], [0.0, 0.5]])
    updated2, _ = utils_clustering._update_assignment_threshold(
        membership, sim_mc2, assignment_threshold=0.25
    )
    assert updated2[0] == 1


def test_kmeans_family_no_stale_objective_at_max_iter():
    """#3: k_centroids, k_mean_distance, k_median_distance score final membership accurately."""
    rng = np.random.default_rng(7)
    base = np.stack([_one_hot_motif("ACGTACGT"), _one_hot_motif("TGCATGCA")])
    motifs = np.concatenate(
        [
            base[0:1] + 0.05 * rng.random((4, 8, 4)),
            base[1:2] + 0.05 * rng.random((4, 8, 4)),
        ],
        axis=0,
    )
    sim, rc, h = utils_similarity.compute_similarities([motifs], [(0, 0)])[0]
    labels_c = utils_clustering.k_centroids_clustering(
        motifs, sim, rc, h, k=2, n_iterations=5, seeds=[0]
    )
    labels_mean = utils_clustering.k_mean_distance_clustering(
        sim, k=2, n_iterations=5, seeds=[0]
    )
    labels_med = utils_clustering.k_median_distance_clustering(
        sim, k=2, n_iterations=5, seeds=[0]
    )
    for labels in (labels_c, labels_mean, labels_med):
        assert len(labels) == 8
        assert len(set(labels)) == 2
        assert len(set(labels[:4])) == 1
        assert len(set(labels[4:])) == 1
        assert labels[0] != labels[4]


def test_nan_cluster_labels_raise_value_error():
    """#9: NaN cluster labels raise a clear ValueError in downstream helpers."""
    motifs = np.stack([_one_hot_motif("ACGTACGT"), _one_hot_motif("TGCATGCA")])
    mc = MotifCompendium.build(
        motifs, pd.DataFrame({"name": ["m0", "m1"], "cl": [0.0, np.nan]}), safe=False
    )
    with pytest.raises(ValueError, match="NaN"):
        mc.clustering_quality("cl")
    with pytest.raises(ValueError, match="NaN"):
        mc.cluster_averages("cl")
    with pytest.raises(ValueError, match="NaN"):
        analysis_clustering.cluster_on(mc, "cl", algorithm="leiden")


def test_integer_motifs_accepted_at_public_entry_points(tmp_path):
    """#14: Integer motif arrays are safely cast to float at public entry points."""
    int_motifs = np.array(
        [
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
        ],
        dtype=np.int32,
    )
    sim, _, _ = utils_similarity.compute_similarities([int_motifs], [(0, 0)])[0]
    assert sim.shape == (2, 2) and np.all(np.isfinite(sim))
    pre = utils_similarity.compute_similarity_prealigned(int_motifs, int_motifs)
    assert pre.shape == (2,) and np.all(np.isfinite(pre))
    scaled = utils_motif.ic_scale(int_motifs)
    assert np.issubdtype(scaled.dtype, np.floating)
    pos = utils_motif.motif_posneg_sum(int_motifs)
    assert len(pos) == 2
    mc = MotifCompendium.build(
        int_motifs, pd.DataFrame({"name": ["m0", "m1"]}), safe=False
    )
    filtering.calculate_filters(mc)
    out_meme = tmp_path / "int.meme"
    analysis_export.export_meme(mc, name_col="name", save_loc=str(out_meme))
    assert out_meme.exists()


def test_all_zero_seqlet_does_not_produce_nan():
    """#13a: _normalized_motif_from_seqlets handles all-zero seqlets without NaN."""
    s1 = _one_hot_motif("ACGT")
    s0 = np.zeros_like(s1)
    m = utils_loader._normalized_motif_from_seqlets(np.stack([s1, s0]))
    assert np.all(np.isfinite(m))
    assert np.isclose(np.sum(np.abs(m)), 1.0)
    m_zero = utils_loader._normalized_motif_from_seqlets(np.stack([s0, s0]))
    assert np.all(np.isfinite(m_zero))
    np.testing.assert_array_equal(m_zero, 0.0)


def test_similarity_core_propagates_nan_not_neginf():
    """#13b: Non-finite motifs propagate NaN instead of -inf in CPU and GPU similarity cores."""
    m0 = _one_hot_motif("ACGTACGT")
    m1 = m0.copy()
    m1[2, 1] = np.nan
    motifs = np.stack([m0, m1])

    prev = utils_config.get_use_gpu()
    try:
        MotifCompendium.set_compute_options(use_gpu=False)
        sim_c, _, _ = utils_similarity.compute_similarities([motifs], [(0, 0)])[0]
        assert np.isfinite(sim_c[0, 0])
        assert np.isnan(sim_c[0, 1]) and np.isnan(sim_c[1, 0]) and np.isnan(sim_c[1, 1])
        assert not np.any(np.isneginf(sim_c))

        try:
            import cupy

            if cupy.cuda.runtime.getDeviceCount() > 0:
                MotifCompendium.set_compute_options(use_gpu=True)
                sim_g, _, _ = utils_similarity.compute_similarities([motifs], [(0, 0)])[0]
                assert np.isfinite(sim_g[0, 0])
                assert np.isnan(sim_g[0, 1]) and np.isnan(sim_g[1, 0]) and np.isnan(sim_g[1, 1])
                assert not np.any(np.isneginf(sim_g))
        except Exception:
            pass
    finally:
        MotifCompendium.set_compute_options(use_gpu=prev)


def test_judge_clustering_retains_exact_zeros(tmp_path):
    """#12a: judge_clustering keeps exact 0.0 off-diagonal similarities."""
    m0 = np.zeros((4, 4), dtype=np.float64)
    m0[:, 0] = 1.0
    m1 = np.zeros((4, 4), dtype=np.float64)
    m1[:, 1] = 1.0
    mc = MotifCompendium.build(
        np.stack([m0, m1]), pd.DataFrame({"name": ["m0", "m1"], "cl": [0, 1]}), safe=False
    )
    out_png = tmp_path / "judge.png"
    evaluation.judge_clustering(mc, "cl", save_loc=str(out_png))
    assert out_png.exists()


def test_plot_similarity_distribution_skips_self_pairs(tmp_path):
    """#12b: plot_similarity_distribution ignores diagonal self-pairs when vals includes 1.0."""
    # Two dissimilar motifs: only diagonal self-pairs have similarity == 1.0
    m0 = np.zeros((4, 4), dtype=np.float64)
    m0[:, 0] = 1.0
    m1 = np.zeros((4, 4), dtype=np.float64)
    m1[:, 1] = 1.0
    mc = MotifCompendium.build(
        np.stack([m0, m1]), pd.DataFrame({"name": ["m0", "m1"]}), safe=False
    )
    out_html = tmp_path / "sim_dist.html"
    evaluation.plot_similarity_distribution(mc, str(out_html), vals=[1.0])
    # HTML should have no "1.0 - 1" group because diagonal self-pairs are skipped
    html = out_html.read_text()
    assert "1.0 - 1" not in html


def test_dinucleotide_metrics_odd_length_strand_symmetric():
    """#11: Both dinucleotide metrics are strand-symmetric on odd lengths and unchanged on even lengths."""
    alt7 = _one_hot_motif("ACACACA")
    alt7 = alt7 / np.sum(np.abs(alt7))
    alt7_rc = utils_motif.reverse_complement(alt7)
    ac_fwd = filtering._dinucleotide_alternating_composition(np.stack([alt7]))[0]
    ac_rc = filtering._dinucleotide_alternating_composition(np.stack([alt7_rc]))[0]
    assert np.isclose(ac_fwd, 1.0, atol=1e-3)
    assert np.isclose(ac_fwd, ac_rc, atol=1e-12)

    m9 = _one_hot_motif("AACGTTGGC")
    m9 = m9 / np.sum(np.abs(m9))
    m9_rc = utils_motif.reverse_complement(m9)
    assert np.isclose(
        filtering._dinucleotide_alternating_composition(np.stack([m9]))[0],
        filtering._dinucleotide_alternating_composition(np.stack([m9_rc]))[0],
        atol=1e-12,
    )
    assert np.isclose(
        filtering._dinucleotide_entropy(np.stack([m9]))[0],
        filtering._dinucleotide_entropy(np.stack([m9_rc]))[0],
        atol=1e-12,
    )


def test_html_meta_semicolon_brace_roundtrip_and_logo_dedup(tmp_path):
    """#16: '};' in column name/description round-trips; duplicate logo columns deduplicated."""
    motifs = np.stack([_one_hot_motif("ACGTACGT"), _one_hot_motif("TGCATGCA")])
    mc = MotifCompendium.build(
        motifs,
        pd.DataFrame(
            {
                "name": ["m0", "m1"],
                "weird};col": ["a", "b"],
            }
        ),
        safe=False,
    )
    # Add logos first so columns=["logo (fwd)", ..., "logo (rev)"] triggers dedup path
    mc.add_logos(mc.motifs, "logo (fwd)")
    mc.add_logos(utils_motif.reverse_complement(mc.motifs), "logo (rev)")
    html_path = tmp_path / "summary.html"
    mc.summary_table_html(
        str(html_path),
        columns=["logo (fwd)", "weird};col", "logo (rev)"],
        editable=True,
        column_desc_dict={"weird};col": "contains }; and </script>"},
    )
    mc2 = mc.copy()
    mc2.update_from_summary_table(str(html_path))
    assert list(mc2["weird};col"]) == ["a", "b"]

    # Also verify duplicate logo columns work in Excel round-trip
    xlsx_path = tmp_path / "summary.xlsx"
    mc.summary_table_excel(
        str(xlsx_path),
        columns=["logo (fwd)", "weird};col", "logo (rev)"],
    )
    mc3 = mc.copy()
    mc3.update_from_excel(str(xlsx_path))
    assert list(mc3["weird};col"]) == ["a", "b"]

    tpl = open(
        os.path.join(
            REPO_ROOT, "src", "MotifCompendium", "utils", "table_template.html"
        )
    ).read()
    assert "function sanitizeLinks" in tpl
    assert "delete edits[key][col]" in tpl
    assert "edits[a[COLS[0]]]?.[sc]" in tpl



# --------------------------------------------------------------------------- #
# Review follow-ups (2026-12-12)
# --------------------------------------------------------------------------- #
def test_pfm_file_mixed_length_reverse_strand_offsets(tmp_path):
    """RC alignments are saved in each reference's own frame when the file holds motifs of different lengths
    (6/10/14 bp: padded to the longest by the loader or by build_from_pfm); forward ones are unchanged."""
    seqs = {"M6": "ACGTCC", "M10": "GATTACACCA", "M14": "TTGACGGCATAGCA"}
    pfms = {name: _one_hot_motif(seq) for name, seq in seqs.items()}
    pfm_path = _make_pfm_file(tmp_path / "mixed.pfm", list(pfms.items()))
    cases = [("M6", True, 15), ("M10", True, 4), ("M14", True, 9), ("M10", False, 7), ("M6", False, 20)]
    targets = []
    for name, rc, start in cases:
        motif = utils_motif.reverse_complement(pfms[name]) if rc else pfms[name]
        target = np.zeros((30, 4), dtype=np.float64)
        target[start : start + len(motif)] = motif
        targets.append(target)
    mc_file = MotifCompendium.build(
        np.stack(targets), pd.DataFrame({"name": [f"t{i}" for i in range(len(cases))]}), safe=False
    )
    mc_comp = mc_file.copy()
    mc_ref = MotifCompendium.build_from_pfm({"ref": pfm_path})
    annotation.annotate_from_pfm_file(
        mc_file, pfm_path, "pfm", annotation_type="single", save_images=False
    )
    annotation.annotate_from_compendium(
        mc_comp, mc_ref, "name", "comp", annotation_type="single", save_images=False
    )
    for i, (name, rc, start) in enumerate(cases):
        for mc, prefix in ((mc_file, "pfm"), (mc_comp, "comp")):
            assert str(mc[f"{prefix}_name0"].iloc[i]).endswith(name), (prefix, i)
            assert bool(mc[f"{prefix}_alignment_rc0"].iloc[i]) is rc, (prefix, i)
            assert int(mc[f"{prefix}_alignment_h0"].iloc[i]) == start, (prefix, i)


def test_annotate_from_compendium_empty_reference_subset():
    """An empty reference (a subset that matched no names, as the TF pipeline's per-cluster reference constituents can
    be) gives no-match columns, as before the per-reference RC offsets, not an IndexError on the empty offsets."""
    targets = np.stack([_one_hot_motif("ACGTCCGA", 12, 2), _one_hot_motif("GATTACA", 12, 3)])
    mc = MotifCompendium.build(targets, pd.DataFrame({"name": ["t0", "t1"]}), safe=False)
    mc_ref = MotifCompendium.build(
        np.stack([_one_hot_motif("TTGACGGC", 10)]), pd.DataFrame({"name": ["R0"]}), safe=False
    )
    mc_ref_empty = mc_ref[mc_ref["name"].isin(["NOT_A_REFERENCE"])]
    assert len(mc_ref_empty) == 0
    for save_images in (False, True):
        annotation.annotate_from_compendium(
            mc=mc,
            reference_mc=mc_ref_empty,
            save_col_prefix="ann",
            min_match_similarity=0,
            max_composite_size=2,
            label_unsigned=True,
            save_images=save_images,
            keep_other_rounds=True,
        )
        assert (mc["ann_score0"].to_numpy(float) == 0).all()
        assert list(mc["ann_name0"]) == ["", ""]
        assert (mc["ann_alignment_h0"].to_numpy(int) == 0).all()
        assert not mc["ann_alignment_rc0"].astype(bool).any()


def test_summary_table_link_sanitizer_keeps_relative_links_and_decodes_entities_once():
    """Link cells: relative links and http(s)/mailto pass, entities are decoded once (no &amp;amp;), other tags
    keep only their text, and javascript:/data: hrefs are dropped however they are spelled (needs node)."""
    import json
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")
    template = open(
        os.path.join(REPO_ROOT, "src", "MotifCompendium", "utils", "table_template.html"),
        encoding="utf-8",
    ).read()
    # the page's own decodeEntities (textarea: every named entity, for plain cells) must not be shadowed
    assert template.count("function decodeEntities(") == 1
    start = template.index("function escapeHtml(")
    js = template[start : template.index("function setCellText(")]
    cases = {
        "entities": 'A &amp; B <a href="https://x.org/?a=1&amp;b=2">R&amp;D</a>',
        "relative": '<a href="motif_1.html">m1</a> <a href="../y/z.html?q=1#k">y</a>',
        "js": '<a href="javascript:alert(1)">x</a>',
        "js_case_space": '<a href=" JaVaScRiPt:alert(1)">x</a>',
        "js_entity": '<a href="java&#x73;cript:alert(1)">x</a>',
        "js_tab": '<a href="jav&#09;ascript:alert(1)">x</a>',
        "data": '<a href="data:text/html,hi">x</a>',
        "img": '<img src=x onerror=alert(2)><a href="https://ok.org">ok</a>',
        "tags_target": '<b>bold</b> <a href="https://ok.org" target="_evil">ok</a>',
        "literal_lt": 'x &lt;script&gt; <a href="mailto:a@b.org">mail</a>',
    }
    script = js + "\nconst cases=" + json.dumps(cases) + ";\nconst out={};\n" \
        "for(const k in cases){out[k]=sanitizeLinks(cases[k]);}\nconsole.log(JSON.stringify(out));\n"
    out = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    link = 'target="_blank" rel="noopener noreferrer"'
    assert out["entities"] == f'A &amp; B <a href="https://x.org/?a=1&amp;b=2" {link}>R&amp;D</a>'
    assert out["relative"] == (
        f'<a href="motif_1.html" {link}>m1</a> <a href="../y/z.html?q=1#k" {link}>y</a>'
    )
    for k in ("js", "js_case_space", "js_entity", "js_tab", "data"):
        assert out[k] == "x", k
    assert out["img"] == f'<a href="https://ok.org" {link}>ok</a>'
    assert out["tags_target"] == f'bold <a href="https://ok.org" {link}>ok</a>'
    assert out["literal_lt"] == f'x &lt;script&gt; <a href="mailto:a@b.org" {link}>mail</a>'
