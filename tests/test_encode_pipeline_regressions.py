"""Regression tests for ENCODE pipeline low-evidence filtering, Stage #5 post-MBF alignment, Direct B-Z/C protection, and ISM sanity checks."""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import MotifCompendium  # noqa: E402


def _one_hot_motif(seq: str) -> np.ndarray:
    cmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    arr = np.zeros((len(seq), 4), dtype=np.float64)
    for i, ch in enumerate(seq):
        arr[i, cmap[ch]] = 1.0
    return arr


def _load_module_from_path(module_name: str, rel_path: str):
    path = os.path.join(REPO_ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_artifact_filters_annotated_low_evidence_across_configs():
    """Artifact/QC filters use 'low-evidence', keeping 'unvalidated' strictly for kept unannotated motifs."""
    config_specs = [
        ("bpnet_cfg", "pipeline/bpnet/configs.py", "FilterArgs", "MotifFilterArgs", ("soft_filters", "moderate_filters", "hard_filters")),
        ("chrom_cfg", "pipeline/chrombpnet/configs.py", "FilterArgs", "MotifFilterArgs", ("soft_filters", "hard_filters")),
        ("procap_cfg", "pipeline/procapnet/configs.py", "FilterArgs", "MotifFilterArgs", ("soft_filters", "hard_filters")),
        ("encode_cfg", "pipeline/encode/configs.py", "Encode_FilterArgs", "Encode_MotifFilterArgs", ("soft_filters", "moderate_filters", "hard_filters")),
        ("jaspar26_cfg", "pipeline/jaspar/2026/configs.py", "FilterArgs", "MotifFilterArgs", ("soft_filters", "moderate_filters", "hard_filters")),
    ]
    artifact_names = {"1_minseqlets", "1_minhits", "2_truncated", "3_posneg_inverted", "3_posneg_ratio_1", "3_posneg_ratio_2"}
    for mod_name, rel_path, filter_cls_name, motif_filter_cls_name, groups in config_specs:
        mod = _load_module_from_path(mod_name, rel_path)
        fargs = getattr(mod, filter_cls_name)()
        assert fargs.flag_type_low_evidence == "low-evidence"
        assert "low-evidence" in fargs.filter_flag_types[:-1]
        assert fargs.filter_flag_types[-1] == "unvalidated"
        mfargs = getattr(mod, motif_filter_cls_name)()
        for group in groups:
            for flt in getattr(mfargs, group):
                assert flt.flag_type != "unvalidated", (rel_path, group, flt.name)
                if flt.name in artifact_names:
                    assert flt.flag_type == "low-evidence", (rel_path, group, flt.name)
                if mod_name == "encode_cfg" and flt.name == "1_minseqlets":
                    assert flt.apply_cluster is False, (group, flt.name)


def test_stage5_post_mbf_low_evidence_filter_and_direct_protection():
    """Stage #5 post-Bellman-Ford filter removes unmatched non-Direct <250 seqlets regardless of model count,
    protects Direct A/B-NZ/B-Z/C, keeps Bellman-Ford-matched <250 clusters, and cleanly updates names."""
    sys.path.insert(0, os.path.join(REPO_ROOT, "pipeline", "encode"))
    try:
        import pipeline_encode
    finally:
        sys.path.pop(0)

    pipeline_encode.set_default_configs()
    n = 9
    motifs = np.stack([_one_hot_motif("ACGTACGT") for _ in range(n)])
    df = pd.DataFrame({
        "MCID": [f"MCID_{i}" for i in range(n)],
        "source_cluster": list(range(n)),
        "posneg": ["pos"] * n,
        "flag_remove": [False, False, False, False, False, False, False, False, True],
        "flag_type": [None, None, None, None, None, None, None, None, "tandem-repeats"],
        "direct_type": ["X", "X", "X", "X", "A", "B-NZ", "B-Z", "C", "X"],
        "num_seqlets": [150, 180, 140, 300, 120, 120, 130, 130, 500],
        "model": ["M1", "M1,M2", "M1", "M1", "M1", "M1", "M1", "M1", "M1"],
        "bellman_composite_score": [0.0, 0.55, 0.80, 0.50, 0.0, 0.0, 0.0, 0.0, 0.0],
        "bellman_composite_similarity": [0.0, 0.72, 0.88, 0.70, 0.0, 0.0, 0.0, 0.0, 0.0],
        "label_confidence": ["low", "low", "low", "low", "high", "medium", "medium", "low", "flag"],
        "label": [None, None, "CTCF::AP1", None, "CTCF", "SOX", "ZNF416", "CC2D1A", "tandem-repeats"],
        "label_readable": ["unvalidated", "unvalidated", "CTCF::AP1", "unvalidated", "CTCF", "SOX", "ZNF416", "CC2D1A", "tandem-repeats"],
        "label_core": [None, None, "CTCF", None, "CTCF", "SOX", "ZNF416", "CC2D1A", None],
        "label_core_readable": [None, None, "CTCF", None, "CTCF", "SOX", "ZNF416", "CC2D1A", None],
        "label_flank": [None, None, "AP1", None, None, None, None, None, None],
        "label_subflank": [None] * n,
        "direct_label_core": [None, None, None, None, "CTCF", "SOX", "ZNF416", "CC2D1A", None],
        "composite": [False, False, True, False, False, False, False, False, False],
        "num_subunit": [1, 1, 2, 1, 1, 1, 1, 1, 1],
    })
    mc = MotifCompendium.build(motifs, df, safe=False)
    mc_combined = MotifCompendium.build(
        motifs,
        pd.DataFrame({
            "name": [f"mc_{i}" for i in range(n)],
            "allmodelcluster": list(range(n)),
            "simple_name": [None] * n,
        }),
        safe=False,
    )

    n_removed = pipeline_encode.apply_post_mbf_low_evidence_filter(mc)
    assert n_removed == 2

    name_map, simple_map = pipeline_encode.assign_allmodelcluster_names(mc, mc_combined, "allmodelcluster")

    assert list(mc["flag_remove"]) == [True, True, False, False, False, False, False, False, True]
    assert list(mc["flag_type"].iloc[[0, 1, 8]]) == ["low-evidence", "low-evidence", "tandem-repeats"]
    assert list(mc["name"].iloc[[0, 1]]) == ["low-evidence_0", "low-evidence_1"]
    assert list(mc["simple_name"].iloc[[0, 1]]) == ["low-evidence", "low-evidence"]
    assert mc["name"].iloc[2] == "CTCF::AP1_pos_low_0"
    assert mc["name"].iloc[3] == "unvalidated_0"
    assert list(mc["name"].iloc[4:8]) == ["CTCF_pos_high_0", "SOX_pos_med_0", "ZNF416_pos_med_0", "CC2D1A_pos_low_0"]
    assert mc_combined["allmodelcluster_name"].iloc[1] == "low-evidence_1"
    assert mc_combined["simple_name"].iloc[1] == "low-evidence"
    assert name_map[7] == "CC2D1A_pos_low_0"
    assert simple_map[3] == "unvalidated"

    motif_idx_df = pd.DataFrame({
        "atlas": ["TF", "TF", "TF", "TF"],
        "direct_type": ["C", "C", "X", "X"],
        "flag_remove": [False, True, False, True],
        "allmodelcluster_name": ["unvalidated_0", "low-evidence_0", "unvalidated_0", "low-evidence_0"],
    })
    cats = list(pipeline_encode.motif_category_types(motif_idx_df, "allmodelcluster_name", "flag_remove", {"unvalidated_0"}))
    assert cats == ["direct", "non-canonical", "unvalidated", "non-canonical"]


def test_assign_mbf_composites_preserves_direct_c_unmatched():
    """Unmatched Direct C motifs keep their own core label instead of being overwritten to unvalidated."""
    sys.path.insert(0, os.path.join(REPO_ROOT, "pipeline", "encode"))
    try:
        import pipeline_encode
    finally:
        sys.path.pop(0)

    pipeline_encode.set_default_configs()
    ref_motifs = np.stack([_one_hot_motif("GGGGGGGG")])
    mc_ref = MotifCompendium.build(
        ref_motifs,
        pd.DataFrame({"name": ["REF_G"], "reference_cluster": ["G_0"], "label": ["G"]}),
        safe=False,
    )
    target_motifs = np.stack([_one_hot_motif("AAAAAAAA"), _one_hot_motif("AAAAAAAA"), _one_hot_motif("AAAAAAAA")])
    mc_target = MotifCompendium.build(
        target_motifs,
        pd.DataFrame({
            "MCID": ["M0", "M1", "M2"],
            "name": ["CC2D1A_pos_low_0", "X_pos_low_0", "CTCF::AP1_pos_high_0"],
            "direct_type": ["C", "X", "A"],
            "composite": [False, False, True],
            "num_subunit": [1, 1, 2],
            "label_confidence": ["low", "low", "high"],
            "label": ["CC2D1A", "FOO", "CTCF::AP1"],
            "label_readable": ["CC2D1A", "FOO", "CTCF::AP1"],
            "label_core": ["CC2D1A", "FOO", "CTCF"],
            "label_core_readable": ["CC2D1A", "FOO", "CTCF"],
            "label_flank": [None, None, "AP1"],
            "direct_label": ["CC2D1A", None, "CTCF::AP1"],
        }),
        safe=False,
    )
    pipeline_encode.assign_mbf_composites(mc_target, mc_ref, ic_scale=False, processes=1)
    assert mc_target["label"].iloc[0] == "CC2D1A"
    assert mc_target["label_readable"].iloc[0] == "CC2D1A"
    assert pd.isna(mc_target["label"].iloc[1])
    assert mc_target["label_readable"].iloc[1] == "unvalidated"
    assert mc_target["label"].iloc[2] == "CTCF"
    assert mc_target["label_readable"].iloc[2] == "CTCF"
    assert bool(mc_target["composite"].iloc[2]) is False


def test_ism_hard_soft_exclusivity_and_corrupted_run_checks():
    """Hard and soft are mutually exclusive, corrupted ISM checks catch NaN/Inf/bounds, and check_predictions handles all-NaN."""
    import warnings

    sys.path.insert(0, os.path.join(REPO_ROOT, "pipeline", "encode"))
    try:
        import configs as encode_configs
        import pipeline_encode_composite
    finally:
        sys.path.pop(0)

    cargs = encode_configs.Encode_CompositeArgs()
    assert cargs.result_priority == ("hard", "soft", "no synergy")
    assert "hard & soft" not in cargs.result_col_suffix

    pipeline_encode_composite.set_default_configs()
    check_run = pipeline_encode_composite.check_corrupted_ism_run

    assert check_run(pd.Series({
        "max_abs_log_counts": 8.5, "baseline_spread": 0.001,
        "joint_vs_ind_max": 0.5, "joint_vs_ind_med_distance": 0.1,
        "joint_effect": 1.2, "joint_vs_sum_p_value": 1e-4,
    })) == ""
    assert check_run(pd.Series({
        "max_abs_log_counts": 7.2, "baseline_spread": 0.0,
        "joint_vs_ind_max": 0.4, "joint_vs_ind_med_distance": np.nan,
        "joint_effect": 1.1, "joint_vs_sum_p_value": 1e-4,
    })) == ""
    assert "not finite" in check_run(pd.Series({
        "max_abs_log_counts": np.nan, "baseline_spread": 0.0,
        "joint_vs_ind_max": 0.4, "joint_effect": 1.1, "joint_vs_sum_p_value": 1e-4,
    }))
    assert "not finite" in check_run(pd.Series({
        "max_abs_log_counts": 5.0, "baseline_spread": 0.0,
        "joint_vs_ind_max": np.nan, "joint_effect": 1.1, "joint_vs_sum_p_value": 1e-4,
    }))
    assert "not finite" in check_run(pd.Series({
        "max_abs_log_counts": 5.0, "baseline_spread": 0.0,
        "joint_vs_ind_max": 0.4, "joint_effect": 1.1, "joint_vs_sum_p_value": np.nan,
    }))
    assert "|log counts|" in check_run(pd.Series({"max_abs_log_counts": 25.0, "baseline_spread": 0.0}))
    assert "backgrounds predicted differently" in check_run(pd.Series({"max_abs_log_counts": 5.0, "baseline_spread": 0.2}))
    assert "no sanity check saved" in check_run(pd.Series({"joint_vs_ind_max": 30.0, "joint_effect": 1.0}))
    assert check_run(pd.Series({"joint_vs_ind_max": 1.5, "joint_effect": 2.0})) == ""

    if importlib.util.find_spec("torch") is not None:
        sys.path.insert(0, os.path.join(REPO_ROOT, "pipeline", "encode"))
        try:
            import utils_composite_ism
        finally:
            sys.path.pop(0)
        bad_reduced = {
            "A": {"y_before": {"counts_foldmean": np.full((4, 1), np.nan)}, "y_after": {"counts_foldmean": np.full((4, 1), np.nan)}},
            "B": {"y_before": {"counts_foldmean": np.full((4, 1), np.nan)}, "y_after": {"counts_foldmean": np.full((4, 1), np.nan)}},
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            problems, stats = utils_composite_ism.check_predictions(bad_reduced)
        assert any("not finite" in p for p in problems)
        assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
        assert not np.isnan(stats["baseline_spread"])
