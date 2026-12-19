#!/usr/bin/env python
# coding: utf-8
"""
ENCODE MotifCompendium: merge the composites by their ISM cooperativity, into the final ENCODE MotifCompendium (C6).

After pipeline_encode.py (the ENCODE compendium; its composites and their subunits in --composite-dir) and
pipeline_encode_composite_ism.py (ISM cooperativity per composite and model, in <composite-dir>/ism), as
composite/validate_composite_motifs.ipynb (after the ISM runs):

  1. ISM: each composite's ISM contributions and results, per model, compared with the composite (similarity,
     spacing); each (composite, model) classified as hard, soft or no synergy (a run that meets both the hard and
     the soft criteria is hard), and each composite by its strongest evidence across models. <composite-dir>/html/motifcompendium_encodecluster_composite_ism*.html; with
     --save-all also the ISM evidence (mc/motifcompendium_encodecluster_composite_ism_motifs{_init,}.mc, its metadata TSVs in
     export/) and the classified composites (mc/motifcompendium_encodecluster_composite_ism.mc)
  2. Merge: duplicate composites (centroids, until no pair is similar enough), then the soft and no-synergy composites
     of the same reference clusters; the merged ones reannotated; the no-synergy composites removed.
  3. The encodecluster level (C6): the singles and the merged composites. The allmodelclusters of pipeline_encode.py
     (C5) in no encodecluster are its removed ones and the composites left out (no synergy; no subunits or no ISM
     results). As a
     clustering, each encodecluster has a number (source_cluster) and a C6 MCID, and each C5 allmodelcluster its
     encodecluster's number, or why it has none (<composite-dir>/metadata/motifcompendium_encodecluster_membership.tsv);
     the encodeclusters are named as pipeline_encode.py names its allmodelclusters ({prename}_{counter}). The
     composites left out are the level's removed compendium (--save-all; numbered and with C6 MCIDs after the
     encodeclusters, named by flag type as the combine names its removed allmodelclusters: no-synergy_0, ...).
  4. Exported as an allmodelcluster level, in <composite-dir> (motifcompendium_encodecluster_filtered: .mc, HTML, metadata TSV, MEME;
     with --save-all motifcompendium_encodecluster_removed, the same files; the membership), and (--update-constituents
     now; defer: later, --update-constituents only) added to the levels
     below, which keep their own names and flags: the allmodelclusters (C5) get their encodecluster's number, name
     and filter flag; every atlas level and the motif indexes its name and filter flag; then the motif index of the
     level. Then pipeline_encode_hits.py --level encodecluster.

This stage does not change the ENCODE stage's (pipeline_encode.py) names, MCIDs or flags: it can be rerun on its outputs
(the encodecluster columns it added are replaced).
"""
import os
import sys
import time
import re
import argparse
import logging
import json
import importlib.util

import h5py
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

import MotifCompendium
import MotifCompendium.utils.analysis as utils_analysis
import MotifCompendium.utils.motif as utils_motif
import MotifCompendium.utils.similarity as utils_similarity
import MotifCompendium.utils.config as utils_config


# The ENCODE stage (its configs, paths, export and save_replace): the module pipeline_encode_full.py has loaded, else
# this script's sibling
if "pipeline_encode" in sys.modules:
    pipeline_encode = sys.modules["pipeline_encode"]
else:
    _spec = importlib.util.spec_from_file_location(
        "pipeline_encode", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline_encode.py")
    )
    pipeline_encode = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = pipeline_encode
    _spec.loader.exec_module(pipeline_encode)
configs = pipeline_encode.configs
save_replace = pipeline_encode.save_replace


#### ARGUMENTS ---------------------------------------------------------------
def setup_parser():
    parser = argparse.ArgumentParser(
        description="ENCODE MotifCompendium: merge the composites by their ISM cooperativity, into the final ENCODE MotifCompendium.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Input / output: the ENCODE stage's directory, the composites
    parser.add_argument("-o", "--output-dir", type=str, required=True,
                        help="Output directory of the ENCODE stage (pipeline_encode.py --output-dir), overwritten with the final compendium.")
    parser.add_argument("--composite-dir", type=str, default=None,
                        help="Directory of the composites and their ISM runs (default: 'composite', next to --output-dir).")
    parser.add_argument("--mcid-version", type=str, default="V0", help="ENCODE MCID version.")
    parser.add_argument("--update-constituents", choices=["now", "defer", "only"], default="now",
                        help="This stage's update of the levels below its own (the allmodelclusters, every atlas level and the motif indexes: their encodecluster; the level's motif index). now: by this stage; defer: not (they stay as they were, e.g. until the last level is made: run_pipeline_encode_propagate.sh); only: that update alone, from this stage's saved outputs (nothing else is run).")
    parser.add_argument("--save-all", action="store_true",
                        help="Also save the ISM evidence (motifcompendium_encodecluster_composite_ism_motifs{_init,}.mc, its "
                             "metadata TSVs) and the classified composites (motifcompendium_encodecluster_composite_ism.mc).")
    parser.add_argument("--tfatlas-dir", type=str, required=True,
                        help="Output root of the TF atlas pipeline (pipeline/bpnet/pipeline_bpnet.py).")
    parser.add_argument("--chromatlas-dir", type=str, required=True,
                        help="Output root of the Chromatin atlas pipeline (pipeline/chrombpnet/pipeline_chrombpnet.py).")
    parser.add_argument("--procapatlas-dir", type=str, required=True,
                        help="Output root of the ProCap atlas pipeline (pipeline/procapnet/pipeline_procapnet.py).")

    # Input: Reference databases
    parser.add_argument("--mc-ref-qc", type=str, required=True,
                        help="ENCODE QC reference PFM MotifCompendium object (.mc).")
    parser.add_argument("--mc-ref-direct", type=str, required=True,
                        help="ENCODE QC + in vitro reference PFM MotifCompendium object (.mc).")
    parser.add_argument("--mc-ref-clustered-hr-metadata", type=str, required=True,
                        help="Metadata TSV of the human-readable clustered reference.")
    parser.add_argument("--column-desc-tsv", type=str, required=True,
                        help="TSV describing HTML summary table column names.")

    # Input: initial metadata of each atlas (the ENCODE combine's; accepted, not read by this stage)
    parser.add_argument("--tf-init-metadata", type=str, default=None,
                        help="Initial TF-MoDISco metadata TSV of the TF atlas (not read by this stage).")
    parser.add_argument("--chrom-init-metadata", type=str, default=None,
                        help="Initial TF-MoDISco metadata TSV of the Chromatin atlas (not read by this stage).")
    parser.add_argument("--procap-init-metadata", type=str, default=None,
                        help="Initial TF-MoDISco metadata TSV of the ProCap atlas (not read by this stage).")

    # Compute
    parser.add_argument("-g", "--use-gpu", action="store_true", help="Use GPU for processing.")
    parser.add_argument("-cp", "--max-cpus", type=int, default=1, help="Maximum number of CPUs to use.")
    parser.add_argument("-ch", "--max-chunk", type=int, default=1000,
                        help="Maximum number of motifs to process at a time. Set to -1 for no chunking.")
    parser.add_argument("--unsafe", action="store_false", dest="safe",
                        help="Do not check the validity of the MotifCompendium objects.")
    parser.add_argument("--no-ic", action="store_false", dest="ic",
                        help="Do not scale motifs by information content.")
    parser.add_argument("--fast-plot", action="store_true",
                        help="Reduce the resolution of logo images for faster plotting.")
    parser.add_argument("--export-modisco", action="store_true", help="Also export TF-MoDISco HDF5 files (default: off).")
    parser.add_argument("-t", "--time", action="store_true", help="Print time taken for each step.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print verbose output.")

    return parser.parse_args()


#### DEFAULT OPTIONS ---------------------------------------------------------
def set_default_configs():
    """Bind the ENCODE config classes (configs.PROFILES["ENCODE"]) to module globals, here and in pipeline_encode
    (whose functions this stage calls)."""
    pipeline_encode.set_default_configs()
    for name, cls in configs.PROFILES["ENCODE"].items():
        globals()[name] = cls()


#### FUNCTIONS ---------------------------------------------------------------
def load_reference(path, safe):
    """A reference MotifCompendium: .mc, else a PFM file."""
    if path.endswith(".mc"):
        return MotifCompendium.load(path, safe=safe)
    return MotifCompendium.build_from_pfm(pfm_dict={os.path.splitext(os.path.basename(path))[0]: path}, safe=safe)


def align_columns(mcs):
    """Give each MotifCompendium every column and image of the others (None where absent), for MotifCompendium.combine."""
    columns = list(dict.fromkeys(col for mc in mcs for col in mc.columns()))
    images = list(dict.fromkeys(image for mc in mcs for image in mc.images()))
    for mc in mcs:
        for col in columns:
            if col not in mc.columns():
                mc.metadata[col] = [None] * len(mc)
        for image_col in images:
            if image_col not in mc.images():
                mc.set_images(image_name=image_col, images=[None] * len(mc))


def _combine_order(metadata, group):
    """
    Rows in the order the combine (pipeline_encode.py) sorts its allmodelclusters: by posneg (pos first), then
    num_seqlets, both descending, within each group (group: one key per row, ascending, e.g. single before composite;
    ties keep the given order). A merged composite of both signs (posneg "pos,neg") is with the negative ones, as its
    name ("_neg_").

    Returns:
        order: Row positions - list of int
    """
    keys = pd.DataFrame({
        "group": np.asarray(group),
        "pos": (metadata[MetadataCols.posneg_col].astype(str) == "pos").to_numpy(),
        "num_seqlets": pd.to_numeric(metadata[MetadataCols.num_seqlet_col], errors="coerce").to_numpy(),
        "row": np.arange(len(metadata)),
    })
    keys = keys.sort_values(["group", "pos", "num_seqlets", "row"], ascending=[True, False, False, True],
                            na_position="last")
    return keys["row"].astype(int).tolist()


def _is_true(values):
    """A boolean column as bool (True, "True", 1; missing: False)."""
    return values.map(lambda v: (not pd.isna(v)) and str(v).strip().lower() in ("true", "1", "1.0")).to_numpy(dtype=bool)


def _encodecluster_cols():
    """The columns the propagate (pipeline_encode.export_encodecluster_constituents()) adds to the allmodelclusters (C5):
    their encodecluster's number, name, filter flag and labels (dropped before a rerun of this stage)."""
    return [VisualizeArgs.encodecluster_cluster_col, VisualizeArgs.encodecluster_name_col,
            VisualizeArgs.encodecluster_flag_col, VisualizeArgs.encodecluster_mcid_col,
            VisualizeArgs.encodecluster_flag_type_col, VisualizeArgs.encodecluster_composite_col,
            VisualizeArgs.encodecluster_label_col, VisualizeArgs.encodecluster_label_core_col,
            VisualizeArgs.encodecluster_label_flank_col, VisualizeArgs.encodecluster_label_subflank_col,
            VisualizeArgs.encodecluster_simple_name_col]


def ism_config_mismatch(config_path, composite_row, name, encid):
    """
    Why an ISM run is not of this composite and model (an in-place rerun of the combine can give a name to another
    composite): its config.tsv (pipeline_encode_composite_ism.py) against the composite's name, model, motif strings
    (seqA, seqB) and spacing, as in the composite metadata the ISM stage read (composite_row). None if it matches.
    """
    if not os.path.exists(config_path):
        return "no config.tsv"
    config = pd.read_csv(config_path, sep="\t", keep_default_na=False, na_values=[""]).iloc[0]
    expected = {
        "motif_name": name,
        "ENCID": encid,
        "seqA": composite_row[f"{CompositeArgs.composite_ref_col}_{VisualizeArgs.motif_string_col}0"],
        "seqB": composite_row[f"{CompositeArgs.composite_ref_col}_{VisualizeArgs.motif_string_col}1"],
        "observed_spacing": composite_row[f"{CompositeArgs.composite_ref_col}_spacing"],
    }
    for key, value in expected.items():
        got = config.get(key)
        if key == "observed_spacing":
            both = pd.to_numeric(pd.Series([got, value], dtype=object), errors="coerce")
            same = bool(both.isna().all() or (both.notna().all() and both.iloc[0] == both.iloc[1]))
        else:
            same = str(got) == str(value)
        if not same:
            return f"config.tsv {key} {got!r}, the composite's {value!r}"
    return None


def ism_tri_config_mismatch(config_path, composite_row, name, encid):
    """
    Why a tri ISM run (<run>/CompositeArgs.ism_tri_dir/) is not of this tri-composite and model: its config.tsv
    against the composite's name, model, the three motif strings (seqA, seqB, seqC: core, flank, subflank) and their
    starts (startA, startB, startC), as in the composite metadata the ISM stage read. None if it matches.
    """
    if not os.path.exists(config_path):
        return "no config.tsv"
    config = pd.read_csv(config_path, sep="\t", keep_default_na=False, na_values=[""]).iloc[0]
    expected = {"motif_name": name, "ENCID": encid, "mode": CompositeArgs.ism_tri_run_mode}
    for j, letter in enumerate("ABC"):
        expected[f"seq{letter}"] = composite_row[f"{CompositeArgs.composite_ref_col}_{VisualizeArgs.motif_string_col}{j}"]
        expected[f"start{letter}"] = composite_row[f"{CompositeArgs.composite_ref_col}_start{j}"]
    for key, value in expected.items():
        got = config.get(key)
        if key.startswith("start"):
            both = pd.to_numeric(pd.Series([got, value], dtype=object), errors="coerce")
            same = bool(both.notna().all() and both.iloc[0] == both.iloc[1])
        else:
            same = str(got) == str(value)
        if not same:
            return f"config.tsv {key} {got!r}, the composite's {value!r}"
    return None


def check_corrupted_ism_run(results_row):
    """
    Why an ISM run's predictions fail the sanity check (a GPU that corrupted them silently, with no CUDA error),
    or "" when they pass. max_abs_log_counts and baseline_spread are written by the ISM run and by
    pipeline_encode_composite_ism.py --recompute-pvalues; a run from before them (neither field) is checked by
    its effects, which are differences of log counts (ism_max_abs_effect). Non-finite values (including NaN) in
    saved sanity fields or required summary statistics are flagged as corrupted; joint_vs_ind_med_distance may
    legitimately be NaN (tri runs or sweeps without 20-150 bp spacings).
    """
    reasons = []
    checked = False
    for field_i, bound_i, what_i in (
        ("max_abs_log_counts", CompositeArgs.ism_max_abs_log_counts, "|log counts|"),
        ("baseline_spread", CompositeArgs.ism_max_baseline_spread, "backgrounds predicted differently by"),
    ):
        if field_i not in results_row:
            continue
        checked = True
        value_i = results_row[field_i]
        try:
            fval = float(value_i)
        except (TypeError, ValueError):
            reasons.append(f"{field_i} not finite")
            continue
        if pd.isna(value_i) or not np.isfinite(fval):
            reasons.append(f"{field_i} not finite")
        elif fval > bound_i:
            reasons.append(f"{what_i} {fval:.3g} (> {bound_i:g})")
    for field_i in ("joint_vs_ind_max", "joint_effect", "joint_vs_sum_p_value"):
        if field_i not in results_row:
            continue
        value_i = results_row[field_i]
        try:
            fval = float(value_i)
        except (TypeError, ValueError):
            reasons.append(f"{field_i} not finite")
            continue
        if pd.isna(value_i) or not np.isfinite(fval):
            reasons.append(f"{field_i} not finite")
        elif field_i != "joint_vs_sum_p_value" and not checked and abs(fval) > CompositeArgs.ism_max_abs_effect:
            reasons.append(f"{field_i} {fval:.3g} (> {CompositeArgs.ism_max_abs_effect:g}, "
                           f"no sanity check saved with this run)")
    if "joint_vs_ind_med_distance" in results_row:
        value_i = results_row["joint_vs_ind_med_distance"]
        if value_i is not None and not pd.isna(value_i):
            try:
                fval = float(value_i)
            except (TypeError, ValueError):
                reasons.append("joint_vs_ind_med_distance not finite")
            else:
                if not np.isfinite(fval):
                    reasons.append("joint_vs_ind_med_distance not finite")
                elif not checked and abs(fval) > CompositeArgs.ism_max_abs_effect:
                    reasons.append(f"joint_vs_ind_med_distance {fval:.3g} (> {CompositeArgs.ism_max_abs_effect:g}, "
                                   f"no sanity check saved with this run)")
    return "; ".join(reasons)


def is_tri_composite(row):
    """A tri-composite (identify_composites(): a third subunit placed; the ISM stage runs its tri test)."""
    value = row.get(f"{CompositeArgs.composite_ref_col}_{VisualizeArgs.motif_string_col}2")
    return isinstance(value, str) and value != ""


def demote_tri_to_di(mc, rows):
    """
    Tri-composites (rows: positions) without a passing tri ISM run: di-composites of their core and flank, as their
    di runs (the sweep of that pair) classed them. In place: two subunits; labels (label, readable, direct) their first
    two parts; no subflank or third subunit (composite_reference_*2 and its logo).
    """
    if len(rows) == 0:
        return
    metadata = mc.metadata
    first_two = lambda v: "::".join(str(v).split("::")[:2]) if isinstance(v, str) else v
    cols_none = [LabelCols.label_subflank_col, LabelCols.label_subflank_readable_col] + [
        f"{CompositeArgs.composite_ref_col}_{field}2"
        for field in ("name", "cluster", "score", "alignment_rc", "alignment_h", "start", "end", VisualizeArgs.motif_string_col)]
    for col in [LabelCols.label_col, LabelCols.label_readable_col, LabelCols.direct_label_col] + cols_none + [MetadataCols.num_subunit_col]:
        if col not in metadata:
            continue
        metadata[col] = metadata[col].astype(object)
        position = metadata.columns.get_loc(col)
        for row in rows:
            value = metadata.iat[row, position]
            metadata.iat[row, position] = 2 if col == MetadataCols.num_subunit_col else (None if col in cols_none else first_two(value))
    logo_col = f"{CompositeArgs.composite_ref_col}_logo2"
    if logo_col in mc.images():
        images = list(mc.get_images(logo_col))
        for row in rows:
            images[row] = None
        mc.set_images(image_name=logo_col, images=images)


def rename_relabeled_singles(mc_single):
    """
    C6 singles relabeled by the combine's Bellman step after the combine had named them (pipeline_encode.py,
    assign_mbf_composites(): a low-confidence motif takes the decomposition's label, its readable label too; a demoted
    high or medium confidence composite its own core label, its readable label kept, a composite's "::"; an
    unvalidated one no label, its readable label MetadataCols.name_unknown): those whose readable label is a
    composite's ("::", with a label), or whose prename does not follow their readable label by the combine's naming rule
    ("{label_readable}_{pos|neg}_{confidence}"; a flag type: itself). Each takes its label (none: its readable label,
    e.g. unvalidated) as its readable label and that rule's prename, so its C6 name follows its final label. In place
    (mc_single's metadata); returns how many.
    """
    metadata = mc_single.metadata
    sign_all = np.where(metadata[MetadataCols.posneg_col].to_numpy() == "pos", "pos", "neg")
    confidence_all = metadata[LabelCols.label_conf_col].to_numpy()
    conf_all = np.select([confidence_all == LabelCols.label_confs[i] for i in range(3)], LabelCols.label_confs_simple[:-1],
                         default=LabelCols.label_confs_simple[2])
    rule = lambda labels, signs, confs: np.array(
        [l if l in FilterArgs.filter_flag_types else f"{l}_{s}_{c}" for l, s, c in zip(labels, signs, confs)], dtype=object)
    readable_all = metadata[LabelCols.label_readable_col].astype(str).to_numpy()
    has_label = metadata[LabelCols.label_col].notna().to_numpy() & (metadata[LabelCols.label_col].astype(str) != "").to_numpy()
    stale = ~_is_true(metadata[MetadataCols.composite_col]) & (
        (has_label & (np.char.find(readable_all.astype(str), "::") >= 0))
        | (metadata[MetadataCols.prename_col].astype(str).to_numpy() != rule(readable_all, sign_all, conf_all)))
    if not stale.any():
        return 0
    rows = np.flatnonzero(stale)  # positions
    label = np.where(has_label, metadata[LabelCols.label_col].astype(str).to_numpy(), readable_all)[rows]
    prename = rule(label, sign_all[rows], conf_all[rows])
    for col, values in ((LabelCols.label_readable_col, label), (MetadataCols.prename_col, prename)):
        metadata[col] = metadata[col].astype(object)
        metadata.iloc[rows, metadata.columns.get_loc(col)] = values
    return int(stale.sum())


def check_composite_names(metadata):
    """
    C6's names against its composites: a composite's name and label have "::" (core::flank), a single's neither
    (e.g. analysis/encode/matrix_tf.py and matrix_tissue.py tell composites by "::" in the name). Raises ValueError if not.
    """
    is_composite = _is_true(metadata[MetadataCols.composite_col])
    for col in (MetadataCols.name_col, LabelCols.label_col):
        has = metadata[col].astype(str).str.contains("::", regex=False).to_numpy()
        bad = (is_composite & ~has) | (~is_composite & has)
        if bad.any():
            examples = metadata.loc[bad, [MetadataCols.name_col, LabelCols.label_col, MetadataCols.composite_col]].head(5).to_dict("records")
            raise ValueError(f"C6 {col}: {int((is_composite & ~has).sum())} composites without '::', "
                             f"{int((~is_composite & has).sum())} singles with '::', e.g. {examples}")


def final_encode_compendium(mc_encode, mc_allmodelcluster_filtered, mc_allmodelcluster_removed, mc_encode_composite_nosynergy,
                            mcid_prefix, safe):
    """
    The encodecluster level (C6): the C6 clusters of mc_encode (the singles and the merged composites), ordered as the
    combine orders its allmodelclusters (the singles, then the composites, each by posneg, pos first, then num_seqlets,
    descending: _combine_order()), numbered as a clustering in that order (source_cluster 0..N-1), with C6 MCIDs
    (mcid_prefix + number), named as the
    combine names its allmodelclusters ({prename}_{counter}; simple name: prename). The allmodelclusters of the combine (C5)
    in no encodecluster are its removed ones (mc_allmodelcluster_removed) and its filtered ones left out of C6 (the
    no-synergy composites, else the composites without subunits or ISM results: the level's removed compendium,
    removed_encode_compendium()). A C6 composite
    holds the C5 composites merged into it (their MCIDs: CompositeArgs.duplicate_members_col); a C6 single is its own
    C5 one. The encodecluster columns of an earlier run on the C5 compendia are dropped first.

    Returns:
        (mc_encodecluster (mc_encode, numbered and named), membership (one row per C5 allmodelcluster: its MCID,
         name and source_cluster, and its encodecluster's (VisualizeArgs.encodecluster_*_col) number, MCID,
         name and simple name, or none: flag True, flag type the combine's for its removed ones, no-synergy or
         composite-unannotated for those left out), allmodelclusters left out of C6, by flag type)
    """
    id_col, name_col = MetadataCols.unique_id_col, MetadataCols.name_col
    flag_col, flag_type_col = FilterArgs.filter_flag_col, FilterArgs.filter_flag_type_col
    members_col = CompositeArgs.duplicate_members_col
    encodecluster_cluster_col = VisualizeArgs.encodecluster_cluster_col
    for mc_i in (mc_encode, mc_allmodelcluster_filtered, mc_allmodelcluster_removed):
        mc_i.metadata.drop(columns=_encodecluster_cols(), errors="ignore", inplace=True)

    # Order: the singles (already the combine's order), then the composites, each by posneg, then num_seqlets
    # (none: v1's MotifCompendium refuses an empty list of positions)
    is_composite = mc_encode[MetadataCols.composite_col].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
    # The composite flag (bool) and type: a composite's final ism_class (of its mode's runs, the strongest over its
    # models; a merge keeps the strongest), none for a single
    ism_class = (mc_encode[CompositeArgs.ism_class_col] if CompositeArgs.ism_class_col in mc_encode.columns()
                 else pd.Series([None] * len(mc_encode), dtype=object))
    mc_encode[MetadataCols.composite_col] = is_composite
    mc_encode[CompositeArgs.composite_type_col] = [
        ism_class_i if composite_i and pd.notna(ism_class_i) else None for composite_i, ism_class_i in zip(is_composite, ism_class)]
    # ism_mode: the composite's number of subunits, an integer (2, not 2.0 beside the singles' none)
    if CompositeArgs.ism_mode_col in mc_encode.columns():
        mc_encode[CompositeArgs.ism_mode_col] = pd.Series(
            [int(mode_i) if pd.notna(mode_i) else None for mode_i in mc_encode[CompositeArgs.ism_mode_col]], dtype=object).to_numpy()
    if len(mc_encode):
        mc_encode = mc_encode[_combine_order(mc_encode.metadata, is_composite.astype(int))]

    # C5 allmodelclusters of each C6 one: a composite's are its members' MCIDs; a single is its own C5 allmodelcluster,
    # found by its name (its MCID is the C6 one by now)
    allmodelcluster_filtered_ids = mc_allmodelcluster_filtered[id_col].astype(str)
    allmodelcluster_id_by_name = dict(zip(mc_allmodelcluster_filtered[name_col].astype(str), allmodelcluster_filtered_ids))
    members_values = mc_encode[members_col] if members_col in mc_encode.columns() else pd.Series([None] * len(mc_encode))
    encodecluster_row_by_allmodelcluster_id = {}
    in_two = []  # (C5 allmodelcluster, its first C6 row, its second)
    for row, (name, members) in enumerate(zip(mc_encode[name_col].astype(str), members_values)):
        if pd.notna(members) and str(members).strip():
            allmodelcluster_ids = [allmodelcluster_id.strip() for allmodelcluster_id in str(members).split(",") if allmodelcluster_id.strip()]
        elif name in allmodelcluster_id_by_name:
            allmodelcluster_ids = [allmodelcluster_id_by_name[name]]
        else:
            raise ValueError(f"C6 single {name} (row {row}) is not a filtered allmodelcluster of the combine")
        for allmodelcluster_id in allmodelcluster_ids:
            if allmodelcluster_id in encodecluster_row_by_allmodelcluster_id:
                in_two.append((allmodelcluster_id, encodecluster_row_by_allmodelcluster_id[allmodelcluster_id], row))
            encodecluster_row_by_allmodelcluster_id[allmodelcluster_id] = row
    if in_two:
        allmodelcluster_id, row_a, row_b = in_two[0]
        encodecluster_names = mc_encode[name_col].astype(str).to_numpy()
        raise ValueError(
            f"{len(in_two)} allmodelclusters of the combine are in two C6 allmodelclusters, e.g. {allmodelcluster_id}: rows {row_a} "
            f"({encodecluster_names[row_a]}) and {row_b} ({encodecluster_names[row_b]}). The C6 singles and "
            "composites must come from the same composites (the singles: the filtered allmodelclusters outside the "
            "composites of the ISM analysis)."
        )
    not_filtered = set(encodecluster_row_by_allmodelcluster_id) - set(allmodelcluster_filtered_ids)
    if not_filtered:
        raise ValueError(f"C6 members that are not filtered allmodelclusters of the combine: {sorted(not_filtered)[:5]}")

    # Left out of C6: the no-synergy composites, else the composites without subunits or ISM results
    nosynergy_allmodelcluster_ids = {
        allmodelcluster_id.strip()
        for members in mc_encode_composite_nosynergy[members_col].dropna().astype(str)
        for allmodelcluster_id in members.split(",") if allmodelcluster_id.strip()
    } if members_col in mc_encode_composite_nosynergy.columns() else set()
    left_out_ids = allmodelcluster_filtered_ids[~allmodelcluster_filtered_ids.isin(encodecluster_row_by_allmodelcluster_id)]
    left_out_type = dict(zip(left_out_ids, np.where(
        left_out_ids.isin(nosynergy_allmodelcluster_ids), CompositeArgs.flag_type_no_synergy, CompositeArgs.flag_type_unannotated)))
    num_left_out = {str(k): int(n) for k, n in pd.Series(list(left_out_type.values()), dtype=object).value_counts().items()}
    logging.info(f"Left out of C6: {num_left_out}")

    # As a clustering: the encodeclusters' numbers (source_cluster) and C6 MCIDs
    mc_encode[flag_col] = False
    numbers = np.arange(len(mc_encode))
    mc_encode[ClusterArgs.source_cluster_col] = numbers
    mc_encode[id_col] = [f"{mcid_prefix}{number:08d}" for number in numbers]

    # Names: as the combine names its allmodelclusters (pipeline_encode.py, "Rename: {prename_col}_{counter}")
    mc_encode.metadata[MetadataCols.counter_col] = mc_encode.metadata.dropna(subset=[MetadataCols.prename_col]).groupby(MetadataCols.prename_col).cumcount().reindex(mc_encode.metadata.index, fill_value=0).astype(int)
    mc_encode.metadata[MetadataCols.name_new_col] = mc_encode.metadata[MetadataCols.prename_col] + "_" + mc_encode.metadata[MetadataCols.counter_col].astype(str)
    mc_encode.metadata[name_col] = mc_encode.metadata[MetadataCols.name_new_col]
    mc_encode.metadata.drop(columns=[MetadataCols.name_new_col, MetadataCols.counter_col], axis=1, inplace=True)
    mc_encode[MetadataCols.simple_name_col] = mc_encode[MetadataCols.prename_col]
    if mc_encode[name_col].isna().any() or not mc_encode[name_col].is_unique:
        raise ValueError("Encodecluster names are missing or not unique (prename)")
    check_composite_names(mc_encode.metadata)
    logging.info(f"Encodecluster level: {len(mc_encode)} encodeclusters")

    # Membership table: each C5 allmodelcluster (its MCID, name, source_cluster), with its encodecluster
    # (encodecluster_*), or why it has none
    allmodelcluster_all = pd.concat([
        mc_allmodelcluster_filtered.metadata[[id_col, name_col, ClusterArgs.source_cluster_col]].assign(**{flag_type_col: None}),
        mc_allmodelcluster_removed.metadata[[id_col, name_col, ClusterArgs.source_cluster_col, flag_type_col]],
    ], ignore_index=True)
    allmodelcluster_ids = allmodelcluster_all[id_col].astype(str)
    encodecluster_numbers = pd.array([encodecluster_row_by_allmodelcluster_id.get(allmodelcluster_id) for allmodelcluster_id in allmodelcluster_ids], dtype="Int64")
    in_encodecluster = ~pd.isna(encodecluster_numbers)
    encodecluster_md = mc_encode.metadata
    take = lambda col: [encodecluster_md[col].iloc[int(n)] if pd.notna(n) else None for n in encodecluster_numbers]
    membership = pd.DataFrame({
        id_col: allmodelcluster_ids.to_numpy(),
        name_col: allmodelcluster_all[name_col].to_numpy(),
        ClusterArgs.source_cluster_col: allmodelcluster_all[ClusterArgs.source_cluster_col].to_numpy(),
        encodecluster_cluster_col: encodecluster_numbers,
        VisualizeArgs.encodecluster_mcid_col: take(id_col),
        VisualizeArgs.encodecluster_name_col: take(name_col),
        VisualizeArgs.encodecluster_simple_name_col: take(MetadataCols.simple_name_col),
        VisualizeArgs.encodecluster_flag_col: ~in_encodecluster,
        VisualizeArgs.encodecluster_flag_type_col: [
            None if in_level else left_out_type.get(allmodelcluster_id, flag_type)
            for in_level, allmodelcluster_id, flag_type in zip(in_encodecluster, allmodelcluster_ids, allmodelcluster_all[flag_type_col])],
    })
    return mc_encode, membership, num_left_out


def removed_encode_compendium(mc_encodecluster, membership, mc_allmodelcluster_filtered, mc_encode_composite_nosynergy,
                              mcid_prefix, safe):
    """
    The removed compendium of the encodecluster level (C6): the filtered allmodelclusters of the combine (C5) that
    final_encode_compendium() leaves out (its membership: flag types no-synergy and composite-unannotated), as the
    level's removed clusters: the no-synergy composites as they were merged (the rows of mc_encode_composite_nosynergy
    holding them, with their ISM evidence; their C5 MCIDs in CompositeArgs.duplicate_members_col), then the
    composites without subunits or ISM results (their C5 rows), each by posneg, then num_seqlets, descending
    (_combine_order()).
    As a combine names its removed allmodelclusters: flag_remove True, flag
    type and prename (and simple name) the flag type, name {flag type}_{counter}, confidence flagged; numbered
    (source_cluster) and with C6 MCIDs after the encodeclusters (mc_encodecluster). The membership is not changed
    (the left-out allmodelclusters keep no encodecluster); the label columns stay the composites'.

    Returns:
        mc_encodecluster_removed, or None when no allmodelcluster is left out
    """
    id_col, name_col = MetadataCols.unique_id_col, MetadataCols.name_col
    flag_col, flag_type_col = FilterArgs.filter_flag_col, FilterArgs.filter_flag_type_col
    members_col = CompositeArgs.duplicate_members_col
    no_synergy, unannotated = CompositeArgs.flag_type_no_synergy, CompositeArgs.flag_type_unannotated
    membership_type = membership[VisualizeArgs.encodecluster_flag_type_col]
    left_out = {flag_type: set(membership.loc[(membership_type == flag_type).to_numpy(), id_col].astype(str))
                for flag_type in (no_synergy, unannotated)}

    # The no-synergy composites: the rows holding the left-out no-synergy allmodelclusters
    nosynergy_members = [
        {allmodelcluster_id.strip() for allmodelcluster_id in str(members).split(",") if allmodelcluster_id.strip()}
        if pd.notna(members) else set()
        for members in (mc_encode_composite_nosynergy[members_col] if members_col in mc_encode_composite_nosynergy.columns()
                        else [None] * len(mc_encode_composite_nosynergy))
    ]
    nosynergy_rows = [row for row, members in enumerate(nosynergy_members) if members & left_out[no_synergy]]
    in_level = [(row, sorted(nosynergy_members[row] - left_out[no_synergy])[:3]) for row in nosynergy_rows
                if nosynergy_members[row] - left_out[no_synergy]]
    if in_level:
        raise ValueError(f"{len(in_level)} no-synergy composites hold allmodelclusters that are in an encodecluster, e.g. "
                         f"row {in_level[0][0]}: {in_level[0][1]}")
    held = [allmodelcluster_id for row in nosynergy_rows for allmodelcluster_id in nosynergy_members[row]]
    if len(held) != len(set(held)) or set(held) != left_out[no_synergy]:
        logging.warning(f"Removed encodeclusters: {len(left_out[no_synergy])} left-out no-synergy allmodelclusters, "
                        f"{len(set(held))} in the no-synergy composites ({len(held) - len(set(held))} in two)")

    # The composites without subunits or ISM results: their C5 rows
    unannotated_mask = mc_allmodelcluster_filtered[id_col].astype(str).isin(left_out[unannotated]).to_numpy()
    parts = []
    if nosynergy_rows:
        parts.append((no_synergy, mc_encode_composite_nosynergy[nosynergy_rows]))
    if unannotated_mask.any():
        mc_unannotated = mc_allmodelcluster_filtered[unannotated_mask]
        mc_unannotated[members_col] = mc_unannotated[id_col].astype(str)
        parts.append((unannotated, mc_unannotated))
    if not parts:
        return None

    # One compendium (the columns and images of both)
    columns = list(dict.fromkeys(col for _, mc_i in parts for col in mc_i.columns()))
    images = list(dict.fromkeys(image for _, mc_i in parts for image in mc_i.images()))
    for _, mc_i in parts:
        for col in columns:
            if col not in mc_i.columns():
                mc_i.metadata[col] = [None] * len(mc_i)
        for image_col in images:
            if image_col not in mc_i.images():
                mc_i.set_images(image_name=image_col, images=[None] * len(mc_i))
    flag_types = [flag_type for flag_type, mc_i in parts for _ in range(len(mc_i))]
    mc_removed = MotifCompendium.combine([mc_i for _, mc_i in parts], safe=safe) if len(parts) > 1 else parts[0][1]
    mc_removed.metadata.drop(columns=_encodecluster_cols(), errors="ignore", inplace=True)
    # Order: by flag type (as parts), then posneg, then num_seqlets
    part_of = [k for k, (_, mc_i) in enumerate(parts) for _ in range(len(mc_i))]
    order = _combine_order(mc_removed.metadata, part_of)
    mc_removed = mc_removed[order]
    flag_types = [flag_types[k] for k in order]

    # As the level's removed clusters: flagged, numbered after the encodeclusters, named by their flag type
    mc_removed[flag_col] = True
    mc_removed[flag_type_col] = flag_types
    mc_removed[LabelCols.label_conf_col] = LabelCols.label_confs[-1]
    numbers = np.arange(len(mc_encodecluster), len(mc_encodecluster) + len(mc_removed))
    mc_removed[ClusterArgs.source_cluster_col] = numbers
    mc_removed[id_col] = [f"{mcid_prefix}{number:08d}" for number in numbers]
    mc_removed[MetadataCols.prename_col] = flag_types
    counters = pd.Series(flag_types).groupby(flag_types).cumcount().to_numpy()
    mc_removed[name_col] = [f"{flag_type}_{counter}" for flag_type, counter in zip(flag_types, counters)]
    mc_removed[MetadataCols.simple_name_col] = flag_types
    logging.info(f"Removed encodeclusters: {len(mc_removed)} "
                 f"({dict(pd.Series(flag_types).value_counts())}; {len(set(held))} no-synergy allmodelclusters)")
    return mc_removed


def encodecluster_level(args, cpaths, mc_allmodelcluster, mc_allmodelcluster_filtered, mc_allmodelcluster_removed, mc_encode_composite,
                        mc_encode_composite_nosynergy, unique_id_initial, html_column_desc_dict, log_path):
    """
    The encodecluster level (C6): the merged composites (mc_encode_composite; the no-synergy ones,
    mc_encode_composite_nosynergy, left out) and the combine's other filtered allmodelclusters (the singles), numbered,
    named and exported (final_encode_compendium(), removed_encode_compendium(), export_encodecluster_level()), added to
    the levels below (--update-constituents now), then the args JSON. The end of run_encode_composite(); without
    composites (empty compendia), C6 is the singles.
    """
    # mc_allmodelcluster must be the ENCODE combine's filtered compendium (C5): once the final export has run, mc_allmodelcluster_filtered_path
    # holds the final one, which a new kernel loads as mc_allmodelcluster (and C6 would be built from C6)
    if CompositeArgs.ism_class_col in mc_allmodelcluster.columns():
        raise ValueError(f"mc_allmodelcluster is already a final compendium (it has {CompositeArgs.ism_class_col}): rerun the ENCODE combine first.")

    # ENCODE: Single: the filtered allmodelclusters outside the composites of the ISM analysis (cpaths.mc_composite_path, as
    # loaded under "ISM Cooperativity"), whatever mc_allmodelcluster's composite flags say: resumed after the ISM runs, mc_allmodelcluster may
    # hold other flags than the MBF that selected the composites (e.g. an earlier ENCODE combine's, without the MBF). The
    # composites dropped as errors ("Drop: Errors": core, flank or subflank label "_...") stay out of C6.
    mc_encode_composite_ids = set(MotifCompendium.load(cpaths.mc_composite_path, safe=args.safe)[MetadataCols.unique_id_col].astype(str))
    mc_allmodelcluster_error = (mc_allmodelcluster[MetadataCols.composite_col] == True) & (
        mc_allmodelcluster[LabelCols.label_core_col].astype(str).str.startswith("_") | mc_allmodelcluster[LabelCols.label_flank_col].astype(str).str.startswith("_")
        | (mc_allmodelcluster[LabelCols.label_subflank_col].astype(str).str.startswith("_") if LabelCols.label_subflank_col in mc_allmodelcluster.columns() else False)
    )
    mc_allmodelcluster_single = mc_allmodelcluster[~mc_allmodelcluster[MetadataCols.unique_id_col].astype(str).isin(mc_encode_composite_ids) & ~mc_allmodelcluster_error]
    logging.info(f"C6 singles: {len(mc_allmodelcluster_single)} of {len(mc_allmodelcluster)} filtered allmodelclusters "
                 f"({len(mc_encode_composite_ids)} composites, {int(mc_allmodelcluster_error.sum())} dropped as errors)")
    # Singles relabeled after the combine named them: the combine names its allmodelclusters (prename, from
    # label_readable) before its Bellman step, which relabels its low-confidence motifs and demotes unsupported
    # composites (pipeline_encode.py, assign_mbf_composites()). Such a single is named by its final label
    renamed = rename_relabeled_singles(mc_allmodelcluster_single)
    if renamed:
        logging.info(f"C6 singles relabeled by the combine's Bellman step, renamed by their label: {renamed}")

    # Re-Combine: Full ENCODE MotifCompendium
    mc_encode_columns = list(dict.fromkeys(mc_allmodelcluster_single.columns() + mc_encode_composite.columns()))  # in order: reproducible
    mc_encode_images = list(dict.fromkeys(mc_allmodelcluster_single.images() + mc_encode_composite.images()))

    for mc_encode_i in [mc_allmodelcluster_single, mc_encode_composite]:
        for col in mc_encode_columns:
            if col not in mc_encode_i.columns():
                mc_encode_i.metadata[col] = [None] * len(mc_encode_i)
        for image_col in mc_encode_images:
            if image_col not in mc_encode_i.images():
                mc_encode_i.set_images(image_name=image_col, images=[None] * len(mc_encode_i))

    mc_encode = MotifCompendium.combine(
        [mc_allmodelcluster_single, mc_encode_composite],
        safe=args.safe,
    ) if len(mc_encode_composite) else mc_allmodelcluster_single  # No composites: the singles

    ## Name: MCID
    # MCID
    mc_encode[MetadataCols.unique_id_col] = unique_id_initial + f"_{CompositeArgs.mcid_level}_" + mc_encode.metadata.index.map('{:08d}'.format)

    ### ENCODECLUSTER LEVEL (C6) ------------------------------------------------------------------------------
    # Numbered (as a clustering), with C6 MCIDs, named, with each allmodelcluster of the combine (C5) mapped to its
    # encodecluster (or why it has none)
    logging.info("Encodecluster level (C6)...")
    mc_encodecluster, encodecluster_membership_df, num_left_out = final_encode_compendium(
        mc_encode, mc_allmodelcluster_filtered, mc_allmodelcluster_removed, mc_encode_composite_nosynergy,
        f"{unique_id_initial}_{CompositeArgs.mcid_level}_", safe=args.safe,
    )
    # Its removed compendium (--save-all): the allmodelclusters left out
    mc_encodecluster_removed = removed_encode_compendium(
        mc_encodecluster, encodecluster_membership_df, mc_allmodelcluster_filtered, mc_encode_composite_nosynergy,
        f"{unique_id_initial}_{CompositeArgs.mcid_level}_", safe=args.safe,
    ) if args.save_all else None

    # Stale with a new C6: the motif index of an earlier one (the propagate's, which the hits read: written again by
    # --update-constituents now or only); without --save-all, an earlier run's removed compendium
    stale_paths = [cpaths.metadata_encodecluster_motif_index_path]
    if not args.save_all:
        stale_paths += [cpaths.mc_encodecluster_removed_path, cpaths.html_encodecluster_removed_path,
                        cpaths.metadata_encodecluster_removed_path, cpaths.meme_encodecluster_removed_path]
    for path in stale_paths:
        if os.path.exists(path):
            os.remove(path)
            logging.info(f"Removed (an earlier C6's): {path}")

    # #### Export: the encodecluster level (<composite-dir>); added to the allmodelclusters and every level below
    # (--update-constituents now)
    pipeline_encode.export_encodecluster_level(args, cpaths, mc_encodecluster, encodecluster_membership_df, html_column_desc_dict,
                                               mc_encodecluster_removed=mc_encodecluster_removed)
    if args.update_constituents == "now":
        pipeline_encode.export_encodecluster_constituents(args, cpaths, mc_encodecluster, encodecluster_membership_df)
    else:
        logging.info("The levels below the encodeclusters: not updated (--update-constituents defer; later: --update-constituents only)")

    # Args JSON
    args_record = {
        "parser_args": vars(args),
        "configs": pipeline_encode.collect_configs_snapshot(),
        "composite_dir": cpaths.composite_dir,
        "num_encodecluster": len(mc_encodecluster),
        "num_left_out_of_encodecluster": num_left_out,
        "num_encodecluster_removed": None if mc_encodecluster_removed is None else len(mc_encodecluster_removed),
        "log_path": log_path,
    }
    args_json_path = os.path.join(cpaths.metadata_dir, "args_encodecluster.json")
    os.makedirs(os.path.dirname(args_json_path), exist_ok=True)
    with open(args_json_path, "w") as f:
        json.dump(args_record, f, indent=2, default=str)

    logging.info(f"Completed run: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")


def run_encode_composite(args):
    """ENCODE: merge the composites by their ISM cooperativity, into the final ENCODE MotifCompendium"""

    ### OPTIONS -----------------------------------------------------------------
    # Run log, in <output-dir>/logs/, as in the ENCODE stage
    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir,
        f"log_pipeline_composite_{os.path.basename(os.path.normpath(args.output_dir))}"
        f"_{time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())}.out",
    )
    # force=True: each stage replaces the previous stage's handlers (incl. its log file)
    logging.basicConfig(
        force=True,
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path)]
    )
    logging.info(f'Run started: {time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())}')
    logging.info(f"Writing run log to: {log_path}")

    MotifCompendium.set_compute_options(
        max_chunk=args.max_chunk,
        max_cpus=args.max_cpus,
        use_gpu=args.use_gpu,
        ic_scale=args.ic,
        fast_plotting=args.fast_plot,
    )

    ### PATHS --------------------------------------------------------------------
    paths = pipeline_encode.allmodelcluster_paths(args)
    cpaths = pipeline_encode.composite_paths(getattr(args, "composite_dir", None) or pipeline_encode.default_composite_dir(args.output_dir))
    logging.info(f"Composites: {cpaths.composite_dir}")

    ## Derived identifiers
    unique_id_initial = configs.mcid_root(MetadataCols.unique_id_col, args.mcid_version)
    allmodelcluster_cluster_col = pipeline_encode.allmodelcluster_cluster_col_name()

    ## HTML column descriptions
    html_column_desc_df = pd.read_csv(args.column_desc_tsv, sep="\t", header=0)
    html_column_desc_dict = html_column_desc_df.set_index('column_name')['column_desc'].to_dict()

    ### INPUTS -------------------------------------------------------------------
    # The ENCODE stage's compendium (C5): filtered (the singles and the composites, with their decomposition) and
    # removed allmodelclusters (from its _all compendium: the _removed one is saved with --save-all only)
    logging.info("Loading the ENCODE compendia (pipeline_encode.py)...")
    mc_allmodelcluster = MotifCompendium.load(paths.mc_allmodelcluster_filtered_path, safe=args.safe)
    mc_allmodelcluster_all = MotifCompendium.load(paths.mc_allmodelcluster_path, safe=args.safe)
    mc_allmodelcluster_removed = mc_allmodelcluster_all[mc_allmodelcluster_all[FilterArgs.filter_flag_col].astype(bool).to_numpy()]
    del mc_allmodelcluster_all
    if CompositeArgs.ism_class_col in mc_allmodelcluster.columns():
        raise ValueError(
            f"{paths.mc_allmodelcluster_filtered_path} is already the final compendium of an earlier run of this stage "
            f"({CompositeArgs.ism_class_col}), not the ENCODE stage's: rerun pipeline_encode.py before this stage."
        )
    mc_allmodelcluster_filtered = mc_allmodelcluster

    # References: without multimers, IC-scaled, with their reference cluster and its label
    logging.info("Loading reference motif databases...")
    mc_ref_qc = load_reference(args.mc_ref_qc, args.safe)
    mc_ref_direct = load_reference(args.mc_ref_direct, args.safe)

    mc_ref_qc = mc_ref_qc[~mc_ref_qc[MetadataCols.name_col].str.contains('::')]
    mc_ref_direct = mc_ref_direct[~mc_ref_direct[MetadataCols.name_col].str.contains('::')]

    mc_ref_qc.motifs = utils_motif.ic_scale(mc_ref_qc.motifs)
    mc_ref_direct.motifs = utils_motif.ic_scale(mc_ref_direct.motifs)

    _, mc_ref_qc_cluster_name_dict, mc_ref_qc_cluster_label_dict = pipeline_encode.prepare_composite_reference(
        mc_ref_direct, args.mc_ref_clustered_hr_metadata)
    for mc_ref in (mc_ref_qc, mc_ref_direct):
        mc_ref[CompositeArgs.reference_cluster_col] = mc_ref[MetadataCols.name_col].map(mc_ref_qc_cluster_name_dict)
        mc_ref[LabelCols.label_col] = mc_ref[MetadataCols.name_col].map(mc_ref_qc_cluster_label_dict)

    # Composite, ISM metadata cols
    composite_cols = [
        MetadataCols.name_col,
        MetadataCols.assay_col,
        LabelCols.label_core_col,
        LabelCols.label_core_readable_col,
        LabelCols.label_flank_col,
        LabelCols.label_flank_readable_col,
        LabelCols.label_subflank_col,
        LabelCols.label_subflank_readable_col,
        MetadataCols.num_subunit_col,
        f'{CompositeArgs.composite_ref_col}_spacing',
    ] + [
        col
        for i in range(CompositeArgs.max_submotifs_composite)
        for col in [
            f"{CompositeArgs.composite_ref_col}_name{i}",
            f'{CompositeArgs.composite_ref_col}_cluster{i}',
            f"{CompositeArgs.composite_ref_col}_score{i}",
            f"{CompositeArgs.composite_ref_col}_alignment_rc{i}",
            f"{CompositeArgs.composite_ref_col}_alignment_h{i}",
            f"{CompositeArgs.composite_ref_col}_start{i}",
            f"{CompositeArgs.composite_ref_col}_end{i}",
            f"{CompositeArgs.composite_ref_col}_{VisualizeArgs.motif_string_col}{i}",
        ]
    ]

    ### COMPOSITES (composite/validate_composite_motifs.ipynb, after the ISM runs) -----------------------------
    # Load MotifCompendium: ENCODE composite
    mc_encode_composite = MotifCompendium.load(cpaths.mc_composite_path, safe=args.safe)
    # The ISM evidence and the classified composites: saved with --save-all only, else an earlier run's are deleted
    ism_evidence_paths = (cpaths.mc_composite_ism_motifs_init_path, cpaths.mc_composite_ism_motifs_path, cpaths.mc_composite_ism_path,
                          cpaths.metadata_composite_ism_motifs_path, cpaths.metadata_composite_ism_motifs_agg_path)

    def c5_without_composites(mc_encode_composite_empty):
        """C6 without composites (none, or none with ISM results; the ones there are left out): the singles. The ISM
        outputs of an earlier run (other composites) are deleted."""
        for path in ism_evidence_paths + (cpaths.mc_composite_ism_dedup_path, cpaths.html_composite_ism_path,
                                          cpaths.html_composite_ism_dedup_path):
            if os.path.exists(path):
                os.remove(path)
        encodecluster_level(args, cpaths, mc_allmodelcluster, mc_allmodelcluster_filtered, mc_allmodelcluster_removed, mc_encode_composite_empty,
                            mc_encode_composite_empty, unique_id_initial, html_column_desc_dict, log_path)

    if len(mc_encode_composite) == 0:
        # The combine found no composites (so the ISM stage ran none): no ISM evidence to read, nothing to classify or
        # merge; C6 is the singles
        logging.info("No composites: the ISM cooperativity and the merge are skipped; the encodecluster level (C6) is "
                     "the filtered allmodelclusters")
        c5_without_composites(mc_encode_composite)
        return
    if not args.save_all:
        for path in ism_evidence_paths:
            if os.path.exists(path):
                os.remove(path)
                logging.info(f"Removed (an earlier run's; --save-all saves it): {path}")

    # Metadata: the models (IDs) the composite was found in
    mc_encode_composite[CompositeArgs.num_ids_col] = mc_encode_composite[MetadataCols.id_col].str.split(",").str.len()
    # The models with an ISM result, per composite (its classes' n_encids_* summed): not num_ids, which the merge with
    # the composites would split into num_ids_x, num_ids_y
    num_ism_runs_col = "num_ism_runs"

    # Load metadata
    mc_encode_composite_metadata_df = pd.read_csv(cpaths.metadata_composite_path, sep="\t", header=0)

    # ## Compare optimal spacing vs. original motif

    # Load ISM cooperativity metadata
    mc_encode_composite_metadata_model_df = pd.read_csv(cpaths.metadata_composite_model_path, sep="\t",)

    # Explode MetadataCols.name_col
    mc_encode_composite_metadata_model_explode_df = mc_encode_composite_metadata_model_df.copy()
    mc_encode_composite_metadata_model_explode_df[MetadataCols.name_col] = mc_encode_composite_metadata_model_explode_df[MetadataCols.name_col].str.split(",")
    mc_encode_composite_metadata_model_explode_df = mc_encode_composite_metadata_model_explode_df.explode(MetadataCols.name_col)
    # Runs of the composites only (the combine's compendium; the tables are written with it)
    composite_names = mc_encode_composite[MetadataCols.name_col].astype(str)
    is_composite_run = mc_encode_composite_metadata_model_explode_df[MetadataCols.name_col].astype(str).isin(set(composite_names)).to_numpy()
    if not is_composite_run.all():
        logging.warning(f"{int((~is_composite_run).sum())} (composite, model) rows of {cpaths.metadata_composite_model_path} "
                        f"name no composite of {cpaths.mc_composite_path}, left out: e.g. "
                        f"{mc_encode_composite_metadata_model_explode_df.loc[~is_composite_run, MetadataCols.name_col].tolist()[:3]}")
        mc_encode_composite_metadata_model_explode_df = mc_encode_composite_metadata_model_explode_df[is_composite_run]

    # Record original composite metadata (not over the run's own columns, e.g. its model's assay)
    for composite_metadata_col in composite_cols[1:]:
        if composite_metadata_col in mc_encode_composite_metadata_model_df.columns:
            continue
        if composite_metadata_col not in mc_encode_composite_metadata_df.columns:  # e.g. no subflank (an earlier combine)
            mc_encode_composite_metadata_model_explode_df[composite_metadata_col] = None
            continue
        mc_encode_composite_metadata_model_explode_df[composite_metadata_col] = mc_encode_composite_metadata_model_explode_df[MetadataCols.name_col].map(
            mc_encode_composite_metadata_df.set_index(MetadataCols.name_col)[composite_metadata_col]
        )

    # Record path of contribs_mean.h5, results.tsv: ism_composite_motifs.py writes to
    # cpaths.ism_dir/<name, with "/" -> ".">/<ID>/, so apply the same sanitization here
    mc_encode_composite_metadata_model_explode_df[CompositeArgs.ism_contrib_path_col] = mc_encode_composite_metadata_model_explode_df.apply(
        lambda row: os.path.join(cpaths.ism_dir, row[MetadataCols.name_col].replace("/", "."), row[MetadataCols.id_col], "contribs_mean.h5"),
        axis=1,
    )
    mc_encode_composite_metadata_model_explode_df[CompositeArgs.ism_results_path_col] = mc_encode_composite_metadata_model_explode_df.apply(
        lambda row: os.path.join(cpaths.ism_dir, row[MetadataCols.name_col].replace("/", "."), row[MetadataCols.id_col], "results.tsv"),
        axis=1,
    )

    # Load ISM contributions: each (composite, model)'s di run, and a tri-composite's tri run (<run>/ism_tri_dir/: its
    # discovered arrangement), one row each (ism_mode)
    logging.info("Loading the ISM contributions and results...")
    contrib_motifs = []
    contrib_footprints = []
    mode_di, mode_tri = CompositeArgs.ism_mode_di, CompositeArgs.ism_mode_tri
    ism_scores = {
        CompositeArgs.name_id_col: [],
        MetadataCols.name_col: [],
        CompositeArgs.ism_mode_col: [],
        f'ism_{VisualizeArgs.motif_string_col}_0': [],
        f'ism_{VisualizeArgs.motif_string_col}_1': [],
        f'ism_{VisualizeArgs.motif_string_col}_2': [],
        CompositeArgs.ism_spacing_col: [],
        MetadataCols.id_col: [],
        CompositeArgs.ism_z_score_col: [],
        CompositeArgs.ism_p_value_col: [],
        CompositeArgs.ism_effect_max_col: [],
        CompositeArgs.ism_effect_medium_col: [],
    }

    def corrupted_run(results_row):
        """
        Why an ISM run's predictions fail the sanity check (a GPU that corrupted them silently, with no CUDA error),
        or "" when they pass. max_abs_log_counts and baseline_spread are written by the ISM run and by
        pipeline_encode_composite_ism.py --recompute-pvalues; a run from before them (neither field) is checked by
        its effects, which are differences of log counts (ism_max_abs_effect).
        """
        return check_corrupted_ism_run(results_row)

    unadjusted_runs = []  # ISM runs whose p-value predates the selection-adjusted test
    missing_runs, mismatched_runs = [], []  # Left out: runs without results; runs of another composite (config.tsv)
    corrupted_runs = []  # Left out: runs whose predictions fail the sanity check (a faulty GPU: corrupted_run())
    missing_tri_runs = []  # Tri-composites' tri runs without results (the composite: classed by its di runs)
    run_rows = [
        (row, mode)
        for _, row in mc_encode_composite_metadata_model_explode_df.iterrows()
        for mode in ([mode_di] + ([mode_tri] if is_tri_composite(row) else []))
    ]
    for row, mode_i in run_rows:
        name_i = row[MetadataCols.name_col]
        id_i = row[MetadataCols.id_col]
        name_id_i = f"{name_i}_{id_i}" if mode_i == mode_di else f"{name_i}_{id_i}_{CompositeArgs.ism_tri_run_mode}"
        contrib_path_i = row[CompositeArgs.ism_contrib_path_col]
        results_path_i = row[CompositeArgs.ism_results_path_col]
        if mode_i == mode_tri:
            contrib_path_i = os.path.join(os.path.dirname(contrib_path_i), CompositeArgs.ism_tri_dir, os.path.basename(contrib_path_i))
            results_path_i = os.path.join(os.path.dirname(results_path_i), CompositeArgs.ism_tri_dir, os.path.basename(results_path_i))
        if (os.path.exists(contrib_path_i)) and (os.path.exists(results_path_i)):
            # The run must be of this composite and model
            config_path_i = os.path.join(os.path.dirname(results_path_i), "config.tsv")
            mismatch_i = (ism_config_mismatch(config_path_i, row, name_i, id_i) if mode_i == mode_di
                          else ism_tri_config_mismatch(config_path_i, row, name_i, id_i))
            if mismatch_i:
                mismatched_runs.append(f"{os.path.dirname(results_path_i)}: {mismatch_i}")
                continue

            ## Contributions
            with h5py.File(contrib_path_i, "r") as f:
                contribs_mean = f["data"][:]                  # (100 seqs, 4, 2114), float16

            # Average across seqs
            contributions_mean = contribs_mean.astype(np.float32).mean(axis=0)   # (4, 2114)

            MIDPOINT = 2114 // 2                                                  # 1057
            motif = contributions_mean[:, MIDPOINT - 50 : MIDPOINT + 50]          # (4, 100)

            ## Results
            results_df = pd.read_csv(results_path_i, sep="\t").iloc[0]
            # Predictions a GPU corrupted silently (no CUDA error): left out, as a run without results
            corrupted_i = corrupted_run(results_df)
            if corrupted_i:
                corrupted_runs.append(f"{os.path.dirname(results_path_i)}: {corrupted_i}")
                continue
            if "joint_vs_sum_p_value_method" not in results_df.index:
                unadjusted_runs.append(os.path.dirname(results_path_i))
            p_value = results_df["joint_vs_sum_p_value"]
            effect_max = results_df["joint_vs_ind_max"]
            seqA = results_df["seq1"]
            seqB = results_df["seq2"]
            if mode_i == mode_di:
                best_spacing = int(results_df["best_spacing"])
                seqC = None
                z_score = results_df["max_Z"]
                effect_medium = results_df["joint_vs_ind_med_distance"]
                # Footprint: the arrangement as the ISM stage's multisubstitute placed it, centred as a whole (seqA,
                # the spacing, then seqB; a negative spacing overlaps them)
                start_A = MIDPOINT - (len(seqA) + len(seqB) + best_spacing) // 2
                footprint = contributions_mean[:, start_A : start_A + len(seqA) + best_spacing + len(seqB)]   # (4, len(seqA)+spacing+len(seqB))
            else:
                # Tri: one arrangement, the discovered one (no spacing sweep: no best spacing, z-score or
                # medium-distance effect); its effect the smallest excess of ABC over a pair plus the third
                best_spacing = np.nan
                seqC = results_df["seq3"]
                z_score = np.nan
                effect_medium = np.nan
                # Footprint: the three subunits' span in the window (frame_start, frame_end: the ISM stage's frame)
                frame = [results_df.get(col) for col in ("frame_start", "frame_end")]
                footprint = (contributions_mean[:, int(frame[0]):int(frame[1])] if all(pd.notna(v) for v in frame)
                             else motif)

            # Store
            contrib_motifs.append(motif)
            contrib_footprints.append(footprint)
        
            ism_scores[CompositeArgs.name_id_col].append(name_id_i)
            ism_scores[MetadataCols.name_col].append(name_i)
            ism_scores[CompositeArgs.ism_mode_col].append(mode_i)
            ism_scores[MetadataCols.id_col].append(id_i)

            ism_scores[f'ism_{VisualizeArgs.motif_string_col}_0'].append(seqA)
            ism_scores[f'ism_{VisualizeArgs.motif_string_col}_1'].append(seqB)
            ism_scores[f'ism_{VisualizeArgs.motif_string_col}_2'].append(seqC)
            ism_scores[CompositeArgs.ism_spacing_col].append(best_spacing)
        
            ism_scores[CompositeArgs.ism_z_score_col].append(z_score)
            ism_scores[CompositeArgs.ism_p_value_col].append(p_value)
            ism_scores[CompositeArgs.ism_effect_max_col].append(effect_max)
            ism_scores[CompositeArgs.ism_effect_medium_col].append(effect_medium)
        elif mode_i == mode_tri:
            missing_tri_runs.append(os.path.dirname(results_path_i))
        else:
            missing_runs.append(os.path.dirname(results_path_i))

    # The cooperativity p-values must all be the selection-adjusted ones (utils_ism_stats.py)
    if unadjusted_runs:
        raise RuntimeError(
            f"{len(unadjusted_runs)} ISM runs have the earlier Wilcoxon p-value, not adjusted for the choice of the best "
            f"arrangement (no joint_vs_sum_p_value_method in results.tsv), e.g. {unadjusted_runs[0]}. Recompute them "
            f"from their saved predictions first: python pipeline/encode/pipeline_encode_composite_ism.py "
            f"--recompute-pvalues --ism-dir {os.path.dirname(os.path.dirname(unadjusted_runs[0]))}"
        )

    # Coverage: each composite's (composite, model) runs with ISM results (its di runs)
    num_runs = composite_names.map(mc_encode_composite_metadata_model_explode_df[MetadataCols.name_col].astype(str).value_counts()).fillna(0).astype(int).to_numpy()
    run_names = pd.Series(ism_scores[MetadataCols.name_col], dtype=object).astype(str)
    run_is_di = pd.Series(ism_scores[CompositeArgs.ism_mode_col], dtype=object).eq(mode_di).to_numpy()
    num_runs_done = composite_names.map(run_names[run_is_di].value_counts()).fillna(0).astype(int).to_numpy()
    has_ism = num_runs_done > 0
    logging.info(f"ISM runs with results: {len(contrib_motifs)} of {len(mc_encode_composite_metadata_model_explode_df)}; "
                 f"composites: {int((has_ism & (num_runs_done == num_runs)).sum())} with all their runs, "
                 f"{int((has_ism & (num_runs_done < num_runs)).sum())} with some, {int((~has_ism).sum())} with none")
    if missing_runs:
        logging.warning(f"{len(missing_runs)} ISM runs without results (contribs_mean.h5, results.tsv), left out: e.g. {missing_runs[:3]}")
    if mismatched_runs:
        logging.warning(f"{len(mismatched_runs)} ISM runs not of their composite and model (config.tsv), left out: e.g. {mismatched_runs[:3]}")
    if corrupted_runs:
        corrupted_path = os.path.join(cpaths.export_dir, "motifcompendium_encodecluster_composite_ism_corrupted.tsv")
        pd.DataFrame({"run": [r.split(": ", 1)[0] for r in corrupted_runs],
                      "reason": [r.split(": ", 1)[1] for r in corrupted_runs]}).to_csv(corrupted_path, sep="\t", index=False)
        logging.warning(f"{len(corrupted_runs)} ISM runs whose predictions fail the sanity check (a GPU corrupted them "
                        f"silently), left out as runs without results -> {corrupted_path}: e.g. {corrupted_runs[:3]}")
    if missing_tri_runs:
        logging.warning(f"{len(missing_tri_runs)} tri ISM runs without results (the tri-composite is classed by its di runs): "
                        f"e.g. {missing_tri_runs[:3]}")
    # Composites without ISM results: left out of C6, as the composites without subunits (flag type
    # composite-unannotated: final_encode_compendium())
    if not has_ism.all():
        logging.warning(f"{int((~has_ism).sum())} composites without ISM results, left out of C6 "
                        f"({CompositeArgs.flag_type_unannotated}): e.g. {composite_names[~has_ism].tolist()[:5]}")
        mc_encode_composite = mc_encode_composite[has_ism.tolist()]  # By mask (v1: no empty list of positions)
    if not has_ism.any():
        c5_without_composites(mc_encode_composite)
        return
    # The runs of the composites kept (a tri run of a composite without di results: left out with it)
    kept_names = set(mc_encode_composite[MetadataCols.name_col].astype(str))
    kept_runs = np.flatnonzero(run_names.isin(kept_names).to_numpy())
    if len(kept_runs) < len(run_names):
        contrib_motifs = [contrib_motifs[k] for k in kept_runs]
        contrib_footprints = [contrib_footprints[k] for k in kept_runs]
        ism_scores = {col: [values[k] for k in kept_runs] for col, values in ism_scores.items()}

    # Pad motifs, footprints to same length
    max_motif_len = max(m.shape[1] for m in contrib_motifs)
    max_footprint_len = max(f.shape[1] for f in contrib_footprints)
    for i in range(len(contrib_motifs)):
        motif = contrib_motifs[i]
        footprint = contrib_footprints[i]

        # Pad motif
        if motif.shape[1] < max_motif_len:
            pad_width = max_motif_len - motif.shape[1]
            pad_left = pad_width // 2
            pad_right = pad_width - pad_left
            contrib_motifs[i] = np.pad(motif, ((0, 0), (pad_left, pad_right)), mode='constant', constant_values=0)

        # Pad footprint
        if footprint.shape[1] < max_footprint_len:
            pad_width = max_footprint_len - footprint.shape[1]
            pad_left = pad_width // 2
            pad_right = pad_width - pad_left
            contrib_footprints[i] = np.pad(footprint, ((0, 0), (pad_left, pad_right)), mode='constant', constant_values=0)

    # Stack motifs, footprints (order: N, L, 4)
    contrib_motifs_stacked = np.stack(contrib_motifs, axis=0).transpose(0, 2, 1)   # (N, L, 4)
    contrib_footprints_stacked = np.stack(contrib_footprints, axis=0).transpose(0, 2, 1)   # (N, L, 4)

    # Build DataFrame: ISM scores
    ism_scores_df = pd.DataFrame(ism_scores)

    # Apply Benjamini-Hochberg correction for multiple testing: over the runs with a p-value (a run without one: no
    # adjusted p-value either, so no synergy)
    p_values = pd.to_numeric(ism_scores_df[CompositeArgs.ism_p_value_col], errors="coerce").to_numpy(dtype=float)
    tested = ~np.isnan(p_values)
    p_values_adj = np.full(len(p_values), np.nan)
    if tested.any():
        p_values_adj[tested] = false_discovery_control(p_values[tested], method="bh")
    if not tested.all():
        logging.warning(f"{int((~tested).sum())} ISM runs without a p-value: not adjusted (BH over the other {int(tested.sum())}), "
                        "classified no synergy")
    ism_scores_df[CompositeArgs.ism_p_value_adj_col] = p_values_adj

    # Concatenate ISM scores with metadata, based on MetadataCols.name_col and MetadataCols.id_col
    composite_ism_metadata_df = ism_scores_df.merge(
        mc_encode_composite_metadata_model_explode_df,
        on=[MetadataCols.name_col, MetadataCols.id_col],
        how='left',
    )

    # Build MotifCompendium: ISM contributions
    mc_encode_composite_ism_motifs = MotifCompendium.build(
        motifs=contrib_motifs_stacked,
        metadata=composite_ism_metadata_df,
        safe=args.safe,
    )
    # mc_encode_composite_ism_footprints = MotifCompendium.build(
    #     motifs=contrib_footprints_stacked,
    #     metadata=composite_ism_metadata_df,
    #     safe=args.safe,
    # )

    # Save MotifCompendium: ISM contributions
    if args.save_all:  # the ISM evidence: --save-all
        save_replace(mc_encode_composite_ism_motifs, cpaths.mc_composite_ism_motifs_init_path)
    # mc_encode_composite_ism_footprints.save(mc_encode_composite_ism_footprints_init_path)

    # Calculate similarity: ENCODE composite vs ISM contributions
    mc_encode_composite_motifs_adj = mc_encode_composite.motifs.copy()
    ism_motifs_adj = mc_encode_composite_ism_motifs.motifs.copy()
    # ism_footprints_adj = mc_encode_composite_ism_footprints.motifs.copy()

    max_length = max(mc_encode_composite_motifs_adj.shape[1], ism_motifs_adj.shape[1])
    if mc_encode_composite_motifs_adj.shape[1] < max_length:
        pad = max_length - mc_encode_composite_motifs_adj.shape[1]
        mc_encode_composite_motifs_adj = np.pad(mc_encode_composite_motifs_adj, ((0, 0), (0, pad), (0, 0)))
    if ism_motifs_adj.shape[1] < max_length:
        pad = max_length - ism_motifs_adj.shape[1]
        ism_motifs_adj = np.pad(ism_motifs_adj, ((0, 0), (0, pad), (0, 0)))

    mc_ism_motifs_similarity, mc_ism_motifs_alignment_rc, mc_ism_motifs_alignment_h = utils_similarity.compute_similarities(
        [ism_motifs_adj, mc_encode_composite_motifs_adj],
        [(0, 1)],
    )[0]
    # mc_ism_footprints_similarity, mc_ism_footprints_alignment_rc, mc_ism_footprints_alignment_h = utils_motif.compute_similarities(
    #     [ism_footprints_adj, mc_encode_composite_motifs_adj],
    #     [(0, 1)],
    # )[0]

    # Store similarity score
    mc_encode_composite_ism_idx = mc_encode_composite_ism_motifs[MetadataCols.name_col].map(
        pd.Series(
            np.arange(len(mc_encode_composite.metadata)),
            index=mc_encode_composite.metadata[MetadataCols.name_col],
        )
    ).to_numpy(dtype=int)
    mc_encode_composite_ism_motifs[CompositeArgs.ism_similarity_col] = (
        mc_ism_motifs_similarity[np.arange(len(mc_encode_composite_ism_idx)), mc_encode_composite_ism_idx]
    )
    # mc_encode_composite_ism_footprints[ism_similarity_footprint_col] = (
    #     mc_ism_footprints_similarity[np.arange(len(mc_encode_composite_ism_idx)), mc_encode_composite_ism_idx]
    # )

    # Calculate spacing difference: ENCODE composite vs. ISM contributions
    mc_encode_composite_ism_motifs[CompositeArgs.ism_spacing_diff_col] = abs(
        mc_encode_composite_ism_motifs[CompositeArgs.ism_spacing_col] - mc_encode_composite_ism_motifs[f'{CompositeArgs.composite_ref_col}_spacing']
    )
    # mc_encode_composite_ism_footprints[CompositeArgs.ism_spacing_diff_col] = abs(
    #     mc_encode_composite_ism_footprints[CompositeArgs.ism_spacing_col] - mc_encode_composite_ism_footprints[f'{CompositeArgs.composite_ref_col}_spacing']
    # )

    # Determine identity: ENCODE composite vs. ISM contributions
    mc_encode_composite_ism_motifs[CompositeArgs.ism_identity_col] = (
        (mc_encode_composite_ism_motifs[CompositeArgs.ism_similarity_col] >= CompositeArgs.ism_similarity_threshold) &
        (mc_encode_composite_ism_motifs[CompositeArgs.ism_spacing_diff_col] <= CompositeArgs.ism_spacing_threshold)
    )
    # Tri runs: at the discovered arrangement (no spacing difference); identity by similarity alone
    is_tri_run = (mc_encode_composite_ism_motifs[CompositeArgs.ism_mode_col] == mode_tri).to_numpy()
    if is_tri_run.any():
        mc_encode_composite_ism_motifs.metadata.loc[is_tri_run, CompositeArgs.ism_spacing_diff_col] = np.nan
        mc_encode_composite_ism_motifs.metadata.loc[is_tri_run, CompositeArgs.ism_identity_col] = (
            mc_encode_composite_ism_motifs.metadata.loc[is_tri_run, CompositeArgs.ism_similarity_col] >= CompositeArgs.ism_similarity_threshold)
    # mc_encode_composite_ism_footprints[CompositeArgs.ism_identity_col] = (
    #     (mc_encode_composite_ism_footprints[CompositeArgs.ism_similarity_col] >= CompositeArgs.ism_similarity_threshold) &
    #     (mc_encode_composite_ism_footprints[CompositeArgs.ism_spacing_diff_col] <= CompositeArgs.ism_spacing_threshold)
    # )

    # ## Classify: Hard, soft, no cooperativity

    # ### Classify: one classification per motif per ENCID model

    def classify_syntax(row):
        if row[CompositeArgs.ism_mode_col] == mode_tri:  # One arrangement: hard if significant and large enough
            is_hard = (row[CompositeArgs.ism_p_value_adj_col] < CompositeArgs.p_val_thresh
                       and row[CompositeArgs.ism_effect_max_col] > CompositeArgs.delta_thresh)
            return "hard" if is_hard else "no synergy"
        is_synergistic = row[CompositeArgs.ism_p_value_adj_col] < CompositeArgs.p_val_thresh
        is_hard = is_synergistic and row[CompositeArgs.ism_effect_max_col] > CompositeArgs.delta_thresh and row[CompositeArgs.ism_z_score_col] > CompositeArgs.z_thresh
        if is_hard:  # hard and soft are exclusive: a run that meets both is hard (user, 2026-12-18)
            return "hard"
        is_soft = is_synergistic and row[CompositeArgs.ism_effect_medium_col] > CompositeArgs.delta_thresh
        return "soft" if is_soft else "no synergy"

    # Roll up the per-(motif, ENCID) classification into one call per motif: a
    # composite motif is tested against every ENCID/biosample where both TFs are
    # assayed, so we take the strongest evidence across ENCIDs as representative --
    # cooperativity detected in even one relevant biological context is real
    # evidence of the underlying grammar, even if it isn't significant in every
    # context tested (e.g. TF expression/cofactor availability differs by biosample).
    result_priority = list(CompositeArgs.result_priority)
    result_rank = {r: i for i, r in enumerate(result_priority)}

    # Apply classification
    mc_encode_composite_ism_motifs[CompositeArgs.ism_class_col] = mc_encode_composite_ism_motifs.metadata.apply(classify_syntax, axis=1)
    # mc_encode_composite_ism_footprints[CompositeArgs.ism_class_col] = mc_encode_composite_ism_footprints.metadata.apply(classify_syntax, axis=1)

    # Save MotifCompendium: ISM contributions
    if args.save_all:  # the ISM evidence: --save-all
        save_replace(mc_encode_composite_ism_motifs, cpaths.mc_composite_ism_motifs_path)
    # mc_encode_composite_ism_footprints.save(mc_encode_composite_ism_footprints_path)

    # ### Classify: one classification per motif (aggregate)

    # Apply classification rank
    mc_encode_composite_ism_motifs[CompositeArgs.ism_class_rank_col] = mc_encode_composite_ism_motifs[CompositeArgs.ism_class_col].map(result_rank)

    # Each composite's mode: a tri-composite stays one with a hard tri run in any model, else it is the di-composite of
    # its core and flank (demote_tri_to_di(); its di runs class it, no synergy included). Its class counts, best run
    # and ISM logo: from the runs of its mode
    run_metadata = mc_encode_composite_ism_motifs.metadata
    tri_hard_names = set(run_metadata.loc[(run_metadata[CompositeArgs.ism_mode_col] == mode_tri)
                                          & (run_metadata[CompositeArgs.ism_class_col] == "hard"), MetadataCols.name_col].astype(str))
    composite_mode = run_metadata[MetadataCols.name_col].astype(str).map(lambda name: mode_tri if name in tri_hard_names else mode_di)
    mc_encode_composite_ism_runs = mc_encode_composite_ism_motifs[(run_metadata[CompositeArgs.ism_mode_col] == composite_mode).tolist()]
    tri_names = {str(name) for _, row in mc_encode_composite.metadata.iterrows() if is_tri_composite(row) for name in [row[MetadataCols.name_col]]}
    demoted_rows = [position for position, name in enumerate(mc_encode_composite[MetadataCols.name_col].astype(str))
                    if name in tri_names and name not in tri_hard_names]
    logging.info(f"Tri-composites: {len(tri_names)}, {len(tri_names & tri_hard_names)} with a hard tri run; the other "
                 f"{len(demoted_rows)} are di-composites of their core and flank")
    demote_tri_to_di(mc_encode_composite, demoted_rows)
    # mc_encode_composite_ism_footprints[CompositeArgs.ism_class_rank_col] = mc_encode_composite_ism_footprints[CompositeArgs.ism_class_col].map(result_rank)

    # Count classification per composite motif (across models)
    mc_encode_composite_ism_motifs_class_counts = (
        mc_encode_composite_ism_runs.metadata.groupby(
            [MetadataCols.name_col, CompositeArgs.ism_class_col])[MetadataCols.id_col].nunique()
            .unstack(fill_value=0)
            .reindex(columns=result_priority, fill_value=0)
            .rename(columns=CompositeArgs.result_col_suffix)
            .add_prefix("n_encids_")
    )
    # mc_encode_composite_ism_footprints_class_counts = (
    #     mc_encode_composite_ism_footprints.metadata.groupby(
    #         [MetadataCols.name_col, MetadataCols.id_col]).size()
    #         .unstack(fill_value=0)
    #         .reindex(columns=result_priority, fill_value=0)
    #         .rename(columns=CompositeArgs.result_col_suffix)
    #         .add_prefix("n_encids_")
    # )

    # Metadata
    mc_encode_composite_ism_motifs_class_counts[num_ism_runs_col] = mc_encode_composite_ism_motifs_class_counts.sum(axis=1)
    # mc_encode_composite_ism_footprints_class_counts[CompositeArgs.num_ids_col] = mc_encode_composite_ism_footprints_class_counts.sum(axis=1)

    # Best per composite motif: strongest evidence of cooperativity across all models (class, then adjusted
    # p-value, then the highest z-score, as the merges rank their representative)
    mc_encode_composite_ism_motifs_class_best = (
        mc_encode_composite_ism_runs.metadata.sort_values(
            [MetadataCols.name_col, CompositeArgs.ism_class_rank_col, CompositeArgs.ism_p_value_adj_col, CompositeArgs.ism_z_score_col],
            ascending=[True, True, True, False], kind="stable",
        ).drop_duplicates(MetadataCols.name_col, keep="first").set_index(MetadataCols.name_col)
    )
    # mc_encode_composite_ism_footprints_class_best = (
    #     mc_encode_composite_ism_footprints.metadata.sort_values(
    #         [MetadataCols.name_col, CompositeArgs.ism_class_rank_col, CompositeArgs.ism_p_value_adj_col, CompositeArgs.ism_z_score_col], kind="stable"
    #     ).groupby(MetadataCols.name_col).first()
    # )

    # Best per composite motif: Index
    mc_encode_composite_ism_motifs_best_idx = mc_encode_composite_ism_motifs_class_best[CompositeArgs.name_id_col].map(
        pd.Series(
            np.arange(len(mc_encode_composite_ism_runs.metadata)),
            index=mc_encode_composite_ism_runs[CompositeArgs.name_id_col],
        )
    ).to_numpy(dtype=int)

    # Logos: of the best ISM motif of each composite only (the composites' ISM logos)
    mc_encode_composite_ism_motifs_best = mc_encode_composite_ism_runs[mc_encode_composite_ism_motifs_best_idx.tolist()]
    mc_encode_composite_ism_motifs_best.add_logos(
        motifs=mc_encode_composite_ism_motifs_best.motifs,
        image_name="logo (fwd)",
        trim=VisualizeArgs.html_logo_trim
    )
    mc_encode_composite_ism_motifs_best.add_logos(
        motifs=utils_motif.reverse_complement(mc_encode_composite_ism_motifs_best.motifs),
        image_name="logo (rev)",
        trim=VisualizeArgs.html_logo_trim
    )
    mc_encode_composite_ism_motifs_class_logos = pd.DataFrame({
        CompositeArgs.name_id_col: mc_encode_composite_ism_motifs_class_best[CompositeArgs.name_id_col],
        CompositeArgs.ism_logo_fwd_col: list(mc_encode_composite_ism_motifs_best.get_images("logo (fwd)")),
        CompositeArgs.ism_logo_rev_col: list(mc_encode_composite_ism_motifs_best.get_images("logo (rev)")),
    }).set_index(CompositeArgs.name_id_col)
    del mc_encode_composite_ism_motifs_best

    # Merge counts, best
    mc_encode_composite_ism_motifs_class_metadata = mc_encode_composite_ism_motifs_class_counts.join(
        mc_encode_composite_ism_motifs_class_best[[
            CompositeArgs.name_id_col,
            MetadataCols.id_col,
            CompositeArgs.ism_mode_col,
            f'ism_{VisualizeArgs.motif_string_col}_0',
            f'ism_{VisualizeArgs.motif_string_col}_1',
            f'ism_{VisualizeArgs.motif_string_col}_2',
            CompositeArgs.ism_similarity_col,
            CompositeArgs.ism_spacing_col,
            CompositeArgs.ism_spacing_diff_col,
            CompositeArgs.ism_identity_col,
            CompositeArgs.ism_class_col, 
            CompositeArgs.ism_z_score_col, 
            CompositeArgs.ism_p_value_col, 
            CompositeArgs.ism_p_value_adj_col, 
            CompositeArgs.ism_effect_max_col, 
            CompositeArgs.ism_effect_medium_col
        ]]
    )
    # mc_encode_composite_ism_footprints_class = mc_encode_composite_ism_footprints_class_counts.join(
    #     mc_encode_composite_ism_footprints_class_best[[CompositeArgs.ism_class_col, MetadataCols.id_col, CompositeArgs.ism_z_score_col, CompositeArgs.ism_p_value_col, CompositeArgs.ism_p_value_adj_col, CompositeArgs.ism_effect_max_col, CompositeArgs.ism_effect_medium_col]]
    # )

    # Rename: Best ID
    mc_encode_composite_ism_motifs_class_metadata.rename(columns={
        CompositeArgs.name_id_col: CompositeArgs.ism_name_id_best_col,
        MetadataCols.id_col: CompositeArgs.ism_id_best_col,
    }, inplace=True)
    # mc_encode_composite_ism_footprints_class.rename(columns={MetadataCols.id_col: f'{MetadataCols.id_col}_best'}, inplace=True)

    mc_encode_composite.metadata.rename(columns={
        'ism_best_id': CompositeArgs.ism_id_best_col,
    }, inplace=True)

    # Combine with metadata (use motifs)
    mc_encode_composite.metadata["_motif_row"] = np.arange(len(mc_encode_composite))
    mc_encode_composite.metadata = (
        mc_encode_composite.metadata
        .merge(
            mc_encode_composite_ism_motifs_class_metadata,
            on=MetadataCols.name_col,
            how="left",
            sort=False,
            validate="one_to_one",
        )
        .sort_values("_motif_row", kind="stable")
        .drop(columns="_motif_row")
        .reset_index(drop=True)
    )

    for ism_logo_col in [CompositeArgs.ism_logo_fwd_col, CompositeArgs.ism_logo_rev_col]:
        mc_encode_composite.set_images(
            image_name=ism_logo_col,
            images=mc_encode_composite_ism_motifs_class_logos.loc[mc_encode_composite[CompositeArgs.ism_name_id_best_col]][ism_logo_col].to_list()
        )

    # Sort by name
    mc_encode_composite.sort(
        by=[MetadataCols.name_col],
        ascending=True,
        inplace=True,
    )

    # Save ISM cooperativity metadata
    if args.save_all:  # the ISM evidence: --save-all
        os.makedirs(os.path.dirname(cpaths.metadata_composite_ism_motifs_path), exist_ok=True)
        mc_encode_composite_ism_motifs.metadata.to_csv(cpaths.metadata_composite_ism_motifs_path, sep="\t", index=False)
        os.makedirs(os.path.dirname(cpaths.metadata_composite_ism_motifs_agg_path), exist_ok=True)
        mc_encode_composite_ism_motifs_class_metadata.to_csv(cpaths.metadata_composite_ism_motifs_agg_path, sep="\t", index=True)

    # os.makedirs(os.path.dirname(mc_encode_composite_ism_footprints_metadata_path), exist_ok=True)
    # mc_encode_composite_ism_footprints.metadata.to_csv(mc_encode_composite_ism_footprints_metadata_path, sep="\t", index=False)
    # os.makedirs(os.path.dirname(mc_encode_composite_ism_footprints_metadata_agg_path), exist_ok=True)
    # mc_encode_composite_ism_footprints_class.to_csv(mc_encode_composite_ism_footprints_metadata_agg_path, sep="\t", index=True)

    # HTML summary table: ISM cooperativity
    os.makedirs(os.path.dirname(cpaths.html_composite_ism_path), exist_ok=True)
    mc_encode_composite.summary_table_html(
        html_out=cpaths.html_composite_ism_path,
        columns=[
            html_col for html_col in CompositeArgs.html_columns_composite if html_col in (mc_encode_composite.columns() + mc_encode_composite.images())
        ],
        logo_trimming=VisualizeArgs.html_logo_trim,
        editable=True,
        column_desc_dict=html_column_desc_dict,
    )

    # Save MotifCompendium: ENCODE composite with ISM metadata (--save-all)
    if args.save_all:
        save_replace(mc_encode_composite, cpaths.mc_composite_ism_path)

    # ### Clean up composites

    # Keep copy
    mc_encode_composite_all = mc_encode_composite.copy()

    # #### Merge: Duplicate motifs

    # Initialize duplicate provenance. Rerun the cleanup load cell to start a new merge.
    if MetadataCols.unique_id_col not in mc_encode_composite.metadata:
        raise KeyError(f"{MetadataCols.unique_id_col} is required for duplicate provenance")
    mc_encode_composite.metadata.drop(columns=["duplicate_name", "duplicate_members"], errors="ignore", inplace=True)
    mc_encode_composite[CompositeArgs.duplicate_members_col] = mc_encode_composite[MetadataCols.unique_id_col].astype(str)
    mc_encode_composite[CompositeArgs.duplicate_num_members_col] = 1
    mc_encode_composite[CompositeArgs.duplicate_score_col] = 0.0

    # Each composite's ISM runs: its C5 MCID (as in duplicate_members_col), model (ID) and class rank
    ism_runs = mc_encode_composite_ism_runs.metadata[[MetadataCols.name_col, MetadataCols.id_col, CompositeArgs.ism_class_rank_col]].copy()
    ism_runs["_member"] = ism_runs[MetadataCols.name_col].map(pd.Series(
        mc_encode_composite[MetadataCols.unique_id_col].astype(str).to_numpy(), index=mc_encode_composite[MetadataCols.name_col].to_numpy()))
    # A merged composite's labels: its representative's (comma-joined ones would give C6 names with commas)
    representative_label_cols = {
        MetadataCols.name_col, MetadataCols.prename_col, MetadataCols.simple_name_col, LabelCols.label_col,
        LabelCols.label_readable_col, LabelCols.label_core_col, LabelCols.label_core_readable_col, LabelCols.label_flank_col,
        LabelCols.label_flank_readable_col, LabelCols.label_subflank_col, LabelCols.label_subflank_readable_col,
        LabelCols.direct_label_col, LabelCols.direct_label_core_col,
        LabelCols.direct_label_core_readable_col, LabelCols.label_conf_col,
    }

    def ism_run_counts(members):
        """
        Per merged composite (members: its C5 MCIDs, comma-joined; index: the merged composites), its models with ISM
        results (num_ism_runs) by class (n_encids_*): each model once, at its strongest class across the members (a
        model of two members is not counted twice).
        """
        member_of = members.str.split(",").explode().str.strip()
        runs = pd.DataFrame({"_group": member_of.index, "_member": member_of.to_numpy()}).merge(ism_runs, on="_member")
        strongest = runs.groupby(["_group", MetadataCols.id_col])[CompositeArgs.ism_class_rank_col].min().reset_index()
        strongest[CompositeArgs.ism_class_col] = strongest[CompositeArgs.ism_class_rank_col].map(dict(enumerate(result_priority)))
        counts = (
            strongest.groupby(["_group", CompositeArgs.ism_class_col]).size()
            .unstack(fill_value=0)
            .reindex(index=members.index, columns=result_priority, fill_value=0)
            .rename(columns=CompositeArgs.result_col_suffix)
            .add_prefix("n_encids_")
        )
        counts[num_ism_runs_col] = counts.sum(axis=1)
        return counts

    def comma_union(values):
        """Flatten existing comma lists, retaining each token once in input order."""
        tokens = dict.fromkeys(
            token.strip() for value in values.dropna().astype(str)
            for token in value.split(",") if token.strip()
        )
        return ",".join(tokens) if tokens else None

    def aggregate_composite_memberships(mc, cluster_col, centroid):
        """One representative for composite/ISM fields and the labels (representative_label_cols); union other
        strings, sum counts; num_ids: the union of the IDs; n_encids_*, num_ism_runs: recounted (ism_run_counts()).
        Centroids: weighted as every level's cluster averages (ClusterArgs.average_weight_col)."""
        metadata = mc.metadata.reset_index(drop=True).copy()
        metadata[CompositeArgs.ism_class_rank_col] = metadata[CompositeArgs.ism_class_col].map(result_rank)
        metadata["_representative_position"] = np.arange(len(metadata))
        ranked = metadata.sort_values(
            [cluster_col, CompositeArgs.ism_class_rank_col, CompositeArgs.ism_p_value_adj_col, CompositeArgs.ism_z_score_col,
             "_representative_position"],
            ascending=[True, True, True, False, True], na_position="last", kind="stable",
        )
        best = ranked.drop_duplicates(cluster_col).set_index(cluster_col, drop=False)
        groups = metadata.groupby(cluster_col, sort=True)
        keep = {cluster_col, CompositeArgs.soft_nosynergy_membership_col, MetadataCols.composite_col} | representative_label_cols
        sums = {MetadataCols.num_seqlet_col, MetadataCols.num_hits_col,
                MetadataCols.total_contrib_score_col, MetadataCols.group_total_contrib_score_col, MetadataCols.num_constituents_col}
        for col in metadata:
            if col in keep or col.startswith("ism_") or col.startswith("composite_"):
                continue
            nonnull = metadata[col].dropna()
            if col in sums:
                best[col] = groups[col].sum(min_count=1)
            elif len(nonnull) and nonnull.map(lambda value: isinstance(value, str)).all():
                best[col] = groups[col].agg(comma_union)
        best[CompositeArgs.duplicate_members_col] = groups[CompositeArgs.duplicate_members_col].agg(comma_union)
        best[CompositeArgs.duplicate_num_members_col] = best[CompositeArgs.duplicate_members_col].str.split(",").str.len()
        best[CompositeArgs.duplicate_score_col] = groups[CompositeArgs.duplicate_score_col].max()
        if CompositeArgs.soft_nosynergy_num_members_col in metadata:
            best[CompositeArgs.soft_nosynergy_num_members_col] = groups[CompositeArgs.soft_nosynergy_num_members_col].max()
        # The models: the IDs (unioned above) counted; the ISM runs' classes recounted over the members
        if CompositeArgs.num_ids_col in metadata:
            best[CompositeArgs.num_ids_col] = best[MetadataCols.id_col].map(
                lambda ids: len([i for i in str(ids).split(",") if i.strip()]) if pd.notna(ids) else 0)
        for col, values in ism_run_counts(best[CompositeArgs.duplicate_members_col]).items():
            best[col] = values
        if centroid:
            working = mc.copy()
            working.metadata = metadata
            weight_col = ClusterArgs.average_weight_col if ClusterArgs.average_weight_col in metadata else None
            if weight_col is not None:
                weights = pd.to_numeric(metadata[weight_col], errors="coerce")
                if not (np.isfinite(weights).all() and (weights > 0).all()):
                    weight_col = None
            merged = working.cluster_averages(
                clustering=cluster_col, aggregations=[], weight_col=weight_col,
                compute_quality_stats=False,
            )
            best = best.loc[merged.metadata["source_cluster"].to_numpy()]
        positions = best["_representative_position"].to_numpy(dtype=int).tolist()
        if not centroid:
            merged = mc[positions]
        merged.metadata = best.drop(columns="_representative_position").reset_index(drop=True)
        merged.metadata[ClusterArgs.source_cluster_col] = best[cluster_col].to_numpy()
        if centroid:
            for image_name in mc.images():
                if image_name not in {"logo (fwd)", "logo (rev)"}:
                    images = mc.get_images(image_name)
                    merged.set_images(image_name, [images[i] for i in positions])
        return merged

    def assign_duplicate_memberships(mc):
        """Greedy disjoint pairs, descending similarity, then ascending row positions."""
        i, j = np.where(np.triu(mc.similarity > CompositeArgs.duplicate_sim_threshold, k=1))
        candidates = sorted(zip(mc.similarity[i, j], i, j), key=lambda x: (-x[0], x[1], x[2]))
        membership = np.full(len(mc), -1, dtype=int)
        scores = mc[CompositeArgs.duplicate_score_col].to_numpy(dtype=float).copy()
        next_cluster = 0
        for score, i, j in candidates:
            if membership[i] == -1 and membership[j] == -1:
                membership[[i, j]] = next_cluster
                scores[[i, j]] = np.maximum(scores[[i, j]], score)
                next_cluster += 1
        pair_count = next_cluster
        singletons = np.flatnonzero(membership < 0)
        membership[singletons] = np.arange(next_cluster, next_cluster + len(singletons))
        mc[CompositeArgs.duplicate_cluster_col] = membership
        mc[CompositeArgs.duplicate_score_col] = scores
        return pair_count

    # Steps 1–2: assign duplicate memberships, then aggregate motifs/metadata.
    # Centroids must be recomputed between rounds to decide the next memberships.
    for duplicate_iteration in range(len(mc_encode_composite)):
        pair_count = assign_duplicate_memberships(mc_encode_composite)
        if not pair_count:
            break
        mc_encode_composite = aggregate_composite_memberships(
            mc_encode_composite, CompositeArgs.duplicate_cluster_col, centroid=True
        )
        logging.info(f"Duplicate round {duplicate_iteration + 1}: {pair_count} pairs, "
                     f"{len(mc_encode_composite)} remaining")

    # #### Merge: Soft + No synergy

    # Step 1: assign memberships from the exact ordered reference-cluster tuple (a tri-composite's third too: di and
    # tri composites never merge here; a di-composite's third is "", its tuple shown as the pair)
    mc_encode_composite_all = mc_encode_composite.copy()
    soft_nosynergy_ref_cluster_cols = [
        f"{CompositeArgs.composite_ref_col}_cluster0", f"{CompositeArgs.composite_ref_col}_cluster1",
    ]
    soft_nosynergy_membership = mc_encode_composite_all.metadata.copy()
    eligible = (
        soft_nosynergy_membership[CompositeArgs.ism_class_col].isin(["soft", "no synergy"])
        & soft_nosynergy_membership[soft_nosynergy_ref_cluster_cols].notna().all(axis=1)
    )
    soft_nosynergy_keys = soft_nosynergy_membership.loc[eligible, soft_nosynergy_ref_cluster_cols].copy()
    third_cluster_col = f"{CompositeArgs.composite_ref_col}_cluster2"
    soft_nosynergy_keys[third_cluster_col] = (
        soft_nosynergy_membership.loc[eligible, third_cluster_col].where(
            soft_nosynergy_membership.loc[eligible, third_cluster_col].notna(), "").astype(str)
        if third_cluster_col in soft_nosynergy_membership else "")
    pairs = pd.MultiIndex.from_frame(soft_nosynergy_keys)
    codes, unique_pairs = (
        pd.factorize(pairs, sort=True)
        if len(pairs)
        else (np.array([], dtype=int), [])
    )
    memberships = np.full(len(soft_nosynergy_membership), -1, dtype=int)
    memberships[np.flatnonzero(eligible.to_numpy())] = codes
    singletons = np.flatnonzero(~eligible.to_numpy())
    memberships[singletons] = np.arange(len(unique_pairs), len(unique_pairs) + len(singletons))
    soft_nosynergy_membership[CompositeArgs.soft_nosynergy_membership_col] = pd.Series(
        [None] * len(soft_nosynergy_membership), index=soft_nosynergy_membership.index, dtype=object
    )
    soft_nosynergy_membership.loc[eligible, CompositeArgs.soft_nosynergy_membership_col] = [
        repr(pair[:2] if pair[2] == "" else pair) for pair in pairs
    ]
    soft_nosynergy_membership[CompositeArgs.soft_nosynergy_merge_cluster_col] = memberships
    soft_nosynergy_membership[CompositeArgs.soft_nosynergy_num_members_col] = (
        soft_nosynergy_membership.groupby(CompositeArgs.soft_nosynergy_merge_cluster_col)[MetadataCols.name_col].transform("size")
        .where(eligible, 0)
    )
    mc_encode_composite_all.metadata = soft_nosynergy_membership

    # Step 2: retain each group's best observed motif and aggregate its metadata.
    mc_encode_composite = aggregate_composite_memberships(
        mc_encode_composite_all, CompositeArgs.soft_nosynergy_merge_cluster_col, centroid=False
    )
    logging.info(f"Soft/no-synergy merge: {len(mc_encode_composite_all)} -> {len(mc_encode_composite)}")

    # Step 3: reannotate only groups actually merged by the soft/no-synergy step.
    # The complete result is restored after assigning labels to this subset.
    mc_encode_composite_merged = mc_encode_composite.copy()
    soft_reannotation_mask = mc_encode_composite[CompositeArgs.soft_nosynergy_num_members_col].to_numpy() > 1
    soft_reannotation_idx = np.flatnonzero(soft_reannotation_mask).astype(int)
    # By mask: with no group merged, an empty compendium (v1's MotifCompendium refuses an empty list of positions)
    mc_encode_composite = mc_encode_composite[soft_reannotation_mask.tolist()]
    mc_encode_composite[LabelCols.label_col] = MetadataCols.name_unknown
    # Preserve the inherited flank for direct-label rules; indirect labels are reassigned below.

    ## [General] Label contribclusters
    utils_analysis.assign_label_from_other_compendium(
        assign_to_mc=mc_encode_composite,
        assign_from_mc=mc_ref_qc,
        from_label_col=MetadataCols.name_col,
        save_col_prefix=ReferenceMatchCols.ref_col,
        min_score=MotifMatchArgs.min_composite_score,
        max_submotifs=MotifMatchArgs.max_submotifs,
        label_unsigned=True,
        save_images=True,
        logo_trimming=0,
    )

    ## Annotate: Centroids (Indirect)
    # Map human-readable name
    ref_readable_name_cols = [f'{ReferenceMatchCols.ref_readable_col}_name{i}' for i in range(MotifMatchArgs.max_submotifs)]
    ref_score_cols = [f'{ReferenceMatchCols.ref_col}_score{i}' for i in range(MotifMatchArgs.max_submotifs)]
    # The reference-matching call is intentionally skipped for an empty
    # reannotation subset. Give that empty frame the expected typed columns so
    # the rest of this cell remains a args.safe no-op.
    for i in range(MotifMatchArgs.max_submotifs):
        reference_name_col = f'{ReferenceMatchCols.ref_col}_name{i}'
        reference_score_col = f'{ReferenceMatchCols.ref_col}_score{i}'
        if reference_name_col not in mc_encode_composite.metadata:
            mc_encode_composite[reference_name_col] = pd.Series(
                index=mc_encode_composite.metadata.index, dtype=object
            )
        if reference_score_col not in mc_encode_composite.metadata:
            mc_encode_composite[reference_score_col] = pd.Series(
                index=mc_encode_composite.metadata.index, dtype=float
            )
    reference_name_map = mc_ref_qc_cluster_label_dict if len(mc_encode_composite) else {}
    if DirectTypeArgs.direct_type_col not in mc_encode_composite.metadata:
        mc_encode_composite[DirectTypeArgs.direct_type_col] = pd.Series(
            index=mc_encode_composite.metadata.index, dtype=object
        )
    for i, (ref_readable_name_col, ref_score_col) in enumerate(zip(ref_readable_name_cols, ref_score_cols)):    
        mc_encode_composite[ref_readable_name_col] = mc_encode_composite[f'{ReferenceMatchCols.ref_col}_name{i}'].map(reference_name_map)

    # cateogory: Mask
    mask_direct_allmodelcluster = mc_encode_composite[DirectTypeArgs.direct_type_col].str.contains("|".join(DirectTypeArgs.direct_types[:4]), na=False)
    mask_nondirect_allmodelcluster = ~mask_direct_allmodelcluster
    mask_monomer_allmodelcluster_nondirect = (
        mask_nondirect_allmodelcluster
        & (mc_encode_composite[f'{ReferenceMatchCols.ref_col}_score0'] > MotifMatchArgs.min_single_score)
        & ~(mc_encode_composite[f'{ReferenceMatchCols.ref_col}_score1'] > MotifMatchArgs.min_composite_score)
        & ~(mc_encode_composite[f'{ReferenceMatchCols.ref_col}_score2'] > MotifMatchArgs.min_composite_score)
    )
    mask_dimer_allmodelcluster_nondirect = (
        mask_nondirect_allmodelcluster
        & (mc_encode_composite[f'{ReferenceMatchCols.ref_col}_score0'] > MotifMatchArgs.min_composite_score)
        & (mc_encode_composite[f'{ReferenceMatchCols.ref_col}_score1'] > MotifMatchArgs.min_composite_score)
        & ~(mc_encode_composite[f'{ReferenceMatchCols.ref_col}_score2'] > MotifMatchArgs.min_composite_score)
    )
    mask_trimer_allmodelcluster_nondirect = (
        mask_nondirect_allmodelcluster
        & (mc_encode_composite[f'{ReferenceMatchCols.ref_col}_score0'] > MotifMatchArgs.min_composite_score)
        & (mc_encode_composite[f'{ReferenceMatchCols.ref_col}_score1'] > MotifMatchArgs.min_composite_score)
        & (mc_encode_composite[f'{ReferenceMatchCols.ref_col}_score2'] > MotifMatchArgs.min_composite_score)
    )
    mask_multimer_allmodelcluster_nondirect = (
        mask_dimer_allmodelcluster_nondirect | mask_trimer_allmodelcluster_nondirect
    )
    mask_matched_modelcluster_nondirect = (
        mask_monomer_allmodelcluster_nondirect | mask_dimer_allmodelcluster_nondirect | mask_trimer_allmodelcluster_nondirect
    )

    # Dimer-style notation
    mc_encode_composite.metadata.loc[mask_matched_modelcluster_nondirect, LabelCols.label_core_col] = mc_encode_composite.metadata.loc[mask_matched_modelcluster_nondirect, ref_readable_name_cols[0]]
    mc_encode_composite.metadata.loc[mask_matched_modelcluster_nondirect, LabelCols.label_core_readable_col] = mc_encode_composite.metadata.loc[mask_matched_modelcluster_nondirect, ref_readable_name_cols[0]]
    mc_encode_composite.metadata.loc[mask_dimer_allmodelcluster_nondirect, LabelCols.label_flank_col] = mc_encode_composite.metadata.loc[mask_dimer_allmodelcluster_nondirect, ref_readable_name_cols[1]]
    if mask_trimer_allmodelcluster_nondirect.any():
        # Its first two subunits: the merged groups are di-composites (soft and no-synergy classes come from di runs; a
        # tri-composite is merged only as a di-composite, demote_tri_to_di())
        mc_encode_composite.metadata.loc[mask_trimer_allmodelcluster_nondirect, LabelCols.label_flank_col] = mc_encode_composite.metadata.loc[mask_trimer_allmodelcluster_nondirect, ref_readable_name_cols[1]]
    # mc_encode_composite.metadata.loc[mask_dimer_allmodelcluster_nondirect, num_subunit_col] = 2
    # mc_encode_composite.metadata.loc[mask_trimer_allmodelcluster_nondirect, num_subunit_col] = 3
    # mc_encode_composite.metadata[MetadataCols.composite_col] = mc_encode_composite.metadata[num_subunit_col] > min_composite_subunit

    # # Trimer-style notation
    # mc_encode_composite[ref_readable_name_col] = mc_encode_composite.metadata[
    #     [
    #         f'{ReferenceMatchCols.ref_readable_col}_name{submotif_i}' 
    #         for submotif_i in range(MotifMatchArgs.max_submotifs)
    #     ]
    # ].agg(
    #     lambda x: "::".join(filter(pd.notna, x)), axis=1
    # )

    # Concatenate all unique annotations
    mc_encode_composite[ReferenceMatchCols.ref_name_col] = mc_encode_composite.metadata[
        [f'{ReferenceMatchCols.ref_col}_name{submotif_i}' for submotif_i in range(MotifMatchArgs.max_submotifs)]
    ].agg(
        lambda x: ",".join(name for name in pd.unique(x.dropna().astype(str)) if name),  # Matched rounds only (unmatched: "")
        axis=1
    )

    # Assign new labels
    # Count occurrence: Core TF family (Direct). The *_set columns hold the families sorted, a list (a set's order
    # differs between runs), as pipeline_encode.py's
    mc_encode_composite_all[LabelCols.direct_label_core_readable_col_set] = mc_encode_composite_all[LabelCols.direct_label_core_readable_col].apply(lambda x: sorted(set(re.split(r",|-", x))) if pd.notna(x) else x)
    mc_encode_composite_all_explode_core_readable_direct = mc_encode_composite_all.metadata.explode(LabelCols.direct_label_core_readable_col_set)

    # Count occurrence: Core TF family
    mc_encode_composite_all[LabelCols.label_core_readable_col_set] = mc_encode_composite_all[LabelCols.label_core_readable_col].apply(lambda x: sorted(set(re.split(r",|-", x))) if pd.notna(x) else x)
    mc_encode_composite_all_explode_core_readable = mc_encode_composite_all.metadata.explode(LabelCols.label_core_readable_col_set)

    # Count occurrence: Composite TF family
    mc_encode_composite_all[LabelCols.label_flank_col_set] = mc_encode_composite_all[LabelCols.label_flank_col].apply(lambda x: sorted(set(re.split(r",|-", x))) if pd.notna(x) else x)
    mc_encode_composite_all_explode_flank = mc_encode_composite_all.metadata.explode(LabelCols.label_flank_col_set)

    ## Count occurrences: Create pivot table
    # Core: Direct: Monomer. Metadata concatenation can serialize the
    # composite flag as a string, so normalize it before boolean masking.
    mc_encode_composite_all_is_composite = (
        mc_encode_composite_all_explode_core_readable_direct[MetadataCols.composite_col]
        .astype(str).str.strip().str.lower().isin(['true', '1', '1.0'])
    )
    mc_encode_composite_core_readable_direct_monomer_pivot = pd.pivot_table(
        mc_encode_composite_all_explode_core_readable_direct.loc[~mc_encode_composite_all_is_composite],
        index=CompositeArgs.soft_nosynergy_merge_cluster_col,
        columns=LabelCols.direct_label_core_readable_col_set,
        values=MetadataCols.total_contrib_score_col,
        aggfunc='sum',
        fill_value=0
    )
    mc_encode_composite_core_readable_direct_monomer_pivot = mc_encode_composite_core_readable_direct_monomer_pivot.div(
        mc_encode_composite_core_readable_direct_monomer_pivot.sum(axis=1), axis=0)

    # Core: Direct: All
    mc_encode_composite_core_readable_direct_pivot = pd.pivot_table(
        mc_encode_composite_all_explode_core_readable_direct,
        index=CompositeArgs.soft_nosynergy_merge_cluster_col,
        columns=LabelCols.direct_label_core_readable_col_set,
        values=MetadataCols.total_contrib_score_col,
        aggfunc='sum',
        fill_value=0
    )
    mc_encode_composite_core_readable_direct_pivot = mc_encode_composite_core_readable_direct_pivot.div(
        mc_encode_composite_core_readable_direct_pivot.sum(axis=1), axis=0)

    # Core: All
    mc_encode_composite_core_readable_pivot = pd.pivot_table(
        mc_encode_composite_all_explode_core_readable,
        index=CompositeArgs.soft_nosynergy_merge_cluster_col,
        columns=LabelCols.label_core_readable_col_set,
        values=MetadataCols.total_contrib_score_col,
        aggfunc='sum',
        fill_value=0
    )
    mc_encode_composite_core_readable_pivot = mc_encode_composite_core_readable_pivot.div(
        mc_encode_composite_core_readable_pivot.sum(axis=1), axis=0)

    # Composite
    mc_encode_composite_flank_pivot = pd.pivot_table(
        mc_encode_composite_all_explode_flank,
        index=CompositeArgs.soft_nosynergy_merge_cluster_col,
        columns=LabelCols.label_flank_col_set,
        values=MetadataCols.total_contrib_score_col,
        aggfunc='sum',
        fill_value=0
    )
    mc_encode_composite_flank_pivot = mc_encode_composite_flank_pivot.div(
        mc_encode_composite_flank_pivot.sum(axis=1), axis=0)

    # Assign labels: Functions
    def is_valid(x):
        """Pandas-args.safe validity check"""
        return pd.notna(x) and x != ""


    def assign_direct_label_core(row):
        """Assign label using weighted occurrence from constituents"""
        # Initialize
        direct_label_core = None
        direct_label_core_readable = None
        source_cluster = row[CompositeArgs.soft_nosynergy_merge_cluster_col]

        # 1: Assign Direct TF (if only one Direct TF)
        tf_direct = row[DirectTypeArgs.tf_direct_col]
        tf_family_direct = row[DirectTypeArgs.family_direct_col]
        if is_valid(tf_direct) and ("," not in str(tf_direct)):
            direct_label_core = str(tf_direct).strip()

            if is_valid(tf_family_direct):
                direct_label_core_readable = str(tf_family_direct).strip()
            else:
                direct_label_core_readable = direct_label_core
    
        # 2: Assign Direct Core TF family (if only one Direct TF family)
        direct_label_core_constituents = row[LabelCols.direct_label_core_constit_all_col]
        if (
            pd.isna(direct_label_core_readable)
            and pd.isna(direct_label_core)
            and is_valid(direct_label_core_constituents)
            and ("," not in str(direct_label_core_constituents))
        ):
            direct_label_core = str(direct_label_core_constituents).strip()
            direct_label_core_readable = direct_label_core

        # 3: Assign Direct Core TF family (Direct: monomer only)
        if (
            pd.isna(direct_label_core_readable)
            and pd.isna(direct_label_core)
            and (source_cluster in mc_encode_composite_core_readable_direct_monomer_pivot.index)
        ):
            core_readable_direct_monomer_frac = mc_encode_composite_core_readable_direct_monomer_pivot.loc[source_cluster]

            if core_readable_direct_monomer_frac.sum() > 0:
                for major_family_frac in np.arange(VisualizeArgs.max_major_family_frac, VisualizeArgs.major_family_increment, VisualizeArgs.major_family_increment):
                    major_family_mask = core_readable_direct_monomer_frac >= major_family_frac
                    if major_family_mask.any():
                        direct_label_core = "-".join(
                            core_readable_direct_monomer_frac[major_family_mask]
                            .sort_values(ascending=False)
                            .index[:VisualizeArgs.max_major_family_count]
                        )
                        direct_label_core_readable = direct_label_core
                        break

        # 4: Assign Direct Core TF family (Direct: all)
        if (
            pd.isna(direct_label_core_readable)
            and pd.isna(direct_label_core)
            and (source_cluster in mc_encode_composite_core_readable_direct_pivot.index)
        ):
            core_readable_direct_frac = mc_encode_composite_core_readable_direct_pivot.loc[source_cluster]

            if core_readable_direct_frac.sum() > 0:
                for major_family_frac in np.arange(VisualizeArgs.max_major_family_frac, VisualizeArgs.major_family_increment, VisualizeArgs.major_family_increment):
                    major_family_mask = core_readable_direct_frac >= major_family_frac
                    if major_family_mask.any():
                        direct_label_core = "-".join(
                            core_readable_direct_frac[major_family_mask]
                            .sort_values(ascending=False)
                            .index[:VisualizeArgs.max_major_family_count]
                        )
                        direct_label_core_readable = direct_label_core
                        break

        return direct_label_core, direct_label_core_readable


    def assign_label_core(row):
        # Initialize
        label_core = None
        label_core_readable = None
        source_cluster = row[CompositeArgs.soft_nosynergy_merge_cluster_col]

        # 1: Assign core TF (if only one TF)
        label_core_constituents = row[LabelCols.label_core_constit_all_col]
        if (
            is_valid(label_core_constituents)
            and ("," not in str(label_core_constituents))
        ):
            label_core = str(label_core_constituents).strip()
            label_core_readable = label_core
    
        # 2: Combine core TFs
        if (
            pd.isna(label_core_readable)
            and pd.isna(label_core)
            and (source_cluster in mc_encode_composite_core_readable_pivot.index)
        ):
            label_core_readable_frac = mc_encode_composite_core_readable_pivot.loc[source_cluster]
            if label_core_readable_frac.sum() > 0:
                for major_family_frac in np.arange(VisualizeArgs.max_major_family_frac, VisualizeArgs.major_family_increment, VisualizeArgs.major_family_increment):
                    major_family_mask = label_core_readable_frac >= major_family_frac
                    if major_family_mask.any():
                        label_core = "-".join(
                            label_core_readable_frac[major_family_mask]
                            .sort_values(ascending=False)
                            .index[:VisualizeArgs.max_major_family_count]
                        )
                        label_core_readable = label_core
                        break

        return label_core, label_core_readable


    def assign_label_flank(row):
        # Initialize
        label_flank = None
        source_cluster = row[CompositeArgs.soft_nosynergy_merge_cluster_col]

        # 1: Assign Flank TF (if only one Flank TF)
        label_flank_constituents = row[LabelCols.label_flank_constit_all_col]
        if (
            is_valid(label_flank_constituents)
            and ("," not in str(label_flank_constituents))
        ):
            label_flank = str(label_flank_constituents).strip()

        # 2: Combine composite TF families
        if (
            pd.isna(label_flank)
            and (source_cluster in mc_encode_composite_flank_pivot.index)
        ):
            composite_family_frac = mc_encode_composite_flank_pivot.loc[source_cluster]
            if composite_family_frac.sum() > 0:
                for major_family_frac in np.arange(VisualizeArgs.max_major_family_frac, VisualizeArgs.major_family_increment, VisualizeArgs.major_family_increment):
                    major_family_mask = composite_family_frac >= major_family_frac
                    if major_family_mask.any():
                        label_flank = "-".join(
                            composite_family_frac[major_family_mask]
                            .sort_values(ascending=False)
                            .index[:VisualizeArgs.max_major_family_count]
                        )
                        break

        return label_flank


    def compose_label(row, label_core, flank_fn):
        """Flank and combined label of a core: {core}::{flank} for a composite whose flank resolves, else {core}."""
        if not is_valid(label_core):
            return None, None
        mask_composite = bool(row[MetadataCols.composite_col])
        mask_has_composite = is_valid(row[LabelCols.label_flank_col]) or is_valid(row[LabelCols.label_flank_constit_all_col])  # Centroid or constituent flank
        if mask_composite and mask_has_composite:
            label_flank = flank_fn(row)
            if is_valid(label_flank):
                return label_flank, str(label_core) + "::" + str(label_flank)
            return label_flank, str(label_core)  # Flank unresolved: Core only
        return None, str(label_core)


    def centroid_flank(row):
        """Flank of an annotated centroid: its own, else its constituents'."""
        return row[LabelCols.label_flank_col] if is_valid(row[LabelCols.label_flank_col]) else assign_label_flank(row)


    def assign_labels(row):
        """Direct label (Rule 1) and label (Rules 1-4) of a row, by column: one pass, so every rule reads the row as annotated."""
        label_core = None
        label_core_readable = None
        label_flank = None
        label_combined = None

        ## Rule 1: Direct readable name
        direct_type = row[DirectTypeArgs.direct_type_col]
        if is_valid(direct_type) and any(dt in str(direct_type) for dt in DirectTypeArgs.direct_types[:4]):
            label_core, label_core_readable = assign_direct_label_core(row)
            label_flank, label_combined = compose_label(row, label_core, assign_label_flank)
        direct_labels = {
            LabelCols.direct_label_core_col: label_core,
            LabelCols.direct_label_core_readable_col: label_core_readable,
            LabelCols.direct_label_col: label_combined,
        }

        ## Rule 2: Indirect, with annotated centroid: Use centroid's core (and flank, else constituent flank)
        if (
            pd.isna(label_core)
            and pd.isna(label_combined)
            and is_valid(row[LabelCols.label_core_col])
            and is_valid(row[LabelCols.label_core_readable_col])
        ):
            label_core = str(row[LabelCols.label_core_col])
            label_core_readable = str(row[LabelCols.label_core_readable_col])
            label_flank, label_combined = compose_label(row, label_core, centroid_flank)

        ## Rule 3: Indirect, with annotated constituents: Use constituent's annotations
        if (
            pd.isna(label_core)
            and pd.isna(label_combined)
            and is_valid(row[LabelCols.label_core_constit_all_col])
        ):
            label_core, label_core_readable = assign_label_core(row)
            label_flank, label_combined = compose_label(row, label_core, assign_label_flank)

        ## Rule 4: Unknown
        if pd.isna(label_combined):
            label_core = None
            label_core_readable = None
            label_flank = None
            label_combined = MetadataCols.name_unknown

        return {
            **direct_labels,
            LabelCols.label_core_col: label_core,
            LabelCols.label_core_readable_col: label_core_readable,
            LabelCols.label_flank_col: label_flank,
            LabelCols.label_col: label_combined,
        }

    # Add human-readable labels: Direct (Rule 1) and label (Rules 1-4), in one pass over the same annotated rows
    label_cols = [
        LabelCols.direct_label_core_col, LabelCols.direct_label_core_readable_col, LabelCols.direct_label_col,
        LabelCols.label_core_col, LabelCols.label_core_readable_col, LabelCols.label_flank_col, LabelCols.label_col,
    ]
    labels = pd.DataFrame(
        mc_encode_composite.metadata.apply(assign_labels, axis=1).tolist(),
        index=mc_encode_composite.metadata.index,
        columns=label_cols,
    )
    for col in label_cols:
        mc_encode_composite[col] = labels[col]

    # Restore full result, preserving the rows outside this reannotation subset.
    for col in mc_encode_composite.metadata:
        if col not in mc_encode_composite_merged.metadata:
            mc_encode_composite_merged.metadata[col] = None
        if len(soft_reannotation_idx):
            mc_encode_composite_merged.metadata.loc[soft_reannotation_idx, col] = (
                mc_encode_composite.metadata[col].to_numpy()
            )
    for image_name in mc_encode_composite.images():
        images = (list(mc_encode_composite_merged.get_images(image_name))
                  if image_name in mc_encode_composite_merged.images()
                  else [None] * len(mc_encode_composite_merged))
        for idx, value in zip(soft_reannotation_idx, mc_encode_composite.get_images(image_name)):
            images[idx] = value
        mc_encode_composite_merged.set_images(image_name, images)
    mc_encode_composite = mc_encode_composite_merged

    def assign_direct_composite(
        target_mc,
        direct_reference_mc,
        indirect_reference_mc,
        min_score,
        max_submotifs=1,
        label_unsigned=True,
        save_images=True,
        logo_trimming=True,
        save_col_prefix="match",
    ):
        """Assign a direct core first, then optional residual submotif matches.

        This is local rather than imported from ``pipeline_encode.py`` because that
        pipeline binds a different set of global configuration classes.  The
        implementation uses this notebook's column names and MotifCompendium APIs.
        """
        if not len(target_mc) or not len(direct_reference_mc) or max_submotifs < 1:
            return

        target = target_mc.motifs.copy()
        direct = direct_reference_mc.motifs.copy()
        indirect = indirect_reference_mc.motifs.copy()
        max_length = max(target.shape[1], direct.shape[1], indirect.shape[1])

        def pad(motifs):
            return np.pad(motifs, ((0, 0), (0, max_length - motifs.shape[1]), (0, 0)))

        target, direct, indirect = pad(target), pad(direct), pad(indirect)
        direct_raw, indirect_raw = direct.copy(), indirect.copy()
        if label_unsigned:
            target, direct, indirect = np.abs(target), np.abs(direct), np.abs(indirect)

        ic_scale = utils_config.get_ic_scale()
        if ic_scale:
            target, direct, indirect = (
                utils_motif.ic_scale(target),
                utils_motif.ic_scale(direct),
                utils_motif.ic_scale(indirect),
            )

        def normalize(motifs):
            norms = np.linalg.norm(motifs, axis=(1, 2), keepdims=True)
            return np.divide(motifs, norms, out=np.zeros_like(motifs), where=norms != 0)

        try:
            # Scaled above: the similarities below without IC scaling (restored as it was, finally)
            utils_config.set_ic_scale(False)
            working = normalize(target)
            direct_norm, indirect_norm = normalize(direct), normalize(indirect)
            reference_norm = np.concatenate([direct_norm, indirect_norm], axis=0)
            reference_raw = np.concatenate([direct_raw, indirect_raw], axis=0)
            direct_names = direct_reference_mc[MetadataCols.name_col].tolist()
            reference_names = direct_names + indirect_reference_mc[MetadataCols.name_col].tolist()
            active = np.ones(len(working), dtype=bool)

            for submotif_i in range(max_submotifs):
                candidates = direct_norm if submotif_i == 0 else reference_norm
                candidate_raw = direct_raw if submotif_i == 0 else reference_raw
                candidate_names = direct_names if submotif_i == 0 else reference_names
                if not len(candidates) or not active.any():
                    break
                similarity, alignment_rc, alignment_h = utils_similarity.compute_similarities(
                    [working, candidates], [(0, 1)]
                )[0]
                target_norm = np.linalg.norm(working, axis=(1, 2))[:, None]
                candidate_norm = np.linalg.norm(candidates, axis=(1, 2))[None, :]
                similarity *= target_norm * candidate_norm
                match_idx = similarity.argmax(axis=1)
                match_score = similarity[np.arange(len(working)), match_idx] * np.sqrt(submotif_i + 1)
                active &= match_score >= min_score
                match_score = np.where(active, match_score, 0.0)
                match_motifs = candidate_raw[match_idx].copy()
                match_motifs[~active] = 0
                match_motifs_scaled = candidates[match_idx].copy()  # as matched (IC-scaled if enabled): subtracted below
                match_motifs_scaled[~active] = 0
                match_labels = [candidate_names[idx] if keep else None for idx, keep in zip(match_idx, active)]
                target_mc[f"{save_col_prefix}_score{submotif_i}"] = match_score
                target_mc[f"{save_col_prefix}_name{submotif_i}"] = match_labels
                if save_images:
                    target_mc.add_logos(match_motifs, f"{save_col_prefix}_logo{submotif_i}", logo_trimming)
                if not active.any():
                    break
                working = utils_motif.remove_motif_component(
                    working,
                    match_motifs_scaled,
                    alignment_rc[np.arange(len(working)), match_idx],
                    alignment_h[np.arange(len(working)), match_idx],
                )
                working[~active] = 0
        finally:
            utils_config.set_ic_scale(ic_scale)


    ### Annotate: Best label
    # Rebuild all best-label fields on each run.  This prevents old annotations or
    # image columns from surviving a notebook rerun for rows without a valid label.
    mc_encode_composite.metadata.drop(
        columns=[
            col for col in mc_encode_composite.metadata
            if col.startswith(f"{LabelCols.best_label_ref_col}_")
        ],
        inplace=True,
    )
    existing_best_label_images = [
        image_name for image_name in mc_encode_composite.images()
        if image_name.startswith(f"{LabelCols.best_label_ref_col}_")
    ]
    if existing_best_label_images:
        mc_encode_composite.delete_images(existing_best_label_images)
    for submotif_i in range(CompositeArgs.max_submotifs_composite):
        mc_encode_composite[f"{LabelCols.best_label_ref_col}_name{submotif_i}"] = None
        mc_encode_composite[f"{LabelCols.best_label_ref_col}_score{submotif_i}"] = 0.0

    # Update Core, Core (Direct), Flank
    mc_encode_composite[LabelCols.label_readable_col] = mc_encode_composite[LabelCols.label_col]
    mc_encode_composite[LabelCols.label_core_col] = np.where(
        mc_encode_composite[LabelCols.label_col].str.contains("::", na=False),
        mc_encode_composite[LabelCols.label_col].str.split("::").str[0],
        mc_encode_composite[LabelCols.label_col]
    )
    mc_encode_composite[LabelCols.direct_label_core_col] = np.where(
        mc_encode_composite[DirectTypeArgs.direct_type_col].str.contains("|".join(DirectTypeArgs.direct_types[:4]), na=False),
        np.where(
            mc_encode_composite[LabelCols.label_col].str.contains("::", na=False),
            mc_encode_composite[LabelCols.label_col].str.split("::").str[0],
            mc_encode_composite[LabelCols.label_col]
        ),
        None
    )
    mc_encode_composite[LabelCols.label_flank_col] = np.where(
        mc_encode_composite[LabelCols.label_col].str.contains("::", na=False),
        mc_encode_composite[LabelCols.label_col].str.split("::").str[1],
        None
    )
    # A tri-composite's subflank: the label's third part
    mc_encode_composite[LabelCols.label_subflank_col] = np.where(
        mc_encode_composite[LabelCols.label_col].str.count("::").fillna(0) >= 2,
        mc_encode_composite[LabelCols.label_col].str.split("::").str[2],
        None
    )

    # Each row's best-label columns and images (by position; every value, None included)
    best_label_values = {
        col: mc_encode_composite[col].tolist() for col in mc_encode_composite.columns()
        if col.startswith(f"{LabelCols.best_label_ref_col}_")
    }
    best_label_images = {}
    for motif_row, (_, row) in enumerate(mc_encode_composite.metadata.iterrows()):
        # MotifCompendium: Subset
        mc_encode_composite_i = mc_encode_composite[[motif_row]]
        label_core_i = re.split(r'[-/]', row[LabelCols.label_core_col]) if pd.notna(row[LabelCols.label_core_col]) else []
        direct_label_core_i = re.split(r'[-/]', row[LabelCols.direct_label_core_col]) if pd.notna(row[LabelCols.direct_label_core_col]) else []
        label_flank_i = re.split(r'[-/]', row[LabelCols.label_flank_col]) if pd.notna(row[LabelCols.label_flank_col]) else []
        label_subflank_i = re.split(r'[-/]', row[LabelCols.label_subflank_col]) if pd.notna(row[LabelCols.label_subflank_col]) else []
        composite_i = str(row[MetadataCols.composite_col]).strip().lower() in {"true", "1", "1.0"}
        max_submotifs_i = (3 if label_subflank_i else 2) if composite_i else 1  # A tri-composite: 3

        ## [General] Reference annotations
        # Reference: Subset
        if direct_label_core_i:
            mc_ref_core_i = mc_ref_direct[
                (mc_ref_direct[ReferenceMatchCols.ref_tf_col].isin(direct_label_core_i)) |
                (mc_ref_direct[ReferenceMatchCols.ref_family_col].isin(direct_label_core_i))
            ]
        else:
            mc_ref_core_i = mc_ref_qc[
                (mc_ref_qc[ReferenceMatchCols.ref_tf_col].isin(label_core_i)) |
                (mc_ref_qc[ReferenceMatchCols.ref_family_col].isin(label_core_i))
            ]
        mc_ref_composite_i = mc_ref_qc[
            (mc_ref_qc[ReferenceMatchCols.ref_tf_col].isin(label_flank_i + label_subflank_i)) |
            (mc_ref_qc[ReferenceMatchCols.ref_family_col].isin(label_flank_i + label_subflank_i))
        ]

        # Annotate with name references
        if len(mc_ref_core_i) > 0:
            assign_direct_composite(
                target_mc=mc_encode_composite_i,
                direct_reference_mc=mc_ref_core_i,
                indirect_reference_mc=mc_ref_composite_i,
                save_col_prefix=LabelCols.best_label_ref_col,
                min_score=0,
                max_submotifs=max_submotifs_i if len(mc_ref_composite_i) > 0 else 1,
                label_unsigned=True,
                save_images=True,
                logo_trimming=0,
            )
    
        ## Update: Metadata, Images (the row's best-label ones)
        for col in mc_encode_composite_i.columns():
            if col.startswith(f"{LabelCols.best_label_ref_col}_"):
                best_label_values.setdefault(col, [None] * len(mc_encode_composite))[motif_row] = mc_encode_composite_i[col].iloc[0]
        for image_col in mc_encode_composite_i.images():
            if image_col.startswith(LabelCols.best_label_ref_col):
                best_label_images.setdefault(image_col, [None] * len(mc_encode_composite))[motif_row] = mc_encode_composite_i.get_images(image_col)[0]

    # Apply updates: Metadata, Images
    for col, values in best_label_values.items():
        mc_encode_composite[col] = values
    for image_col, images in best_label_images.items():
        mc_encode_composite.set_images(image_name=image_col, images=images)
    del best_label_values, best_label_images


    ## Set label readable type
    # Filtered
    label_conf_conditions = [
        mc_encode_composite[DirectTypeArgs.direct_type_col].str.contains(DirectTypeArgs.direct_types[0], na=False),  # High: A
        mc_encode_composite[DirectTypeArgs.direct_type_col].str.contains("|".join(DirectTypeArgs.direct_types[1:3]), na=False),  # Medium: B-NZ, B-Z
        ~mc_encode_composite[FilterArgs.filter_flag_col].astype(str).str.lower().isin(["true", "1", "1.0"]), # Low: Not flagged
        mc_encode_composite[FilterArgs.filter_flag_col].astype(str).str.lower().isin(["true", "1", "1.0"]),  # Flagged
    ]
    mc_encode_composite[LabelCols.label_conf_col] = np.select(
        label_conf_conditions,  # High, Medium, low, Flagged
        LabelCols.label_confs, # High, Medium, low, Flagged
        default=LabelCols.label_confs[-1]  # Remaining: Flagged
    )


    ## Simple name: ({+_-})_{prename}_{H_M_L}
    sign = np.where(mc_encode_composite[MetadataCols.posneg_col] == "pos", "pos", "neg")
    conf = np.select([
        mc_encode_composite[LabelCols.label_conf_col] == LabelCols.label_confs[0],
        mc_encode_composite[LabelCols.label_conf_col] == LabelCols.label_confs[1],
        mc_encode_composite[LabelCols.label_conf_col] == LabelCols.label_confs[2],
        ],
        LabelCols.label_confs_simple[:-1],
        default=LabelCols.label_confs_simple[2],
    )

    mc_encode_composite[MetadataCols.prename_col] = np.where(
        ~mc_encode_composite[LabelCols.label_readable_col].isin(FilterArgs.filter_flag_types),
        (mc_encode_composite[LabelCols.label_readable_col]
            + "_" + sign
            + "_" + conf),
        mc_encode_composite[LabelCols.label_readable_col],
    )

    # Simple name = Prename
    mc_encode_composite[MetadataCols.simple_name_col] = mc_encode_composite[MetadataCols.prename_col]

    # Show the final consensus motif in the duplicate-logo column for merged rows.
    duplicate_logo_motifs = np.where(
        (mc_encode_composite.metadata[CompositeArgs.duplicate_num_members_col].to_numpy() > 1)[:, None, None],
        mc_encode_composite.motifs,
        0,
    )
    mc_encode_composite.add_logos(
        motifs=duplicate_logo_motifs,
        image_name=CompositeArgs.duplicate_logo_col,
        trim=VisualizeArgs.html_logo_trim,
    )

    # #### Remove: No synergy

    # Remove: No synergy
    mc_encode_composite_nosynergy = mc_encode_composite[mc_encode_composite[CompositeArgs.ism_class_col] == "no synergy"]
    mc_encode_composite = mc_encode_composite[mc_encode_composite[CompositeArgs.ism_class_col] != "no synergy"]

    # ### Plot

    # HTML summary table: ISM cooperativity
    os.makedirs(os.path.dirname(cpaths.html_composite_ism_dedup_path), exist_ok=True)
    mc_encode_composite.summary_table_html(
        html_out=cpaths.html_composite_ism_dedup_path,
        columns=CompositeArgs.html_columns_composite,
        logo_trimming=VisualizeArgs.html_logo_trim,
        editable=True,
        column_desc_dict=html_column_desc_dict,
    )

    # Save MotifCompendium: ENCODE composite with ISM metadata and merged duplicates
    save_replace(mc_encode_composite, cpaths.mc_composite_ism_dedup_path)

    # ### Re-combine all: ENCODE MotifCompendium (C6)

    encodecluster_level(args, cpaths, mc_allmodelcluster, mc_allmodelcluster_filtered, mc_allmodelcluster_removed, mc_encode_composite,
                        mc_encode_composite_nosynergy, unique_id_initial, html_column_desc_dict, log_path)


#### MAIN ----------------------------------------------------------------------
if __name__ == "__main__":
    args = setup_parser()
    set_default_configs()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    logging.info("ENCODE composites: run started.")

    stage_dir_args = pipeline_encode.atlas_stage_dir_args(args.tfatlas_dir, args.chromatlas_dir, args.procapatlas_dir)
    if args.time:
        start_time = time.time()
    if args.update_constituents == "only":
        pipeline_encode.run_encodecluster_constituents(pipeline_encode.stage_args(args, **stage_dir_args))
    else:
        run_encode_composite(pipeline_encode.stage_args(args, **stage_dir_args))
    if args.time:
        logging.info(f"Time taken: {time.time() - start_time:.2f}s")
    logging.info(f'ENCODE composites: run completed: {time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())}')
