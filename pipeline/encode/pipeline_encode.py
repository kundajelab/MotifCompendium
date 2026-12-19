#!/usr/bin/env python
# coding: utf-8
"""
ENCODE MotifCompendium: combine the TF, Chromatin and ProCap modelclusters into allmodelclusters.

Inputs are the output roots of the three atlas pipelines, each <dir>/{counts,profile,combined}:

  --tfatlas-dir      pipeline/bpnet/pipeline_bpnet.py            (TF atlas)
  --chromatlas-dir   pipeline/chrombpnet/pipeline_chrombpnet.py  (Chromatin atlas)
  --procapatlas-dir  pipeline/procapnet/pipeline_procapnet.py    (ProCap atlas)

The modelclusters are force-clustered (DCC + k-means, recursively) into allmodelclusters, which
are annotated, filtered, decomposed into reference monomers (composites) and exported; the
results are written back into the atlas pipelines' directories. The composites and their
subunits are written to --composite-dir, for the next stages:

  pipeline_encode_composite_ism.py  ISM cooperativity of each composite, per model
  pipeline_encode_composite.py      merge the composites by their cooperativity: the final
                                    ENCODE MotifCompendium, exported again to every level
  pipeline_encode_hits.py           FiNeMo hits indexed and annotated with the final allmodelclusters

pipeline_encode_full.py runs the atlas pipelines and these stages in one process.
"""
# Annotations are lazily evaluated: the helper signatures reference per-atlas
# config classes (configs.MotifFilterArgs) that only exist as profile variants.
from __future__ import annotations

import os
import sys
import time
import re
import argparse
import logging
import json
import dataclasses
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pandas as pd

import MotifCompendium
import MotifCompendium.utils.analysis as utils_analysis
import MotifCompendium.utils.motif as utils_motif
import MotifCompendium.utils.similarity as utils_similarity
import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.composite as utils_composite

import importlib.util
# Configs: this script's own configs.py, imported under a name of its own (not "configs"), so that the
# atlas pipelines can be imported side by side (see pipeline/encode/pipeline_encode_full.py)
_configs_spec = importlib.util.spec_from_file_location(
    "configs_encode", os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs.py")
)
configs = importlib.util.module_from_spec(_configs_spec)
sys.modules[_configs_spec.name] = configs
_configs_spec.loader.exec_module(configs)



#### ARGUMENTS ---------------------------------------------------------------
def setup_parser():
    parser = argparse.ArgumentParser(
        description="ENCODE MotifCompendium: combine the TF, Chromatin and ProCap modelclusters into allmodelclusters.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Output
    parser.add_argument("-o", "--output-dir", type=str, required=True,
                        help="Output directory of the ENCODE combine stage.")
    parser.add_argument("--mcid-version", type=str, default="V0", help="ENCODE MCID version.")
    parser.add_argument("--update-constituents", choices=["now", "defer", "only"], default="now",
                        help="This stage's update of the levels below its own (every atlas level and the motif indexes: their allmodelcluster, final flags and confidence). now: by this stage; defer: not (they stay as they were, e.g. until the last level is made: run_pipeline_encode_propagate.sh); only: that update alone, from this stage's saved outputs (nothing else is run).")
    parser.add_argument("--save-all", action="store_true",
                        help="Also save every level's removed clusters (motifcompendium_*_removed: .mc, HTML, MEME, metadata "
                             "TSV); the _all and _filtered ones are always saved.")

    # Input: the atlas pipelines' output roots, each <dir>/{counts,profile,combined}
    parser.add_argument("--tfatlas-dir", type=str, required=True,
                        help="Output root of the TF atlas pipeline (pipeline/bpnet/pipeline_bpnet.py).")
    parser.add_argument("--chromatlas-dir", type=str, required=True,
                        help="Output root of the Chromatin atlas pipeline (pipeline/chrombpnet/pipeline_chrombpnet.py).")
    parser.add_argument("--procapatlas-dir", type=str, required=True,
                        help="Output root of the ProCap atlas pipeline (pipeline/procapnet/pipeline_procapnet.py).")

    # Output: composites (the inputs of pipeline_encode_composite_ism.py)
    parser.add_argument("--composite-dir", type=str, default=None,
                        help="Output directory of the composites (default: 'composite', next to --output-dir; kept out of "
                             "--output-dir, which a rerun of this stage clears).")
    parser.add_argument("--all-paths-tsv", type=str, default=None,
                        help="(Optional) Model metadata TSV (raw/all_paths.tsv of composite/build_all_paths.py), for the "
                             "model, assay and atlas of each model in the per-model composite metadata.")

    # Input: Reference databases
    parser.add_argument("--mc-ref-qc", type=str, required=True,
                        help="ENCODE QC reference PFM MotifCompendium object (.mc).")
    parser.add_argument("--mc-ref-direct", type=str, required=True,
                        help="ENCODE QC + in vitro reference PFM MotifCompendium object (.mc).")
    parser.add_argument("--mc-ref-clustered-hr-metadata", type=str, required=True,
                        help="Metadata TSV of the human-readable clustered reference.")
    parser.add_argument("--ref-invitro", type=str, required=True,
                        help="Reference in-vitro PFM/MotifCompendium.")
    parser.add_argument("--column-desc-tsv", type=str, required=True,
                        help="TSV describing HTML summary table column names.")

    # Input: initial metadata of each atlas (source annotations, hits annotation)
    parser.add_argument("--tf-init-metadata", type=str, required=True,
                        help="Initial TF-MoDISco metadata TSV of the TF atlas.")
    parser.add_argument("--chrom-init-metadata", type=str, required=True,
                        help="Initial TF-MoDISco metadata TSV of the Chromatin atlas.")
    parser.add_argument("--procap-init-metadata", type=str, required=True,
                        help="Initial TF-MoDISco metadata TSV of the ProCap atlas.")

    # Input: QC (each optional: its QC step is skipped without it), curation, hits annotation
    parser.add_argument("--mc-qc-remove-removed", type=str, default=None,
                        help="(Optional) Removed MotifCompendium object (.mc) from the prior QC-remove run.")
    parser.add_argument("--mc-qc-pass-filtered", type=str, default=None,
                        help="(Optional) Filtered MotifCompendium object (.mc) from the prior QC-pass run.")
    parser.add_argument("--mc-qc-pass-lowq", type=str, default=None,
                        help="(Optional) Low-quality MotifCompendium object (.mc) from the prior QC-pass run.")
    parser.add_argument("--metadata-edited", type=str, default=None,
                        help="(Optional) Manually edited filtered-metadata CSV: this run's C5 metadata, curated (its rows "
                             "are matched by MCID, num_seqlets and motif_string; a sheet of another run is refused).")
    parser.add_argument("--hg38-fasta", type=str, default=None,
                        help="Not used: the hits are annotated by pipeline_encode_hits.py (accepted for existing launchers).")
    parser.add_argument("--gencode-gtf", type=str, default=None,
                        help="Not used: the hits are annotated by pipeline_encode_hits.py (accepted for existing launchers).")

    # Compute
    parser.add_argument("-g", "--use-gpu", action="store_true", help="Use GPU for processing.")
    parser.add_argument("-cp", "--max-cpus", type=int, default=1, help="Maximum number of CPUs to use.")
    parser.add_argument("-ch", "--max-chunk", type=int, default=1000,
                        help="Maximum number of motifs to process at a time. Set to -1 for no chunking.")
    parser.add_argument("--var-chunk", action="store_true",
                        help="Starting from max_chunk, dynamically reduce chunk size based on available memory.")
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
    """Bind the ENCODE config classes (configs.PROFILES["ENCODE"]) to module globals."""
    global MetadataCols, TFAnnotationCols, TissueCols, ReferenceMatchCols, LabelCols
    global MotifMatchArgs, DirectTypeArgs, FilterArgs, MotifFilterArgs
    global ClusterArgs, VisualizeArgs, HitsCols, EncodeCombineArgs, MotifCompendiumArgs, CompositeArgs

    for name, cls in configs.PROFILES["ENCODE"].items():
        globals()[name] = cls()


#### ARG ALIASES -------------------------------------------------------------
# run_encode_combine() reads args.<ref_name>; this CLI exposes the same inputs under the flag
# names of pipeline_encode_full.py. stage_args() mirrors each one onto the reference name.
ARG_ALIASES = {
    "ref_qc":                     "mc_ref_qc",
    "ref_direct":                 "mc_ref_direct",
    "ref_clustered_hr_metadata":  "mc_ref_clustered_hr_metadata",
    "hg38":                       "hg38_fasta",
    "gencode":                    "gencode_gtf",
    "mc_qc_removed":              "mc_qc_remove_removed",
    "mc_qc_passed":               "mc_qc_pass_filtered",
    "mc_qc_lowq":                 "mc_qc_pass_lowq",
}

#### PATHS / PROVENANCE -----------------------------------------------------
def stage_args(args, **overrides):
    """A per-stage args namespace: the shared CLI args plus stage-specific wiring."""
    d = vars(args).copy()
    d.update(overrides)
    # Mirror this CLI's flag names onto the names the confirmed stage bodies expect
    for ref_name, cli_name in ARG_ALIASES.items():
        if d.get(ref_name) is None and cli_name in d:
            d[ref_name] = d[cli_name]
    return Namespace(**d)


def export_modisco_named(mc_export, save_loc):
    """
    utils_analysis.export_compendium_modisco of mc_export by name, with "/" in a name as "." (h5py treats "/" as a path separator; e.g. a
    reference label with one, or the flag type high-GC/AT of runs before 2026-11-25), as the ENCODE combine exports its levels.
    """
    modisco_name_col = "_modisco_name"
    mc_export[modisco_name_col] = mc_export[MetadataCols.name_col].astype(str).str.replace("/", ".", regex=False).to_numpy()
    try:
        utils_analysis.export_compendium_modisco(mc=mc_export, name_col=modisco_name_col, save_loc=save_loc)
    finally:
        mc_export.delete_columns(modisco_name_col)


def collect_configs_snapshot():
    """Snapshot every dataclass in configs.py, exactly as instantiated for this run.

    Nothing in the pipeline mutates the config dataclasses at runtime, so instantiating them
    fresh here reproduces the values the run actually used.
    """
    snapshot = {}
    for config_name in sorted(dir(configs)):
        if config_name.startswith("_"):
            continue
        config_cls = getattr(configs, config_name)
        if not (isinstance(config_cls, type) and dataclasses.is_dataclass(config_cls)):
            continue
        try:
            snapshot[config_name] = dataclasses.asdict(config_cls())
        except Exception as exc:  # keep the dump best-effort rather than failing the run
            snapshot[config_name] = f"<could not serialize: {exc}>"
    return snapshot


def collect_previous_args(upstream_dirs):
    """Load the args.json of each upstream run so provenance chains across pipeline stages.

    Args:
        upstream_dirs: iterable of (label, run_output_dir) pairs. Each run's args.json is
          expected at <run_output_dir>/metadata/args.json.
    """
    previous = {}
    for label, run_dir in upstream_dirs:
        if not run_dir:
            continue
        prev_path = os.path.join(run_dir, "metadata", "args.json")
        if not os.path.exists(prev_path):
            previous[label] = f"<not found: {prev_path}>"
            continue
        try:
            with open(prev_path) as prev_handle:
                previous[label] = json.load(prev_handle)
        except Exception as exc:
            previous[label] = f"<could not read {prev_path}: {exc}>"
    return previous


#### FUNCTIONS ---------------------------------------------------------------
def assign_direct_composite(
    target_mc: MotifCompendium.MotifCompendium,
    direct_reference_mc: MotifCompendium.MotifCompendium,
    indirect_reference_mc: MotifCompendium.MotifCompendium,
    min_score: float,
    max_submotifs: int = 1,
    label_unsigned: bool = True,
    save_images: bool = True,
    logo_trimming: bool | float | int = True,
    save_col_prefix: str = "match",
) -> None:
    # Check arguments
    my_motifs = target_mc.motifs.copy() # (N,)
    direct_reference_motifs = direct_reference_mc.motifs.copy() # (M_1,)
    indirect_reference_motifs = indirect_reference_mc.motifs.copy() # (M_2,)
    # Sign: Use absolute values
    if label_unsigned:
        my_motifs = np.abs(my_motifs)
        direct_reference_motifs = np.abs(direct_reference_motifs)
        indirect_reference_motifs = np.abs(indirect_reference_motifs)
    # Length: Resize motifs to match length (L,)
    max_length = max(my_motifs.shape[1], direct_reference_motifs.shape[1], indirect_reference_motifs.shape[1])
    if my_motifs.shape[1] < max_length:
        my_pad = max_length - my_motifs.shape[1]
        my_motifs = np.pad(my_motifs, ((0, 0), (0, my_pad), (0, 0)))
    if direct_reference_motifs.shape[1] < max_length:
        direct_pad = max_length - direct_reference_motifs.shape[1]
        direct_reference_motifs = np.pad(direct_reference_motifs, ((0, 0), (0, direct_pad), (0, 0)))
    if indirect_reference_motifs.shape[1] < max_length:
        indirect_pad = max_length - indirect_reference_motifs.shape[1]
        indirect_reference_motifs = np.pad(indirect_reference_motifs, ((0, 0), (0, indirect_pad), (0, 0)))

    # Save raw references before IC-scaling and L2 normalization
    direct_reference_motifs_raw = direct_reference_motifs
    indirect_reference_motifs_raw = indirect_reference_motifs

    # Initial: IC-scale (only once)
    if utils_config.get_ic_scale():
        ic_scale = True
        my_motifs = utils_motif.ic_scale(my_motifs)
        direct_reference_motifs = utils_motif.ic_scale(direct_reference_motifs)
        indirect_reference_motifs = utils_motif.ic_scale(indirect_reference_motifs)
        utils_config.set_ic_scale(False)  # Turn off IC scale for rest of function
    else:
        ic_scale = False

    # Restored in the finally below, also when a step raises
    try:
        # Initial: L2 normalize motifs (comparable scales)
        my_motifs_norm = np.linalg.norm(my_motifs, axis=(1, 2), keepdims=True)
        my_motifs = np.divide(my_motifs, my_motifs_norm, where=my_motifs_norm!=0)
    
        direct_reference_motifs_norm = np.linalg.norm(direct_reference_motifs, axis=(1, 2), keepdims=True)
        direct_reference_motifs = np.divide(direct_reference_motifs, direct_reference_motifs_norm,
                  where=direct_reference_motifs_norm!=0)
    
        indirect_reference_motifs_norm = np.linalg.norm(indirect_reference_motifs, axis=(1, 2), keepdims=True)
        indirect_reference_motifs = np.divide(indirect_reference_motifs, indirect_reference_motifs_norm,
                  where=indirect_reference_motifs_norm!=0)

        # Combine direct + indirect reference
        reference_motifs = np.concatenate(
            [direct_reference_motifs, indirect_reference_motifs], axis=0
        )  # (M_1 + M_2, L, 4)
        reference_motifs_raw = np.concatenate(
            [direct_reference_motifs_raw, indirect_reference_motifs_raw], axis=0
        )  # (M_1 + M_2, L, 4)
        reference_metadata_name_list = (
            direct_reference_mc.metadata[MetadataCols.name_col].tolist() + indirect_reference_mc.metadata[MetadataCols.name_col].tolist()
        )

        # Find best match, per iteration
        match_scores = []
        match_labels = []
        match_motifs = []
        match_idxs = []
        match_mask = np.ones((my_motifs.shape[0],), dtype=bool)  # (N,)

        ## Direct match:
        # Compute similarity
        sim, alignment_rc, alignment_h = utils_similarity.compute_similarities(
            [my_motifs, direct_reference_motifs], [(0, 1)]
        )[0]

        # Scale
        my_motifs_norm = np.linalg.norm(my_motifs, axis=(1, 2))[:, np.newaxis]
        direct_reference_motifs_norm = np.linalg.norm(direct_reference_motifs, axis=(1, 2))[np.newaxis, :]
        sim = sim * (my_motifs_norm * direct_reference_motifs_norm)  # unscale L2 norm
    
        # Identify matches, Scale score by i
        match_score = np.max(sim, axis=1) * np.sqrt(1)  # (N,)
        match_idx = np.argmax(sim, axis=1)  # (N,)
        alignment_rc = alignment_rc[
            np.arange(alignment_rc.shape[0]), match_idx
        ]  # (N,)
        alignment_h = alignment_h[
            np.arange(alignment_h.shape[0]), match_idx
        ]  # (N,)
        match_motif = direct_reference_motifs_raw[match_idx]
        match_motif_scaled = direct_reference_motifs[match_idx]  # as matched (IC-scaled if enabled): subtracted below
        # Remove matches below threshold
        match_mask = match_mask & (match_score >= min_score)  # (N,)
        match_score[~match_mask] = 0
        match_idx[~match_mask] = -1
        match_motif[~match_mask] = 0
        match_motif_scaled[~match_mask] = 0
        # Subtract best match
        my_motifs = utils_motif.remove_motif_component(
            my_motifs,
            match_motif_scaled,
            alignment_rc,
            alignment_h,
        )
        # Remove motifs with no match
        my_motifs[~match_mask] = 0
        # Save match information
        match_label = [direct_reference_mc.metadata[MetadataCols.name_col].tolist()[x] if x >= 0 else None for x in match_idx]
        match_motifs.append(match_motif)
        match_scores.append(match_score)
        match_labels.append(match_label)
        match_idxs.append(match_idx)

        ## Composite match:
        for i in range(1, max_submotifs):
            if len(my_motifs) > 0:
                # Compute similarity
                sim, alignment_rc, alignment_h = utils_similarity.compute_similarities(
                    [my_motifs, reference_motifs], [(0, 1)]
                )[0]
                # Unscale L2 norm
                my_motifs_norm = np.linalg.norm(my_motifs, axis=(1, 2))[:, np.newaxis]
                reference_motifs_norm = np.linalg.norm(reference_motifs, axis=(1, 2))[np.newaxis, :]
                sim = sim * (
                    my_motifs_norm * reference_motifs_norm
                )  # (N, M)
            
                # Identify matches, Scale score by i
                match_score = np.max(sim, axis=1) * np.sqrt(i + 1)  # (N,)
                match_idx = np.argmax(sim, axis=1)  # (N,)
                alignment_rc = alignment_rc[
                    np.arange(alignment_rc.shape[0]), match_idx
                ]  # (N,)
                alignment_h = alignment_h[
                    np.arange(alignment_h.shape[0]), match_idx
                ]  # (N,)
                match_motif = reference_motifs_raw[match_idx]  # (N, L, 4)
                match_motif_scaled = reference_motifs[match_idx]  # (N, L, 4), as matched (IC-scaled if enabled): subtracted below
            
                # Remove matches below threshold
                match_mask = match_mask & (match_score >= min_score)  # (N,)
                match_score[~match_mask] = 0  # (N,)
                match_idx[~match_mask] = -1  # (N,)
                match_motif[~match_mask] = 0  # (N, L, 4)
                match_motif_scaled[~match_mask] = 0  # (N, L, 4)
    
                # Subtract best match
                if match_mask.any():
                    my_motifs = utils_motif.remove_motif_component(
                        my_motifs,
                        match_motif_scaled,
                        alignment_rc,
                        alignment_h,
                    )
                    # Remove motifs with no match
                    my_motifs[~match_mask] = 0
                    # Save match information
                    match_label = [reference_metadata_name_list[x] if x >= 0 else None for x in match_idx]
                    match_motifs.append(match_motif)
                    match_scores.append(match_score)
                    match_labels.append(match_label)
                    match_idxs.append(match_idx)
                else:
                    break
            else:
                break
    finally:
        # Restore IC-scale setting
        if ic_scale:
            utils_config.set_ic_scale(True)
    
    # Save match information
    for i in range(len(match_scores)):
        target_mc.metadata[f"{save_col_prefix}_score{i}"] = match_scores[i]  # Save scores
        target_mc.metadata[f"{save_col_prefix}_name{i}"] = match_labels[i]  # Save labels
        # Save logos, matches only
        if save_images:
            # Generate forward logos if not provided
            target_mc.add_logos(
                match_motifs[i], f"{save_col_prefix}_logo{i}", logo_trimming
            )


def aggregate_weighted_avg(mc: MotifCompendium, mc_cluster: MotifCompendium, 
        cluster_col: str, agg_col: str, new_col: str, weight_col: str, ) -> None:
    """
    Aggregate the MotifCompendium object by weighted average.
    
    Args:
        mc (MotifCompendium): The sub MotifCompendium object.
        mc_cluster (MotifCompendium): The cluster averaged MotifCompendium object.
        cluster_col (str): The column name of clusterings.
        agg_col (str): The column name to aggregate.
        new_col (str): The column name to save the new weighted average.
        weight_col (str): The column name to use for weights.
        
    Returns:
        None
    """
    weighted_avgs = []
    for cluster_id in mc_cluster["source_cluster"]:
        mc_subset = mc[mc[cluster_col] == cluster_id]
        if len(mc_subset) == 0:
            weighted_avgs.append(np.nan)
            continue
        
        mask = mc_subset[agg_col].notna()
        if not mask.any():
            weighted_avgs.append(np.nan)
            continue
        
        values = mc_subset.metadata.loc[mask, agg_col]
        weights = mc_subset.metadata.loc[mask, weight_col]
        weighted_avg = (values * weights).sum() / weights.sum()
        weighted_avgs.append(weighted_avg)
    
    mc_cluster[new_col] = weighted_avgs


def apply_filter_threshold(
    mc: MotifCompendium,
    flag_col: str,
    flag_type_col: str,
    metric: str,
    operation: str,
    threshold: int | float | bool | str | list | set | tuple,
    invert: bool = False,
    override: bool = False,
    flag_type: str | None = None,
) -> None:
    """
    Apply a filter threshold to the MotifCompendium object.
    
    Args:
        mc (MotifCompendium): The MotifCompendium object.
        flag_col (str): The column name to use for the filter flag.
        flag_type_col (str): The column name to use for the flag type.
        metric (str): The metric to use for the filter.
        operation (str): The operation to use for the filter. One of: <, <=, >, >=, ==, !=
        threshold (int | float | bool | str | list | set | tuple): The threshold to use for the filter.
        flag_type (str): The type of flag to apply.
        invert (bool): Whether to invert the filter or not.
        override (bool): Whether to override the existing flag or not.
    Returns:
        None
    """
    # Filters on the number of FiNeMo hits: Skipped if no FiNeMo paths are provided (see add_num_hits)
    if metric == MetadataCols.num_hits_col and metric not in mc.columns():
        logging.info(f"Skipping filter on {metric}: no FiNeMo paths provided")
        return

    # Apply filter
    if operation == "<":
        filter_result = (mc[metric] < threshold)
    elif operation == "<=":
        filter_result = (mc[metric] <= threshold)
    elif operation == ">":
        filter_result = (mc[metric] > threshold)
    elif operation == ">=":
        filter_result = (mc[metric] >= threshold)
    elif operation == "==":
        filter_result = (mc[metric] == threshold)
    elif operation == "!=":
        filter_result = (mc[metric] != threshold)
    elif operation == "isna":
        filter_result = (mc[metric].isna())
    elif operation == "notna":
        filter_result = (mc[metric].notna())
    elif operation == "contains":
        if isinstance(threshold, str):
            filter_result = mc[metric].str.contains(threshold, na=False)
        elif isinstance(threshold, (list, set, tuple)):
            filter_result = mc[metric].apply(lambda x: pd.notna(x) and any(t in x for t in threshold))
        else:
            raise ValueError("Threshold must be a string, list, set, or tuple for 'contains' operation.")
    elif operation == "isin":
        if not isinstance(threshold, (list, set, tuple)):
            raise ValueError("Threshold must be a list, set, or tuple for 'isin' operation.")
        filter_result = (mc[metric].isin(threshold))
    else:
        raise ValueError("Invalid operation for filter threshold.")
    
    # Invert: True -> False, False -> True
    if invert is True:
        filter_result = ~filter_result
    
    # Standard: True | False = True
    if override is False:
        mc[flag_col] = mc[flag_col] | filter_result

    # Override: True & False = False
    elif override is True:
        mc[flag_col] = mc[flag_col] & filter_result
    
    # Apply filter type
    if flag_type is not None:
        mc.metadata.loc[filter_result, flag_type_col] = flag_type


def apply_filter_clusters(
    mc: MotifCompendium,
    motif_filter_args: configs.MotifFilterArgs,
    filter_flag_col: str,
    filter_flag_type_col: str,
) -> None:
    """
    Apply cluster filters to the MotifCompendium object.

    Args:
        mc (MotifCompendium): The MotifCompendium object.
        motif_filter_args (configs.MotifFilterArgs): The filter arguments.
        filter_flag_col (str): The column name to use for the filter flag.

    Returns:
        None
    """
    # Filter #1: Soft filters
    for filter_args in motif_filter_args.soft_filters:
        if filter_args.apply_cluster:
            logging.info(f"Applying cluster filter: {filter_args.name}")
            apply_filter_threshold(
                mc=mc,
                flag_col=filter_flag_col,
                flag_type_col=filter_flag_type_col,
                metric=filter_args.metric,
                operation=filter_args.operation,
                threshold=filter_args.threshold,
                invert=filter_args.invert,
                override=filter_args.override,
                flag_type=filter_args.flag_type,
            )

    # Filter #2: Soft override: Any match.  See apply_filter_motifs() for
    # the two supported profile schemas and their ordering.
    soft_override_filters = getattr(
        motif_filter_args,
        "soft_override_filters",
        getattr(motif_filter_args, "override_filters", ()),
    )
    for soft_override_filter_args in soft_override_filters:
        if soft_override_filter_args.apply_cluster:
            logging.info(f"Applying cluster override filter: {soft_override_filter_args.name}")
            apply_filter_threshold(
                mc=mc,
                flag_col=filter_flag_col,
                flag_type_col=filter_flag_type_col,
                metric=soft_override_filter_args.metric,
                operation=soft_override_filter_args.operation,
                threshold=soft_override_filter_args.threshold,
                invert=soft_override_filter_args.invert,
                override=soft_override_filter_args.override,
            )

    # Filter #3: Moderate filters
    for moderate_filter_args in getattr(motif_filter_args, "moderate_filters", ()):
        if moderate_filter_args.apply_cluster:
            logging.info(f"Applying cluster moderate filter: {moderate_filter_args.name}")
            apply_filter_threshold(
                mc=mc,
                flag_col=filter_flag_col,
                flag_type_col=filter_flag_type_col,
                metric=moderate_filter_args.metric,
                operation=moderate_filter_args.operation,
                threshold=moderate_filter_args.threshold,
                invert=moderate_filter_args.invert,
                override=moderate_filter_args.override,
                flag_type=moderate_filter_args.flag_type,
            )
    
    # Filter #4: Moderate override: Direct match
    for moderate_override_filter_args in getattr(motif_filter_args, "moderate_override_filters", ()):
        if moderate_override_filter_args.apply_cluster:
            logging.info(f"Applying cluster moderate override filter: {moderate_override_filter_args.name}")
            apply_filter_threshold(
                mc=mc,
                flag_col=filter_flag_col,
                flag_type_col=filter_flag_type_col,
                metric=moderate_override_filter_args.metric,
                operation=moderate_override_filter_args.operation,
                threshold=moderate_override_filter_args.threshold,
                invert=moderate_override_filter_args.invert,
                override=moderate_override_filter_args.override,
            )

    # Filter #5: Apply hard filters
    for hard_filter_args in motif_filter_args.hard_filters:
        if hard_filter_args.apply_cluster:
            logging.info(f"Applying cluster hard filter: {hard_filter_args.name}")
            apply_filter_threshold(
                mc=mc,
                flag_col=filter_flag_col,
                flag_type_col=filter_flag_type_col,
                metric=hard_filter_args.metric,
                operation=hard_filter_args.operation,
                threshold=hard_filter_args.threshold,
                invert=hard_filter_args.invert,
                override=hard_filter_args.override,
                flag_type=hard_filter_args.flag_type,
            )



#### PATHS --------------------------------------------------------------------
def allmodelcluster_paths(args):
    """Inputs (the atlas pipelines' compendia) and outputs (<output-dir>) of the ENCODE stages, by name."""
    ## Input: TF atlas
    mc_modelcluster_filtered_tf_path = os.path.join(args.tf_all_heads_dir, "mc", "motifcompendium_modelcluster_filtered.mc")
    mc_modelcluster_tf_path = os.path.join(args.tf_all_heads_dir, "mc", "motifcompendium_modelcluster_all.mc")

    mc_counts_tf_path = os.path.join(args.tf_counts_dir, "mc", "motifcompendium_motif_all.mc")
    mc_cluster_counts_tf_path = os.path.join(args.tf_counts_dir, "mc", "motifcompendium_cluster_all.mc")
    mc_contribcluster_counts_tf_path = os.path.join(args.tf_counts_dir, "mc", "motifcompendium_contribcluster_all.mc")

    mc_profile_tf_path = os.path.join(args.tf_profile_dir, "mc", "motifcompendium_motif_all.mc")
    mc_cluster_profile_tf_path = os.path.join(args.tf_profile_dir, "mc", "motifcompendium_cluster_all.mc")
    mc_contribcluster_profile_tf_path = os.path.join(args.tf_profile_dir, "mc", "motifcompendium_contribcluster_all.mc")


    ## Input: Chromatin atlas
    mc_modelcluster_filtered_chrom_path = os.path.join(args.chrom_all_heads_dir, "mc", "motifcompendium_modelcluster_filtered.mc")
    mc_modelcluster_chrom_path = os.path.join(args.chrom_all_heads_dir, "mc", "motifcompendium_modelcluster_all.mc")

    mc_counts_chrom_path = os.path.join(args.chrom_counts_dir, "mc", "motifcompendium_motif_all.mc")
    mc_cluster_counts_chrom_path = os.path.join(args.chrom_counts_dir, "mc", "motifcompendium_cluster_all.mc")
    mc_contribcluster_counts_chrom_path = os.path.join(args.chrom_counts_dir, "mc", "motifcompendium_contribcluster_all.mc")

    mc_profile_chrom_path = os.path.join(args.chrom_profile_dir, "mc", "motifcompendium_motif_all.mc")
    mc_cluster_profile_chrom_path = os.path.join(args.chrom_profile_dir, "mc", "motifcompendium_cluster_all.mc")
    mc_contribcluster_profile_chrom_path = os.path.join(args.chrom_profile_dir, "mc", "motifcompendium_contribcluster_all.mc")


    ## Input: ProCap atlas
    mc_modelcluster_filtered_procap_path = os.path.join(args.procap_all_heads_dir, "mc", "motifcompendium_modelcluster_filtered.mc")
    mc_modelcluster_procap_path = os.path.join(args.procap_all_heads_dir, "mc", "motifcompendium_modelcluster_all.mc")

    mc_counts_procap_path = os.path.join(args.procap_counts_dir, "mc", "motifcompendium_motif_all.mc")
    mc_cluster_counts_procap_path = os.path.join(args.procap_counts_dir, "mc", "motifcompendium_cluster_all.mc")
    mc_contribcluster_counts_procap_path = os.path.join(args.procap_counts_dir, "mc", "motifcompendium_contribcluster_all.mc")

    mc_profile_procap_path = os.path.join(args.procap_profile_dir, "mc", "motifcompendium_motif_all.mc")
    mc_cluster_profile_procap_path = os.path.join(args.procap_profile_dir, "mc", "motifcompendium_cluster_all.mc")
    mc_contribcluster_profile_procap_path = os.path.join(args.procap_profile_dir, "mc", "motifcompendium_contribcluster_all.mc")


    ## Output: MotifCompendium object
    mc_dir = os.path.join(args.output_dir, "mc")

    mc_modelcluster_combined_path = os.path.join(mc_dir, "motifcompendium_modelcluster_combined.mc")
    mc_allmodelcluster_path = os.path.join(mc_dir, "motifcompendium_allmodelcluster_all.mc")
    mc_allmodelcluster_filtered_path = os.path.join(mc_dir, "motifcompendium_allmodelcluster_filtered.mc")
    mc_allmodelcluster_removed_path = os.path.join(mc_dir, "motifcompendium_allmodelcluster_removed.mc")

    ## Output: HTML summary table
    html_dir = os.path.join(args.output_dir, "html")

    html_allmodelcluster_path = os.path.join(html_dir, "motifcompendium_allmodelcluster_all.html")
    html_allmodelcluster_filtered_path = os.path.join(html_dir, "motifcompendium_allmodelcluster_filtered.html")
    html_allmodelcluster_removed_path = os.path.join(html_dir, "motifcompendium_allmodelcluster_removed.html")
    html_allmodelcluster_edited_path = os.path.join(html_dir, "motifcompendium_allmodelcluster_all_edited.html")
    html_allmodelcluster_edited_filtered_path = os.path.join(html_dir, "motifcompendium_allmodelcluster_filtered_edited.html")
    html_allmodelcluster_edited_removed_path = os.path.join(html_dir, "motifcompendium_allmodelcluster_removed_edited.html")

    ## Output: Export - MoDISco HDF5, MEME
    export_dir = os.path.join(args.output_dir, "export")

    modisco_allmodelcluster_path = os.path.join(export_dir, "motifcompendium_allmodelcluster_all.h5")
    modisco_allmodelcluster_filtered_path = os.path.join(export_dir, "motifcompendium_allmodelcluster_filtered.h5")
    modisco_allmodelcluster_removed_path = os.path.join(export_dir, "motifcompendium_allmodelcluster_removed.h5")

    meme_allmodelcluster_path = os.path.join(export_dir, "motifcompendium_allmodelcluster_all.meme.txt")
    meme_allmodelcluster_filtered_path = os.path.join(export_dir, "motifcompendium_allmodelcluster_filtered.meme.txt")
    meme_allmodelcluster_removed_path = os.path.join(export_dir, "motifcompendium_allmodelcluster_removed.meme.txt")

    ## Output: Metadata
    metadata_dir = os.path.join(args.output_dir, "metadata")

    metadata_modelcluster_combined_path = os.path.join(metadata_dir, "motifcompendium_modelcluster_combined_metadata.tsv")
    metadata_allmodelcluster_path = os.path.join(metadata_dir, "motifcompendium_allmodelcluster_all_metadata.tsv")
    metadata_allmodelcluster_filtered_path = os.path.join(metadata_dir, "motifcompendium_allmodelcluster_filtered_metadata.tsv")
    metadata_allmodelcluster_removed_path = os.path.join(metadata_dir, "motifcompendium_allmodelcluster_removed_metadata.tsv")
    metadata_motif_index_path = os.path.join(metadata_dir, "motifcompendium_allmodelcluster_motif_index.tsv")
    level_name_col = VisualizeArgs.allmodelcluster_name_col  # Each motif's cluster of the level, in its motif index (the hits')
    metadata_motif_category_path = os.path.join(metadata_dir, "motifcompendium_allmodelcluster_motif_category.tsv")

    args_json_path = os.path.join(metadata_dir, "args.json")

    ## Output: Hits annotation
    metadata_hits_path = os.path.join(metadata_dir, "motifcompendium_allmodelcluster_metadata_hits.tsv")
    hits_annotated_dir = os.path.join(export_dir, "hits_annotated")

    ## Per-atlas lookup: upstream pipeline directory, by atlas / head
    mc_dirs = {
        EncodeCombineArgs.tfatlas_id: {
            'all-heads': args.tf_all_heads_dir,
            'counts': args.tf_counts_dir,
            'profile': args.tf_profile_dir,
        },
        EncodeCombineArgs.chromatlas_id: {
            'all-heads': args.chrom_all_heads_dir,
            'counts': args.chrom_counts_dir,
            'profile': args.chrom_profile_dir,
        },
        EncodeCombineArgs.procapatlas_id: {
            'all-heads': args.procap_all_heads_dir,
            'counts': args.procap_counts_dir,
            'profile': args.procap_profile_dir,
        },
    }
    return SimpleNamespace(**{name: value for name, value in locals().items() if name != "args"})


def composite_paths(composite_dir):
    """Composite outputs (composite/{identify,validate}_composite_motifs.ipynb): <composite-dir>/{mc,export,html,metadata,ism}."""
    return SimpleNamespace(
        composite_dir=composite_dir,
        ism_dir=os.path.join(composite_dir, "ism"),
        # Composites (pipeline_encode.py); the per-motif and per-model tables are the ISM stage's inputs
        mc_composite_path=os.path.join(composite_dir, "mc", "motifcompendium_encodecluster_composite.mc"),
        metadata_composite_path=os.path.join(composite_dir, "export", "motifcompendium_encodecluster_composite_metadata.tsv"),
        metadata_composite_model_path=os.path.join(composite_dir, "export", "motifcompendium_encodecluster_composite_metadata_model.tsv"),
        html_mbf_path=os.path.join(composite_dir, "html", "motifcompendium_allmodelcluster_mbf.html"),
        html_composite_path=os.path.join(composite_dir, "html", "motifcompendium_encodecluster_composite.html"),
        # ISM cooperativity (the ISM evidence and the classified composites: --save-all) and the merged composites
        # (pipeline_encode_composite.py)
        mc_composite_ism_motifs_init_path=os.path.join(composite_dir, "mc", "motifcompendium_encodecluster_composite_ism_motifs_init.mc"),
        mc_composite_ism_motifs_path=os.path.join(composite_dir, "mc", "motifcompendium_encodecluster_composite_ism_motifs.mc"),
        mc_composite_ism_path=os.path.join(composite_dir, "mc", "motifcompendium_encodecluster_composite_ism.mc"),
        mc_composite_ism_dedup_path=os.path.join(composite_dir, "mc", "motifcompendium_encodecluster_composite_ism_deduplicated.mc"),
        metadata_composite_ism_motifs_path=os.path.join(composite_dir, "export", "motifcompendium_encodecluster_composite_ism_motifs_metadata.tsv"),
        metadata_composite_ism_motifs_agg_path=os.path.join(composite_dir, "export", "motifcompendium_encodecluster_composite_ism_motifs_metadata_agg.tsv"),
        html_composite_ism_path=os.path.join(composite_dir, "html", "motifcompendium_encodecluster_composite_ism.html"),
        html_composite_ism_dedup_path=os.path.join(composite_dir, "html", "motifcompendium_encodecluster_composite_ism_deduplicated.html"),
        # The encodecluster level (C6; pipeline_encode_composite.py): the encodeclusters (motifcompendium_encodecluster_filtered,
        # as every level's _filtered), the removed ones (the allmodelclusters (C5) it leaves out: --save-all), the membership
        # of the allmodelclusters, the motif index, the hits annotation (pipeline_encode_hits.py)
        metadata_dir=os.path.join(composite_dir, "metadata"),
        export_dir=os.path.join(composite_dir, "export"),
        mc_encodecluster_filtered_path=os.path.join(composite_dir, "mc", "motifcompendium_encodecluster_filtered.mc"),
        html_encodecluster_filtered_path=os.path.join(composite_dir, "html", "motifcompendium_encodecluster_filtered.html"),
        metadata_encodecluster_filtered_path=os.path.join(composite_dir, "metadata", "motifcompendium_encodecluster_filtered_metadata.tsv"),
        meme_encodecluster_filtered_path=os.path.join(composite_dir, "export", "motifcompendium_encodecluster_filtered.meme.txt"),
        mc_encodecluster_removed_path=os.path.join(composite_dir, "mc", "motifcompendium_encodecluster_removed.mc"),
        html_encodecluster_removed_path=os.path.join(composite_dir, "html", "motifcompendium_encodecluster_removed.html"),
        metadata_encodecluster_removed_path=os.path.join(composite_dir, "metadata", "motifcompendium_encodecluster_removed_metadata.tsv"),
        meme_encodecluster_removed_path=os.path.join(composite_dir, "export", "motifcompendium_encodecluster_removed.meme.txt"),
        metadata_encodecluster_membership_path=os.path.join(composite_dir, "metadata", "motifcompendium_encodecluster_membership.tsv"),
        metadata_encodecluster_motif_index_path=os.path.join(composite_dir, "metadata", "motifcompendium_encodecluster_motif_index.tsv"),
        metadata_hits_path=os.path.join(composite_dir, "metadata", "motifcompendium_encodecluster_metadata_hits.tsv"),
        hits_annotated_dir=os.path.join(composite_dir, "export", "hits_annotated"),
    )


def hits_level_paths(args, cpaths, level):
    """allmodelcluster_paths(args), with {mc,html,metadata,meme}_level{,_filtered,_removed}_path those of the level the hits
    are indexed and summarized by (pipeline_encode_hits.py --level): the allmodelclusters' (C5) or, level "encodecluster",
    the encodecluster level's (C6; cpaths: composite_paths()), whose motif index, name column and hits outputs then also
    replace the allmodelclusters'. The encodecluster level's hits are its encodeclusters' (its "filtered" compendium): its
    removed compendium (the allmodelclusters it leaves out) has no encodecluster names in the motif index, so no hits (None)."""
    paths = allmodelcluster_paths(args)
    for kind in ("mc", "html", "metadata", "meme"):
        if level == "encodecluster":
            level_path = getattr(cpaths, f"{kind}_encodecluster_filtered_path")
            level_paths = (level_path, level_path, None)
        else:
            level_paths = tuple(getattr(paths, f"{kind}_allmodelcluster{suffix}_path") for suffix in ("", "_filtered", "_removed"))
        for suffix, level_path in zip(("", "_filtered", "_removed"), level_paths):
            setattr(paths, f"{kind}_level{suffix}_path", level_path)
    if level == "encodecluster":
        paths.metadata_motif_index_path = cpaths.metadata_encodecluster_motif_index_path
        paths.level_name_col = VisualizeArgs.encodecluster_name_col
        for name in ("metadata_dir", "export_dir", "metadata_hits_path", "hits_annotated_dir"):
            setattr(paths, name, getattr(cpaths, name))
    return paths


def atlas_stage_dir_args(tfatlas_dir, chromatlas_dir, procapatlas_dir):
    """The atlas pipelines' stage directories ({atlas}_{all_heads,counts,profile}_dir), from their output roots."""
    stage_dir_args = {}
    for atlas_key, atlas_dir in {"tf": tfatlas_dir, "chrom": chromatlas_dir, "procap": procapatlas_dir}.items():
        stage_dir_args.update({
            f"{atlas_key}_dir": os.path.join(atlas_dir, "all-heads"),
            f"{atlas_key}_all_heads_dir": os.path.join(atlas_dir, "all-heads"),
            f"{atlas_key}_counts_dir": os.path.join(atlas_dir, "counts"),
            f"{atlas_key}_profile_dir": os.path.join(atlas_dir, "profile"),
        })
        modelcluster_path = os.path.join(atlas_dir, "all-heads", "mc", "motifcompendium_modelcluster_filtered.mc")
        if not os.path.exists(modelcluster_path):
            raise FileNotFoundError(f"Atlas pipeline output not found (has it completed?): {modelcluster_path}")
    return stage_dir_args


def allmodelcluster_cluster_col_name():
    """The allmodelcluster of each modelcluster (mc_modelcluster_combined), as named by its clustering."""
    return f"allmodelcluster_rec_{ClusterArgs.cluster_algorithm_force}-{ClusterArgs.cluster_sim_threshold_force}_{ClusterArgs.cluster_algorithm_kmeans}-{ClusterArgs.cluster_sim_assignment_threshold_kmeans}"


def default_composite_dir(output_dir):
    """<run>/encode, next to <run>/all-models: the composites, their ISM runs and the encodecluster level (C6),
    kept out of the ENCODE output directory, which a rerun clears."""
    return os.path.join(os.path.dirname(os.path.normpath(output_dir)), CompositeArgs.composite_dir_name)


# Save MotifCompendium over a file that later stages load.  On this filesystem, h5py can exceptionally raise
# EACCES while closing a very large file.  Write transactionally so a failed close cannot corrupt it: the previous
# file is left as it was and the save fails (the run stops: the TSV, MEME and HTML written next to it are new).
def save_replace(mc, save_path):
    # MotifCompendium.save appends ``.mc`` when absent, so retain that
    # extension on the temporary path to make the replacement target
    # unambiguous.
    temp_path = f"{save_path}.tmp.mc"
    if os.path.exists(temp_path):
        os.remove(temp_path)
    try:
        mc.save(temp_path)
        os.replace(temp_path, save_path)
    except Exception as exc:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        if isinstance(exc, RuntimeError) and "unable to close file" in str(exc):
            raise RuntimeError(
                f"h5py could not close {temp_path} (EACCES): {save_path} is not updated (the previous compendium, if "
                "any, is left as it was); rerun this stage"
            ) from exc
        raise


#### COMPOSITES: FUNCTIONS ----------------------------------------------------
# From composite/identify_composite_motifs.ipynb, up to the ISM cooperativity runs (pipeline_encode_composite_ism.py).
def prepare_composite_reference(mc_ref_direct, ref_clustered_hr_metadata_path, length_filter=True):
    """
    Direct reference monomers for the composite decomposition, with their reference cluster and its human-readable
    label: without the reference composites, the long non-ZNF motifs (length_filter) and the IRFs (but one).

    Returns:
        (mc_ref_direct_monomer, reference cluster name per reference motif, reference cluster label per reference motif)
    """
    # Annotate motifs: Human-readable
    mc_ref_clustered_hr_metadata = pd.read_csv(ref_clustered_hr_metadata_path, sep="\t")

    mc_ref_clustered_hr_metadata[ReferenceMatchCols.ref_readable_col] = mc_ref_clustered_hr_metadata[MetadataCols.name_col].str.split("_").str[0]  # Remove "_{#}"
    mc_ref_clustered_hr_metadata['motifs_name'] = mc_ref_clustered_hr_metadata['motifs'].str.split(",")
    mc_ref_clustered_hr_metadata_expand = mc_ref_clustered_hr_metadata.explode("motifs_name")

    mc_ref_qc_cluster_name_dict = dict(zip(mc_ref_clustered_hr_metadata_expand['motifs_name'], mc_ref_clustered_hr_metadata_expand[MetadataCols.name_col]))
    mc_ref_qc_cluster_label_dict = dict(zip(mc_ref_clustered_hr_metadata_expand['motifs_name'], mc_ref_clustered_hr_metadata_expand[ReferenceMatchCols.ref_readable_col]))

    # Reference: Without composites
    mc_ref_direct_monomer = mc_ref_direct[~mc_ref_direct[MetadataCols.name_col].isin(CompositeArgs.ref_composites)]
    mc_ref_direct_monomer[CompositeArgs.reference_cluster_col] = mc_ref_direct_monomer[MetadataCols.name_col].map(mc_ref_qc_cluster_name_dict)
    mc_ref_direct_monomer[LabelCols.label_col] = mc_ref_direct_monomer[MetadataCols.name_col].map(mc_ref_qc_cluster_label_dict)

    # Add motif string
    idx_to_acgt = np.array(["", "A", "C", "G", "T"])
    for rc in ["fwd", "rev"]:
        if rc == "rev":
            motifs = utils_motif.reverse_complement(mc_ref_direct_monomer.motifs)
        else:
            motifs = mc_ref_direct_monomer.motifs

        # Identify argmax (1-indexed)
        mc_ref_argmax = motifs.argmax(axis=-1) + 1          # shape (N, L), values 1-4
        all_zero = (motifs == 0).all(axis=-1)                  # shape (N, L)

        mc_ref_idxmax = np.where(all_zero, 0, mc_ref_argmax)

        # Convert idx to ACGT string
        mc_ref_strings = np.array([
            "".join(idx_to_acgt[row])
            for row in mc_ref_idxmax
        ])

        # Add motif string to MotifCompendium
        mc_ref_direct_monomer[f"{VisualizeArgs.motif_string_col}_{rc}"] = mc_ref_strings

    # Remove long non-ZNF motifs
    mask_match_name = (
        mc_ref_direct_monomer.metadata[MetadataCols.name_col].str.contains(CompositeArgs.monomer_long_tf_names, na=False)
        | mc_ref_direct_monomer.metadata[TFAnnotationCols.family_col].isin(CompositeArgs.monomer_long_families)
    )
    mask_match_nonznf = ~(
        mc_ref_direct_monomer.metadata[TFAnnotationCols.tfclass_family_name_col].astype(str).str.contains("zinc|ZF", case=False, na=False)
        | mc_ref_direct_monomer.metadata[TFAnnotationCols.humantf_dbd_col].astype(str).str.contains("C2H2", case=False, na=False)
        | mc_ref_direct_monomer.metadata[TFAnnotationCols.family_col].astype(str).str.contains("ZNF|ZSCAN|ZKSCAN|ZBTB", case=False, na=False)
        | mc_ref_direct_monomer.metadata[TFAnnotationCols.family_col].astype(str).str.lower().str.startswith("z", na=False)
    )
    mask_match = mask_match_name | mask_match_nonznf
    mask_length = mc_ref_direct_monomer.metadata[f"{VisualizeArgs.motif_string_col}_fwd"].str.len() > CompositeArgs.monomer_max_length
    if length_filter:
        mc_ref_direct_monomer = mc_ref_direct_monomer[~(mask_match & mask_length)]

    # Remove all IRF, except one
    mc_ref_direct_monomer = mc_ref_direct_monomer[~((mc_ref_direct_monomer[MetadataCols.name_col].str.contains("IRF")) & (mc_ref_direct_monomer[MetadataCols.name_col] != CompositeArgs.monomer_irf_keep))]

    return mc_ref_direct_monomer, mc_ref_qc_cluster_name_dict, mc_ref_qc_cluster_label_dict


def _mbf_target(motif, ref_len):
    """A motif as the decomposition takes it: its all-zero columns trimmed, zero-padded at the end to the reference
    length."""
    motif = utils_motif.trim_motif(motif, 0)  # (L, 4)
    if motif.shape[0] < ref_len:
        motif = np.pad(motif, ((0, ref_len - motif.shape[0]), (0, 0)))
    return motif


def _mbf_composite_kwargs(ic_scale):
    """assign_mbf_composites()'s settings of run_modified_bellman_ford_composite() (the combine's, CompositeArgs.bellman_*),
    as values: its worker processes are spawned and bind no configs."""
    return dict(
        sim_threshold=CompositeArgs.bellman_sim_min_threshold,
        overlap_penalty_fraction=CompositeArgs.bellman_overlap_penalty_fraction,
        match_count_max=CompositeArgs.bellman_match_count_max,
        match_count_penalty=CompositeArgs.bellman_match_count_penalty,
        match_count_fraction=CompositeArgs.bellman_match_count_fraction,
        subunit_motif_trim=CompositeArgs.bellman_subunit_motif_trim,
        label_unsigned=True,
        allow_reverse_comp=True,
        ic_scale=ic_scale,
        target_similarity=CompositeArgs.bellman_target_similarity,
        collapse=CompositeArgs.bellman_collapse,
    )


_MBF_WORKER = {}  # A worker's reference monomers and settings (_mbf_worker_init())
_MBF_SLOW_WARNING = ".*much slower than 2 subunits.*"  # run_modified_bellman_ford_composite(), match_count_max > 2


def _mbf_worker_init(subunit_motif_stack, kwargs):
    _MBF_WORKER.update(stack=subunit_motif_stack, kwargs=kwargs)


def _mbf_worker(target):
    """run_modified_bellman_ford_composite() of one target against the worker's monomers (its 3-subunit warning: once,
    by assign_mbf_composites())."""
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_MBF_SLOW_WARNING)
        return utils_composite.run_modified_bellman_ford_composite(
            target_motif=target, subunit_motif_stack=_MBF_WORKER["stack"], **_MBF_WORKER["kwargs"])


def _run_mbf_composites(targets, subunit_motif_stack, kwargs, processes):
    """run_modified_bellman_ford_composite() of each target, in order: in this process (processes 1), else in processes
    spawned worker processes, each on the CPU (CUDA_VISIBLE_DEVICES empty while they start, so that CuPy finds no device
    and NumPy runs Bellman-Ford: forked workers would share this process's CUDA context, and many workers one GPU) with
    one BLAS thread (processes workers already use as many CPUs). The two can differ by float rounding (GPU and CPU
    sums)."""
    # A spawned worker imports the module of _mbf_worker by name: this script itself (__main__), else this module by its
    # file's name, from its directory (put on sys.path while the workers start: the stages load it from its path)
    here = os.path.dirname(os.path.abspath(__file__))
    module_name = os.path.splitext(os.path.basename(__file__))[0]
    if processes > 1 and __name__ not in ("__main__", module_name):
        logging.warning(f"Modified Bellman-Ford: this module is loaded as {__name__!r}, which worker processes cannot import: "
                        f"in this process")
        processes = 1
    if processes <= 1 or len(targets) < 2:
        _mbf_worker_init(subunit_motif_stack, kwargs)
        return [_mbf_worker(target) for target in targets]
    import multiprocessing
    worker_env = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                  "NUMEXPR_NUM_THREADS": "1"}
    saved_env = {key: os.environ.get(key) for key in worker_env}
    os.environ.update(worker_env)
    added_path = here not in sys.path
    if added_path:
        sys.path.insert(0, here)
    try:  # Pool() starts its workers here
        pool = multiprocessing.get_context("spawn").Pool(
            min(processes, len(targets)), initializer=_mbf_worker_init, initargs=(subunit_motif_stack, kwargs))
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if added_path:
            sys.path.remove(here)
    with pool:
        return pool.map(_mbf_worker, targets, chunksize=1)


def assign_mbf_composites(mc_allmodelcluster, mc_ref_composite, ic_scale, verbose=False, processes=1):
    """
    Modified Bellman-Ford: decompose each motif into reference monomers, with up to
    CompositeArgs.bellman_match_count_max (3) subunits (bellman_* columns and the aligned-reference logo). A motif that
    is not high or medium confidence always takes the decomposition's call (user, 2026-11-19): a composite when it finds
    more than one subunit at a similarity of at least min_single_score, its core and flank labels (and with a third
    subunit its subflank label: a tri-composite) the matched reference clusters'; else a single of the first matched
    reference cluster's label (one subunit) when it fits at a similarity of at least min_single_score, else unvalidated
    (also with no decomposition; user, 2026-11-24: set_unvalidated()). Its readable label follows (C6 renames the singles it relabels:
    pipeline_encode_composite.rename_relabeled_singles()). A high or medium confidence composite stops being one when
    the decomposition does not find that, but keeps its own core label (demote_to_own_core()); a high or medium
    confidence single never becomes a composite. The decompositions run in processes worker processes (_run_mbf_composites(); 3 subunits take seconds
    per motif), then are recorded in order.
    """
    # Motifs and their metadata rows are matched by position below
    mc_allmodelcluster.metadata.reset_index(drop=True, inplace=True)
    if LabelCols.label_subflank_col not in mc_allmodelcluster.columns():  # A tri-composite's third subunit
        mc_allmodelcluster.metadata[LabelCols.label_subflank_col] = None

    # Initialize columns
    mc_allmodelcluster.metadata[CompositeArgs.bellman_score_col] = 0.0
    mc_allmodelcluster.metadata[CompositeArgs.bellman_sim_col] = 0.0
    mc_allmodelcluster.metadata[CompositeArgs.bellman_orient_col] = None
    mc_allmodelcluster.metadata[CompositeArgs.bellman_align_col] = None
    mc_allmodelcluster.metadata[CompositeArgs.bellman_name_col] = None
    mc_allmodelcluster.metadata[CompositeArgs.bellman_label_col] = None

    mc_ref_composite_motifs = mc_ref_composite.motifs  # (F, M, 4)
    ref_len = mc_ref_composite_motifs.shape[1]  # M
    # Aligned reference motifs: 2*M + L - 2 columns, with the ENCODE motif starting at column M-1
    aligned_motifs = np.zeros((mc_allmodelcluster.motifs.shape[0], max(mc_allmodelcluster.motifs.shape[1], ref_len) + 2 * ref_len - 2, mc_allmodelcluster.motifs.shape[2]))

    ## Run dynamic programming: every ENCODE MotifCompendium motif (in worker processes), then each recorded in order
    if CompositeArgs.bellman_match_count_max > 2 and CompositeArgs.bellman_collapse == "sum_norm":
        logging.info(f"Modified Bellman-Ford: up to {CompositeArgs.bellman_match_count_max} subunits (exact, branch and bound: "
                     f"seconds per motif), {len(mc_allmodelcluster.metadata)} motifs in {max(1, int(processes or 1))} processes")
    mbf_results = _run_mbf_composites(
        [_mbf_target(mc_allmodelcluster.motifs[i], ref_len) for i in range(len(mc_allmodelcluster.metadata))],
        mc_ref_composite_motifs, _mbf_composite_kwargs(ic_scale), int(processes or 1))
    for i, row_allmodelcluster in mc_allmodelcluster.metadata.iterrows():
        name_i = row_allmodelcluster.get(MetadataCols.name_col, row_allmodelcluster[MetadataCols.unique_id_col])
        unique_id_i = row_allmodelcluster[MetadataCols.unique_id_col]
        composite_i = row_allmodelcluster[MetadataCols.composite_col]
        label_conf_i = row_allmodelcluster[LabelCols.label_conf_col]
        direct_type_i = row_allmodelcluster.get(DirectTypeArgs.direct_type_col)
        is_direct_i = pd.notna(direct_type_i) and any(dt in str(direct_type_i) for dt in DirectTypeArgs.direct_types[:4])

        if verbose:
            logging.info(f"Processing: {name_i}")

        (bellman_score, bellman_sim_score, bellman_aligned_ref_stack, bellman_aligned_ref_idx, bellman_aligned_ref_rc, bellman_aligned_ref_h, bellman_aligned_ref_scale) = mbf_results[i]

        # Aligned reference motif (collapsed)
        bellman_aligned_ref_collapse = bellman_aligned_ref_stack.sum(axis=0)  # (2*M + L - 2, 4)
        bellman_aligned_ref_collapse = utils_motif.pad_motif(
            bellman_aligned_ref_collapse[np.newaxis, :, :], aligned_motifs.shape[1])

        # Record, in original MotifCompendium
        org_idx = (mc_allmodelcluster.metadata[MetadataCols.unique_id_col] == unique_id_i).idxmax()
        if bellman_score > row_allmodelcluster[CompositeArgs.bellman_score_col]:
            # Identify reference motifs used in alignment: One per match (a reference motif can match more than once)
            match_idx = np.where(bellman_aligned_ref_scale > 0)[0]
            match_idx_sort = match_idx[np.argsort(-bellman_aligned_ref_scale[match_idx], kind="stable")]  # Sort by descending scale factor
            ref_idx_sort = bellman_aligned_ref_idx[match_idx_sort]  # Positions in mc_ref_composite
            ref_num = len(ref_idx_sort)
            ref_names = mc_ref_composite.metadata[MetadataCols.name_col].iloc[ref_idx_sort].to_list()
            ref_names_combined = "::".join(ref_names)
            ref_orient_combined = "::".join("rev" if rc else "for" for rc in bellman_aligned_ref_rc[match_idx_sort])  # Per reference motif, as ref_names
            ref_start_combined = "::".join(str(h - (ref_len - 1)) for h in bellman_aligned_ref_h[match_idx_sort])  # Start in motif_i_trimmed, per reference motif
            ref_cluster_names = mc_ref_composite.metadata[CompositeArgs.reference_cluster_col].iloc[ref_idx_sort].to_list()  # If using mc_ref
            ref_cluster_labels = mc_ref_composite.metadata[LabelCols.label_col].iloc[ref_idx_sort].to_list()
            ref_cluster_names_combined = "::".join(ref_cluster_names)
            ref_cluster_labels_combined = "::".join(ref_cluster_labels)

            # Bellman: Composite condition
            bellman_composite = (
                (ref_num > 1)
                and (bellman_sim_score >= MotifMatchArgs.min_single_score)
            )

            # Update metadata: Bellman
            mc_allmodelcluster.metadata.loc[org_idx, CompositeArgs.bellman_score_col] = bellman_score
            mc_allmodelcluster.metadata.loc[org_idx, CompositeArgs.bellman_sim_col] = bellman_sim_score
            mc_allmodelcluster.metadata.loc[org_idx, CompositeArgs.bellman_orient_col] = ref_orient_combined
            mc_allmodelcluster.metadata.loc[org_idx, CompositeArgs.bellman_align_col] = ref_start_combined
            mc_allmodelcluster.metadata.loc[org_idx, CompositeArgs.bellman_name_col] = ref_names_combined
            mc_allmodelcluster.metadata.loc[org_idx, CompositeArgs.bellman_label_col] = ref_cluster_labels_combined

            # Update metadata: Composite
            if label_conf_i not in LabelCols.label_confs[0:2] and not bellman_composite and bellman_sim_score < MotifMatchArgs.min_single_score:
                # Low confidence, fitting below min_single_score: Direct C keeps its own core label; non-direct is unvalidated
                if is_direct_i:
                    if composite_i:
                        demote_to_own_core(mc_allmodelcluster.metadata, org_idx)
                else:
                    set_unvalidated(mc_allmodelcluster.metadata, org_idx)
            elif label_conf_i not in LabelCols.label_confs[0:2]:  # Low confidence (not high, medium): the decomposition decides
                # Composite or single, and its labels, whatever the motif was (user, 2026-11-19; before, only a flip of
                # the composite flag relabeled a motif)
                label_i = "::".join(ref_cluster_labels[:3]) if bellman_composite else ref_cluster_labels[0]
                mc_allmodelcluster.metadata.loc[org_idx, MetadataCols.composite_col] = bellman_composite
                mc_allmodelcluster.metadata.loc[org_idx, MetadataCols.num_subunit_col] = ref_num if bellman_composite else 1
                mc_allmodelcluster.metadata.loc[org_idx, LabelCols.label_core_col] = ref_cluster_labels[0]  # If using mc_ref
                mc_allmodelcluster.metadata.loc[org_idx, LabelCols.label_core_readable_col] = ref_cluster_labels[0]
                mc_allmodelcluster.metadata.loc[org_idx, LabelCols.label_flank_col] = ref_cluster_labels[1] if bellman_composite else None
                # A third subunit: a tri-composite's subflank
                mc_allmodelcluster.metadata.loc[org_idx, LabelCols.label_subflank_col] = ref_cluster_labels[2] if bellman_composite and ref_num > 2 else None
                mc_allmodelcluster.metadata.loc[org_idx, LabelCols.label_col] = label_i
                mc_allmodelcluster.metadata.loc[org_idx, LabelCols.label_readable_col] = label_i
            elif composite_i and not bellman_composite:
                # High, medium: a composite the decomposition does not support becomes a single of its own core label
                # (its flank dropped; the label and direct label "core::flank" -> core). A single stays one
                demote_to_own_core(mc_allmodelcluster.metadata, org_idx)

            aligned_motifs[org_idx] = bellman_aligned_ref_collapse # Save aligned motif
        elif label_conf_i not in LabelCols.label_confs[0:2]:  # No decomposition (score <= 0): Direct C keeps its own core label; non-direct is unvalidated
            if is_direct_i:
                if composite_i:
                    demote_to_own_core(mc_allmodelcluster.metadata, org_idx)
            else:
                set_unvalidated(mc_allmodelcluster.metadata, org_idx)
        elif composite_i:  # High, medium: a composite with no decomposition stops being one and keeps its own core label
            demote_to_own_core(mc_allmodelcluster.metadata, org_idx)

    # Visualize aligned motifs, in original MotifCompendium
    mc_allmodelcluster.add_logos(
        motifs=aligned_motifs,
        image_name=CompositeArgs.bellman_logo_col,
        trim=0,
    )


def set_unvalidated(metadata_df, idx):
    """
    A low-confidence motif the decomposition does not validate (assign_mbf_composites(): a single fitting below
    min_single_score, or no decomposition): unvalidated, as the combine's labels leave a motif without a reference match
    (label and core labels none, readable label MetadataCols.name_unknown, a single of one subunit). In place, row idx
    (label).
    """
    for col in (LabelCols.label_col, LabelCols.label_core_col, LabelCols.label_core_readable_col, LabelCols.label_flank_col,
                LabelCols.label_subflank_col):
        if col in metadata_df.columns:
            metadata_df[col] = metadata_df[col].astype(object)
            metadata_df.loc[idx, col] = None
    metadata_df.loc[idx, MetadataCols.composite_col] = False
    metadata_df.loc[idx, MetadataCols.num_subunit_col] = 1
    metadata_df.loc[idx, LabelCols.label_readable_col] = MetadataCols.name_unknown


def demote_to_own_core(metadata_df, idx):
    """
    A composite made a single of its own core label (assign_mbf_composites(): a Direct composite the decomposition does
    not support): composite False, one subunit, no flank or subflank; its label, readable label and direct label
    "core::flank" -> core (the label: its core label, label_core, else its label's part before "::"; the direct label:
    its part before "::"). In place, row idx (label).
    """
    label = metadata_df.loc[idx, LabelCols.label_col]
    core = metadata_df.loc[idx, LabelCols.label_core_col]
    if pd.isna(core) or str(core) == "":
        core = str(label).split("::")[0]
    metadata_df.loc[idx, MetadataCols.composite_col] = False
    metadata_df.loc[idx, MetadataCols.num_subunit_col] = 1
    metadata_df.loc[idx, LabelCols.label_flank_col] = None
    if LabelCols.label_subflank_col in metadata_df.columns:
        metadata_df.loc[idx, LabelCols.label_subflank_col] = None
    metadata_df.loc[idx, LabelCols.label_col] = core
    if LabelCols.label_readable_col in metadata_df.columns:
        readable = metadata_df.loc[idx, LabelCols.label_readable_col]
        if pd.isna(readable) or str(readable) == "":
            metadata_df.loc[idx, LabelCols.label_readable_col] = core
        elif "::" in str(readable):
            metadata_df.loc[idx, LabelCols.label_readable_col] = str(readable).split("::")[0]
    if LabelCols.direct_label_col in metadata_df.columns:
        direct = metadata_df.loc[idx, LabelCols.direct_label_col]
        if not pd.isna(direct) and "::" in str(direct):
            metadata_df.loc[idx, LabelCols.direct_label_col] = str(direct).split("::")[0]


def write_back_rows(mc, mc_rows, rows, columns, image_names):
    """Set columns and images of mc's rows (positions) to those of mc_rows (mc[rows]), None and NaN included."""
    for col in columns:
        values = mc_rows.metadata[col].to_numpy()
        if col not in mc.metadata:
            mc.metadata[col] = None
        if mc.metadata[col].dtype != values.dtype:
            mc.metadata[col] = mc.metadata[col].astype(object)
        mc.metadata.iloc[rows, mc.metadata.columns.get_loc(col)] = values
    for image_name in image_names:
        images = list(mc.get_images(image_name)) if image_name in mc.images() else [None] * len(mc)
        for row, image in zip(rows, mc_rows.get_images(image_name)):
            images[row] = image
        mc.set_images(image_name, images)


def apply_post_mbf_low_evidence_filter(mc_allmodelcluster):
    """
    Stage #5 post-Bellman-Ford low-evidence filter: among kept allmodelclusters, remove any cluster that (1) was not
    matched by the modified Bellman-Ford decomposition (score <= 0 or similarity < MotifMatchArgs.min_single_score),
    (2) has no Direct TF support (none of A, B-NZ, B-Z, C), and (3) has fewer than FilterArgs.min_unmatched_seqlets
    (250) seqlets (regardless of how many models it came from). Flagged rows are annotated as FilterArgs.flag_type_low_evidence
    ("low-evidence") so MetadataCols.name_unknown ("unvalidated") is reserved strictly for kept unannotated motifs.

    Returns:
        int: Number of newly flagged clusters.
    """
    metadata = mc_allmodelcluster.metadata
    flagged = metadata[FilterArgs.filter_flag_col].to_numpy(dtype=bool)
    bellman_score = pd.to_numeric(metadata[CompositeArgs.bellman_score_col], errors="coerce").fillna(0.0).to_numpy()
    bellman_sim = pd.to_numeric(metadata[CompositeArgs.bellman_sim_col], errors="coerce").fillna(0.0).to_numpy()
    bellman_matched = (bellman_score > 0) & (bellman_sim >= MotifMatchArgs.min_single_score)
    direct_mask = metadata[DirectTypeArgs.direct_type_col].str.contains(
        "|".join(DirectTypeArgs.direct_types[:4]), na=False
    ).to_numpy()
    low_seqlets = pd.to_numeric(metadata[MetadataCols.num_seqlet_col], errors="coerce").fillna(0.0).to_numpy() < FilterArgs.min_unmatched_seqlets
    mask_remove = (~flagged) & (~bellman_matched) & (~direct_mask) & low_seqlets
    n_removed = int(mask_remove.sum())
    if n_removed == 0:
        return 0

    low_ev = FilterArgs.flag_type_low_evidence
    if FilterArgs.filter_flag_type_col not in metadata.columns:
        metadata[FilterArgs.filter_flag_type_col] = None
    metadata[FilterArgs.filter_flag_type_col] = metadata[FilterArgs.filter_flag_type_col].astype(object)
    metadata.loc[mask_remove, FilterArgs.filter_flag_col] = True
    metadata.loc[mask_remove, FilterArgs.filter_flag_type_col] = low_ev
    metadata.loc[mask_remove, LabelCols.label_conf_col] = LabelCols.label_confs[-1]
    for col in (LabelCols.label_col, LabelCols.label_readable_col, MetadataCols.prename_col):
        if col in metadata.columns:
            metadata[col] = metadata[col].astype(object)
            metadata.loc[mask_remove, col] = low_ev
    for col in (LabelCols.direct_label_core_col, LabelCols.label_core_col, LabelCols.label_core_readable_col,
                LabelCols.label_flank_col, LabelCols.label_subflank_col):
        if col in metadata.columns:
            metadata[col] = metadata[col].astype(object)
            metadata.loc[mask_remove, col] = None
    if MetadataCols.composite_col in metadata.columns:
        metadata.loc[mask_remove, MetadataCols.composite_col] = False
    if MetadataCols.num_subunit_col in metadata.columns:
        metadata.loc[mask_remove, MetadataCols.num_subunit_col] = 1
    return n_removed


def assign_allmodelcluster_prenames(mc_allmodelcluster):
    """
    Compute MetadataCols.prename_col (and removed rows' LabelCols.label_readable_col) on mc_allmodelcluster from each
    row's final flag_remove, flag_type, label_readable, posneg, and label_confidence. Kept rows whose readable label is
    not in FilterArgs.filter_flag_types get "{label_readable}_{pos|neg}_{conf}"; flag types and unvalidated stay bare.
    Removed rows take their flag_type as both label_readable and prename.
    """
    metadata = mc_allmodelcluster.metadata
    flagged = metadata[FilterArgs.filter_flag_col].to_numpy(dtype=bool)
    kept = ~flagged

    sign = np.where(metadata[MetadataCols.posneg_col].to_numpy() == "pos", "pos", "neg")
    label_conf = metadata[LabelCols.label_conf_col].to_numpy()
    conf = np.select(
        [
            label_conf == LabelCols.label_confs[0],
            label_conf == LabelCols.label_confs[1],
            label_conf == LabelCols.label_confs[2],
        ],
        LabelCols.label_confs_simple[:-1],
        default=LabelCols.label_confs_simple[2],
    )

    metadata[LabelCols.label_readable_col] = metadata[LabelCols.label_readable_col].astype(object)
    metadata[MetadataCols.prename_col] = pd.Series(None, index=metadata.index, dtype=object)

    if kept.any():
        kept_readable = metadata.loc[kept, LabelCols.label_readable_col]
        kept_missing = kept_readable.isna()
        kept_prename = np.where(
            kept_missing,
            None,
            np.where(
                ~kept_readable.isin(FilterArgs.filter_flag_types),
                kept_readable.astype(str) + "_" + sign[kept] + "_" + conf[kept],
                kept_readable,
            ),
        )
        metadata.loc[kept, MetadataCols.prename_col] = kept_prename

    if flagged.any():
        removed_flag = metadata.loc[flagged, FilterArgs.filter_flag_type_col]
        metadata.loc[flagged, LabelCols.label_readable_col] = removed_flag
        metadata.loc[flagged, MetadataCols.prename_col] = removed_flag


def assign_allmodelcluster_names(mc_allmodelcluster, mc_modelcluster_combined, allmodelcluster_cluster_col):
    """
    Assign prename, unique {prename}_{counter} name, and simple_name on mc_allmodelcluster, then map allmodelcluster
    names and simple names onto mc_modelcluster_combined. Returns (name_map, simple_name_map).
    """
    assign_allmodelcluster_prenames(mc_allmodelcluster)

    n_no_prename = int(mc_allmodelcluster[MetadataCols.prename_col].isna().sum())
    if n_no_prename:
        logging.warning(f"{n_no_prename} allmodelclusters without a prename (no label or flag type): no name")
    mc_allmodelcluster.metadata[MetadataCols.counter_col] = (
        mc_allmodelcluster.metadata.dropna(subset=[MetadataCols.prename_col]).groupby(MetadataCols.prename_col).cumcount()
        .reindex(mc_allmodelcluster.metadata.index).fillna(0).astype(int))
    mc_allmodelcluster.metadata[MetadataCols.name_new_col] = mc_allmodelcluster.metadata[MetadataCols.prename_col] + "_" + mc_allmodelcluster.metadata[MetadataCols.counter_col].astype(str)
    mc_allmodelcluster.metadata[MetadataCols.name_col] = mc_allmodelcluster.metadata[MetadataCols.name_new_col]
    mc_allmodelcluster.metadata.drop(columns=[MetadataCols.name_new_col, MetadataCols.counter_col], axis=1, inplace=True)

    # Simple name = Prename
    mc_allmodelcluster[MetadataCols.simple_name_col] = mc_allmodelcluster[MetadataCols.prename_col]

    # Map: Modelcluster to allmodelcluster
    modelcluster2allmodelcluster_name_map = dict(zip(mc_allmodelcluster[ClusterArgs.source_cluster_col], mc_allmodelcluster[MetadataCols.name_col]))
    modelcluster2allmodelcluster_simple_map = dict(zip(mc_allmodelcluster[ClusterArgs.source_cluster_col], mc_allmodelcluster[MetadataCols.simple_name_col]))

    mc_modelcluster_combined[VisualizeArgs.allmodelcluster_name_col] = mc_modelcluster_combined[allmodelcluster_cluster_col].map(modelcluster2allmodelcluster_name_map)
    mc_modelcluster_combined[MetadataCols.simple_name_col] = mc_modelcluster_combined[allmodelcluster_cluster_col].map(modelcluster2allmodelcluster_simple_map).fillna(mc_modelcluster_combined[MetadataCols.simple_name_col]).fillna(MetadataCols.name_unknown)
    return modelcluster2allmodelcluster_name_map, modelcluster2allmodelcluster_simple_map


def assign_rows(metadata_df, rows_df):
    """
    rows_df's rows written over those of metadata_df with the same index (both indexed by the unique ID; rows_df's a
    subset): every column of rows_df, None and NaN included (DataFrame.update() skips them); a column metadata_df lacks
    is added (NaN on its other rows). The other columns and rows, the row order and the column order are kept.
    Returns the new metadata_df.
    """
    rows = metadata_df.index.get_indexer(rows_df.index)
    if (rows < 0).any():
        raise ValueError(f"Rows not in the compendium: {rows_df.index[rows < 0].tolist()[:3]}")
    metadata_df = metadata_df.copy()
    for col in rows_df.columns:
        values = rows_df[col].infer_objects()
        if col not in metadata_df.columns:
            metadata_df[col] = values.reindex(metadata_df.index)
            continue
        target = metadata_df[col].dtype
        if target != values.dtype:
            numeric = all(pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
                          for dtype in (target, values.dtype))
            if numeric and pd.api.types.is_integer_dtype(target) and values.notna().all() and (values % 1 == 0).all():
                values = values.astype(target)  # Whole numbers: the column stays an int one
            else:
                metadata_df[col] = metadata_df[col].astype(np.result_type(target, values.dtype) if numeric else object)
        metadata_df.iloc[rows, metadata_df.columns.get_loc(col)] = values.to_numpy()
    return metadata_df


def edited_sheet_error(metadata_edited, edited_ids, run_prefix, run_metadata_path):
    """The error for a --metadata-edited sheet none of whose rows is one of this run's filtered allmodelclusters (its MCIDs:
    edited_ids; this run's prefix: run_prefix)."""
    sheet_prefixes = sorted(pd.Series(edited_ids, dtype=str).str.rsplit(configs.MCID_SEP, n=1).str[0].unique())
    return ValueError(
        f"--metadata-edited {metadata_edited}: none of its {len(edited_ids)} rows is one of this run's filtered "
        f"allmodelclusters (by MCID, num_seqlets and motif_string): the sheet is from another run (its MCIDs: "
        f"{', '.join(prefix + '.*' for prefix in sheet_prefixes[:3])}; this run's: {run_prefix}.*). Re-export and "
        f"curate this run's C5 metadata ({run_metadata_path}), or drop --metadata-edited."
    )


def combine_references(mcs, names, safe):
    """MotifCompendium.combine(mcs, names) with each motif's reference name in source_compendium (as the TF atlas
    pipeline's, v1point1): a source_compendium column of mcs (the in vitro reference has one) is left out of the combine
    and restored in mcs afterwards (v1's combine() refuses it; next_version's replaced it with the names)."""
    source_col = "source_compendium"
    saved = []
    for mc_ref in mcs:
        if source_col in mc_ref.columns():
            saved.append((mc_ref, mc_ref.columns().index(source_col), mc_ref[source_col].copy()))
            mc_ref.delete_columns(source_col)
    try:
        return MotifCompendium.combine(mcs, names, safe=safe)
    finally:
        for mc_ref, loc, values in saved:
            mc_ref.metadata.insert(loc, source_col, values)


def annotate_family(metadata_df, tf_col, family_col):
    # Family: Remove number at end
    metadata_df[family_col] = metadata_df[tf_col].apply(
        lambda x: x[:-3] if (len(x) > 3 and x[-3:].isdigit()) else (x[:-2] if x[-2:].isdigit() else (x[:-1] if x[-1:].isdigit() else x))
    )

    # Family: If matched with known family
    for family in CompositeArgs.families:
        metadata_df.loc[metadata_df[tf_col].str.upper().str.contains(family), family_col] = family

    # MX = MAX
    metadata_df.loc[metadata_df[tf_col].str.contains("MX"), family_col] = "MAX"


def identify_composites(mc_allmodelcluster, mc_ref_direct_monomer, mc_ref_qc_cluster_name_dict, mc_ref_direct_monomer_all,
                        ic_scale=True):
    """
    The composites of mc_allmodelcluster (its filtered allmodelclusters), each with its reference subunits placed by
    the modified Bellman-Ford (utils_composite.run_modified_bellman_ford_composite(), with the combine's Bellman
    settings, CompositeArgs.bellman_*, but its similarity threshold CompositeArgs.subunit_sim_min_threshold), exactly
    as many as its labels: a di-composite the best pair of one reference motif of its core label and one of its flank
    label, a tri-composite (a subflank label) the best set of one of each of its core, flank and subflank labels
    (subunit_groups; the same motif may be in several, e.g. FOX::FOX). Per subunit (0: core, 1: flank, 2: subflank):
    name, cluster, score (cosine to its window), orientation, start, end and motif string, as Bellman trims and places
    it (subunit_trim_spans(): no other trimming), and its logo; the spacing between the core and the flank; the set's
    MotifCompendium similarity ({composite_reference}_similarity); num_subunit, the number placed. Positions are
    columns of the composite motif (a subunit may overhang either end). The columns of further subunits
    (CompositeArgs.max_submotifs_composite) are left empty. A tri-composite without an aligned set of its three labels
    falls back to its core and flank (a di-composite: subflank and its part of the label dropped; a warning).

    The subunit candidates of a core, flank or subflank label are its monomers of the composite reference
    (mc_ref_direct_monomer), else, when it has none there (every motif of the label is longer than
    CompositeArgs.monomer_max_length, e.g. CBFB, CAMTA, FERD3L, NFKB), its monomers of mc_ref_direct_monomer_all: the
    same reference without the length filter. The references are passed as loaded (IC-scaled once) and untrimmed:
    Bellman IC-scales and trims them itself (ic_scale, CompositeArgs.bellman_subunit_motif_trim).
    """
    # Identify composites
    mc_encode_composite = mc_allmodelcluster[(mc_allmodelcluster[MetadataCols.composite_col] == True)]
    if LabelCols.label_subflank_col not in mc_encode_composite.columns():
        mc_encode_composite.metadata[LabelCols.label_subflank_col] = None
    has_subflank = lambda mc: mc[LabelCols.label_subflank_col].astype("string").fillna("").str.len().gt(0).to_numpy()

    # Drop: Errors, Filter flag names
    prefix = CompositeArgs.composite_error_prefix
    subflank_error = mc_encode_composite[LabelCols.label_subflank_col].astype("string").str.startswith(prefix).fillna(False).astype(bool)
    mc_encode_composite = mc_encode_composite[~((mc_encode_composite[LabelCols.label_core_col].str.startswith(prefix))
                                                | (mc_encode_composite[LabelCols.label_flank_col].str.startswith(prefix))
                                                | subflank_error)]

    # Label: Family (a subflank's: tri-composites only)
    annotate_family(mc_encode_composite.metadata, tf_col=LabelCols.label_core_col, family_col=LabelCols.label_core_readable_col)
    annotate_family(mc_encode_composite.metadata, tf_col=LabelCols.label_flank_col, family_col=LabelCols.label_flank_readable_col)
    tri = has_subflank(mc_encode_composite)
    mc_encode_composite.metadata[LabelCols.label_subflank_readable_col] = None
    if tri.any():
        subflank_df = mc_encode_composite.metadata.loc[tri, [LabelCols.label_subflank_col]].copy()
        annotate_family(subflank_df, tf_col=LabelCols.label_subflank_col, family_col=LabelCols.label_subflank_readable_col)
        mc_encode_composite.metadata.loc[tri, LabelCols.label_subflank_readable_col] = subflank_df[LabelCols.label_subflank_readable_col].to_numpy()

    composite_ref_col = CompositeArgs.composite_ref_col
    ref_names = mc_ref_direct_monomer_all[MetadataCols.name_col].astype(str).to_numpy()
    ref_row_by_name = {name: row for row, name in enumerate(ref_names)}
    ref_motifs = mc_ref_direct_monomer_all.motifs  # (R, M, 4): as loaded (IC-scaled once), untrimmed
    M = ref_motifs.shape[1]
    trim = CompositeArgs.bellman_subunit_motif_trim
    idx_to_acgt = np.array(["A", "C", "G", "T"])
    n_sub = CompositeArgs.max_submotifs_composite
    fields = ["name", "cluster", "score", "alignment_rc", "alignment_h", "start", "end", VisualizeArgs.motif_string_col]
    roles = ("Core", "Flank", "Subflank")
    rows, logos, fallbacks = [], [[] for _ in range(n_sub)], []
    for motif_row, (_, row) in enumerate(mc_encode_composite.metadata.iterrows()):
        name_i = row[MetadataCols.name_col]
        labels_i = [(row[LabelCols.label_core_col], row[LabelCols.label_core_readable_col]),
                    (row[LabelCols.label_flank_col], row[LabelCols.label_flank_readable_col])]
        if tri[motif_row]:
            labels_i.append((row[LabelCols.label_subflank_col], row[LabelCols.label_subflank_readable_col]))

        # Reference: the monomers of each label (core, flank[, subflank])
        role_names = []
        for role, (label_j, label_family_j) in zip(roles, labels_i):
            names_j = sorted(_subunit_reference_names(mc_ref_direct_monomer, mc_ref_direct_monomer_all, label_j, label_family_j))
            if len(names_j) == 0:
                raise ValueError(f"{role} label '{label_j}' ({label_family_j}) not found in reference motifs.")
            role_names.append(names_j)

        # Target: the composite motif without its all-zero columns (from column first_col), at least M long
        motif_i = mc_encode_composite.motifs[motif_row]
        first_col = int(np.flatnonzero(np.abs(motif_i).sum(axis=1) > 0)[0])
        target_i = utils_motif.trim_motif(motif_i, 0)
        if target_i.shape[0] < M:
            target_i = np.pad(target_i, ((0, M - target_i.shape[0]), (0, 0)))

        # Bellman: exactly one motif of each label (a tri-composite without such a set: its core and flank)
        fallback_i = False
        while True:
            n_roles = len(role_names)
            names_i = [name for names_j in role_names for name in names_j]
            groups_i = np.array([j for j, names_j in enumerate(role_names) for _ in names_j])
            stack_i = ref_motifs[[ref_row_by_name[name] for name in names_i]]  # (F, M, 4)
            (score_i, sim_score_i, aligned_i, idx_i, rc_i, h_i, _) = utils_composite.run_modified_bellman_ford_composite(
                target_motif=target_i,
                subunit_motif_stack=stack_i,
                sim_threshold=CompositeArgs.subunit_sim_min_threshold,
                overlap_penalty_fraction=CompositeArgs.bellman_overlap_penalty_fraction,
                match_count_max=n_roles,
                match_count_penalty=CompositeArgs.bellman_match_count_penalty,
                match_count_fraction=CompositeArgs.bellman_match_count_fraction,
                subunit_motif_trim=trim,
                label_unsigned=True,
                allow_reverse_comp=True,
                ic_scale=ic_scale,
                target_similarity=CompositeArgs.bellman_target_similarity,
                collapse=CompositeArgs.bellman_collapse,
                subunit_groups=groups_i,
            )
            if len(idx_i) == n_roles and sorted(groups_i[idx_i].tolist()) == list(range(n_roles)):
                break
            if n_roles == 3:
                logging.warning(f"Composite {name_i}: no set of a core ('{labels_i[0][0]}'), a flank ('{labels_i[1][0]}') and a "
                                f"subflank ('{labels_i[2][0]}') reference motif aligned: its core and flank (a di-composite)")
                role_names, labels_i, fallback_i = role_names[:2], labels_i[:2], True
                continue
            raise ValueError(f"Composite {name_i}: no pair of a core ('{labels_i[0][0]}') and a flank ('{labels_i[1][0]}') "
                             f"reference motif aligned (matches: {[names_i[k] for k in idx_i]})")
        spans_i = utils_composite.subunit_trim_spans(stack_i, trim, ic_scale=ic_scale)  # (F, 2): Bellman's trimming

        # The target as Bellman scores it (IC-scaled, unsigned, M-1 columns past either end): each subunit's window
        target_scored = np.abs(utils_motif.ic_scale(target_i) if ic_scale else target_i)
        target_scored = np.pad(target_scored, ((M - 1, M - 1), (0, 0)))

        # Per subunit, by role: 0 core, 1 flank, 2 subflank
        out = {MetadataCols.unique_id_col: row[MetadataCols.unique_id_col],
               f"{composite_ref_col}_similarity": float(sim_score_i),
               MetadataCols.num_subunit_col: n_roles}
        if fallback_i:  # Its core and flank: a di-composite (its label's first two parts)
            fallbacks.append((motif_row, "::".join(str(row[LabelCols.label_col]).split("::")[:2])))
        intervals = []
        for j in range(n_roles):
            k = int(np.flatnonzero(groups_i[idx_i] == j)[0])  # The match of this role
            f, rc, h = int(idx_i[k]), bool(rc_i[k]), int(h_i[k])
            s0, s1 = spans_i[f]
            segment = stack_i[f][s0:s1]  # The reference motif as Bellman trimmed it, as loaded
            segment = segment[::-1, ::-1] if rc else segment  # As it matched
            start = h - (M - 1) + first_col  # In the composite motif's columns
            end = start + (s1 - s0)
            window, subunit = target_scored[h:h + (s1 - s0)], aligned_i[k][h:h + (s1 - s0)]
            norm = np.linalg.norm(window) * np.linalg.norm(subunit)
            out.update({
                f"{composite_ref_col}_name{j}": names_i[f],
                f"{composite_ref_col}_cluster{j}": mc_ref_qc_cluster_name_dict.get(names_i[f]),
                f"{composite_ref_col}_score{j}": float((window * subunit).sum() / norm) if norm > 0 else 0.0,
                f"{composite_ref_col}_alignment_rc{j}": rc,
                f"{composite_ref_col}_alignment_h{j}": start,
                f"{composite_ref_col}_start{j}": start,
                f"{composite_ref_col}_end{j}": end,
                f"{composite_ref_col}_{VisualizeArgs.motif_string_col}{j}": "".join(
                    idx_to_acgt[segment[np.abs(segment).sum(axis=1) > 0].argmax(axis=1)]),
            })
            intervals.append((start, end))
            logos[j].append(segment)
        for j in range(n_roles, n_sub):  # Further subunits: none
            out.update({f"{composite_ref_col}_{field}{j}": None for field in fields})
            logos[j].append(None)

        # Spacing: the gap between the core and the flank (negative: they overlap)
        (start0, end0), (start1, end1) = intervals[:2]
        out[f"{composite_ref_col}_spacing"] = max(start1 - end0, start0 - end1)
        rows.append(out)

    # Apply: Metadata (by position), logos
    if len(rows) == 0:  # No composites: their subunit columns and logos, without rows (the outputs' columns)
        for col in ([f"{composite_ref_col}_similarity"] + [f"{composite_ref_col}_{field}{j}" for j in range(n_sub) for field in fields]
                    + [f"{composite_ref_col}_spacing"]):
            mc_encode_composite.metadata[col] = pd.Series(dtype=object)
        for j in range(n_sub):
            image_name = f"{composite_ref_col}_logo{j}"
            if image_name in mc_encode_composite.images():
                mc_encode_composite.delete_images(image_name)
            mc_encode_composite.set_images(image_name=image_name, images=[])
        return mc_encode_composite
    subunit_df = pd.DataFrame(rows)
    if not (subunit_df[MetadataCols.unique_id_col].to_numpy() == mc_encode_composite[MetadataCols.unique_id_col].to_numpy()).all():
        raise ValueError("Composite subunits are not in the order of the composites")
    for col in subunit_df.columns:
        if col != MetadataCols.unique_id_col:
            mc_encode_composite.metadata[col] = subunit_df[col].to_numpy()
    # Tri-composites placed as their core and flank: di-composites (no subflank; the label's first two parts)
    for motif_row, label in fallbacks:
        for col, value in ((LabelCols.label_subflank_col, None), (LabelCols.label_subflank_readable_col, None), (LabelCols.label_col, label)):
            mc_encode_composite.metadata[col] = mc_encode_composite.metadata[col].astype(object)
            mc_encode_composite.metadata.iloc[motif_row, mc_encode_composite.metadata.columns.get_loc(col)] = value
    for j in range(n_sub):  # Each role's logo: of the composites with that subunit, none for the others
        image_name = f"{composite_ref_col}_logo{j}"
        if image_name in mc_encode_composite.images():
            mc_encode_composite.delete_images(image_name)
        has_j = np.array([segment is not None for segment in logos[j]])
        segments = [segment for segment in logos[j] if segment is not None]
        stack = None
        if segments:
            width = max(len(segment) for segment in segments)
            stack = np.stack([np.pad(segment, ((0, width - len(segment)), (0, 0))) for segment in segments])
        if has_j.all():  # Every composite (the core, the flank)
            mc_tri = mc_encode_composite
            mc_tri.add_logos(stack, image_name, trim=0)
            continue
        images = [None] * len(mc_encode_composite)
        if has_j.any():  # The tri-composites' subflank
            mc_tri = mc_encode_composite[has_j.tolist()]
            mc_tri.add_logos(stack, image_name, trim=0)
            for position, image in zip(np.flatnonzero(has_j), mc_tri.get_images(image_name)):
                images[position] = image
        mc_encode_composite.set_images(image_name=image_name, images=images)
    return mc_encode_composite


def _reference_label_mask(mc_ref, label_i, label_family_i):
    """Reference motifs of a core or flank label: by family, else TF, of the label, else of its family, else of each part."""
    if (label_i in mc_ref[ReferenceMatchCols.ref_family_col].unique()):
        return mc_ref[ReferenceMatchCols.ref_family_col] == label_i
    elif (label_i in mc_ref[ReferenceMatchCols.ref_tf_col].unique()):
        return mc_ref[ReferenceMatchCols.ref_tf_col] == label_i
    elif (label_family_i in mc_ref[ReferenceMatchCols.ref_family_col].unique()):
        return mc_ref[ReferenceMatchCols.ref_family_col] == label_family_i
    elif (label_family_i in mc_ref[ReferenceMatchCols.ref_tf_col].unique()):
        return mc_ref[ReferenceMatchCols.ref_tf_col] == label_family_i
    mask = pd.Series([False] * len(mc_ref), index=mc_ref.metadata.index)
    for label_j in label_i.split("-"):
        if label_j in mc_ref[ReferenceMatchCols.ref_family_col].unique():
            mask |= mc_ref[ReferenceMatchCols.ref_family_col] == label_j
        elif label_j in mc_ref[ReferenceMatchCols.ref_tf_col].unique():
            mask |= mc_ref[ReferenceMatchCols.ref_tf_col] == label_j
    if pd.notna(label_family_i):
        for label_family_j in label_family_i.split("-"):
            if label_family_j in mc_ref[ReferenceMatchCols.ref_family_col].unique():
                mask |= mc_ref[ReferenceMatchCols.ref_family_col] == label_family_j
            elif label_family_j in mc_ref[ReferenceMatchCols.ref_tf_col].unique():
                mask |= mc_ref[ReferenceMatchCols.ref_tf_col] == label_family_j
    return mask


def _subunit_reference_names(mc_ref_direct_monomer, mc_ref_direct_monomer_all, label_i, label_family_i):
    """Names of the subunit candidates of a core or flank label: its composite-reference monomers, else all of its monomers."""
    for mc_ref in (mc_ref_direct_monomer, mc_ref_direct_monomer_all):
        mask = _reference_label_mask(mc_ref, label_i, label_family_i)
        if mask.sum() > 0:
            return set(mc_ref[MetadataCols.name_col][mask.to_numpy()])
    return set()


def export_composites(mc_allmodelcluster, mc_encode_composite, composite_paths_ns, all_paths_tsv, html_column_desc_dict):
    """
    The inputs of the ISM cooperativity runs (pipeline_encode_composite_ism.py), in <composite-dir>: the composites'
    metadata (per motif and per model), .mc and HTML, and the HTML of the decomposition of every motif (mc_allmodelcluster).
    """
    composite_ref_col = CompositeArgs.composite_ref_col

    # HTML: Modified Bellman-Ford
    html_columns_allmodelcluster = [html_col for html_col in VisualizeArgs.html_columns if html_col in (mc_allmodelcluster.columns() + mc_allmodelcluster.images())]
    html_column_desc_dict_allmodelcluster = {col: html_column_desc_dict.get(col, col) for col in html_columns_allmodelcluster}

    os.makedirs(os.path.dirname(composite_paths_ns.html_mbf_path), exist_ok=True)
    mc_allmodelcluster.summary_table_html(
        html_out=composite_paths_ns.html_mbf_path,
        columns=[
            MetadataCols.name_col, MetadataCols.composite_col, MetadataCols.num_subunit_col,
            CompositeArgs.bellman_score_col, CompositeArgs.bellman_sim_col, CompositeArgs.bellman_align_col,
            CompositeArgs.bellman_name_col, CompositeArgs.bellman_label_col, CompositeArgs.bellman_logo_col,
            f'{LabelCols.best_label_ref_col}_score0', f'{LabelCols.best_label_ref_col}_name0', f'{LabelCols.best_label_ref_col}_logo0',
        ],
        logo_trimming=VisualizeArgs.html_logo_trim,
        editable=True,
        column_desc_dict=html_column_desc_dict_allmodelcluster,
    )

    # Save metadata
    mc_encode_composite.metadata = mc_encode_composite.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore')
    os.makedirs(os.path.dirname(composite_paths_ns.metadata_composite_path), exist_ok=True)
    mc_encode_composite.metadata.to_csv(composite_paths_ns.metadata_composite_path, sep="\t", index=False)

    # Metadata (row = per model): the models each composite is tested in
    mc_encode_composite_metadata_explode = mc_encode_composite.metadata.copy()
    mc_encode_composite_metadata_explode[MetadataCols.id_col] = mc_encode_composite_metadata_explode[MetadataCols.id_col].str.split(",")
    mc_encode_composite_metadata_explode = mc_encode_composite_metadata_explode.explode(MetadataCols.id_col)

    mc_encode_composite_metadata_model = mc_encode_composite_metadata_explode.groupby(MetadataCols.id_col, as_index=False)[MetadataCols.name_col].agg(
        lambda x: ",".join(pd.unique(x.dropna().astype(str)))
    ) if len(mc_encode_composite_metadata_explode) else pd.DataFrame(columns=[MetadataCols.id_col, MetadataCols.name_col])  # No composites: no models (the ISM stage runs none)
    mc_encode_composite_metadata_model[MetadataCols.num_constituents_col] = mc_encode_composite_metadata_model[MetadataCols.name_col].str.split(",").str.len()
    if all_paths_tsv:
        # Model metadata: one row per (model, head); the model-level columns are the same for both heads
        all_paths_df = pd.read_csv(all_paths_tsv, sep="\t", header=0)
        all_paths_model_df = all_paths_df.drop_duplicates('experiment').set_index('experiment')
        mc_encode_composite_metadata_model[MetadataCols.model_col] = mc_encode_composite_metadata_model[MetadataCols.id_col].map(all_paths_model_df[MetadataCols.model_col])  # bpnet, chrombpnet, procapnet
        mc_encode_composite_metadata_model[MetadataCols.assay_col] = mc_encode_composite_metadata_model[MetadataCols.id_col].map(all_paths_model_df[MetadataCols.assay_col])
        mc_encode_composite_metadata_model[VisualizeArgs.atlas_col] = mc_encode_composite_metadata_model[MetadataCols.id_col].map(all_paths_model_df[VisualizeArgs.atlas_col])  # TF, Chrom, ProCap
    else:
        logging.info("No --all-paths-tsv: the per-model composite metadata has no model, assay or atlas columns.")

    os.makedirs(os.path.dirname(composite_paths_ns.metadata_composite_model_path), exist_ok=True)
    mc_encode_composite_metadata_model.to_csv(composite_paths_ns.metadata_composite_model_path, sep="\t", index=False)

    # Save summary table HTML: the subunits (identify_composites(): Bellman's core, flank and a tri-composite's subflank)
    html_columns_allmodelcluster = [f"{composite_ref_col}_similarity", f"{composite_ref_col}_spacing", MetadataCols.num_subunit_col] + [
            col
            for i in range(CompositeArgs.max_submotifs_composite)
            for col in [
                f"{composite_ref_col}_name{i}",
                f'{composite_ref_col}_cluster{i}',
                f"{composite_ref_col}_score{i}",
                f"{composite_ref_col}_logo{i}",
                f"{composite_ref_col}_alignment_rc{i}",
                f"{composite_ref_col}_alignment_h{i}",
                f"{composite_ref_col}_start{i}",
                f"{composite_ref_col}_end{i}",
                f"{composite_ref_col}_{VisualizeArgs.motif_string_col}{i}",
            ]
        ] + [
        html_col for html_col in VisualizeArgs.html_columns if html_col in (mc_encode_composite.columns() + mc_encode_composite.images())
    ]

    os.makedirs(os.path.dirname(composite_paths_ns.html_composite_path), exist_ok=True)
    mc_encode_composite.summary_table_html(
        html_out=composite_paths_ns.html_composite_path,
        columns=html_columns_allmodelcluster,
        logo_trimming=VisualizeArgs.html_logo_trim,
        editable=True,
        column_desc_dict=html_column_desc_dict,
    )

    # Save MotifCompendium: ENCODE composites
    os.makedirs(os.path.dirname(composite_paths_ns.mc_composite_path), exist_ok=True)
    save_replace(mc_encode_composite, composite_paths_ns.mc_composite_path)
    logging.info(f"Composites: {len(mc_encode_composite)} of {len(mc_allmodelcluster)} filtered allmodelclusters, in "
                 f"{len(mc_encode_composite_metadata_model)} models: {composite_paths_ns.composite_dir}")


#### EXPORT: FUNCTIONS ---------------------------------------------------------
def motif_category_types(motif_index_df, name_col, flag_col, filtered_names):
    """Each motif's category (DirectTypeArgs.category_types): from its atlas, direct type, filter flag (flag_col) and
    cluster of the level (name_col; filtered_names: those of the level's filtered clusters). The motif index's
    category (export_allmodelcluster_constituents(): the allmodelclusters), or the encodecluster level's."""
    # Unvalidated: a cluster named name_unknown. As strings: a level whose kept rows have no cluster name (all NaN,
    # read back from its TSV as float) has no .str
    unvalidated = motif_index_df[name_col].astype("string").str.contains(MetadataCols.name_unknown, na=False).to_numpy()
    in_filtered = motif_index_df[name_col].isin(filtered_names).to_numpy()
    kept = (motif_index_df[flag_col] == False).to_numpy() & in_filtered
    return np.select(
        [
            # TF Atlas: Direct (any kept Direct A/B-NZ/B-Z/C motif stays Direct)
            ((motif_index_df[VisualizeArgs.atlas_col] == EncodeCombineArgs.tfatlas_id)
             & (motif_index_df[DirectTypeArgs.direct_type_col].isin(DirectTypeArgs.direct_types[:4]))
             & kept),
            # TF Atlas: Indirect
            ((motif_index_df[VisualizeArgs.atlas_col] == EncodeCombineArgs.tfatlas_id)
             & (~motif_index_df[DirectTypeArgs.direct_type_col].isin(DirectTypeArgs.direct_types[:4]))
             & kept
             & (~unvalidated)),
            # TF Atlas: Unvalidated
            ((motif_index_df[VisualizeArgs.atlas_col] == EncodeCombineArgs.tfatlas_id)
             & (~motif_index_df[DirectTypeArgs.direct_type_col].isin(DirectTypeArgs.direct_types[:4]))
             & kept
             & (unvalidated)),
            # TF Atlas: Non-canonical
            ((motif_index_df[VisualizeArgs.atlas_col] == EncodeCombineArgs.tfatlas_id)
             & (~kept)),
            # Chromatin Atlas: Canonical
            ((motif_index_df[VisualizeArgs.atlas_col] == EncodeCombineArgs.chromatlas_id)
             & kept
             & (~unvalidated)),
            # Chromatin Atlas: Unvalidated
            ((motif_index_df[VisualizeArgs.atlas_col] == EncodeCombineArgs.chromatlas_id)
             & kept
             & (unvalidated)),
            # Chromatin Atlas: Non-canonical
            ((motif_index_df[VisualizeArgs.atlas_col] == EncodeCombineArgs.chromatlas_id)
             & (~kept)),
            # ProCap Atlas: Canonical
            ((motif_index_df[VisualizeArgs.atlas_col] == EncodeCombineArgs.procapatlas_id)
             & kept
             & (~unvalidated)),
            # ProCap Atlas: Unvalidated
            ((motif_index_df[VisualizeArgs.atlas_col] == EncodeCombineArgs.procapatlas_id)
             & kept
             & (unvalidated)),
            # ProCap Atlas: Non-canonical
            ((motif_index_df[VisualizeArgs.atlas_col] == EncodeCombineArgs.procapatlas_id)
             & (~kept)),
        ],
        [
            DirectTypeArgs.category_types[0],
            DirectTypeArgs.category_types[1],
            DirectTypeArgs.category_types[3],
            DirectTypeArgs.category_types[4],
            DirectTypeArgs.category_types[2],
            DirectTypeArgs.category_types[3],
            DirectTypeArgs.category_types[4],
            DirectTypeArgs.category_types[2],
            DirectTypeArgs.category_types[3],
            DirectTypeArgs.category_types[4],
        ],
        default=DirectTypeArgs.category_types[4]
    )


def recompile_allmodelcluster_metadata(args, mc_allmodelcluster):
    """
    The biosample and tissue annotations of the allmodelclusters (mc_allmodelcluster, in place), recompiled from the
    atlases' initial metadata (--{tf,chrom,procap}-init-metadata) by their experiments (ID): the sanitized values, each
    once, sorted. Before the composites are taken from the allmodelclusters (export_composites()) and the ENCODE compendia
    written (export_allmodelcluster_level()).
    """
    #### Aggregate: Metadata ----------------------------------
    logging.info("Recompiling metadata from the atlases' initial metadata...")

    # Load the original per-atlas metadata.  This stage has no ``--metadata``
    # argument: the final ENCODE compendium contains motifs from both atlases,
    # so the source annotations must be assembled from their two initial
    # metadata tables rather than from the curated QC-edit sheet.
    def read_initial_metadata(metadata_path, atlas_name):
        if metadata_path.endswith(".csv"):
            metadata_df = pd.read_csv(metadata_path, dtype="string")
        elif metadata_path.endswith(".tsv"):
            metadata_df = pd.read_csv(metadata_path, sep="\t", dtype="string")
        else:
            raise ValueError(
            "Initial metadata must be a CSV or TSV file: "
            f"{metadata_path}"
            )
        # Tissue annotations: the column was named "celltype" in metadata tables before 2026-12-17
        if TissueCols.tissue_col not in metadata_df.columns and TissueCols.legacy_tissue_col in metadata_df.columns:
            logging.warning(f"{metadata_path}: legacy column {TissueCols.legacy_tissue_col!r} renamed {TissueCols.tissue_col!r}")
            metadata_df = metadata_df.rename(columns={TissueCols.legacy_tissue_col: TissueCols.tissue_col})
        metadata_df[VisualizeArgs.atlas_col] = atlas_name
        return metadata_df

    allmodelcluster_metadata_df = pd.concat(
        (
            read_initial_metadata(args.tf_init_metadata, EncodeCombineArgs.tfatlas_id),
            read_initial_metadata(args.chrom_init_metadata, EncodeCombineArgs.chromatlas_id),
            read_initial_metadata(args.procap_init_metadata, EncodeCombineArgs.procapatlas_id),
        ),
        ignore_index=True,
        sort=False,
    )

    # Metadata: Recompile
    metadata_recompile_cols = [
        MetadataCols.biosample_col,
        TissueCols.tissue_col,
        TissueCols.organ_col,
        TissueCols.slim_cell_col,
        TissueCols.slim_organ_col,
        TissueCols.slim_dev_col,
        TissueCols.slim_system_col,
    ]
    required_metadata_cols = [MetadataCols.id_col, *metadata_recompile_cols]
    missing_metadata_cols = [
        col for col in required_metadata_cols if col not in allmodelcluster_metadata_df.columns
    ]
    if missing_metadata_cols:
        raise ValueError(
            "Initial atlas metadata is missing required columns: "
            + ", ".join(missing_metadata_cols)
        )

    # Clean up metadata
    allmodelcluster_metadata_df[metadata_recompile_cols] = (
        allmodelcluster_metadata_df[metadata_recompile_cols]
        .astype("string")
        .apply(lambda s: (
            s.str.replace(r"[ '\t]+", "-", regex=True)
                .str.replace(r"-+", "-", regex=True)
                .str.strip("-")
        ))
    )

    # Recompile metadata: each comma-separated value once (a cell may hold several)
    def join_unique(values):
        values = values.dropna().astype(str)
        return ",".join(sorted({part for value in values for part in value.split(",") if part != ""}))

    def recompile_metadata(mc_allmodelcluster_i, allmodelcluster_metadata_df, recompile_cols):
        rows_to_ids = (
            mc_allmodelcluster_i.metadata[[MetadataCols.id_col]]
            .assign(_row=mc_allmodelcluster_i.metadata.index)
            .assign(_encid=lambda d: d[MetadataCols.id_col].astype(str).str.split(","))
            .explode("_encid")
        )

        merged = rows_to_ids.merge(
            allmodelcluster_metadata_df,
            left_on="_encid",
            right_on=MetadataCols.id_col,
            how="left",
            suffixes=("", "_source"),
        )

        compiled = (
            merged.groupby("_row")[recompile_cols]
            .agg(join_unique)
            .reindex(mc_allmodelcluster_i.metadata.index)
            .fillna("")
        )

        mc_allmodelcluster_i.metadata.loc[:, recompile_cols] = compiled

    # Recompile metadata: the whole compendium, before its composites, filtered and removed allmodelclusters are exported
    recompile_metadata(mc_allmodelcluster, allmodelcluster_metadata_df, metadata_recompile_cols)


def export_allmodelcluster_level(args, mc_allmodelcluster, mc_modelcluster_combined, html_column_desc_dict):
    """
    Write the ENCODE compendium out: mc_allmodelcluster is the whole compendium (filtered and removed, by filter_flag_col;
    its annotations recompiled: recompile_allmodelcluster_metadata()). In <output-dir>: the ENCODE compendia (all,
    filtered, removed: .mc, HTML, MEME, metadata TSV, MoDISco H5 with --export-modisco) and the combined modelclusters.
    The levels below: export_allmodelcluster_constituents().
    """
    paths = allmodelcluster_paths(args)

    # #### Visualize HTML
    # # Add: Notes
    # mc_allmodelcluster.metadata[notes_col] = None
    # mc_allmodelcluster.metadata[checked_col] = None

    # Create HTML
    html_columns_allmodelcluster = [html_col for html_col in VisualizeArgs.html_columns if html_col in (mc_allmodelcluster.columns() + mc_allmodelcluster.images())]
    html_column_desc_dict_allmodelcluster = {col: html_column_desc_dict.get(col, col) for col in html_columns_allmodelcluster}

    os.makedirs(os.path.dirname(paths.html_allmodelcluster_path), exist_ok=True)
    mc_allmodelcluster.summary_table_html(
        html_out=paths.html_allmodelcluster_path,
        columns=html_columns_allmodelcluster,
        logo_trimming=VisualizeArgs.html_logo_trim,
        editable=True,
        column_desc_dict=html_column_desc_dict_allmodelcluster,
    )

    os.makedirs(os.path.dirname(paths.html_allmodelcluster_filtered_path), exist_ok=True)
    mc_allmodelcluster_filtered = mc_allmodelcluster[~mc_allmodelcluster[FilterArgs.filter_flag_col]]
    mc_allmodelcluster_filtered.summary_table_html(
        html_out=paths.html_allmodelcluster_filtered_path,
        columns=html_columns_allmodelcluster,
        logo_trimming=VisualizeArgs.html_logo_trim,
        editable=True,
        column_desc_dict=html_column_desc_dict_allmodelcluster,
    )

    mc_allmodelcluster_removed = mc_allmodelcluster[mc_allmodelcluster[FilterArgs.filter_flag_col]]
    if getattr(args, "save_all", False):
        os.makedirs(os.path.dirname(paths.html_allmodelcluster_removed_path), exist_ok=True)
        mc_allmodelcluster_removed.summary_table_html(
            html_out=paths.html_allmodelcluster_removed_path,
            columns=html_columns_allmodelcluster,
            logo_trimming=VisualizeArgs.html_logo_trim,
            editable=True,
            column_desc_dict=html_column_desc_dict_allmodelcluster,
        )

    # # Create HTML: Edited
    # html_columns_allmodelcluster = [html_col for html_col in html_columns if html_col in (mc_allmodelcluster.columns() + mc_allmodelcluster.images())]
    # html_column_desc_dict_allmodelcluster = {col: html_column_desc_dict.get(col, col) for col in html_columns_allmodelcluster}

    # os.makedirs(os.path.dirname(paths.html_allmodelcluster_edited_path), exist_ok=True)
    # mc_allmodelcluster.summary_table_html(
    #     html_out=paths.html_allmodelcluster_edited_path,
    #     columns=html_columns_allmodelcluster,
    #     logo_trimming=html_logo_trim,
    #     editable=True,
    #     column_desc_dict=html_column_desc_dict_allmodelcluster,
    # )

    # os.makedirs(os.path.dirname(paths.html_allmodelcluster_edited_filtered_path), exist_ok=True)
    # mc_allmodelcluster_filtered = mc_allmodelcluster[~mc_allmodelcluster[filter_flag_col]]
    # mc_allmodelcluster_filtered.summary_table_html(
    #     html_out=paths.html_allmodelcluster_edited_filtered_path,
    #     columns=html_columns_allmodelcluster+['checked', f'{qc_col}_name0', f'{qc_col}_score0'],
    #     logo_trimming=html_logo_trim,
    #     editable=True,
    #     column_desc_dict=html_column_desc_dict_allmodelcluster,
    # )

    # os.makedirs(os.path.dirname(paths.html_allmodelcluster_edited_removed_path), exist_ok=True)
    # mc_allmodelcluster_removed = mc_allmodelcluster[mc_allmodelcluster[filter_flag_col]]
    # mc_allmodelcluster_removed.summary_table_html(
    #     html_out=paths.html_allmodelcluster_edited_removed_path,
    #     columns=html_columns_allmodelcluster + [filter_flag_col, filter_flag_type_col, f'{qc_col}_score0'],
    #     logo_trimming=html_logo_trim,
    #     editable=True,
    #     column_desc_dict=html_column_desc_dict_allmodelcluster,
    # )

    # Clean up
    mc_allmodelcluster.metadata = mc_allmodelcluster.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore')
    mc_allmodelcluster_filtered.metadata = mc_allmodelcluster_filtered.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore')
    mc_allmodelcluster_removed.metadata = mc_allmodelcluster_removed.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore')
    mc_modelcluster_combined.metadata = mc_modelcluster_combined.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore')

    # Save MotifCompendium: ENCODE
    os.makedirs(os.path.dirname(paths.mc_allmodelcluster_path), exist_ok=True)
    mc_allmodelcluster.save(paths.mc_allmodelcluster_path)

    os.makedirs(os.path.dirname(paths.mc_allmodelcluster_filtered_path), exist_ok=True)
    mc_allmodelcluster_filtered.save(paths.mc_allmodelcluster_filtered_path)

    if getattr(args, "save_all", False):
        os.makedirs(os.path.dirname(paths.mc_allmodelcluster_removed_path), exist_ok=True)
        mc_allmodelcluster_removed.save(paths.mc_allmodelcluster_removed_path)

    os.makedirs(os.path.dirname(paths.mc_modelcluster_combined_path), exist_ok=True)
    mc_modelcluster_combined.save(paths.mc_modelcluster_combined_path)

    # Load MotifCompendium: ENCODE
    # mc_modelcluster_combined = MotifCompendium.load(paths.mc_modelcluster_combined_path, safe=safe)


    # ### Export
    # Export as MEME txt
    os.makedirs(os.path.dirname(paths.meme_allmodelcluster_path), exist_ok=True)
    utils_analysis.export_compendium_meme(
        mc=mc_allmodelcluster,
        name_col=MetadataCols.name_col,
        save_loc=paths.meme_allmodelcluster_path,
        trim_importance=(1/(2*mc_allmodelcluster.motifs.shape[1])), probabilities=False,
    )

    os.makedirs(os.path.dirname(paths.meme_allmodelcluster_filtered_path), exist_ok=True)
    utils_analysis.export_compendium_meme(
        mc=mc_allmodelcluster_filtered,
        name_col=MetadataCols.name_col,
        save_loc=paths.meme_allmodelcluster_filtered_path,
        trim_importance=(1/(2*mc_allmodelcluster_filtered.motifs.shape[1])), probabilities=False,
    )

    if getattr(args, "save_all", False):
        os.makedirs(os.path.dirname(paths.meme_allmodelcluster_removed_path), exist_ok=True)
        utils_analysis.export_compendium_meme(
            mc=mc_allmodelcluster_removed,
            name_col=MetadataCols.name_col,
            save_loc=paths.meme_allmodelcluster_removed_path,
            trim_importance=(1/(2*mc_allmodelcluster_removed.motifs.shape[1])), probabilities=False,
        )

    # Metadata TSV
    os.makedirs(os.path.dirname(paths.metadata_modelcluster_combined_path), exist_ok=True)
    mc_modelcluster_combined.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore').to_csv(paths.metadata_modelcluster_combined_path, sep="\t", index=False)

    os.makedirs(os.path.dirname(paths.metadata_allmodelcluster_path), exist_ok=True)
    mc_allmodelcluster.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore').to_csv(paths.metadata_allmodelcluster_path, sep="\t", index=False)

    os.makedirs(os.path.dirname(paths.metadata_allmodelcluster_path), exist_ok=True)
    mc_allmodelcluster_filtered.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore').to_csv(paths.metadata_allmodelcluster_filtered_path, sep="\t", index=False)

    os.makedirs(os.path.dirname(paths.metadata_allmodelcluster_path), exist_ok=True)
    if getattr(args, "save_all", False):
        mc_allmodelcluster_removed.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore').to_csv(paths.metadata_allmodelcluster_removed_path, sep="\t", index=False)

    # MoDISco HDF5 (--export-modisco), as the atlas pipelines' levels: pattern names may hold no "/" (e.g. a removed
    # high-GC/AT_0 of runs before 2026-11-25), "." in its place
    if getattr(args, "export_modisco", False):
        modisco_name_col = "_modisco_name"
        modisco_exports = [(mc_allmodelcluster, paths.modisco_allmodelcluster_path),
                           (mc_allmodelcluster_filtered, paths.modisco_allmodelcluster_filtered_path)]
        if getattr(args, "save_all", False):
            modisco_exports.append((mc_allmodelcluster_removed, paths.modisco_allmodelcluster_removed_path))
        for mc_export, modisco_path in modisco_exports:
            os.makedirs(os.path.dirname(modisco_path), exist_ok=True)
            mc_export[modisco_name_col] = mc_export[MetadataCols.name_col].astype(str).str.replace("/", ".", regex=False).to_numpy()
            try:
                utils_analysis.export_compendium_modisco(mc=mc_export, name_col=modisco_name_col, save_loc=modisco_path)
            finally:
                mc_export.delete_columns(modisco_name_col)
            if args.verbose:
                logging.info(f'Saved at: {modisco_path}')



def export_level_flag(args, mc_level_flag, mc_level_dir, mc_level_suffix, suffix_flag, level, column_desc_dict):
    """
    One flag slice of an atlas level, into the atlas pipeline's directory (mc_level_dir), as the atlas pipelines name
    it ({file_general}{mc_level_suffix}{suffix_flag}{suffix}{filetype}): MEME, MoDISco H5 (--export-modisco), metadata
    TSV, HTML (but at the motif level: no logos to summarise; column_desc_dict: its column descriptions) and .mc.
    export_allmodelcluster_constituents(), export_encodecluster_constituents().
    """

    def out_path(subdir, suffix, suffix_filetype):
        file_name = (EncodeCombineArgs.file_general + mc_level_suffix + suffix_flag
                     + suffix + suffix_filetype)
        path = os.path.join(mc_level_dir, subdir, file_name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    # MEME txt
    path = out_path('export', '', '.meme.txt')
    utils_analysis.export_compendium_meme(
        mc=mc_level_flag,
        name_col=MetadataCols.name_col,
        save_loc=path,
        trim_importance=(1/(2*mc_level_flag.motifs.shape[1])), probabilities=False,
    )
    if args.verbose:
        logging.info(f'Saved at: {path}')

    # MoDISco HDF5
    if args.export_modisco:
        path = out_path('export', '', '.h5')
        export_modisco_named(mc_level_flag, path)
        if args.verbose:
            logging.info(f'Saved at: {path}')

    # Metadata TSV
    path = out_path('metadata', EncodeCombineArgs.suffix_metadata, '.tsv')
    mc_level_flag.metadata.to_csv(path, sep="\t", index=False)
    if args.verbose:
        logging.info(f'Saved at: {path}')

    # HTML summary table: Clusters only, motifs have no logos to summarise
    if level != 'motif':
        path = out_path('html', '', '.html')
        html_columns_level = [html_col for html_col in VisualizeArgs.html_columns
                              if html_col in (mc_level_flag.columns() + mc_level_flag.images())]
        mc_level_flag.summary_table_html(
            html_out=path,
            columns=html_columns_level,
            logo_trimming=VisualizeArgs.html_logo_trim,
            editable=True,
            column_desc_dict=column_desc_dict,
        )
        if args.verbose:
            logging.info(f'Saved at: {path}')

    # MotifCompendium object
    path = out_path('mc', '', '.mc')
    save_replace(mc_level_flag, path)
    if args.verbose:
        logging.info(f'Saved at: {path}')


def export_allmodelcluster_constituents(args, mc_allmodelcluster, mc_modelcluster_combined, modelcluster2allmodelcluster_name_map,
                            modelcluster2allmodelcluster_simple_map, allmodelcluster_cluster_col, html_column_desc_dict):
    """
    The allmodelclusters, propagated to every level below (after export_allmodelcluster_level(); --update-constituents only: on their own,
    from the combine's saved outputs, run_allmodelcluster_constituents()). modelcluster2allmodelcluster_*_map map each allmodelcluster of
    mc_modelcluster_combined (allmodelcluster_cluster_col) to its name and simple name in mc_allmodelcluster. In the atlas
    pipelines' directories: every level's compendia (all, filtered, removed: .mc, metadata TSV, MEME, HTML but at the
    motif level) and the motif indexes, with their allmodelcluster, final filter flags, flag types (a removed row: its
    allmodelcluster's, else its own; a kept row: none) and confidence, over the atlas pipelines' own files (each level's modelcluster: the atlas pipelines' update of their levels); in <output-dir>, the
    ENCODE motif index. The FiNeMo hits are annotated by pipeline_encode_hits.py, from these outputs.
    """
    paths = allmodelcluster_paths(args)
    mc_allmodelcluster_filtered = mc_allmodelcluster[~mc_allmodelcluster[FilterArgs.filter_flag_col].astype(bool).to_numpy()]
    # The levels' HTML column descriptions: the allmodelcluster level's (export_allmodelcluster_level())
    html_columns_allmodelcluster = [html_col for html_col in VisualizeArgs.html_columns if html_col in (mc_allmodelcluster.columns() + mc_allmodelcluster.images())]
    html_column_desc_dict_allmodelcluster = {col: html_column_desc_dict.get(col, col) for col in html_columns_allmodelcluster}

    # ### Motif index
    # Load MotifCompendium
    mc_counts_tf = MotifCompendium.load(paths.mc_counts_tf_path, safe=args.safe)
    mc_cluster_counts_tf = MotifCompendium.load(paths.mc_cluster_counts_tf_path, safe=args.safe)
    mc_contribcluster_counts_tf = MotifCompendium.load(paths.mc_contribcluster_counts_tf_path, safe=args.safe)

    mc_profile_tf = MotifCompendium.load(paths.mc_profile_tf_path, safe=args.safe)
    mc_cluster_profile_tf = MotifCompendium.load(paths.mc_cluster_profile_tf_path, safe=args.safe)
    mc_contribcluster_profile_tf = MotifCompendium.load(paths.mc_contribcluster_profile_tf_path, safe=args.safe)

    mc_modelcluster_tf = MotifCompendium.load(paths.mc_modelcluster_tf_path, safe=args.safe)


    mc_counts_chrom = MotifCompendium.load(paths.mc_counts_chrom_path, safe=args.safe)
    mc_cluster_counts_chrom = MotifCompendium.load(paths.mc_cluster_counts_chrom_path, safe=args.safe)
    mc_contribcluster_counts_chrom = MotifCompendium.load(paths.mc_contribcluster_counts_chrom_path, safe=args.safe)

    mc_profile_chrom = MotifCompendium.load(paths.mc_profile_chrom_path, safe=args.safe)
    mc_cluster_profile_chrom = MotifCompendium.load(paths.mc_cluster_profile_chrom_path, safe=args.safe)
    mc_contribcluster_profile_chrom = MotifCompendium.load(paths.mc_contribcluster_profile_chrom_path, safe=args.safe)

    mc_modelcluster_chrom = MotifCompendium.load(paths.mc_modelcluster_chrom_path, safe=args.safe)
    mc_counts_procap = MotifCompendium.load(paths.mc_counts_procap_path, safe=args.safe)
    mc_cluster_counts_procap = MotifCompendium.load(paths.mc_cluster_counts_procap_path, safe=args.safe)
    mc_contribcluster_counts_procap = MotifCompendium.load(paths.mc_contribcluster_counts_procap_path, safe=args.safe)

    mc_profile_procap = MotifCompendium.load(paths.mc_profile_procap_path, safe=args.safe)
    mc_cluster_profile_procap = MotifCompendium.load(paths.mc_cluster_profile_procap_path, safe=args.safe)
    mc_contribcluster_profile_procap = MotifCompendium.load(paths.mc_contribcluster_profile_procap_path, safe=args.safe)

    mc_modelcluster_procap = MotifCompendium.load(paths.mc_modelcluster_procap_path, safe=args.safe)

    # The legacy Chrom profile indexed compendium predates the modelcluster
    # annotation that the corresponding TF profile already carries. Its
    # motifs still retain their contribcluster assignment, so restore the
    # derived modelcluster name before applying the shared ENCODE mapping.
    if VisualizeArgs.modelcluster_name_col not in mc_profile_chrom.columns():
        contribcluster_to_modelcluster = dict(zip(
            mc_contribcluster_profile_chrom[MetadataCols.name_col],
            mc_contribcluster_profile_chrom[VisualizeArgs.modelcluster_name_col],
        ))
        mc_profile_chrom[VisualizeArgs.modelcluster_name_col] = mc_profile_chrom[
            VisualizeArgs.contribcluster_name_col
        ].map(contribcluster_to_modelcluster)
        if mc_profile_chrom[VisualizeArgs.modelcluster_name_col].notna().sum() == 0:
            raise ValueError(
                "Could not recover modelcluster_name for the legacy Chrom "
                "profile compendium from its contribcluster assignments."
            )

    # Update Modelclusters: each atlas's combined modelclusters, every column (None and NaN included)
    mc_modelcluster_combined_metadata = mc_modelcluster_combined.metadata.set_index(MetadataCols.unique_id_col)
    for mc_modelcluster_i in [mc_modelcluster_tf, mc_modelcluster_chrom, mc_modelcluster_procap]:
        for metadata_col in mc_modelcluster_combined.columns():
            if metadata_col not in mc_modelcluster_i.columns():
                mc_modelcluster_i.metadata[metadata_col] = None
        mc_modelcluster_i_metadata = mc_modelcluster_i.metadata.set_index(MetadataCols.unique_id_col)
        mc_modelcluster_i.metadata = assign_rows(
            mc_modelcluster_i_metadata,
            mc_modelcluster_combined_metadata[mc_modelcluster_combined_metadata.index.isin(mc_modelcluster_i_metadata.index)],
        ).reset_index()
    del mc_modelcluster_combined_metadata

    ## Map: Modelcluster to allmodelcluster: Name, Simple name
    mc_modelcluster_tf[VisualizeArgs.allmodelcluster_name_col] = mc_modelcluster_tf[allmodelcluster_cluster_col].map(modelcluster2allmodelcluster_name_map)
    mc_modelcluster_tf[MetadataCols.simple_name_col] = mc_modelcluster_tf[allmodelcluster_cluster_col].map(modelcluster2allmodelcluster_simple_map).fillna(mc_modelcluster_tf[MetadataCols.simple_name_col]).fillna(MetadataCols.name_unknown)

    mc_modelcluster_chrom[VisualizeArgs.allmodelcluster_name_col] = mc_modelcluster_chrom[allmodelcluster_cluster_col].map(modelcluster2allmodelcluster_name_map)
    mc_modelcluster_chrom[MetadataCols.simple_name_col] = mc_modelcluster_chrom[allmodelcluster_cluster_col].map(modelcluster2allmodelcluster_simple_map).fillna(mc_modelcluster_chrom[MetadataCols.simple_name_col]).fillna(MetadataCols.name_unknown)
    mc_modelcluster_procap[VisualizeArgs.allmodelcluster_name_col] = mc_modelcluster_procap[allmodelcluster_cluster_col].map(modelcluster2allmodelcluster_name_map)
    mc_modelcluster_procap[MetadataCols.simple_name_col] = mc_modelcluster_procap[allmodelcluster_cluster_col].map(modelcluster2allmodelcluster_simple_map).fillna(mc_modelcluster_procap[MetadataCols.simple_name_col]).fillna(MetadataCols.name_unknown)

    ## Map: Motif, Cluster, Contribcluster to allmodelcluster: Name, Simple name
    contribcluster2modelcluster_allmodelcluster_map = dict(zip(mc_modelcluster_combined[MetadataCols.name_col], mc_modelcluster_combined[VisualizeArgs.allmodelcluster_name_col]))
    contribcluster2modelcluster_simple_map = dict(zip(mc_modelcluster_combined[MetadataCols.name_col], mc_modelcluster_combined[MetadataCols.simple_name_col]))

    ##  Apply map: Motif, Cluster, Contribcluster to allmodelcluster: Name, Simple name
    mc_contribcluster_counts_tf[VisualizeArgs.allmodelcluster_name_col] = mc_contribcluster_counts_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_contribcluster_counts_tf[MetadataCols.simple_name_col] = mc_contribcluster_counts_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_contribcluster_counts_tf[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_contribcluster_counts_tf[VisualizeArgs.atlas_col] = EncodeCombineArgs.tfatlas_id
    mc_contribcluster_counts_tf.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_cluster_counts_tf[VisualizeArgs.allmodelcluster_name_col] = mc_cluster_counts_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_cluster_counts_tf[MetadataCols.simple_name_col] = mc_cluster_counts_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_cluster_counts_tf[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_cluster_counts_tf[VisualizeArgs.atlas_col] = EncodeCombineArgs.tfatlas_id
    mc_cluster_counts_tf.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_counts_tf[VisualizeArgs.allmodelcluster_name_col] = mc_counts_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_counts_tf[MetadataCols.simple_name_col] = mc_counts_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_counts_tf[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_counts_tf[VisualizeArgs.atlas_col] = EncodeCombineArgs.tfatlas_id
    mc_counts_tf.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')

    mc_contribcluster_profile_tf[VisualizeArgs.allmodelcluster_name_col] = mc_contribcluster_profile_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_contribcluster_profile_tf[MetadataCols.simple_name_col] = mc_contribcluster_profile_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_contribcluster_profile_tf[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_contribcluster_profile_tf[VisualizeArgs.atlas_col] = EncodeCombineArgs.tfatlas_id
    mc_contribcluster_profile_tf.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_cluster_profile_tf[VisualizeArgs.allmodelcluster_name_col] = mc_cluster_profile_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_cluster_profile_tf[MetadataCols.simple_name_col] = mc_cluster_profile_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_cluster_profile_tf[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_cluster_profile_tf[VisualizeArgs.atlas_col] = EncodeCombineArgs.tfatlas_id
    mc_cluster_profile_tf.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_profile_tf[VisualizeArgs.allmodelcluster_name_col] = mc_profile_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_profile_tf[MetadataCols.simple_name_col] = mc_profile_tf[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_profile_tf[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_profile_tf[VisualizeArgs.atlas_col] = EncodeCombineArgs.tfatlas_id
    mc_profile_tf.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')


    mc_contribcluster_counts_chrom[VisualizeArgs.allmodelcluster_name_col] = mc_contribcluster_counts_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_contribcluster_counts_chrom[MetadataCols.simple_name_col] = mc_contribcluster_counts_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_contribcluster_counts_chrom[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_contribcluster_counts_chrom[VisualizeArgs.atlas_col] = EncodeCombineArgs.chromatlas_id
    mc_contribcluster_counts_chrom.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_cluster_counts_chrom[VisualizeArgs.allmodelcluster_name_col] = mc_cluster_counts_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_cluster_counts_chrom[MetadataCols.simple_name_col] = mc_cluster_counts_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_cluster_counts_chrom[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_cluster_counts_chrom[VisualizeArgs.atlas_col] = EncodeCombineArgs.chromatlas_id
    mc_cluster_counts_chrom.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_counts_chrom[VisualizeArgs.allmodelcluster_name_col] = mc_counts_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_counts_chrom[MetadataCols.simple_name_col] = mc_counts_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_counts_chrom[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_counts_chrom[VisualizeArgs.atlas_col] = EncodeCombineArgs.chromatlas_id
    mc_counts_chrom.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')

    mc_contribcluster_profile_chrom[VisualizeArgs.allmodelcluster_name_col] = mc_contribcluster_profile_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_contribcluster_profile_chrom[MetadataCols.simple_name_col] = mc_contribcluster_profile_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_contribcluster_profile_chrom[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_contribcluster_profile_chrom[VisualizeArgs.atlas_col] = EncodeCombineArgs.chromatlas_id
    mc_contribcluster_profile_chrom.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_cluster_profile_chrom[VisualizeArgs.allmodelcluster_name_col] = mc_cluster_profile_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_cluster_profile_chrom[MetadataCols.simple_name_col] = mc_cluster_profile_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_cluster_profile_chrom[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_cluster_profile_chrom[VisualizeArgs.atlas_col] = EncodeCombineArgs.chromatlas_id
    mc_cluster_profile_chrom.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_profile_chrom[VisualizeArgs.allmodelcluster_name_col] = mc_profile_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_profile_chrom[MetadataCols.simple_name_col] = mc_profile_chrom[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_profile_chrom[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_profile_chrom[VisualizeArgs.atlas_col] = EncodeCombineArgs.chromatlas_id
    mc_profile_chrom.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')

    mc_contribcluster_counts_procap[VisualizeArgs.allmodelcluster_name_col] = mc_contribcluster_counts_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_contribcluster_counts_procap[MetadataCols.simple_name_col] = mc_contribcluster_counts_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_contribcluster_counts_procap[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_contribcluster_counts_procap[VisualizeArgs.atlas_col] = EncodeCombineArgs.procapatlas_id
    mc_contribcluster_counts_procap.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_cluster_counts_procap[VisualizeArgs.allmodelcluster_name_col] = mc_cluster_counts_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_cluster_counts_procap[MetadataCols.simple_name_col] = mc_cluster_counts_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_cluster_counts_procap[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_cluster_counts_procap[VisualizeArgs.atlas_col] = EncodeCombineArgs.procapatlas_id
    mc_cluster_counts_procap.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_counts_procap[VisualizeArgs.allmodelcluster_name_col] = mc_counts_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_counts_procap[MetadataCols.simple_name_col] = mc_counts_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_counts_procap[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_counts_procap[VisualizeArgs.atlas_col] = EncodeCombineArgs.procapatlas_id
    mc_counts_procap.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')

    mc_contribcluster_profile_procap[VisualizeArgs.allmodelcluster_name_col] = mc_contribcluster_profile_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_contribcluster_profile_procap[MetadataCols.simple_name_col] = mc_contribcluster_profile_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_contribcluster_profile_procap[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_contribcluster_profile_procap[VisualizeArgs.atlas_col] = EncodeCombineArgs.procapatlas_id
    mc_contribcluster_profile_procap.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_cluster_profile_procap[VisualizeArgs.allmodelcluster_name_col] = mc_cluster_profile_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_cluster_profile_procap[MetadataCols.simple_name_col] = mc_cluster_profile_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_cluster_profile_procap[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_cluster_profile_procap[VisualizeArgs.atlas_col] = EncodeCombineArgs.procapatlas_id
    mc_cluster_profile_procap.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')
    mc_profile_procap[VisualizeArgs.allmodelcluster_name_col] = mc_profile_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_allmodelcluster_map)
    mc_profile_procap[MetadataCols.simple_name_col] = mc_profile_procap[VisualizeArgs.modelcluster_name_col].map(contribcluster2modelcluster_simple_map).fillna(mc_profile_procap[FilterArgs.filter_flag_type_col]).fillna(MetadataCols.name_unknown)
    mc_profile_procap[VisualizeArgs.atlas_col] = EncodeCombineArgs.procapatlas_id
    mc_profile_procap.metadata.drop(columns=EncodeCombineArgs.remove_cols, inplace=True, errors='ignore')

    ## Filter flag: If no allmodelcluster_name_col, then True
    mc_counts_tf[FilterArgs.filter_flag_col] = ~mc_counts_tf[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_cluster_counts_tf[FilterArgs.filter_flag_col] = ~mc_cluster_counts_tf[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_contribcluster_counts_tf[FilterArgs.filter_flag_col] = ~mc_contribcluster_counts_tf[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])

    mc_profile_tf[FilterArgs.filter_flag_col] = ~mc_profile_tf[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_cluster_profile_tf[FilterArgs.filter_flag_col] = ~mc_cluster_profile_tf[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_contribcluster_profile_tf[FilterArgs.filter_flag_col] = ~mc_contribcluster_profile_tf[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])

    mc_modelcluster_tf[FilterArgs.filter_flag_col] = ~mc_modelcluster_tf[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])


    mc_counts_chrom[FilterArgs.filter_flag_col] = ~mc_counts_chrom[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_cluster_counts_chrom[FilterArgs.filter_flag_col] = ~mc_cluster_counts_chrom[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_contribcluster_counts_chrom[FilterArgs.filter_flag_col] = ~mc_contribcluster_counts_chrom[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])

    mc_profile_chrom[FilterArgs.filter_flag_col] = ~mc_profile_chrom[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_cluster_profile_chrom[FilterArgs.filter_flag_col] = ~mc_cluster_profile_chrom[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_contribcluster_profile_chrom[FilterArgs.filter_flag_col] = ~mc_contribcluster_profile_chrom[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])

    mc_modelcluster_chrom[FilterArgs.filter_flag_col] = ~mc_modelcluster_chrom[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])

    mc_counts_procap[FilterArgs.filter_flag_col] = ~mc_counts_procap[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_cluster_counts_procap[FilterArgs.filter_flag_col] = ~mc_cluster_counts_procap[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_contribcluster_counts_procap[FilterArgs.filter_flag_col] = ~mc_contribcluster_counts_procap[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])

    mc_profile_procap[FilterArgs.filter_flag_col] = ~mc_profile_procap[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_cluster_profile_procap[FilterArgs.filter_flag_col] = ~mc_cluster_profile_procap[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])
    mc_contribcluster_profile_procap[FilterArgs.filter_flag_col] = ~mc_contribcluster_profile_procap[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])

    mc_modelcluster_procap[FilterArgs.filter_flag_col] = ~mc_modelcluster_procap[VisualizeArgs.allmodelcluster_name_col].isin(mc_allmodelcluster_filtered[MetadataCols.name_col])

    ## Confidence: If no allmodelcluster_name_col, then Flag
    mc_allmodelcluster_filtered_metadata = mc_allmodelcluster_filtered.metadata.set_index(MetadataCols.name_col)

    mc_counts_tf.metadata[LabelCols.label_conf_col] = mc_counts_tf.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_cluster_counts_tf.metadata[LabelCols.label_conf_col] = mc_cluster_counts_tf.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_contribcluster_counts_tf.metadata[LabelCols.label_conf_col] = mc_contribcluster_counts_tf.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])

    mc_profile_tf.metadata[LabelCols.label_conf_col] = mc_profile_tf.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_cluster_profile_tf.metadata[LabelCols.label_conf_col] = mc_cluster_profile_tf.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_contribcluster_profile_tf.metadata[LabelCols.label_conf_col] = mc_contribcluster_profile_tf.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])

    mc_modelcluster_tf.metadata[LabelCols.label_conf_col] = mc_modelcluster_tf.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])


    mc_counts_chrom.metadata[LabelCols.label_conf_col] = mc_counts_chrom.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_cluster_counts_chrom.metadata[LabelCols.label_conf_col] = mc_cluster_counts_chrom.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_contribcluster_counts_chrom.metadata[LabelCols.label_conf_col] = mc_contribcluster_counts_chrom.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])

    mc_profile_chrom.metadata[LabelCols.label_conf_col] = mc_profile_chrom.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_cluster_profile_chrom.metadata[LabelCols.label_conf_col] = mc_cluster_profile_chrom.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_contribcluster_profile_chrom.metadata[LabelCols.label_conf_col] = mc_contribcluster_profile_chrom.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])

    mc_modelcluster_chrom.metadata[LabelCols.label_conf_col] = mc_modelcluster_chrom.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])

    mc_counts_procap.metadata[LabelCols.label_conf_col] = mc_counts_procap.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_cluster_counts_procap.metadata[LabelCols.label_conf_col] = mc_cluster_counts_procap.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_contribcluster_counts_procap.metadata[LabelCols.label_conf_col] = mc_contribcluster_counts_procap.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])

    mc_profile_procap.metadata[LabelCols.label_conf_col] = mc_profile_procap.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_cluster_profile_procap.metadata[LabelCols.label_conf_col] = mc_cluster_profile_procap.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    mc_contribcluster_profile_procap.metadata[LabelCols.label_conf_col] = mc_contribcluster_profile_procap.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])

    mc_modelcluster_procap.metadata[LabelCols.label_conf_col] = mc_modelcluster_procap.metadata[VisualizeArgs.allmodelcluster_name_col].map(mc_allmodelcluster_filtered_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])

    ## Flag type: a removed row, its allmodelcluster's (in none: its own, removed before the allmodelclusters); a kept row, none
    allmodelcluster_flag_type_map = dict(zip(mc_allmodelcluster[MetadataCols.name_col], mc_allmodelcluster[FilterArgs.filter_flag_type_col]))
    for mc_level in [
        mc_counts_tf, mc_cluster_counts_tf, mc_contribcluster_counts_tf, mc_profile_tf, mc_cluster_profile_tf, mc_contribcluster_profile_tf, mc_modelcluster_tf,
        mc_counts_chrom, mc_cluster_counts_chrom, mc_contribcluster_counts_chrom, mc_profile_chrom, mc_cluster_profile_chrom, mc_contribcluster_profile_chrom, mc_modelcluster_chrom,
        mc_counts_procap, mc_cluster_counts_procap, mc_contribcluster_counts_procap, mc_profile_procap, mc_cluster_profile_procap, mc_contribcluster_profile_procap, mc_modelcluster_procap,
    ]:
        own_flag_type = (mc_level.metadata[FilterArgs.filter_flag_type_col].to_numpy(dtype=object)
                         if FilterArgs.filter_flag_type_col in mc_level.columns() else np.full(len(mc_level), None, dtype=object))
        flag_type = mc_level.metadata[VisualizeArgs.allmodelcluster_name_col].map(allmodelcluster_flag_type_map).to_numpy(dtype=object)
        flag_type = np.where(pd.isna(flag_type), own_flag_type, flag_type)
        mc_level.metadata[FilterArgs.filter_flag_type_col] = np.where(
            mc_level.metadata[FilterArgs.filter_flag_col].to_numpy(dtype=bool), flag_type, None)

    # Motif index: every atlas's motifs, per head
    motif_index_parts = [
        (EncodeCombineArgs.tfatlas_id, 'counts', mc_counts_tf),
        (EncodeCombineArgs.tfatlas_id, 'profile', mc_profile_tf),
        (EncodeCombineArgs.chromatlas_id, 'counts', mc_counts_chrom),
        (EncodeCombineArgs.chromatlas_id, 'profile', mc_profile_chrom),
        (EncodeCombineArgs.procapatlas_id, 'counts', mc_counts_procap),
        (EncodeCombineArgs.procapatlas_id, 'profile', mc_profile_procap),
    ]
    mc_motif_index = pd.concat([mc.metadata for _, _, mc in motif_index_parts], axis=0).reset_index(drop=True)

    # Add motif category type: "direct-tf", "indirect-tf", "tf", "non-canonical"
    mc_motif_index[DirectTypeArgs.category_type_col] = motif_category_types(
        mc_motif_index, VisualizeArgs.allmodelcluster_name_col, FilterArgs.filter_flag_col, mc_allmodelcluster_filtered[MetadataCols.name_col])

    # Export: Motif index
    motif_index_cols = list(VisualizeArgs.motif_index_cols)
    if TissueCols.tissue_col not in mc_motif_index.columns and TissueCols.legacy_tissue_col in mc_motif_index.columns:
        motif_index_cols = [TissueCols.legacy_tissue_col if col == TissueCols.tissue_col else col for col in motif_index_cols]
    mc_motif_index[motif_index_cols].to_csv(paths.metadata_motif_index_path, sep="\t", index=False)
    # mc_motif_index[motif_cateogory_cols].to_csv(mc_motif_cateogory_tsv, sep="\t", index=False)

    # Export: the atlas pipelines' motif indexes (each head's motifs: <head>/metadata/motifcompendium_motif_index.tsv;
    # both heads': <combined>/metadata/motifcompendium_modelcluster_motif_index.tsv), over their files: their own
    # columns, then the ENCODE motif index's they lack (category, confidence, filter flag, allmodelcluster)
    def export_atlas_motif_index(motif_index_df, path):
        own_cols = list(pd.read_csv(path, sep="\t", nrows=0).columns) if os.path.exists(path) else []
        missing_cols = [col for col in own_cols if col not in motif_index_df.columns]
        if missing_cols:
            logging.warning(f"Motif index {path}: columns no longer in the metadata, not written: {missing_cols}")
        cols = [col for col in own_cols if col in motif_index_df.columns]
        cols += [col for col in motif_index_cols if col not in cols and col in motif_index_df.columns]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        motif_index_df[cols].to_csv(path, sep="\t", index=False)
        if args.verbose:
            logging.info(f'Saved at: {path}')

    motif_index_atlas = {}
    motif_index_ends = np.cumsum([len(mc) for _, _, mc in motif_index_parts])
    for (atlas, head, _), end, start in zip(motif_index_parts, motif_index_ends, np.r_[0, motif_index_ends[:-1]]):
        motif_index_head = mc_motif_index.iloc[start:end]
        motif_index_atlas.setdefault(atlas, []).append(motif_index_head)
        export_atlas_motif_index(motif_index_head, os.path.join(paths.mc_dirs[atlas][head], "metadata", "motifcompendium_motif_index.tsv"))
    for atlas, motif_index_heads in motif_index_atlas.items():
        export_atlas_motif_index(
            pd.concat(motif_index_heads, axis=0).reset_index(drop=True),
            os.path.join(paths.mc_dirs[atlas]['all-heads'], "metadata", "motifcompendium_modelcluster_motif_index.tsv"),
        )

    # MotifCompendium objects
    mc_alls = {
        'TF': {
            'all-heads': mc_modelcluster_tf,
            'counts': {
                'contribcluster': mc_contribcluster_counts_tf,
                'cluster': mc_cluster_counts_tf,
                'motif': mc_counts_tf,
            },
            'profile': {
                'contribcluster': mc_contribcluster_profile_tf,
                'cluster': mc_cluster_profile_tf,
                'motif': mc_profile_tf,
            },
        },
        'Chrom': {
            'all-heads': mc_modelcluster_chrom,
            'counts': {
                'contribcluster': mc_contribcluster_counts_chrom,
                'cluster': mc_cluster_counts_chrom,
                'motif': mc_counts_chrom,
            },
            'profile': {
                'contribcluster': mc_contribcluster_profile_chrom,
                'cluster': mc_cluster_profile_chrom,
                'motif': mc_profile_chrom,
            },
        },
        'ProCap': {
            'all-heads': mc_modelcluster_procap,
            'counts': {
                'contribcluster': mc_contribcluster_counts_procap,
                'cluster': mc_cluster_counts_procap,
                'motif': mc_counts_procap,
            },
            'profile': {
                'contribcluster': mc_contribcluster_profile_procap,
                'cluster': mc_cluster_profile_procap,
                'motif': mc_profile_procap,
            },
        },
    }

    level_suffixs = {
        'contribcluster': EncodeCombineArgs.suffix_contribcluster,
        'cluster': EncodeCombineArgs.suffix_cluster,
        'motif': EncodeCombineArgs.suffix_motif,
    }
    mc_suffixs = {
        atlas: {'all-heads': EncodeCombineArgs.suffix_modelcluster, 'counts': level_suffixs, 'profile': level_suffixs}
        for atlas in mc_alls
    }

    # Clean up
    for atlas, atlas_dict in mc_alls.items():
        # Combined
        mc_combined = atlas_dict['all-heads']
        mc_combined.metadata = mc_combined.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore')

        # Head
        for head in ['counts', 'profile']:
            head_dict = atlas_dict[head]

            # Level
            for level, mc_level in head_dict.items():
                mc_level.metadata = mc_level.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore')



    # Export per-atlas compendia, back into the upstream atlas pipeline directories.
    # One pass over every (atlas, head, level, flag) combination writes all four
    # artefacts, so each flag slice is taken once instead of once per artefact.
    # Flags: _filtered, _removed and _all (every row: the level's motifcompendium_*_all.*).
    #   File name: {file_general}{level_suffix}{flag_suffix}{suffix}{filetype}: the atlas pipelines' own files, overwritten
    logging.info("Exporting per-atlas compendia, back into the atlas pipeline directories...")


    for atlas, atlas_dict in mc_alls.items():
        # Combined (modelcluster) level
        level = 'all-heads'
        mc_level = atlas_dict[level]
        for suffix_flag, flag_bool in EncodeCombineArgs.flags:
            if flag_bool is True and not getattr(args, "save_all", False):
                continue  # the removed ones: --save-all
            export_level_flag(
                args,
                mc_level_flag=mc_level if flag_bool is None else mc_level[mc_level[FilterArgs.filter_flag_col] == flag_bool],
                mc_level_dir=paths.mc_dirs[atlas][level],
                mc_level_suffix=mc_suffixs[atlas][level],
                suffix_flag=suffix_flag,
                level=level,
                column_desc_dict=html_column_desc_dict_allmodelcluster,
            )

        # Head: counts, profile
        for head in ['counts', 'profile']:
            for level, mc_level in atlas_dict[head].items():
                for suffix_flag, flag_bool in EncodeCombineArgs.flags:
                    if flag_bool is True and not getattr(args, "save_all", False):
                        continue  # the removed ones: --save-all
                    export_level_flag(
                        args,
                        mc_level_flag=mc_level if flag_bool is None else mc_level[mc_level[FilterArgs.filter_flag_col] == flag_bool],
                        mc_level_dir=paths.mc_dirs[atlas][head],
                        mc_level_suffix=mc_suffixs[atlas][head][level],
                        suffix_flag=suffix_flag,
                        level=level,
                        column_desc_dict=html_column_desc_dict_allmodelcluster,
                    )


def _draw_missing_logos(mc, what):
    """Logos of the rows without one (singles and composites combined with and without them): summary_table_html()
    draws them only for a compendium without the image column."""
    for image_name, reverse in (("logo (fwd)", False), ("logo (rev)", True)):
        if image_name not in mc.images():
            continue
        images = list(mc.get_images(image_name))
        missing = [i for i, image in enumerate(images) if image is None]
        if missing:
            mc_missing = mc[missing]
            mc_missing.delete_images(image_name)
            motifs = mc_missing.get_standard_motif_stack()
            mc_missing.add_logos(utils_motif.reverse_complement(motifs) if reverse else motifs, image_name, VisualizeArgs.html_logo_trim)
            for i, image in zip(missing, mc_missing.get_images(image_name)):
                images[i] = image
            mc.set_images(image_name, images)
            logging.info(f"{image_name}: drawn for the {len(missing)} {what} without one")


def encodecluster_html_columns():
    """The HTML summary-table columns for the encodecluster level (C6): VisualizeArgs.html_columns
    with composite_type and composite inserted right after direct_type."""
    html_columns_encodecluster = []
    for col in VisualizeArgs.html_columns:
        html_columns_encodecluster.append(col)
        if col == DirectTypeArgs.direct_type_col:
            html_columns_encodecluster += [CompositeArgs.composite_type_col, MetadataCols.composite_col]
    return html_columns_encodecluster


def export_encodecluster_level(args, cpaths, mc_encodecluster, membership, html_column_desc_dict,
                               mc_encodecluster_removed=None):
    """
    The encodecluster level (C6: pipeline_encode_composite.py's singles and merged composites) as an allmodelcluster level, in
    <composite-dir> (cpaths): motifcompendium_encodecluster_filtered (.mc, HTML, metadata TSV, MEME), with --save-all its removed
    compendium, motifcompendium_encodecluster_removed (mc_encodecluster_removed: the combine's filtered allmodelclusters, C5, it
    leaves out; the same files; HTML with their flag type and ISM evidence; None: none left out, an earlier run's
    removed files are deleted), and the membership of the allmodelclusters (one row per C5 allmodelcluster: its
    encodecluster, or why it has none). The levels below: export_encodecluster_constituents().
    """
    name_col, flag_col = MetadataCols.name_col, FilterArgs.filter_flag_col
    mc_encodecluster[flag_col] = mc_encodecluster[flag_col].astype(bool)
    _draw_missing_logos(mc_encodecluster, "encodeclusters")

    #### The encodecluster level --------------------------------------------------------------------
    logging.info(f"Encodecluster level: {len(mc_encodecluster)} encodeclusters -> {cpaths.composite_dir}")
    # The levels' HTML columns, with the composite type and flag after direct_type
    html_columns_encodecluster = encodecluster_html_columns()
    html_columns_level = [col for col in html_columns_encodecluster if col in (mc_encodecluster.columns() + mc_encodecluster.images())]
    html_column_desc_dict_level = {col: html_column_desc_dict.get(col, col) for col in html_columns_level}
    for path in (cpaths.mc_encodecluster_filtered_path, cpaths.html_encodecluster_filtered_path,
                 cpaths.metadata_encodecluster_filtered_path, cpaths.meme_encodecluster_filtered_path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    mc_encodecluster.summary_table_html(
        html_out=cpaths.html_encodecluster_filtered_path,
        columns=html_columns_level,
        logo_trimming=VisualizeArgs.html_logo_trim,
        editable=True,
        column_desc_dict=html_column_desc_dict_level,
    )
    utils_analysis.export_compendium_meme(
        mc=mc_encodecluster,
        name_col=name_col,
        save_loc=cpaths.meme_encodecluster_filtered_path,
        trim_importance=(1/(2*mc_encodecluster.motifs.shape[1])), probabilities=False,
    )
    mc_encodecluster.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore').to_csv(
        cpaths.metadata_encodecluster_filtered_path, sep="\t", index=False)
    save_replace(mc_encodecluster, cpaths.mc_encodecluster_filtered_path)

    #### The removed encodeclusters (--save-all): the allmodelclusters the level leaves out ---------------------------
    removed_paths = (cpaths.mc_encodecluster_removed_path, cpaths.html_encodecluster_removed_path,
                     cpaths.metadata_encodecluster_removed_path, cpaths.meme_encodecluster_removed_path)
    if getattr(args, "save_all", False) and mc_encodecluster_removed is not None:
        mc_encodecluster_removed[flag_col] = mc_encodecluster_removed[flag_col].astype(bool)
        _draw_missing_logos(mc_encodecluster_removed, "removed encodeclusters")
        logging.info(f"Encodecluster level: {len(mc_encodecluster_removed)} removed -> {cpaths.mc_encodecluster_removed_path}")
        removed_columns = mc_encodecluster_removed.columns() + mc_encodecluster_removed.images()
        html_columns_removed = list(dict.fromkeys(
            [col for col in VisualizeArgs.html_columns if col in removed_columns]
            + [col for col in [FilterArgs.filter_flag_type_col] + CompositeArgs.html_columns_composite if col in removed_columns]))
        for path in removed_paths:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        mc_encodecluster_removed.summary_table_html(
            html_out=cpaths.html_encodecluster_removed_path,
            columns=html_columns_removed,
            logo_trimming=VisualizeArgs.html_logo_trim,
            editable=True,
            column_desc_dict={col: html_column_desc_dict.get(col, col) for col in html_columns_removed},
        )
        utils_analysis.export_compendium_meme(
            mc=mc_encodecluster_removed,
            name_col=name_col,
            save_loc=cpaths.meme_encodecluster_removed_path,
            trim_importance=(1/(2*mc_encodecluster_removed.motifs.shape[1])), probabilities=False,
        )
        mc_encodecluster_removed.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore').to_csv(
            cpaths.metadata_encodecluster_removed_path, sep="\t", index=False)
        save_replace(mc_encodecluster_removed, cpaths.mc_encodecluster_removed_path)
    elif getattr(args, "save_all", False):
        for path in removed_paths:  # none left out: an earlier run's
            if os.path.exists(path):
                os.remove(path)
        logging.info("Encodecluster level: no allmodelcluster left out (no removed compendium)")

    # Membership: each allmodelcluster (C5), with its encodecluster (or why it has none)
    os.makedirs(os.path.dirname(cpaths.metadata_encodecluster_membership_path), exist_ok=True)
    membership.to_csv(cpaths.metadata_encodecluster_membership_path, sep="\t", index=False)


def export_encodecluster_constituents(args, cpaths, mc_encodecluster, membership):
    """
    The encodecluster level (export_encodecluster_level()) added to every level below, as
    export_allmodelcluster_constituents() adds the allmodelclusters, but keeping theirs (--update-constituents only: on its own,
    from the level's saved outputs, run_encodecluster_constituents()): the allmodelclusters (C5, <output-dir>) get the
    number, name and filter flag (True when in no encodecluster) of their encodecluster
    (VisualizeArgs.encodecluster_{cluster,name,flag}_col); every atlas level (by its allmodelcluster) and the motif
    indexes its name and filter flag (each level's allmodelcluster: export_allmodelcluster_constituents()). Every one of
    them, at every level, also gets its encodecluster's labels (encodecluster_label_values(): encodecluster_composite,
    _label, _label_core, _label_flank, _label_subflank, _simple_name), so a C6 composite's label reaches all its
    subclusters; each level's own label columns stay its own (columns about another level are named after it).
    C6's filter, on every atlas level and the atlas pipelines' motif indexes: a row whose allmodelcluster the combine kept
    but that is in no encodecluster (C6 left it out: no-synergy, composite-unannotated) is removed too (filter flag True,
    flag type: why, confidence: flag; apply_encodecluster_filter()), so each atlas level's _filtered holds exactly its
    rows in the final C6. Each level's _all (export_allmodelcluster_constituents(): every row) is split again and its
    _filtered, _removed (--save-all) and _all written as export_allmodelcluster_constituents() writes them
    (export_level_flag(): MEME, metadata TSV, HTML but at the motif level, .mc). The allmodelclusters (C5) and the ENCODE
    motif index (<output-dir>, the allmodelcluster level's) keep the combine's filter: C6 is made from them. Names, MCIDs
    and the other confidences are those of the ENCODE stage. Then the motif index of the encodecluster level (the hits
    annotation's) and the motifs per level (export_motif_counts(): motif_counts.yaml). Rerunnable after the
    allmodelclusters' update (it only adds removals).
    membership: one row per allmodelcluster (its MCID and name; export_encodecluster_level()).
    """
    paths = allmodelcluster_paths(args)
    name_col, id_col, flag_col = MetadataCols.name_col, MetadataCols.unique_id_col, FilterArgs.filter_flag_col
    flag_type_col = FilterArgs.filter_flag_type_col
    encodecluster_name_col = VisualizeArgs.encodecluster_name_col
    encodecluster_flag_col = VisualizeArgs.encodecluster_flag_col
    encodecluster_cluster_col = VisualizeArgs.encodecluster_cluster_col
    encodecluster_flag_type_col = VisualizeArgs.encodecluster_flag_type_col
    in_encodecluster = membership[encodecluster_cluster_col].notna()
    membership_by_id = membership.set_index(id_col)
    encodecluster_name_by_allmodelcluster_name = dict(zip(membership.loc[in_encodecluster, name_col],
                                                      membership.loc[in_encodecluster, encodecluster_name_col]))
    # Why an allmodelcluster of the combine is in no encodecluster, when the combine kept it (left out of C6)
    left_out = ~in_encodecluster & membership[encodecluster_flag_type_col].isin(
        [CompositeArgs.flag_type_no_synergy, CompositeArgs.flag_type_unannotated])
    left_out_type_by_allmodelcluster_name = dict(zip(membership.loc[left_out, name_col],
                                            membership.loc[left_out, encodecluster_flag_type_col]))
    # Its encodecluster's labels, by the encodecluster's name: composite (bool), label ("core::flank" for a composite),
    # core and flank labels, simple name (encodecluster_label_values())
    label_values_by_encodecluster_name = encodecluster_label_values(mc_encodecluster.metadata)

    def add_label_cols(target, encodecluster_names):
        """Its encodecluster's labels (VisualizeArgs.encodecluster_{composite,label,label_core,label_flank,label_subflank,simple_name}_col;
        missing: in no encodecluster), by the encodecluster's name (a Series, the rows' order)."""
        for col, values in label_values_by_encodecluster_name.items():
            target[col] = encodecluster_names.map(values).to_numpy(dtype=object)

    def add_encodecluster_cols(metadata_df, by_allmodelcluster_name_col):
        """Its encodecluster's name, filter flag (True: none) and labels, by its allmodelcluster's name."""
        metadata_df[encodecluster_name_col] = metadata_df[by_allmodelcluster_name_col].map(encodecluster_name_by_allmodelcluster_name)
        metadata_df[encodecluster_flag_col] = metadata_df[encodecluster_name_col].isna()
        add_label_cols(metadata_df, metadata_df[encodecluster_name_col])
        return metadata_df

    # C6's filter on a level below: why each allmodelcluster is in no encodecluster (the membership's flag type)
    not_in_encodecluster_type_by_allmodelcluster_name = dict(zip(membership.loc[~in_encodecluster, name_col],
                                                             membership.loc[~in_encodecluster, encodecluster_flag_type_col]))

    def apply_encodecluster_filter(metadata_df, by_allmodelcluster_name_col):
        """
        C6's filter (after add_encodecluster_cols()): a row the combine kept (filter flag False) whose allmodelcluster is in
        no encodecluster is removed: filter flag True, flag type why (no-synergy, composite-unannotated; the
        membership's), confidence flag; a kept row has no flag type. Only adds removals: run after
        export_allmodelcluster_constituents() (the propagate's order); rows an earlier C6 removed that this one keeps are
        reported. Returns: the rows it removed (bool array).
        """
        flag = _as_flag(metadata_df[flag_col])
        in_c5 = ~metadata_df[encodecluster_flag_col].to_numpy(dtype=bool)
        stale = flag & in_c5
        if stale.any():
            logging.warning(f"{int(stale.sum())} rows removed but in an encodecluster (an earlier C6's removal?): rerun "
                            "the allmodelclusters' update (export_allmodelcluster_constituents()) first")
        newly = ~flag & ~in_c5
        removed = flag | newly
        metadata_df[flag_col] = removed
        flag_type = (metadata_df[flag_type_col].to_numpy(dtype=object, copy=True) if flag_type_col in metadata_df.columns
                     else np.full(len(metadata_df), None, dtype=object))
        if newly.any():
            why = metadata_df[by_allmodelcluster_name_col].map(not_in_encodecluster_type_by_allmodelcluster_name)
            flag_type[newly] = why[newly].fillna(CompositeArgs.flag_type_unannotated).to_numpy(dtype=object)
        metadata_df[flag_type_col] = np.where(removed, flag_type, None)
        if not newly.any():
            return newly
        if LabelCols.label_conf_col in metadata_df.columns:
            metadata_df[LabelCols.label_conf_col] = metadata_df[LabelCols.label_conf_col].astype(object)
            metadata_df.loc[newly, LabelCols.label_conf_col] = LabelCols.label_confs[-1]
        return newly

    #### The allmodelclusters (C5): the number, name and flag of their encodecluster -------
    logging.info(f"allmodelclusters (C5), with their encodecluster: {args.output_dir}")
    for mc_path, metadata_path in ((paths.mc_allmodelcluster_path, paths.metadata_allmodelcluster_path),
                                   (paths.mc_allmodelcluster_filtered_path, paths.metadata_allmodelcluster_filtered_path),
                                   (paths.mc_allmodelcluster_removed_path, paths.metadata_allmodelcluster_removed_path)):
        if not os.path.exists(mc_path):  # the removed ones: --save-all
            continue
        mc_level = MotifCompendium.load(mc_path, safe=args.safe)
        allmodelcluster_ids = mc_level[id_col].astype(str)
        if not allmodelcluster_ids.isin(membership_by_id.index).all():
            raise ValueError(f"{mc_path}: allmodelclusters not in the membership, e.g. "
                             f"{allmodelcluster_ids[~allmodelcluster_ids.isin(membership_by_id.index)].tolist()[:3]}")
        numbers = allmodelcluster_ids.map(membership_by_id[encodecluster_cluster_col])
        mc_level[encodecluster_cluster_col] = np.array([None if pd.isna(n) else int(n) for n in numbers], dtype=object)
        mc_level[encodecluster_name_col] = allmodelcluster_ids.map(membership_by_id[encodecluster_name_col]).to_numpy()
        mc_level[encodecluster_flag_col] = numbers.isna().to_numpy()
        add_label_cols(mc_level, allmodelcluster_ids.map(membership_by_id[encodecluster_name_col]))
        mc_level.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore').to_csv(metadata_path, sep="\t", index=False)
        save_replace(mc_level, mc_path)
    # The modelclusters the allmodelclusters were combined from
    mc_level = MotifCompendium.load(paths.mc_modelcluster_combined_path, safe=args.safe)
    add_encodecluster_cols(mc_level.metadata, VisualizeArgs.allmodelcluster_name_col)
    mc_level.metadata.drop(columns=EncodeCombineArgs.remove_cols, errors='ignore').to_csv(paths.metadata_modelcluster_combined_path, sep="\t", index=False)
    save_replace(mc_level, paths.mc_modelcluster_combined_path)

    #### Every atlas level, by its allmodelcluster: its encodecluster, and C6's filter --------
    #   From each level's _all (every row); written as export_allmodelcluster_constituents() writes them, file names
    #   {file_general}{level_suffix}{flag_suffix}{suffix}{filetype}
    logging.info("Atlas levels, with their encodecluster and C6's filter...")
    html_column_desc_dict = pd.read_csv(args.column_desc_tsv, sep="\t", header=0).set_index('column_name')['column_desc'].to_dict()
    suffix_all = [suffix_flag for suffix_flag, flag_bool in EncodeCombineArgs.flags if flag_bool is None][0]
    level_suffixs = {'contribcluster': EncodeCombineArgs.suffix_contribcluster, 'cluster': EncodeCombineArgs.suffix_cluster,
                     'motif': EncodeCombineArgs.suffix_motif}
    for atlas, atlas_dirs in paths.mc_dirs.items():
        levels = [('all-heads', atlas_dirs['all-heads'], EncodeCombineArgs.suffix_modelcluster)] + [
            (level, atlas_dirs[head], level_suffix) for head in ('counts', 'profile') for level, level_suffix in level_suffixs.items()]
        for level, level_dir, level_suffix in levels:
            mc_path = os.path.join(level_dir, "mc", EncodeCombineArgs.file_general + level_suffix + suffix_all + ".mc")
            if not os.path.exists(mc_path):
                logging.warning(f"Not found (skipped): {mc_path}")
                continue
            mc_level = MotifCompendium.load(mc_path, safe=args.safe)
            add_encodecluster_cols(mc_level.metadata, VisualizeArgs.allmodelcluster_name_col)
            newly = apply_encodecluster_filter(mc_level.metadata, VisualizeArgs.allmodelcluster_name_col)
            flags = mc_level.metadata[flag_col].to_numpy(dtype=bool)
            logging.info(f"  {atlas} {os.path.basename(os.path.normpath(level_dir))} {level_suffix.lstrip('_')}: {len(mc_level)} rows, "
                         f"{int((~flags).sum())} filtered ({int(newly.sum())} removed by C6)")
            html_columns_level = [col for col in VisualizeArgs.html_columns if col in (mc_level.columns() + mc_level.images())]
            column_desc_dict = {col: html_column_desc_dict.get(col, col) for col in html_columns_level}
            for suffix_flag, flag_bool in EncodeCombineArgs.flags:
                if flag_bool is True and not getattr(args, "save_all", False):
                    continue  # the removed ones: --save-all
                export_level_flag(
                    args,
                    # By mask: a level with no row of this flag gives an empty compendium (v1's MotifCompendium
                    # refuses an empty list of positions, so an empty level is passed as it is)
                    mc_level_flag=mc_level if (flag_bool is None or len(mc_level) == 0) else mc_level[(flags == flag_bool).tolist()],
                    mc_level_dir=level_dir,
                    mc_level_suffix=level_suffix,
                    suffix_flag=suffix_flag,
                    level=level,
                    column_desc_dict=column_desc_dict,
                )

    #### Motif indexes: the ENCODE one and the atlas pipelines', with their encodecluster --
    motif_index_df = pd.read_csv(paths.metadata_motif_index_path, sep="\t", keep_default_na=False, na_values=[""], low_memory=False)
    add_encodecluster_cols(motif_index_df, VisualizeArgs.allmodelcluster_name_col).to_csv(paths.metadata_motif_index_path, sep="\t", index=False)
    # The atlas pipelines' motif indexes: also C6's filter (their category with it: the kept allmodelclusters' names)
    in_encodecluster_allmodelcluster_names = membership.loc[in_encodecluster, name_col]
    for atlas, atlas_dirs in paths.mc_dirs.items():
        for atlas_index_path in [os.path.join(atlas_dirs[head], "metadata", "motifcompendium_motif_index.tsv") for head in ('counts', 'profile')] + [
                os.path.join(atlas_dirs['all-heads'], "metadata", "motifcompendium_modelcluster_motif_index.tsv")]:
            if os.path.exists(atlas_index_path):
                atlas_index_df = pd.read_csv(atlas_index_path, sep="\t", keep_default_na=False, na_values=[""], low_memory=False)
                add_encodecluster_cols(atlas_index_df, VisualizeArgs.allmodelcluster_name_col)
                newly = apply_encodecluster_filter(atlas_index_df, VisualizeArgs.allmodelcluster_name_col)
                if newly.any() and DirectTypeArgs.category_type_col in atlas_index_df.columns:
                    category = motif_category_types(atlas_index_df, VisualizeArgs.allmodelcluster_name_col, flag_col,
                                                    in_encodecluster_allmodelcluster_names)
                    atlas_index_df[DirectTypeArgs.category_type_col] = atlas_index_df[DirectTypeArgs.category_type_col].astype(object)
                    atlas_index_df.loc[newly, DirectTypeArgs.category_type_col] = category[newly]
                atlas_index_df.to_csv(atlas_index_path, sep="\t", index=False)
                logging.info(f"  {atlas_index_path}: {int(newly.sum())} motifs removed by C6")

    # The encodecluster level's motif index: each motif with its encodecluster (encodecluster_name; by
    # it the hits annotation, pipeline_encode_hits.py) and the encodecluster's filter flag, confidence, simple name,
    # flag type and category in the motif index's columns (allmodelcluster_name: its allmodelcluster, as in the ENCODE motif
    # index). A motif in no encodecluster keeps its allmodelcluster's simple name and flag type (the combine's
    # removed ones), or gets why its allmodelcluster was left out (no-synergy, composite-unannotated): its hits' name
    encodecluster_metadata = mc_encodecluster.metadata.set_index(name_col)
    encodecluster_names = motif_index_df[encodecluster_name_col]
    motif_index_encodecluster_df = motif_index_df.copy()
    motif_index_encodecluster_df[flag_col] = motif_index_df[encodecluster_flag_col]
    motif_index_encodecluster_df[LabelCols.label_conf_col] = encodecluster_names.map(
        encodecluster_metadata[LabelCols.label_conf_col]).fillna(LabelCols.label_confs[-1])
    left_out_type = motif_index_df[VisualizeArgs.allmodelcluster_name_col].map(left_out_type_by_allmodelcluster_name)
    motif_index_encodecluster_df[MetadataCols.simple_name_col] = encodecluster_names.map(
        encodecluster_metadata[MetadataCols.simple_name_col]).fillna(left_out_type).fillna(motif_index_df[MetadataCols.simple_name_col])
    motif_index_encodecluster_df[flag_type_col] = np.where(  # A motif in an encodecluster: none
        motif_index_encodecluster_df[flag_col].to_numpy(dtype=bool),
        left_out_type.fillna(motif_index_df[flag_type_col]).to_numpy(dtype=object), None)
    motif_index_encodecluster_df[DirectTypeArgs.category_type_col] = motif_category_types(
        motif_index_encodecluster_df, encodecluster_name_col, flag_col, mc_encodecluster[name_col])
    index_cols = list(VisualizeArgs.motif_index_cols)
    if TissueCols.tissue_col not in motif_index_encodecluster_df.columns and TissueCols.legacy_tissue_col in motif_index_encodecluster_df.columns:
        index_cols = [TissueCols.legacy_tissue_col if col == TissueCols.tissue_col else col for col in index_cols]
    index_cols.insert(index_cols.index(VisualizeArgs.allmodelcluster_name_col) + 1, encodecluster_name_col)
    motif_index_encodecluster_df[index_cols].to_csv(cpaths.metadata_encodecluster_motif_index_path, sep="\t", index=False)
    logging.info(f"Motif index (encodecluster): {cpaths.metadata_encodecluster_motif_index_path}")

    # The motifs per level, model, score and class (motif_counts.yaml, next to the motif index)
    export_motif_counts(args, cpaths, mc_encodecluster.metadata, membership)


# The models (atlases) and scores (heads) of motif_counts.yaml, as the ENCODE paper's table names them
MOTIF_COUNTS_MODELS = {"TF": "BPNet", "Chrom": "ChromBPNet", "ProCap": "ProCapNet"}
MOTIF_COUNTS_SCORES = {"counts": "Counts", "profile": "Profile"}


def _as_flag(values):
    """A filter flag column as bool (True/False, their strings, 1/0; missing: True, as no allmodelcluster)."""
    return values.map(lambda v: True if pd.isna(v) else str(v).strip().lower() in ("true", "1", "1.0")).to_numpy(dtype=bool)


def encodecluster_label_values(encodecluster_metadata):
    """
    The labels export_encodecluster_constituents() gives every level below its encodecluster (C6), by the
    encodecluster's name: {VisualizeArgs.encodecluster_*_col: Series (index: encodecluster name)} for composite (bool:
    True, "True", 1), label ("core::flank" for a composite, "core::flank::subflank" for a tri-composite), core, flank
    and subflank labels and simple name. A label column the
    encodecluster level lacks gives no values (missing at every level).
    """
    names = encodecluster_metadata[MetadataCols.name_col].astype(str).to_numpy()
    values = {}
    for col, source_col in ((VisualizeArgs.encodecluster_composite_col, MetadataCols.composite_col),
                            (VisualizeArgs.encodecluster_label_col, LabelCols.label_col),
                            (VisualizeArgs.encodecluster_label_core_col, LabelCols.label_core_col),
                            (VisualizeArgs.encodecluster_label_flank_col, LabelCols.label_flank_col),
                            (VisualizeArgs.encodecluster_label_subflank_col, LabelCols.label_subflank_col),
                            (VisualizeArgs.encodecluster_simple_name_col, MetadataCols.simple_name_col)):
        if source_col not in encodecluster_metadata.columns:
            values[col] = pd.Series(dtype=object)
            continue
        source = encodecluster_metadata[source_col]
        if col == VisualizeArgs.encodecluster_composite_col:
            source = source.map(lambda v: (not pd.isna(v)) and str(v).strip().lower() in ("true", "1", "1.0"))
        values[col] = pd.Series(source.to_numpy(dtype=object), index=names)
    return values


def _yaml_lines(value, indent=0):
    """A nested dict (str -> int / float / str / None / dict) as block YAML lines, keys in order (strings quoted)."""
    lines = []
    for key, val in value.items():
        if isinstance(val, dict):
            lines.append(" " * indent + f"{key}:")
            lines += _yaml_lines(val, indent + 2)
        else:
            text = "null" if val is None else (json.dumps(val) if isinstance(val, str) else str(val))
            lines.append(" " * indent + f"{key}: {text}")
    return lines


def export_motif_counts(args, cpaths, encodecluster_metadata, membership):
    """
    <composite-dir>/metadata/motif_counts.yaml, next to the encodecluster level's motif index (the propagate's last
    output, export_encodecluster_constituents()): how many motifs each level of the hierarchy holds, per model (atlas:
    BPNet, ChromBPNet, ProCapNet), score (head: Counts, Profile) and class, from the levels' saved metadata:
      stage_6   encodecluster (C6): the final compendium's clusters
      stage_5   allmodelcluster (C5): its rows in the final C6 (the combine's filtered allmodelclusters in an encodecluster)
      stage_4   modelcluster (C4), per model: its _filtered (its rows in the final C6)
      stage_3   contribcluster (C3), per model and score: its _filtered
      stage_2   cluster (C2), per model, score and class: its _filtered, by the category of the encodecluster level's
                motif index (motif_category_types() on the encodeclusters; TF: direct, by direct type A, B = B-NZ + B-Z,
                C; indirect; unvalidated. Chrom, ProCap: validated, unvalidated)
      stage_1   motif (C1), per model and score: every motif (_all: the TF-MoDISco motifs the atlases start from)
      stage_0   hits (C0), per model and score: the FiNeMo hits of every motif (num_hits, _all)
    Then single_composite: the same stages, each split by its final encodecluster's (C6) classification, single or
    composite (MetadataCols.composite_col), trickled down by the encodecluster's name as
    export_encodecluster_constituents() gives every level (encodecluster_label_values()): stage_6 by its own; stage_5
    to stage_3 single / composite; stage_2 single / composite, each by class; stage_1 and stage_0 also
    not_in_encodecluster (the motifs of no final encodecluster: filtered at some level). A row of stage_5 to stage_2
    in no final encodecluster: not_in_encodecluster too (a warning; none expected).
    Then validated_unvalidated: the same stages split by whether their final encodecluster is validated (a reference
    label) or unvalidated (named MetadataCols.name_unknown, as motif_category_types() tells the unvalidated class);
    stage_2 by its totals (its classes already hold the unvalidated ones).
    Then levels: each level's all / filtered / removed (C5: also those in an encodecluster; cluster: by direct type;
    motif: hits of the filtered too). A level whose files are missing: null.
    encodecluster_metadata: the encodecluster level's (C6) metadata; membership: export_encodecluster_level()'s.
    """
    paths = allmodelcluster_paths(args)
    name_col, flag_col, id_col = MetadataCols.name_col, FilterArgs.filter_flag_col, MetadataCols.unique_id_col
    encodecluster_names = encodecluster_metadata[name_col]
    # The splits: each row by its final encodecluster, by the encodecluster's name: single / composite (its
    # classification, as the propagate's VisualizeArgs.encodecluster_composite_col) and validated / unvalidated (named
    # MetadataCols.name_unknown, as motif_category_types())
    composite_of = encodecluster_label_values(encodecluster_metadata)[VisualizeArgs.encodecluster_composite_col].to_dict()
    split_none = "not_in_encodecluster"
    split_kinds = {"single_composite": ("single", "composite"), "validated_unvalidated": ("validated", "unvalidated")}
    split_of = {
        "single_composite": {name: ("composite" if composite else "single") for name, composite in composite_of.items()},
        "validated_unvalidated": {name: ("unvalidated" if MetadataCols.name_unknown in name else "validated") for name in composite_of},
    }

    def split_names(names, kind):
        """Each row's split of kind (names: its encodecluster's): one of split_kinds[kind], or split_none."""
        of = split_of[kind]
        return np.array([of.get(name, split_none) if isinstance(name, str) else split_none for name in names], dtype=object)

    def split_counts(split, kind, weights=None, always_none=False, what=""):
        """{split_kinds[kind][, split_none]} counts of split (weights: their sum instead, e.g. hits). split_none:
        always_none, else only when some (a warning: rows of a final level in no final encodecluster)."""
        weights = np.ones(len(split), dtype=np.int64) if weights is None else np.asarray(weights)
        counts = {s: int(weights[split == s].sum()) for s in split_kinds[kind]}
        n_none = int(weights[split == split_none].sum())
        if always_none:
            counts[split_none] = n_none
        elif n_none:
            logging.warning(f"motif_counts: {what}: {n_none} in no final encodecluster ({split_none})")
            counts[split_none] = n_none
        return counts
    suffix_all = [suffix_flag for suffix_flag, flag_bool in EncodeCombineArgs.flags if flag_bool is None][0]
    level_suffixs = {'modelcluster': EncodeCombineArgs.suffix_modelcluster, 'contribcluster': EncodeCombineArgs.suffix_contribcluster,
                     'cluster': EncodeCombineArgs.suffix_cluster, 'motif': EncodeCombineArgs.suffix_motif}

    def level_metadata(atlas, head, level):
        """A level's _all metadata (the columns counted), or None when missing."""
        path = os.path.join(paths.mc_dirs[atlas][head], "metadata", EncodeCombineArgs.file_general + level_suffixs[level]
                            + suffix_all + EncodeCombineArgs.suffix_metadata + ".tsv")
        if not os.path.exists(path):
            logging.warning(f"motif_counts: not found (null): {path}")
            return None
        use = {flag_col, VisualizeArgs.atlas_col, DirectTypeArgs.direct_type_col, VisualizeArgs.encodecluster_name_col,
               MetadataCols.num_hits_col}
        df = pd.read_csv(path, sep="\t", usecols=lambda col: col in use, keep_default_na=False, na_values=[""], low_memory=False)
        df[flag_col] = _as_flag(df[flag_col])
        return df

    def all_filtered_removed(df):
        if df is None:
            return None
        return {"all": len(df), "filtered": int((~df[flag_col]).sum()), "removed": int(df[flag_col].sum())}

    def level_names(df, kept=True):
        """A level's encodecluster names (kept: its _filtered rows only), or None (no level, or no encodecluster
        names: a level before the propagate)."""
        if df is None or VisualizeArgs.encodecluster_name_col not in df.columns:
            return None
        names = df[VisualizeArgs.encodecluster_name_col]
        return names[~df[flag_col]] if kept else names

    def level_splits(names, what, weights=None, always_none=False):
        """{kind: split_counts()} of a level's encodecluster names (level_names()), or None for each kind."""
        return {kind: None if names is None else split_counts(split_names(names, kind), kind, weights=weights,
                                                               always_none=always_none, what=what)
                for kind in split_kinds}

    def class_counts(atlas, category, direct_type, rows):
        """stage_2's classes of the rows (bool) of a level's kept clusters: TF direct by direct type (B = B-NZ + B-Z),
        indirect, unvalidated; Chrom, ProCap validated, unvalidated; category_types[4] (in no encodecluster or not
        classed) only when some."""
        category, direct_type = category[rows], direct_type[rows]
        is_direct = category == DirectTypeArgs.category_types[0]
        if atlas == EncodeCombineArgs.tfatlas_id:
            classes = {
                "direct": {
                    "A": int((is_direct & (direct_type == "A")).sum()),
                    "B": int((is_direct & direct_type.isin(["B-NZ", "B-Z"])).sum()),
                    "C": int((is_direct & (direct_type == "C")).sum()),
                },
                "indirect": int((category == DirectTypeArgs.category_types[1]).sum()),
                "unvalidated": int((category == DirectTypeArgs.category_types[3]).sum()),
            }
        else:
            classes = {
                "validated": int((category == DirectTypeArgs.category_types[2]).sum()),
                "unvalidated": int((category == DirectTypeArgs.category_types[3]).sum()),
            }
        n_other = int((category == DirectTypeArgs.category_types[4]).sum())
        if n_other:  # Filtered, but in no encodecluster or not classed: shown, not hidden
            classes[DirectTypeArgs.category_types[4]] = n_other
        return classes

    stages = {}
    splits = {kind: {} for kind in split_kinds}
    levels = {}
    # C6, C5
    removed_path = getattr(cpaths, "metadata_encodecluster_removed_path", None)
    n_c6_removed = (len(pd.read_csv(removed_path, sep="\t", usecols=[0])) if removed_path and os.path.exists(removed_path)
                    else None)
    stages["stage_6"] = {"level": "encodecluster (C6)", "motifs": len(encodecluster_metadata)}
    for kind, counts in level_splits(encodecluster_names, "encodeclusters").items():
        splits[kind]["stage_6"] = {"level": "encodecluster (C6)", **counts}
    levels["encodecluster"] = {"filtered": len(encodecluster_metadata), "removed": n_c6_removed}
    c5 = pd.read_csv(paths.metadata_allmodelcluster_path, sep="\t", usecols=[id_col, flag_col], keep_default_na=False, na_values=[""])
    c5_flag = _as_flag(c5[flag_col])
    in_encodecluster = membership[VisualizeArgs.encodecluster_cluster_col].notna()
    # Its rows in the final C6, as stages 3 to 1 (its filtered ones also hold the composites C6 removes: levels)
    stages["stage_5"] = {"level": "allmodelcluster (C5)", "motifs": int(in_encodecluster.sum())}
    names = (membership.loc[in_encodecluster, VisualizeArgs.encodecluster_name_col]
             if VisualizeArgs.encodecluster_name_col in membership.columns else None)
    for kind, counts in level_splits(names, "allmodelclusters").items():
        splits[kind]["stage_5"] = {"level": "allmodelcluster (C5)", **(counts if counts is not None else {"motifs": None})}
    levels["allmodelcluster"] = {"all": len(c5), "filtered": int((~c5_flag).sum()), "removed": int(c5_flag.sum()),
                              "in_encodecluster": int(in_encodecluster.sum())}

    # The atlas levels
    stage_4, stage_3, stage_2, stage_1, stage_0 = ({"level": level} for level in (
        "modelcluster (C4)", "contribcluster (C3)", "cluster (C2)", "motif (C1)", "hits (C0)"))
    atlas_stages = {"stage_4": stage_4, "stage_3": stage_3, "stage_2": stage_2, "stage_1": stage_1, "stage_0": stage_0}
    for kind in split_kinds:
        splits[kind].update({st: {"level": stage["level"]} for st, stage in atlas_stages.items()})
    levels.update({level: {} for level in level_suffixs})
    for atlas, model in MOTIF_COUNTS_MODELS.items():
        if atlas not in paths.mc_dirs:
            continue
        df = level_metadata(atlas, "all-heads", "modelcluster")
        levels["modelcluster"][model] = all_filtered_removed(df)
        stage_4[model] = None if df is None else int((~df[flag_col]).sum())
        for kind, counts in level_splits(level_names(df), f"{model} modelclusters").items():
            splits[kind]["stage_4"][model] = counts
        for level in ("contribcluster", "cluster", "motif"):
            levels[level][model] = {}
        for stage in (stage_3, stage_2, stage_1, stage_0):
            stage[model] = {}
        for kind in split_kinds:
            for st in ("stage_3", "stage_2", "stage_1", "stage_0"):
                splits[kind][st][model] = {}
        for head, score in MOTIF_COUNTS_SCORES.items():
            # C3
            df = level_metadata(atlas, head, "contribcluster")
            levels["contribcluster"][model][score] = all_filtered_removed(df)
            stage_3[model][score] = None if df is None else int((~df[flag_col]).sum())
            for kind, counts in level_splits(level_names(df), f"{model} {score} contribclusters").items():
                splits[kind]["stage_3"][model][score] = counts
            # C2: by class
            df = level_metadata(atlas, head, "cluster")
            levels["cluster"][model][score] = all_filtered_removed(df)
            if df is None:
                stage_2[model][score] = None
                for kind in split_kinds:
                    splits[kind]["stage_2"][model][score] = None
            else:
                if DirectTypeArgs.direct_type_col not in df.columns:
                    df[DirectTypeArgs.direct_type_col] = DirectTypeArgs.direct_types[-1]
                if VisualizeArgs.atlas_col not in df.columns:
                    df[VisualizeArgs.atlas_col] = atlas
                kept = df[~df[flag_col]].reset_index(drop=True)
                category = pd.Series(motif_category_types(kept, VisualizeArgs.encodecluster_name_col, flag_col, encodecluster_names))
                direct_type = kept[DirectTypeArgs.direct_type_col].astype(str)
                is_direct = category == DirectTypeArgs.category_types[0]
                classes = class_counts(atlas, category, direct_type, np.ones(len(kept), dtype=bool))
                if DirectTypeArgs.category_types[4] in classes:
                    logging.warning(f"motif_counts: {model} {score} clusters: {classes[DirectTypeArgs.category_types[4]]} filtered ones "
                                    f"{DirectTypeArgs.category_types[4]}")
                stage_2[model][score] = classes
                if atlas == EncodeCombineArgs.tfatlas_id:  # The direct ones by direct type (B: B-NZ + B-Z)
                    levels["cluster"][model][score]["direct_types"] = {
                        t: int((is_direct & (direct_type == t)).sum()) for t in DirectTypeArgs.direct_types[:4]}
                # single / composite: each by class (its rows in no final encodecluster: counted, not classed);
                # validated / unvalidated: its totals (the classes already hold the unvalidated ones)
                names = level_names(kept)
                splits["validated_unvalidated"]["stage_2"][model][score] = level_splits(
                    names, f"{model} {score} clusters")["validated_unvalidated"]
                if names is None:
                    splits["single_composite"]["stage_2"][model][score] = None
                else:
                    split = split_names(names, "single_composite")
                    split_2 = {s: class_counts(atlas, category, direct_type, split == s) for s in split_kinds["single_composite"]}
                    n_none = int((split == split_none).sum())
                    if n_none:
                        logging.warning(f"motif_counts: {model} {score} clusters: {n_none} in no final encodecluster ({split_none})")
                        split_2[split_none] = n_none
                    splits["single_composite"]["stage_2"][model][score] = split_2
            # C1, hits
            df = level_metadata(atlas, head, "motif")
            levels["motif"][model][score] = all_filtered_removed(df)
            stage_1[model][score] = None if df is None else len(df)
            names = level_names(df, kept=False)
            for kind, counts in level_splits(names, f"{model} {score} motifs", always_none=True).items():
                splits[kind]["stage_1"][model][score] = counts
            if df is None or MetadataCols.num_hits_col not in df.columns:
                stage_0[model][score] = None
                for kind in split_kinds:
                    splits[kind]["stage_0"][model][score] = None
            else:
                hits = pd.to_numeric(df[MetadataCols.num_hits_col], errors="coerce").fillna(0)
                stage_0[model][score] = int(hits.sum())
                for kind, counts in level_splits(names, f"{model} {score} hits", weights=hits.to_numpy(), always_none=True).items():
                    splits[kind]["stage_0"][model][score] = counts
                levels["motif"][model][score]["hits_all"] = int(hits.sum())
                levels["motif"][model][score]["hits_filtered"] = int(hits[~df[flag_col]].sum())
    stages.update(atlas_stages)

    out_path = os.path.join(os.path.dirname(cpaths.metadata_encodecluster_motif_index_path), "motif_counts.yaml")
    run_name = os.path.basename(os.path.dirname(os.path.normpath(args.output_dir)))
    header = [
        "# Motifs per level of the ENCODE MotifCompendium hierarchy (pipeline_encode.export_motif_counts(), the propagate's",
        "# last step): stage_6 encodecluster (C6, the final compendium); stage_5 allmodelcluster (C5), stage_4 modelcluster (C4),",
        "# stage_3 contribcluster (C3), stage_2 cluster (C2, by class): each its rows in the final C6 (C5: levels in_encodecluster,",
        "# C4-C2: _filtered); stage_1 every motif (C1, _all) and stage_0 their FiNeMo hits. Per model (BPNet: TF atlas,",
        "# ChromBPNet: chromatin, ProCapNet: ProCap), score (Counts, Profile) and class (TF: direct by direct type A,",
        "# B = B-NZ + B-Z, C; indirect; unvalidated. Chrom, ProCap: validated, unvalidated). single_composite: the same stages",
        "# split by their final encodecluster's (C6) classification, single or composite, trickled down by its name (C2 also by",
        "# class; C1, C0 also not_in_encodecluster: the motifs of no final encodecluster). validated_unvalidated: the same,",
        "# by whether that encodecluster is validated or unvalidated (C2: totals). levels: all / filtered / removed.",
    ]
    content = {"run": run_name, "written": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), **stages,
               **splits, "levels": levels}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write("\n".join(header + _yaml_lines(content)) + "\n")
    logging.info(f"Motif counts: {out_path}")
    return content


def run_allmodelcluster_constituents(args):
    """--update-constituents only: the allmodelclusters propagated to every level below (export_allmodelcluster_constituents()), from the
    combine's saved outputs (<output-dir>/mc: motifcompendium_allmodelcluster_all.mc, motifcompendium_modelcluster_combined.mc)."""
    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir,
        f"log_pipeline_encode_constituents_{os.path.basename(os.path.normpath(args.output_dir))}"
        f"_{time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())}.out",
    )
    logging.basicConfig(
        force=True,
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path)]
    )
    logging.info(f"Run started (the levels below the allmodelclusters only): {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    logging.info(f"Writing run log to: {log_path}")
    MotifCompendium.set_compute_options(
        max_chunk=args.max_chunk,
        max_cpus=args.max_cpus,
        use_gpu=args.use_gpu,
        ic_scale=args.ic,
        fast_plotting=args.fast_plot,
    )
    paths = allmodelcluster_paths(args)
    mc_allmodelcluster = MotifCompendium.load(paths.mc_allmodelcluster_path, safe=args.safe)
    mc_allmodelcluster[FilterArgs.filter_flag_col] = mc_allmodelcluster[FilterArgs.filter_flag_col].astype(bool)
    mc_modelcluster_combined = MotifCompendium.load(paths.mc_modelcluster_combined_path, safe=args.safe)
    html_column_desc_dict = pd.read_csv(args.column_desc_tsv, sep="\t", header=0).set_index('column_name')['column_desc'].to_dict()
    export_allmodelcluster_constituents(
        args,
        mc_allmodelcluster,
        mc_modelcluster_combined,
        dict(zip(mc_allmodelcluster[ClusterArgs.source_cluster_col], mc_allmodelcluster[MetadataCols.name_col])),
        dict(zip(mc_allmodelcluster[ClusterArgs.source_cluster_col], mc_allmodelcluster[MetadataCols.simple_name_col])),
        allmodelcluster_cluster_col_name(),
        html_column_desc_dict,
    )
    logging.info(f"Completed run: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")


def run_encodecluster_constituents(args):
    """--update-constituents only (pipeline_encode_composite.py): the encodecluster level added to every level below
    (export_encodecluster_constituents()), from its saved outputs (<composite-dir>: the level's .mc and the
    membership of the allmodelclusters)."""
    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir,
        f"log_pipeline_encodecluster_constituents_{os.path.basename(os.path.normpath(args.output_dir))}"
        f"_{time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())}.out",
    )
    logging.basicConfig(
        force=True,
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path)]
    )
    logging.info(f"Run started (the levels below the encodeclusters only): {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")
    logging.info(f"Writing run log to: {log_path}")
    MotifCompendium.set_compute_options(
        max_chunk=args.max_chunk,
        max_cpus=args.max_cpus,
        use_gpu=args.use_gpu,
        ic_scale=args.ic,
        fast_plotting=args.fast_plot,
    )
    cpaths = composite_paths(getattr(args, "composite_dir", None) or default_composite_dir(args.output_dir))
    mc_encodecluster = MotifCompendium.load(cpaths.mc_encodecluster_filtered_path, safe=args.safe)
    membership = pd.read_csv(cpaths.metadata_encodecluster_membership_path, sep="\t", keep_default_na=False, na_values=[""])
    export_encodecluster_constituents(args, cpaths, mc_encodecluster, membership)
    logging.info(f"Completed run: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")


def run_encode_combine(args):
    """ENCODE: combine the TF, Chromatin and ProCap modelclusters into allmodelclusters"""


    ### OPTIONS -----------------------------------------------------------------
    # Set up logging: High-level actions always logged; details gated on --verbose
    # A run log is ALWAYS written into <output-dir>/logs/, as in the per-head pipeline.
    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir,
        f"log_pipeline_{os.path.basename(os.path.normpath(args.output_dir))}"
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

    # Set compute options
    if args.verbose:
        logging.info(
            f"Setting compute options:\n"
            f"  max_chunk={args.max_chunk},\n"
            f"  max_cpus={args.max_cpus},\n"
            f"  use_gpu={args.use_gpu},\n"
            f"  ic_scale={args.ic},\n"
            f"  fast_plot={args.fast_plot},\n"
        )

    MotifCompendium.set_compute_options(
        max_chunk=args.max_chunk,
        max_cpus=args.max_cpus,
        use_gpu=args.use_gpu,
        ic_scale=args.ic,
        fast_plotting=args.fast_plot,
    )

    # Check output
    if args.verbose:
        logging.info(f"Output directory: {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)

    ### PATHS --------------------------------------------------------------------
    ## Derived identifiers
    unique_id_initial = configs.mcid_root(MetadataCols.unique_id_col, args.mcid_version)

    ## Derived clustering column names
    allmodelcluster_cluster_col = allmodelcluster_cluster_col_name()

    ## HTML column descriptions
    html_column_desc_df = pd.read_csv(args.column_desc_tsv, sep="\t", header=0)
    html_column_desc_dict = html_column_desc_df.set_index('column_name')['column_desc'].to_dict()


    ## Inputs and outputs (allmodelcluster_paths())
    paths = allmodelcluster_paths(args)
    mc_modelcluster_filtered_tf_path = paths.mc_modelcluster_filtered_tf_path
    mc_modelcluster_filtered_chrom_path = paths.mc_modelcluster_filtered_chrom_path
    mc_modelcluster_filtered_procap_path = paths.mc_modelcluster_filtered_procap_path
    args_json_path = paths.args_json_path

    # --metadata-edited: a sheet of another run (none of its MCIDs this run's) is refused now, not after the clustering
    mcid_prefix = unique_id_initial + configs.mcid_level(5, "all-models", "TF_Chrom_ProCap", "counts_profile")
    if args.metadata_edited:
        if MetadataCols.unique_id_col not in pd.read_csv(args.metadata_edited, nrows=0).columns:
            raise ValueError(f"Edited metadata {args.metadata_edited}: no '{MetadataCols.unique_id_col}' column (its rows are matched by it).")
        edited_ids = pd.read_csv(args.metadata_edited, usecols=[MetadataCols.unique_id_col])[MetadataCols.unique_id_col].astype(str)
        if not edited_ids.str.startswith(mcid_prefix).any():
            raise edited_sheet_error(args.metadata_edited, edited_ids, mcid_prefix.rstrip("."), paths.metadata_allmodelcluster_filtered_path)
        del edited_ids

    # ## Combine modelcluster
    logging.info("Loading TF, Chromatin and ProCap modelcluster compendia...")

    # ### Load MotifCompendium
    # Load MotifCompendium
    mc_modelcluster_filtered_tf = MotifCompendium.load(mc_modelcluster_filtered_tf_path, safe=args.safe)
    mc_modelcluster_filtered_chrom = MotifCompendium.load(mc_modelcluster_filtered_chrom_path, safe=args.safe)
    mc_modelcluster_filtered_procap = MotifCompendium.load(mc_modelcluster_filtered_procap_path, safe=args.safe)

    # The atlases' own selection: once an ENCODE combine has written its final flags back,
    # motifcompendium_modelcluster_filtered.mc holds those instead, and this stage would recluster an already-filtered selection
    for mc_input, mc_input_path in (
        (mc_modelcluster_filtered_tf, mc_modelcluster_filtered_tf_path),
        (mc_modelcluster_filtered_chrom, mc_modelcluster_filtered_chrom_path),
        (mc_modelcluster_filtered_procap, mc_modelcluster_filtered_procap_path),
    ):
        if VisualizeArgs.allmodelcluster_name_col in mc_input.columns():
            raise ValueError(
                f"{mc_input_path} holds the final flags of an earlier ENCODE combine ({VisualizeArgs.allmodelcluster_name_col}), "
                "not its atlas's own selection: rerun that atlas (its per-head and combine stages) before this stage."
            )

    # Add TF, Chrom, ProCap to source, names, constituents
    mc_modelcluster_filtered_tf[VisualizeArgs.atlas_col] = EncodeCombineArgs.tfatlas_id
    mc_modelcluster_filtered_chrom[VisualizeArgs.atlas_col] = EncodeCombineArgs.chromatlas_id
    mc_modelcluster_filtered_procap[VisualizeArgs.atlas_col] = EncodeCombineArgs.procapatlas_id

    # Preserve all columns, None if not specified
    all_metadata_cols = set(mc_modelcluster_filtered_tf.columns()) | set(mc_modelcluster_filtered_chrom.columns()) | set(mc_modelcluster_filtered_procap.columns())

    for mc in [mc_modelcluster_filtered_tf, mc_modelcluster_filtered_chrom, mc_modelcluster_filtered_procap]:
        for col in sorted(all_metadata_cols):
            if col not in mc.columns():
                mc[col] = None

    # Number of FiNeMo hits: NaN, not None, for an atlas without FiNeMo paths (e.g. ProCap), so that the
    # allmodelcluster sums stay numeric (see the allmodelcluster num_hits below).
    if MetadataCols.num_hits_col in all_metadata_cols:
        for mc in [mc_modelcluster_filtered_tf, mc_modelcluster_filtered_chrom, mc_modelcluster_filtered_procap]:
            mc[MetadataCols.num_hits_col] = pd.to_numeric(mc[MetadataCols.num_hits_col], errors="coerce")

    # Delete all images, except logos
    keep_images = ['logo (fwd)', 'logo (rev)']

    for mc in [mc_modelcluster_filtered_tf, mc_modelcluster_filtered_chrom, mc_modelcluster_filtered_procap]:
        remove_images = set(mc.images()) - set(keep_images)
        mc.delete_images(list(remove_images))


    # ### Import reference
    logging.info("Loading reference motif databases...")

    # Load Ref MotifCompendium
    if args.ref_qc.endswith(".mc"):
        mc_ref_qc = MotifCompendium.load(args.ref_qc, safe=args.safe)
    else:
        mc_ref_qc = MotifCompendium.build_from_pfm(
            pfm_dict={os.path.splitext(os.path.basename(args.ref_qc))[0]: args.ref_qc},
            safe=args.safe,
        )
    if args.ref_invitro.endswith(".mc"):
        mc_ref_invitro = MotifCompendium.load(args.ref_invitro, safe=args.safe)
    else:
        mc_ref_invitro = MotifCompendium.build_from_pfm(
            pfm_dict={os.path.splitext(os.path.basename(args.ref_invitro))[0]: args.ref_invitro},
            safe=args.safe,
        )
    if args.ref_direct:
        if args.ref_direct.endswith(".mc"):
            mc_ref_direct = MotifCompendium.load(args.ref_direct, safe=args.safe)
        else:
            mc_ref_direct = MotifCompendium.build_from_pfm(
                pfm_dict={os.path.splitext(os.path.basename(args.ref_direct))[0]: args.ref_direct},
                safe=args.safe,
            )
    else:
        # Direct: Combine MotifCompendium
        for col in list(set(mc_ref_qc.columns() + mc_ref_invitro.columns())):
            for mc_ref in [mc_ref_qc, mc_ref_invitro,]:
                if col not in mc_ref.columns():
                    mc_ref[col] = None

        mc_ref_direct = combine_references(
            [mc_ref_qc, mc_ref_invitro,],
            ['reference-qc', 'reference-invitro',],
            safe=args.safe,
        )

    # Remove multimers
    mc_ref_qc = mc_ref_qc[~mc_ref_qc[MetadataCols.name_col].str.contains('::')]
    mc_ref_direct = mc_ref_direct[~mc_ref_direct[MetadataCols.name_col].str.contains('::')]

    # IC scale
    mc_ref_qc.motifs = utils_motif.ic_scale(mc_ref_qc.motifs)
    mc_ref_direct.motifs = utils_motif.ic_scale(mc_ref_direct.motifs)

    # Reference: Non-ZNF (including CTCF, REST)
    mc_ref_qc_nonznf_mask = ~(
        mc_ref_qc[TFAnnotationCols.tfclass_family_name_col].astype(str).str.contains("zinc", case=False, na=False)
        | mc_ref_qc[TFAnnotationCols.humantf_dbd_col].astype(str).str.contains("C2H2", case=False, na=False)
        | mc_ref_qc[TFAnnotationCols.family_col].astype(str).str.contains("ZNF|ZSCAN|ZKSCAN|ZBTB", case=False, na=False)
    ) | mc_ref_qc[TFAnnotationCols.family_col].isin(['CTCF', 'REST'])
    mc_ref_qc_nonznf = mc_ref_qc[mc_ref_qc_nonznf_mask]

    # Annotate motifs: Human-readable
    mc_ref_clustered_hr_metadata = pd.read_csv(args.ref_clustered_hr_metadata, sep="\t")

    mc_ref_clustered_hr_metadata[MetadataCols.name_col] = mc_ref_clustered_hr_metadata[MetadataCols.name_col].str.split("_").str[0]  # Remove "_{#}"
    mc_ref_clustered_hr_metadata['motifs_name'] = mc_ref_clustered_hr_metadata['motifs'].str.split(",")
    mc_ref_clustered_hr_metadata_expand = mc_ref_clustered_hr_metadata.explode("motifs_name")

    mc_ref_qc_hr_dict = dict(zip(mc_ref_clustered_hr_metadata_expand['motifs_name'], mc_ref_clustered_hr_metadata_expand[MetadataCols.name_col]))
    mc_ref_qc_tf_dict = dict(zip(mc_ref_qc[MetadataCols.name_col], mc_ref_qc[ReferenceMatchCols.ref_tf_col]))

    mc_ref_qc[LabelCols.label_col] = mc_ref_qc[MetadataCols.name_col].map(mc_ref_qc_hr_dict)


    # #### Pairwise similarity
    # Combine MotifCompendium
    mc_modelcluster_combined = MotifCompendium.combine(
        [mc_modelcluster_filtered_tf, mc_modelcluster_filtered_chrom, mc_modelcluster_filtered_procap],
        safe=args.safe,
    )


    # #### Cluster: allmodelclusters
    logging.info("Force-clustering TF, Chromatin and ProCap modelclusters into allmodelclusters...")
    # Force-cluster
    mc_modelcluster_combined.cluster(
        algorithm=ClusterArgs.cluster_algorithm_force,
        similarity_threshold=ClusterArgs.cluster_sim_threshold_force,
        save_name=allmodelcluster_cluster_col,
        largest_clusters_first=True,
        density=ClusterArgs.cluster_force_density,
        seed=ClusterArgs.seeds[0],
    )
    # Reassign: K-means
    mc_modelcluster_combined.cluster(
        algorithm=ClusterArgs.cluster_algorithm_kmeans,
        save_name=allmodelcluster_cluster_col,
        largest_clusters_first=True,
        init_clustering_col=allmodelcluster_cluster_col,
        weight_col=ClusterArgs.average_weight_col,
        assignment_threshold=ClusterArgs.cluster_sim_assignment_threshold_kmeans,
        n_iterations=ClusterArgs.n_iterations,
    )
    membership_allmodelcluster = mc_modelcluster_combined[allmodelcluster_cluster_col]
    logging.info(f"Unique clusters: {len(set(membership_allmodelcluster))}")

    # Cluster: Recursively
    for i in range(ClusterArgs.cluster_max_iter_force):
        if args.verbose:
            logging.info(f"Recursively clustering: {i}")
        # Force-cluster: DCC
        mc_modelcluster_combined.cluster(
            algorithm=ClusterArgs.cluster_algorithm_force,
            similarity_threshold=ClusterArgs.cluster_sim_threshold_force,
            cluster_on=allmodelcluster_cluster_col,
            cluster_on_weight=ClusterArgs.average_weight_col,
            save_name=allmodelcluster_cluster_col,
            largest_clusters_first=True,
            density=ClusterArgs.cluster_force_density,
            seed=ClusterArgs.seeds[0],
        )
        # Reassign: K-means
        mc_modelcluster_combined.cluster(
            algorithm=ClusterArgs.cluster_algorithm_kmeans,
            save_name=allmodelcluster_cluster_col,
            largest_clusters_first=True,
            init_clustering_col=allmodelcluster_cluster_col,
            weight_col=ClusterArgs.average_weight_col,
            assignment_threshold=ClusterArgs.cluster_sim_assignment_threshold_kmeans,
            n_iterations=ClusterArgs.n_iterations,
        )

        # Check convergence
        new_membership_allmodelcluster = mc_modelcluster_combined[allmodelcluster_cluster_col]
        if args.verbose:
            logging.info(f"  Unique clusters: {len(set(new_membership_allmodelcluster))}")
        if np.array_equal(membership_allmodelcluster, new_membership_allmodelcluster):
            logging.info(f"Final unique clusters: {len(set(new_membership_allmodelcluster))}")
            break
        else:
            membership_allmodelcluster = new_membership_allmodelcluster


    # # ENCODE Atlas

    # #### Average
    # Average MotifCompendium
    aggregations_allmodelcluster = []
    for (agg_col_in, agg, agg_col_out) in ClusterArgs.aggregations:
        if agg_col_in in mc_modelcluster_combined.columns():
            aggregations_allmodelcluster.append((agg_col_in, agg, agg_col_out))

    mc_allmodelcluster = mc_modelcluster_combined.cluster_averages(
        clustering=allmodelcluster_cluster_col,
        aggregations=aggregations_allmodelcluster,
        weight_col=ClusterArgs.average_weight_col,
        compute_quality_stats=False,
    )

    # Number of FiNeMo hits: NaN, not 0, for an allmodelcluster without hits information (only modelclusters of
    # an atlas without FiNeMo paths, e.g. ProCap; cluster_averages() sums the non-NaN values, so 0), so that
    # 1_minhits does not flag it. A mixed cluster sums the hits of its modelclusters that have them.
    if MetadataCols.num_hits_col in mc_allmodelcluster.columns():
        num_hits_allmodelcluster = mc_modelcluster_combined.metadata.groupby(allmodelcluster_cluster_col)[MetadataCols.num_hits_col].sum(min_count=1)
        mc_allmodelcluster[MetadataCols.num_hits_col] = mc_allmodelcluster[ClusterArgs.source_cluster_col].map(num_hits_allmodelcluster)

    # Weighted aggregations
    weighted_aggregations_allmodelcluster = []
    for (agg_col_in, agg, agg_col_out) in ClusterArgs.weighted_aggregations:
        if agg_col_in in mc_modelcluster_combined.columns():
            weighted_aggregations_allmodelcluster.append((agg_col_in, agg, agg_col_out))

    for (agg_col_old, _, agg_col_new) in weighted_aggregations_allmodelcluster:
        aggregate_weighted_avg(
            mc=mc_modelcluster_combined,
            mc_cluster=mc_allmodelcluster,
            cluster_col=allmodelcluster_cluster_col,
            agg_col=agg_col_old,
            new_col=agg_col_new,
            weight_col=ClusterArgs.average_weight_col,
        )

    # Merge aggregations
    merge_aggregations_allmodelcluster = []
    for i, aggregate in enumerate(ClusterArgs.merge_aggregations):
        (agg_col_old, action, agg_col_new) = aggregate
        if agg_col_old in mc_allmodelcluster.columns():
            merge_aggregations_allmodelcluster.append(aggregate)
        if agg_col_new not in mc_allmodelcluster.columns():
            mc_allmodelcluster.metadata[agg_col_new] = None

    for (agg_col_old, _, agg_col_new) in merge_aggregations_allmodelcluster:
        mc_allmodelcluster.metadata[agg_col_new] = mc_allmodelcluster.metadata[[agg_col_old, agg_col_new]].apply(
            lambda row: ",".join(dict.fromkeys(
                part
                for agg in row
                if pd.notna(agg) and agg != ""
                for part in agg.split(",")
                if part not in ("", "None")
            )),
            axis=1
        )


    # #### Calculations
    ## Calculations
    mc_allmodelcluster[MetadataCols.total_contrib_score_ratio_col] = mc_allmodelcluster[MetadataCols.total_contrib_score_col] / mc_allmodelcluster[MetadataCols.group_total_contrib_score_col]  # Contribution score
    mc_allmodelcluster[MetadataCols.posneg_col] = utils_motif.motif_posneg_sum(mc_allmodelcluster.get_standard_motif_stack())  # Positive / negative
    # Composite: when any constituent modelcluster is (its weighted average > 0); none known (NaN): not
    mc_allmodelcluster[MetadataCols.composite_col] = (mc_allmodelcluster[MetadataCols.composite_col].notna()
                                                   & mc_allmodelcluster[MetadataCols.composite_col].astype(bool))

    mc_allmodelcluster.sort(by=[MetadataCols.posneg_col, MetadataCols.num_seqlet_col], ascending=False, inplace=True)  # Sort by pos/neg, num_seqlets
    # mc_allmodelcluster.sort(by=[direct_type_col, composite_col], ascending=True, inplace=True)  # Sort by direct type, composite
    mc_allmodelcluster.add_motif_strings(
        name=VisualizeArgs.motif_string_col,
        importance=VisualizeArgs.motif_string_importance,
        specificity=VisualizeArgs.motif_string_specificity
    )  # Add strings

    ## Add: Unique ID
    mc_allmodelcluster[MetadataCols.unique_id_col] = mcid_prefix + mc_allmodelcluster.metadata.index.map('{:08d}'.format)

    ### Aggregate: Annotations
    mc_tfatlas_metadata_updates = []
    mc_tfatlas_images_updated = pd.DataFrame(index=mc_allmodelcluster[MetadataCols.unique_id_col])
    mc_tfatlas_images_existing = set(mc_allmodelcluster.images())

    for i, row in mc_allmodelcluster.metadata.iterrows():
        # MotifCompendium: Subset
        mc_tfatlas_i = mc_allmodelcluster[[i]]
        ref_name_constituents_i = row[ReferenceMatchCols.ref_name_constit_all_col].split(",") if pd.notna(row[ReferenceMatchCols.ref_name_constit_all_col]) else []
        direct_ref_name_constituents_i = row[ReferenceMatchCols.direct_ref_name_constit_all_col].split(",") if pd.notna(row[ReferenceMatchCols.direct_ref_name_constit_all_col]) else []
        tf_i = row[DirectTypeArgs.tf_direct_col].split(",") if pd.notna(row[DirectTypeArgs.tf_direct_col]) else []
        tf_family_i = row[DirectTypeArgs.family_direct_col].split(",") if pd.notna(row[DirectTypeArgs.family_direct_col]) else []
        composite_i = row[MetadataCols.composite_col]
        max_submotifs_i = 2 if composite_i else 1
        direct_type_i = row[DirectTypeArgs.direct_type_col]

        ## [General] Reference annotations
        if ref_name_constituents_i:
            mc_ref_qc_i = mc_ref_qc[mc_ref_qc[MetadataCols.name_col].isin(ref_name_constituents_i)]

            # Annotate with best reference constituents
            utils_analysis.assign_label_from_other_compendium(
                assign_to_mc=mc_tfatlas_i,
                assign_from_mc=mc_ref_qc_i,
                save_col_prefix=ReferenceMatchCols.best_ref_constit_col,
                min_score=0,
                max_submotifs=max_submotifs_i,
                label_unsigned=True,
                save_images=True,
                logo_trimming=0,
            )

        ## [Direct] Reference annotations 
        if direct_ref_name_constituents_i:
            # Reference direct: Subset (monomer)
            mc_ref_direct_i = mc_ref_direct[
                (mc_ref_direct[MetadataCols.name_col].isin(direct_ref_name_constituents_i)) &
                ((mc_ref_direct[ReferenceMatchCols.ref_tf_col].isin(tf_i)) |
                 (mc_ref_direct[ReferenceMatchCols.ref_family_col].isin(tf_family_i)))
            ]
        
            # Reference: Subset (multimer: homo, hetero)
            mc_ref_i = mc_ref_direct[mc_ref_direct[MetadataCols.name_col].isin(ref_name_constituents_i)]  # Ref direct = Ref QC + Ref Invitro

            # Annotate with best reference constituents
            if len(mc_ref_direct_i) > 0:
                assign_direct_composite(
                    target_mc=mc_tfatlas_i,
                    direct_reference_mc=mc_ref_direct_i,
                    indirect_reference_mc=mc_ref_i,
                    save_col_prefix=ReferenceMatchCols.best_direct_ref_constit_col,
                    min_score=0,
                    max_submotifs=max_submotifs_i,
                    label_unsigned=True,
                    save_images=True,
                    logo_trimming=0,
                )
    
        ## Update: Metadata, Images
        mc_tfatlas_metadata_updates.append(mc_tfatlas_i.metadata.set_index(MetadataCols.unique_id_col))

        new_image_cols = [image_col for image_col in mc_tfatlas_i.images() if image_col not in mc_tfatlas_images_existing]
        mc_tfatlas_i_new_images = pd.DataFrame({
            image_col: pd.Series(
                mc_tfatlas_i.get_images(image_col),
                index=mc_tfatlas_i[MetadataCols.unique_id_col],
            )
            for image_col in new_image_cols
        })
        mc_tfatlas_images_updated = mc_tfatlas_images_updated.combine_first(mc_tfatlas_i_new_images)
        mc_tfatlas_images_updated.update(mc_tfatlas_i_new_images)

    # Apply updates: Metadata (every column, None and NaN included), Images
    mc_tfatlas_metadata_updates_df = pd.concat(mc_tfatlas_metadata_updates)
    mc_allmodelcluster.metadata.set_index(MetadataCols.unique_id_col, inplace=True)
    mc_allmodelcluster.metadata = assign_rows(mc_allmodelcluster.metadata.combine_first(mc_tfatlas_metadata_updates_df), mc_tfatlas_metadata_updates_df)
    mc_allmodelcluster.metadata.reset_index(inplace=True)
    del mc_tfatlas_metadata_updates, mc_tfatlas_metadata_updates_df

    for image_col in mc_tfatlas_images_updated.columns:
        mc_allmodelcluster.set_images(
            image_name=image_col,
            images=mc_tfatlas_images_updated[image_col].where(
                pd.notna(mc_tfatlas_images_updated[image_col]), None).to_list()
        )
    del mc_tfatlas_images_updated, mc_tfatlas_images_existing


    # #### Annotate
    # ### Annotate: Contribclusters
    # Initialize
    # Experiment: Determined by motif; Composite: Determined by cluster
    mc_allmodelcluster[LabelCols.label_col] = MetadataCols.name_unknown  # Initial readable name: Unknown
    # mc_allmodelcluster[direct_label_col] = None  # Inherit TF Atlas
    mc_allmodelcluster[LabelCols.label_core_col] = None
    mc_allmodelcluster[LabelCols.direct_label_core_col] = None
    mc_allmodelcluster[LabelCols.label_flank_col] = None
    mc_allmodelcluster[LabelCols.label_subflank_col] = None
    # mc_allmodelcluster[ref_readable_name_col] = None

    ## [General] Label contribclusters
    utils_analysis.assign_label_from_other_compendium(
        assign_to_mc=mc_allmodelcluster,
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
    for i, (ref_readable_name_col, ref_score_col) in enumerate(zip(ref_readable_name_cols, ref_score_cols)):    
        mc_allmodelcluster[ref_readable_name_col] = mc_allmodelcluster[f'{ReferenceMatchCols.ref_col}_name{i}'].map(mc_ref_qc_hr_dict)

    # cateogory: Mask
    mask_direct_allmodelcluster = mc_allmodelcluster[DirectTypeArgs.direct_type_col].str.contains("|".join(DirectTypeArgs.direct_types[:4]), na=False)
    mask_nondirect_allmodelcluster = ~mask_direct_allmodelcluster
    mask_monomer_allmodelcluster_nondirect = (
        mask_nondirect_allmodelcluster
        & (mc_allmodelcluster[f'{ReferenceMatchCols.ref_col}_score0'] > MotifMatchArgs.min_single_score)
        & ~(mc_allmodelcluster[f'{ReferenceMatchCols.ref_col}_score1'] > MotifMatchArgs.min_composite_score)
        & ~(mc_allmodelcluster[f'{ReferenceMatchCols.ref_col}_score2'] > MotifMatchArgs.min_composite_score)
    )
    mask_dimer_allmodelcluster_nondirect = (
        mask_nondirect_allmodelcluster
        & (mc_allmodelcluster[f'{ReferenceMatchCols.ref_col}_score0'] > MotifMatchArgs.min_composite_score)
        & (mc_allmodelcluster[f'{ReferenceMatchCols.ref_col}_score1'] > MotifMatchArgs.min_composite_score)
        & ~(mc_allmodelcluster[f'{ReferenceMatchCols.ref_col}_score2'] > MotifMatchArgs.min_composite_score)
    )
    mask_trimer_allmodelcluster_nondirect = (
        mask_nondirect_allmodelcluster
        & (mc_allmodelcluster[f'{ReferenceMatchCols.ref_col}_score0'] > MotifMatchArgs.min_composite_score)
        & (mc_allmodelcluster[f'{ReferenceMatchCols.ref_col}_score1'] > MotifMatchArgs.min_composite_score)
        & (mc_allmodelcluster[f'{ReferenceMatchCols.ref_col}_score2'] > MotifMatchArgs.min_composite_score)
    )
    mask_multimer_allmodelcluster_nondirect = (
        mask_dimer_allmodelcluster_nondirect | mask_trimer_allmodelcluster_nondirect
    )
    mask_matched_modelcluster_nondirect = (
        mask_monomer_allmodelcluster_nondirect | mask_dimer_allmodelcluster_nondirect | mask_trimer_allmodelcluster_nondirect
    )

    # Dimer-style notation
    mc_allmodelcluster.metadata.loc[mask_matched_modelcluster_nondirect, LabelCols.label_core_col] = mc_allmodelcluster.metadata.loc[mask_matched_modelcluster_nondirect, ref_readable_name_cols[0]]
    mc_allmodelcluster.metadata.loc[mask_matched_modelcluster_nondirect, LabelCols.label_core_readable_col] = mc_allmodelcluster.metadata.loc[mask_matched_modelcluster_nondirect, ref_readable_name_cols[0]]
    mc_allmodelcluster.metadata.loc[mask_dimer_allmodelcluster_nondirect, LabelCols.label_flank_col] = mc_allmodelcluster.metadata.loc[mask_dimer_allmodelcluster_nondirect, ref_readable_name_cols[1]]
    mc_allmodelcluster.metadata.loc[mask_trimer_allmodelcluster_nondirect, LabelCols.label_flank_col] = mc_allmodelcluster.metadata.loc[mask_trimer_allmodelcluster_nondirect, ref_readable_name_cols[1]]
    mc_allmodelcluster.metadata.loc[mask_trimer_allmodelcluster_nondirect, LabelCols.label_subflank_col] = mc_allmodelcluster.metadata.loc[mask_trimer_allmodelcluster_nondirect, ref_readable_name_cols[2]]
    # mc_allmodelcluster.metadata.loc[mask_dimer_allmodelcluster_nondirect, num_subunit_col] = 2  # Composite: Determined with clusters
    # mc_allmodelcluster.metadata.loc[mask_trimer_allmodelcluster_nondirect, num_subunit_col] = 3
    # mc_allmodelcluster.metadata[composite_col] = mc_allmodelcluster.metadata[num_subunit_col] > min_composite_subunit

    # # Trimer-style notation
    # mc_allmodelcluster[ref_readable_name_col] = mc_allmodelcluster.metadata[
    #     [
    #         f'{ref_readable_col}_name{submotif_i}' 
    #         for submotif_i in range(max_submotifs)
    #     ]
    # ].agg(
    #     lambda x: "::".join(filter(pd.notna, x)), axis=1
    # )

    # Concatenate all unique annotations
    mc_allmodelcluster[ReferenceMatchCols.ref_name_col] = mc_allmodelcluster.metadata[
        [f'{ReferenceMatchCols.ref_col}_name{submotif_i}' for submotif_i in range(MotifMatchArgs.max_submotifs)]
    ].agg(
        lambda x: ",".join(name for name in pd.unique(x.dropna().astype(str)) if name),  # Matched rounds only (unmatched: "")
        axis=1
    )


    # #### Filter
    # Calculate filters
    mc_allmodelcluster[FilterArgs.filter_flag_col] = False
    utils_analysis.calculate_filters(
        mc=mc_allmodelcluster,
        metric_list=MotifFilterArgs.motif_metrics,
        trim_importance=FilterArgs.filter_trim_importance,
        trim_length=FilterArgs.filter_trim_length,
    )

    # Apply filters (low-seqlet unmatched filtering runs after modified Bellman-Ford below, via
    # apply_post_mbf_low_evidence_filter(), so it uses exact Bellman-Ford matches and protects Direct A, B-NZ, B-Z, C)
    if FilterArgs.filter_flag_type_col not in mc_allmodelcluster.columns():
        mc_allmodelcluster[FilterArgs.filter_flag_type_col] = None
    apply_filter_clusters(
        mc=mc_allmodelcluster,
        motif_filter_args=MotifFilterArgs,
        filter_flag_col=FilterArgs.filter_flag_col,
        filter_flag_type_col=FilterArgs.filter_flag_type_col,
    )


    # #### Filter: QC - Remove
    if args.mc_qc_removed:
        # Load QC MotifCompendium: ENCODE QC Filters
        mc_qc_removed = MotifCompendium.load(args.mc_qc_removed, safe=args.safe)

        # Scale: Off
        ic_scale = False
        MotifCompendium.set_compute_options(
            max_chunk=args.max_chunk,
            max_cpus=args.max_cpus,
            use_gpu=args.use_gpu,
            ic_scale=ic_scale,
            fast_plotting=args.fast_plot,
        )

        # Assign label: From QC Removed
        utils_analysis.assign_label_from_other_compendium(
            assign_to_mc=mc_allmodelcluster,
            assign_from_mc=mc_qc_removed[~(
                mc_qc_removed[LabelCols.label_readable_col].isin(
                    (FilterArgs.flag_type_low_evidence, FilterArgs.filter_flag_types[-1])
                )
                & (mc_qc_removed[MetadataCols.num_seqlet_col] < FilterArgs.min_unmatched_seqlets)
            )],  # Do not use: low-evidence / legacy unvalidated, less than 250 seqlets
            from_label_col=LabelCols.label_readable_col,  # After v21: Change to prename_col to label_readable_col,
            save_col_prefix=MetadataCols.qc_col,
            min_score=FilterArgs.qc_min_score_removed,
            max_submotifs=1,
            label_unsigned=False,
            save_images=False,
        )

        # Scale: back to the user's choice (--no-ic: off)
        ic_scale = args.ic
        MotifCompendium.set_compute_options(
            max_chunk=args.max_chunk,
            max_cpus=args.max_cpus,
            use_gpu=args.use_gpu,
            ic_scale=ic_scale,
            fast_plotting=args.fast_plot,
        )

        # Assign QC name: simple name, readable label, filter type (keep all Direct TFs A, B-NZ, B-Z, C regardless of QC score;
        # normalize legacy "unvalidated" flag labels from older reference_removed.mc to "low-evidence")
        mask_qc = (mc_allmodelcluster[f'{MetadataCols.qc_col}_score0'] > FilterArgs.qc_min_score_removed)
        mask_qc_direct = mc_allmodelcluster[DirectTypeArgs.direct_type_col].str.contains(
            "|".join(DirectTypeArgs.direct_types[:4]), na=False
        )
        mask_qc_remove = mask_qc & (~mask_qc_direct)
        qc_flag_labels = mc_allmodelcluster.metadata.loc[mask_qc_remove, f'{MetadataCols.qc_col}_name0'].replace(
            {MetadataCols.name_unknown: FilterArgs.flag_type_low_evidence}
        )
        mc_allmodelcluster.metadata.loc[mask_qc_remove, LabelCols.label_readable_col] = qc_flag_labels
        mc_allmodelcluster.metadata.loc[mask_qc_remove, LabelCols.label_col] = qc_flag_labels
        mc_allmodelcluster.metadata.loc[mask_qc_remove, FilterArgs.filter_flag_type_col] = qc_flag_labels
        mc_allmodelcluster.metadata.loc[mask_qc_remove, MetadataCols.checked_col] = True

        # Filter:
        mask_filter = mc_allmodelcluster[FilterArgs.filter_flag_col] | mask_qc_remove
        mc_allmodelcluster.metadata.loc[mask_filter, FilterArgs.filter_flag_col] = True

        # Update: Filter type (the QC match's; else the label, unless an earlier filter gave one), Core
        # (Direct), Core, Flank, Label confidence
        mask_filter_type = mask_filter & (mask_qc_remove | mc_allmodelcluster[FilterArgs.filter_flag_type_col].isna())
        mc_allmodelcluster.metadata.loc[mask_filter_type, FilterArgs.filter_flag_type_col] = mc_allmodelcluster.metadata.loc[mask_filter_type, LabelCols.label_col]
        mc_allmodelcluster.metadata.loc[mask_filter, LabelCols.direct_label_core_col] = None
        mc_allmodelcluster.metadata.loc[mask_filter, LabelCols.label_core_col] = None
        mc_allmodelcluster.metadata.loc[mask_filter, LabelCols.label_flank_col] = None
        mc_allmodelcluster.metadata.loc[mask_filter, LabelCols.label_subflank_col] = None
        mc_allmodelcluster.metadata.loc[mask_filter, LabelCols.label_conf_col] = LabelCols.label_confs[-1]

    # Remove flagged clusters
    mc_allmodelcluster_filtered = mc_allmodelcluster[~mc_allmodelcluster[FilterArgs.filter_flag_col]]
    mc_allmodelcluster_removed = mc_allmodelcluster[mc_allmodelcluster[FilterArgs.filter_flag_col]]


    # #### Clustering (for sorting only)
    ## Cluster: For sorting only
    # Cluster: Leiden CPM
    logging.info("Clustering allmodelclusters (for sorting only)...")
    mc_allmodelcluster_filtered.cluster(
        algorithm=ClusterArgs.cluster_algorithm_main,
        similarity_threshold=ClusterArgs.cluster_sim_threshold,
        save_name=VisualizeArgs.sort_col,
        largest_clusters_first=True,
        n_iterations=ClusterArgs.n_iterations,
        seeds=ClusterArgs.seeds,
    )

    # Reassign: K-means
    mc_allmodelcluster_filtered.cluster(
        algorithm=ClusterArgs.cluster_algorithm_kmeans,
        save_name=VisualizeArgs.sort_col,
        largest_clusters_first=True,
        init_clustering_col=VisualizeArgs.sort_col,
        weight_col=ClusterArgs.average_weight_col,
        assignment_threshold=ClusterArgs.cluster_sim_assignment_threshold_kmeans,
        n_iterations=ClusterArgs.n_iterations,
    )
    membership_cluster = mc_allmodelcluster_filtered[VisualizeArgs.sort_col]
    logging.info(f"Unique clusters: {len(set(membership_cluster))}")


    # Recursively cluster
    for i in range(ClusterArgs.cluster_max_iter_main):
        if args.verbose:
            logging.info(f"Recursively clustering: {i}")
        # Cluster: Leiden CPM
        mc_allmodelcluster_filtered.cluster(
            algorithm=ClusterArgs.cluster_algorithm_main,
            similarity_threshold=ClusterArgs.cluster_sim_threshold,
            cluster_on=VisualizeArgs.sort_col,
            cluster_on_weight=ClusterArgs.average_weight_col,
            save_name=VisualizeArgs.sort_col,
            largest_clusters_first=True,
            n_iterations=ClusterArgs.n_iterations,
            seeds=ClusterArgs.seeds,
        )
        # Reassign: K-means
        mc_allmodelcluster_filtered.cluster(
            algorithm=ClusterArgs.cluster_algorithm_kmeans,
            save_name=VisualizeArgs.sort_col,
            largest_clusters_first=True,
            init_clustering_col=VisualizeArgs.sort_col,
            weight_col=ClusterArgs.average_weight_col,
            assignment_threshold=ClusterArgs.cluster_sim_assignment_threshold_kmeans,
            n_iterations=ClusterArgs.n_iterations,
        )

        # Check convergence
        new_membership_cluster = mc_allmodelcluster_filtered[VisualizeArgs.sort_col]
        if args.verbose:
            logging.info(f"Unique clusters: {len(set(new_membership_cluster))}")
        if np.array_equal(membership_cluster, new_membership_cluster):
            break
        else:
            membership_cluster = new_membership_cluster


    # Force-cluster
    for i in range(ClusterArgs.cluster_max_iter_force):
        if args.verbose:
            logging.info(f"Recursively clustering: {i}")
        # Cluster: DCC
        mc_allmodelcluster_filtered.cluster(
            algorithm=ClusterArgs.cluster_algorithm_force,
            similarity_threshold=ClusterArgs.cluster_sim_threshold_force,
            cluster_on=VisualizeArgs.sort_col,
            cluster_on_weight=ClusterArgs.average_weight_col,
            save_name=VisualizeArgs.sort_col,
            largest_clusters_first=True,
            density=ClusterArgs.cluster_force_density,
            seed=ClusterArgs.seeds[0],
        )
        # Reassign: K-means
        mc_allmodelcluster_filtered.cluster(
            algorithm=ClusterArgs.cluster_algorithm_kmeans,
            save_name=VisualizeArgs.sort_col,
            largest_clusters_first=True,
            init_clustering_col=VisualizeArgs.sort_col,
            weight_col=ClusterArgs.average_weight_col,
            assignment_threshold=ClusterArgs.cluster_sim_assignment_threshold_kmeans,
            n_iterations=ClusterArgs.n_iterations,
        )
    
        # Check convergence
        new_membership_cluster = mc_allmodelcluster_filtered[VisualizeArgs.sort_col]
        if args.verbose:
            logging.info(f"Unique clusters: {len(set(new_membership_cluster))}")
        if np.array_equal(membership_cluster, new_membership_cluster):
            break
        else:
            membership_cluster = new_membership_cluster


    # #### Final name: ENCODE Atlas
    # Count occurrence: Core TF family (Direct). The *_set columns hold the families sorted, a list: a set prints in
    # its string-hash order, which differs between runs (they are saved in the modelclusters' .mc and TSVs)
    mc_modelcluster_combined[LabelCols.direct_label_core_readable_col_set] = mc_modelcluster_combined[LabelCols.direct_label_core_readable_col].apply(lambda x: sorted(set(re.split(r",|-", x))) if pd.notna(x) else x)
    mc_modelcluster_explode_core_readable_direct = mc_modelcluster_combined.metadata.explode(LabelCols.direct_label_core_readable_col_set)

    # Count occurrence: Core TF family
    mc_modelcluster_combined[LabelCols.label_core_readable_col_set] = mc_modelcluster_combined[LabelCols.label_core_readable_col].apply(lambda x: sorted(set(re.split(r",|-", x))) if pd.notna(x) else x)
    mc_modelcluster_explode_core_readable = mc_modelcluster_combined.metadata.explode(LabelCols.label_core_readable_col_set)

    # Count occurrence: Composite TF family
    mc_modelcluster_combined[LabelCols.label_flank_col_set] = mc_modelcluster_combined[LabelCols.label_flank_col].apply(lambda x: sorted(set(re.split(r",|-", x))) if pd.notna(x) else x)
    mc_modelcluster_explode_flank = mc_modelcluster_combined.metadata.explode(LabelCols.label_flank_col_set)
    # Count occurrence: Subflank TF family (tri-composites; the modelclusters have none: no column, no counts)
    if LabelCols.label_subflank_col in mc_modelcluster_combined.columns():
        mc_modelcluster_combined[LabelCols.label_subflank_col_set] = mc_modelcluster_combined[LabelCols.label_subflank_col].apply(lambda x: sorted(set(re.split(r",|-", x))) if pd.notna(x) else x)
        mc_modelcluster_explode_subflank = mc_modelcluster_combined.metadata.explode(LabelCols.label_subflank_col_set)
    else:
        mc_modelcluster_explode_subflank = None

    ## Count occurrences: Create pivot table
    # Core: Direct: Monomer
    mc_modelcluster_core_readable_direct_monomer_pivot = pd.pivot_table(
        mc_modelcluster_explode_core_readable_direct.loc[~mc_modelcluster_explode_core_readable_direct[MetadataCols.composite_col]],
        index=allmodelcluster_cluster_col,
        columns=LabelCols.direct_label_core_readable_col_set,
        values=MetadataCols.total_contrib_score_col,
        aggfunc='sum',
        fill_value=0
    )
    mc_modelcluster_core_readable_direct_monomer_pivot = mc_modelcluster_core_readable_direct_monomer_pivot.div(
        mc_modelcluster_core_readable_direct_monomer_pivot.sum(axis=1), axis=0)

    # Core: Direct: All
    mc_modelcluster_core_readable_direct_pivot = pd.pivot_table(
        mc_modelcluster_explode_core_readable_direct,
        index=allmodelcluster_cluster_col,
        columns=LabelCols.direct_label_core_readable_col_set,
        values=MetadataCols.total_contrib_score_col,
        aggfunc='sum',
        fill_value=0
    )
    mc_modelcluster_core_readable_direct_pivot = mc_modelcluster_core_readable_direct_pivot.div(
        mc_modelcluster_core_readable_direct_pivot.sum(axis=1), axis=0)

    # Core: All
    mc_modelcluster_core_readable_pivot = pd.pivot_table(
        mc_modelcluster_explode_core_readable,
        index=allmodelcluster_cluster_col,
        columns=LabelCols.label_core_readable_col_set,
        values=MetadataCols.total_contrib_score_col,
        aggfunc='sum',
        fill_value=0
    )
    mc_modelcluster_core_readable_pivot = mc_modelcluster_core_readable_pivot.div(
        mc_modelcluster_core_readable_pivot.sum(axis=1), axis=0)

    # Composite
    mc_modelcluster_flank_pivot = pd.pivot_table(
        mc_modelcluster_explode_flank,
        index=allmodelcluster_cluster_col,
        columns=LabelCols.label_flank_col_set,
        values=MetadataCols.total_contrib_score_col,
        aggfunc='sum',
        fill_value=0
    )
    mc_modelcluster_flank_pivot = mc_modelcluster_flank_pivot.div(
        mc_modelcluster_flank_pivot.sum(axis=1), axis=0)

    # Tri-composite: subflank (none: an empty table)
    if mc_modelcluster_explode_subflank is not None and mc_modelcluster_explode_subflank[LabelCols.label_subflank_col_set].notna().any():
        mc_modelcluster_subflank_pivot = pd.pivot_table(
            mc_modelcluster_explode_subflank,
            index=allmodelcluster_cluster_col,
            columns=LabelCols.label_subflank_col_set,
            values=MetadataCols.total_contrib_score_col,
            aggfunc='sum',
            fill_value=0
        )
        mc_modelcluster_subflank_pivot = mc_modelcluster_subflank_pivot.div(
            mc_modelcluster_subflank_pivot.sum(axis=1), axis=0)
    else:
        mc_modelcluster_subflank_pivot = pd.DataFrame()

    def is_valid(x):
        """Pandas-safe validity check"""
        return pd.notna(x) and x != ""


    def assign_direct_label_core(row):
        """Assign label using weighted occurrence from constituents"""
        # Initialize
        direct_label_core = None
        direct_label_core_readable = None
        source_cluster = row[ClusterArgs.source_cluster_col]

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
            and (source_cluster in mc_modelcluster_core_readable_direct_monomer_pivot.index)
        ):
            core_readable_direct_monomer_frac = mc_modelcluster_core_readable_direct_monomer_pivot.loc[source_cluster]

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
            and (source_cluster in mc_modelcluster_core_readable_direct_pivot.index)
        ):
            core_readable_direct_frac = mc_modelcluster_core_readable_direct_pivot.loc[source_cluster]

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
        source_cluster = row[ClusterArgs.source_cluster_col]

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
            and (source_cluster in mc_modelcluster_core_readable_pivot.index)
        ):
            label_core_readable_frac = mc_modelcluster_core_readable_pivot.loc[source_cluster]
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
        source_cluster = row[ClusterArgs.source_cluster_col]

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
            and (source_cluster in mc_modelcluster_flank_pivot.index)
        ):
            composite_family_frac = mc_modelcluster_flank_pivot.loc[source_cluster]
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


    def assign_label_subflank(row):
        """A tri-composite's subflank TF, as assign_label_flank() its flank: its constituents' one subflank, else their
        major subflank TF families."""
        label_subflank = None
        source_cluster = row[ClusterArgs.source_cluster_col]
        label_subflank_constituents = row.get(LabelCols.label_subflank_constit_all_col)
        if is_valid(label_subflank_constituents) and ("," not in str(label_subflank_constituents)):
            label_subflank = str(label_subflank_constituents).strip()
        if pd.isna(label_subflank) and (source_cluster in mc_modelcluster_subflank_pivot.index):
            subflank_family_frac = mc_modelcluster_subflank_pivot.loc[source_cluster]
            if subflank_family_frac.sum() > 0:
                for major_family_frac in np.arange(VisualizeArgs.max_major_family_frac, VisualizeArgs.major_family_increment, VisualizeArgs.major_family_increment):
                    major_family_mask = subflank_family_frac >= major_family_frac
                    if major_family_mask.any():
                        label_subflank = "-".join(
                            subflank_family_frac[major_family_mask]
                            .sort_values(ascending=False)
                            .index[:VisualizeArgs.max_major_family_count]
                        )
                        break
        return label_subflank


    def compose_label(row, label_core, flank_fn, subflank_fn):
        """Flank, subflank and combined label of a core: {core}::{flank} for a composite whose flank resolves,
        {core}::{flank}::{subflank} for a tri-composite whose subflank resolves too, else {core}."""
        if not is_valid(label_core):
            return None, None, None
        mask_composite = bool(row[MetadataCols.composite_col])
        mask_has_composite = is_valid(row[LabelCols.label_flank_col]) or is_valid(row[LabelCols.label_flank_constit_all_col])  # Centroid or constituent flank
        if mask_composite and mask_has_composite:
            label_flank = flank_fn(row)
            if is_valid(label_flank):
                mask_has_subflank = is_valid(row.get(LabelCols.label_subflank_col)) or is_valid(row.get(LabelCols.label_subflank_constit_all_col))
                label_subflank = subflank_fn(row) if mask_has_subflank else None
                if is_valid(label_subflank):
                    return label_flank, label_subflank, str(label_core) + "::" + str(label_flank) + "::" + str(label_subflank)
                return label_flank, None, str(label_core) + "::" + str(label_flank)
            return label_flank, None, str(label_core)  # Flank unresolved: Core only
        return None, None, str(label_core)


    def centroid_flank(row):
        """Flank of an annotated centroid: its own, else its constituents'."""
        return row[LabelCols.label_flank_col] if is_valid(row[LabelCols.label_flank_col]) else assign_label_flank(row)


    def centroid_subflank(row):
        """Subflank of an annotated centroid: its own, else its constituents'."""
        return row[LabelCols.label_subflank_col] if is_valid(row.get(LabelCols.label_subflank_col)) else assign_label_subflank(row)


    def assign_labels(row):
        """Direct label (Rule 1) and label (Rules 1-4) of a row, by column: one pass, so every rule reads the row as annotated."""
        label_core = None
        label_core_readable = None
        label_flank = None
        label_subflank = None
        label_combined = None

        ## Rule 1: Direct readable name
        direct_type = row[DirectTypeArgs.direct_type_col]
        if is_valid(direct_type) and any(dt in str(direct_type) for dt in DirectTypeArgs.direct_types[:4]):
            label_core, label_core_readable = assign_direct_label_core(row)
            label_flank, label_subflank, label_combined = compose_label(row, label_core, assign_label_flank, assign_label_subflank)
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
            label_flank, label_subflank, label_combined = compose_label(row, label_core, centroid_flank, centroid_subflank)

        ## Rule 3: Indirect, with annotated constituents: Use constituent's annotations
        if (
            pd.isna(label_core)
            and pd.isna(label_combined)
            and is_valid(row[LabelCols.label_core_constit_all_col])
        ):
            label_core, label_core_readable = assign_label_core(row)
            label_flank, label_subflank, label_combined = compose_label(row, label_core, assign_label_flank, assign_label_subflank)

        ## Rule 4: Unknown
        if pd.isna(label_combined):
            label_core = None
            label_core_readable = None
            label_flank = None
            label_subflank = None
            label_combined = MetadataCols.name_unknown

        return {
            **direct_labels,
            LabelCols.label_core_col: label_core,
            LabelCols.label_core_readable_col: label_core_readable,
            LabelCols.label_flank_col: label_flank,
            LabelCols.label_subflank_col: label_subflank,
            LabelCols.label_col: label_combined,
        }

    # Add human-readable labels: Direct (Rule 1) and label (Rules 1-4), in one pass over the same rows
    label_cols = [
        LabelCols.direct_label_core_col, LabelCols.direct_label_core_readable_col, LabelCols.direct_label_col,
        LabelCols.label_core_col, LabelCols.label_core_readable_col, LabelCols.label_flank_col, LabelCols.label_subflank_col,
        LabelCols.label_col,
    ]
    mc_allmodelcluster_filtered.metadata[label_cols] = pd.DataFrame(
        mc_allmodelcluster_filtered.metadata.apply(assign_labels, axis=1).tolist(),
        index=mc_allmodelcluster_filtered.metadata.index,
        columns=label_cols,
    )
    # Name: Contribcluster - Removed
    mc_allmodelcluster_removed[LabelCols.label_col] = mc_allmodelcluster_removed[FilterArgs.filter_flag_type_col]


    # #### Name
    ## Label readable
    mc_allmodelcluster_filtered[LabelCols.label_readable_col] = mc_allmodelcluster_filtered[LabelCols.label_col]
    mc_allmodelcluster_removed[LabelCols.label_readable_col] = mc_allmodelcluster_removed[LabelCols.label_col]


    # #### Apply: QC - Passed
    if args.mc_qc_passed:
        # Load QC MotifCompendium: ENCODE QC Passed
        mc_qc_passed = MotifCompendium.load(args.mc_qc_passed, safe=args.safe)

        # Scale: Off
        ic_scale = False
        MotifCompendium.set_compute_options(
            max_chunk=args.max_chunk,
            max_cpus=args.max_cpus,
            use_gpu=args.use_gpu,
            ic_scale=ic_scale,
            fast_plotting=args.fast_plot,
        )

        # Assign label: From QC Filtered
        utils_analysis.assign_label_from_other_compendium(
            assign_to_mc=mc_allmodelcluster_filtered,
            assign_from_mc=mc_qc_passed,
            from_label_col=LabelCols.label_readable_col,  # After v21: Change to label_readable_col
            save_col_prefix=MetadataCols.qc_col,
            min_score=FilterArgs.qc_min_score_filtered,
            max_submotifs=1,
            label_unsigned=False,
            save_images=False,
        )

        # Scale: back to the user's choice (--no-ic: off)
        ic_scale = args.ic
        MotifCompendium.set_compute_options(
            max_chunk=args.max_chunk,
            max_cpus=args.max_cpus,
            use_gpu=args.use_gpu,
            ic_scale=ic_scale,
            fast_plotting=args.fast_plot,
        )

        # Update label
        mask_qc = mc_allmodelcluster_filtered[f'{MetadataCols.qc_col}_score0'] > FilterArgs.qc_min_score_filtered
        mc_allmodelcluster_filtered.metadata.loc[mask_qc, LabelCols.label_readable_col] = mc_allmodelcluster_filtered.metadata.loc[mask_qc, f'{MetadataCols.qc_col}_name0']
        mc_allmodelcluster_filtered.metadata.loc[mask_qc, LabelCols.label_col] = mc_allmodelcluster_filtered.metadata.loc[mask_qc, f'{MetadataCols.qc_col}_name0']
        mc_allmodelcluster_filtered[LabelCols.label_col] = mc_allmodelcluster_filtered[LabelCols.label_col].str.replace("-like", "", regex=True)

        mc_allmodelcluster_filtered.metadata.loc[mask_qc, MetadataCols.composite_col] = mc_allmodelcluster_filtered.metadata.loc[mask_qc, f'{MetadataCols.qc_col}_name0'].str.contains("::")
        mask_qc_composite = (mask_qc) & (mc_allmodelcluster_filtered[MetadataCols.composite_col])
        mc_allmodelcluster_filtered.metadata.loc[mask_qc_composite, MetadataCols.num_subunit_col] = (
            mc_allmodelcluster_filtered.metadata.loc[mask_qc_composite, f'{MetadataCols.qc_col}_name0'].str.count("::") + 1)

        mc_allmodelcluster_filtered.metadata.loc[mask_qc, MetadataCols.checked_col] = True


    # #### Final Update: Manual

    # - E2F, GMEB, SP140: E2F/CpG
    # - ZNF: ZNF/CpG
    # - GATA, FOX: Homo-dimer
    # - ETV-NFAT, ETS: Homo-dimer
    # - AP1
    # - Unvalidated: Below 200 seqlets
    # - Composite
    if args.metadata_edited:
        # Load edited metadata
        mc_allmodelcluster_metadata_edited = pd.read_csv(args.metadata_edited, index_col=0)

        # ``label`` is the canonical editable QC field.  Accept
        # ``label_readable`` only for legacy curated metadata exports, such
        # as the v23 sheet used for this run.
        if LabelCols.label_col in mc_allmodelcluster_metadata_edited.columns:
            edited_label_col = LabelCols.label_col
        elif LabelCols.label_readable_col in mc_allmodelcluster_metadata_edited.columns:
            edited_label_col = LabelCols.label_readable_col
            mc_allmodelcluster_metadata_edited[LabelCols.label_col] = mc_allmodelcluster_metadata_edited[edited_label_col]
        else:
            raise ValueError(
                "Edited metadata must contain the canonical "
                f"'{LabelCols.label_col}' column."
            )
        for col in (MetadataCols.unique_id_col, MetadataCols.num_seqlet_col):
            if col not in mc_allmodelcluster_metadata_edited.columns:
                raise ValueError(f"Edited metadata {args.metadata_edited}: no '{col}' column (its rows are matched by it).")

        # Apply Filter: Removed
        mc_allmodelcluster_metadata_edited[FilterArgs.filter_flag_col] = mc_allmodelcluster_metadata_edited[edited_label_col].isin(FilterArgs.filter_flag_types[:-1])

        ## Update metadata: From flag_remove, label
        # Filtered: Filter type, Core, Flank, Composite, num_subunit
        mask_filtered = ~mc_allmodelcluster_metadata_edited[FilterArgs.filter_flag_col]
        mc_allmodelcluster_metadata_edited.loc[mask_filtered, FilterArgs.filter_flag_type_col] = None
        mc_allmodelcluster_metadata_edited.loc[mask_filtered, LabelCols.label_core_col] = mc_allmodelcluster_metadata_edited.loc[mask_filtered, LabelCols.label_col].str.split("::").str[0]

        # Composite (a single: no flank)
        mc_allmodelcluster_metadata_edited[MetadataCols.num_subunit_col] = mc_allmodelcluster_metadata_edited[LabelCols.label_col].str.split("::").str.len()
        mc_allmodelcluster_metadata_edited[MetadataCols.composite_col] = (mc_allmodelcluster_metadata_edited[MetadataCols.num_subunit_col] > 1)
        masK_composite = mc_allmodelcluster_metadata_edited[MetadataCols.composite_col] & mask_filtered
        mc_allmodelcluster_metadata_edited[LabelCols.label_flank_col] = None
        mc_allmodelcluster_metadata_edited.loc[masK_composite, LabelCols.label_flank_col] = mc_allmodelcluster_metadata_edited.loc[masK_composite, LabelCols.label_col].str.split("::").str[1]
        # A tri-composite (core::flank::subflank): its subflank
        mc_allmodelcluster_metadata_edited[LabelCols.label_subflank_col] = None
        masK_tri = masK_composite & (mc_allmodelcluster_metadata_edited[MetadataCols.num_subunit_col] > 2)
        mc_allmodelcluster_metadata_edited.loc[masK_tri, LabelCols.label_subflank_col] = mc_allmodelcluster_metadata_edited.loc[masK_tri, LabelCols.label_col].str.split("::").str[2]

        # Removed: Filter type, Core (Direct), Core, Flank, Label confidence
        mask_removed = mc_allmodelcluster_metadata_edited[FilterArgs.filter_flag_col]
        mc_allmodelcluster_metadata_edited.loc[mask_removed, FilterArgs.filter_flag_type_col] = mc_allmodelcluster_metadata_edited.loc[mask_removed, LabelCols.label_col]
        mc_allmodelcluster_metadata_edited.loc[mask_removed, LabelCols.direct_label_core_col] = None
        mc_allmodelcluster_metadata_edited.loc[mask_removed, LabelCols.label_core_col] = None
        mc_allmodelcluster_metadata_edited.loc[mask_removed, LabelCols.label_flank_col] = None
        mc_allmodelcluster_metadata_edited.loc[mask_removed, LabelCols.label_subflank_col] = None
        mc_allmodelcluster_metadata_edited.loc[mask_removed, LabelCols.label_conf_col] = LabelCols.label_confs[-1]

        # The readable label follows ``label``, the canonical field for all QC updates (as in the run, above)
        mc_allmodelcluster_metadata_edited[LabelCols.label_readable_col] = mc_allmodelcluster_metadata_edited[LabelCols.label_col]

        # Match: a row is applied to the filtered allmodelcluster of its MCID only when that is the same allmodelcluster
        # (num_seqlets equal, and motif_string when both have one): an MCID is a position in this run's sort
        run_metadata = mc_allmodelcluster_filtered.metadata
        run_ids = run_metadata[MetadataCols.unique_id_col].astype(str)
        edited_ids = mc_allmodelcluster_metadata_edited[MetadataCols.unique_id_col].astype(str)
        if edited_ids.duplicated().any():
            raise ValueError(f"Edited metadata {args.metadata_edited}: MCIDs listed more than once, e.g. "
                             f"{edited_ids[edited_ids.duplicated()].tolist()[:3]}")
        in_run = edited_ids.isin(run_ids).to_numpy()
        run_rows = pd.Series(np.arange(len(run_ids)), index=run_ids.to_numpy()).reindex(edited_ids[in_run]).to_numpy()
        same = np.zeros(len(edited_ids), dtype=bool)
        if in_run.any():
            same_in_run = (pd.to_numeric(run_metadata[MetadataCols.num_seqlet_col], errors="coerce").to_numpy(dtype=float)[run_rows]
                           == pd.to_numeric(mc_allmodelcluster_metadata_edited[MetadataCols.num_seqlet_col], errors="coerce").to_numpy(dtype=float)[in_run])
            if VisualizeArgs.motif_string_col in mc_allmodelcluster_metadata_edited.columns and VisualizeArgs.motif_string_col in run_metadata.columns:
                run_strings = run_metadata[VisualizeArgs.motif_string_col].to_numpy(dtype=object)[run_rows]
                edited_strings = mc_allmodelcluster_metadata_edited[VisualizeArgs.motif_string_col].to_numpy(dtype=object)[in_run]
                both = ~pd.isna(run_strings) & ~pd.isna(edited_strings)
                same_in_run &= ~both | (run_strings.astype(str) == edited_strings.astype(str))
            same[in_run] = same_in_run
        matched = in_run & same
        n_unmatched_removed = int(edited_ids[~in_run].isin(mc_allmodelcluster_removed[MetadataCols.unique_id_col].astype(str)).sum())
        logging.info(f"Edited metadata {args.metadata_edited}: {int(matched.sum())} of {len(edited_ids)} rows matched and applied; "
                     f"{int((~in_run).sum())} unmatched (MCID not among this run's filtered allmodelclusters; {n_unmatched_removed} "
                     f"of them among its removed ones), {int((in_run & ~same).sum())} identity-mismatched (another allmodelcluster "
                     "under their MCID: num_seqlets or motif_string differ), not applied")
        if not matched.any():
            raise edited_sheet_error(args.metadata_edited, edited_ids, run_ids.str.rsplit(configs.MCID_SEP, n=1).str[0].iloc[0] if len(run_ids) else "(none)",
                                     paths.metadata_allmodelcluster_filtered_path)

        # Update MotifCompendium metadata: the matched rows' curated fields only, by assignment (None clears): label,
        # readable label, filter flag and type, core and flank labels, composite, number of subunits; the removed ones
        # also their direct core label and confidence (flag)
        edited_matched = mc_allmodelcluster_metadata_edited[matched].set_index(MetadataCols.unique_id_col)
        edited_matched.index = edited_matched.index.astype(str)
        run_metadata = run_metadata.set_index(run_ids.to_numpy())
        run_metadata = assign_rows(run_metadata, edited_matched[[
            LabelCols.label_col, LabelCols.label_readable_col, FilterArgs.filter_flag_col, FilterArgs.filter_flag_type_col,
            LabelCols.label_core_col, LabelCols.label_flank_col, LabelCols.label_subflank_col, MetadataCols.composite_col,
            MetadataCols.num_subunit_col]])
        edited_matched_removed = edited_matched[edited_matched[FilterArgs.filter_flag_col].to_numpy(dtype=bool)]
        if len(edited_matched_removed):
            run_metadata = assign_rows(run_metadata, edited_matched_removed[[LabelCols.direct_label_core_col, LabelCols.label_conf_col]])
        mc_allmodelcluster_filtered.metadata = run_metadata.reset_index(drop=True)


    # #### Manual: Rules
    ## Manage: Prename, simple name, label readable
    # Swap "high-GC_AT" (the GC/AT-bias spellings of older references: GC/AT-bias, high-GC/AT, high-GC-AT), "ETV-NFAT"
    mc_allmodelcluster_filtered[LabelCols.label_readable_col] = mc_allmodelcluster_filtered[LabelCols.label_readable_col].str.replace("GC/AT-bias|high-GC/AT|high-GC-AT", "high-GC_AT", regex=True)
    mc_allmodelcluster_filtered[LabelCols.label_readable_col] = mc_allmodelcluster_filtered[LabelCols.label_readable_col].str.replace("ETV-NFAT", "ETV-ETS", regex=True)

    ## Label: TF names only
    # Remove "{TF}-like" from readable label
    mc_allmodelcluster_filtered[LabelCols.label_col] = mc_allmodelcluster_filtered[LabelCols.label_col].str.replace("-like", "", regex=True)
    # Substitute: AP1 to JUN-FOS
    mc_allmodelcluster_filtered[LabelCols.label_col] = mc_allmodelcluster_filtered[LabelCols.label_col].str.replace("AP1", "JUN-FOS", regex=True)
    # Remove: HD/
    mc_allmodelcluster_filtered[LabelCols.label_col] = mc_allmodelcluster_filtered[LabelCols.label_col].str.replace("HD/", "", regex=True)
    # Remove: Non-canonical
    for filter_flag_type in FilterArgs.filter_flag_types:
        mc_allmodelcluster_filtered[LabelCols.label_col] = mc_allmodelcluster_filtered[LabelCols.label_col].str.replace(filter_flag_type, "", regex=True)

    # Remove: Delimiters
    mc_allmodelcluster_filtered[LabelCols.label_col] = mc_allmodelcluster_filtered[LabelCols.label_col].str.replace(r'(::|/|-|_)$', '', regex=True)

    # CpG
    mask_cpg = mc_allmodelcluster_filtered[LabelCols.label_readable_col].str.contains("/CpG", na=False)
    mc_allmodelcluster_filtered.metadata.loc[mask_cpg, LabelCols.label_readable_col] = np.where(
        mc_allmodelcluster_filtered.metadata.loc[mask_cpg, LabelCols.direct_label_col].notna()
        & (mc_allmodelcluster_filtered.metadata.loc[mask_cpg, LabelCols.direct_label_col] != ""),
        mc_allmodelcluster_filtered.metadata.loc[mask_cpg, LabelCols.direct_label_col] + "/CpG",
        "CpG"
    )

    mc_allmodelcluster_filtered.metadata.loc[mask_cpg, LabelCols.label_col] = np.where(
        mc_allmodelcluster_filtered.metadata.loc[mask_cpg, LabelCols.direct_label_col].notna()
        & (mc_allmodelcluster_filtered.metadata.loc[mask_cpg, LabelCols.direct_label_col] != ""),
        mc_allmodelcluster_filtered.metadata.loc[mask_cpg, LabelCols.direct_label_col],
        "CpG"
    )

    # Filter:
    mask_filter = (
        mc_allmodelcluster_filtered[FilterArgs.filter_flag_col] | 
        # mc_allmodelcluster_filtered[direct_type_col].isin(filter_flag_types[:-1]) |
        mc_allmodelcluster_filtered[LabelCols.label_readable_col].isin(FilterArgs.filter_flag_types[:-1])
    )
    mc_allmodelcluster_filtered.metadata.loc[mask_filter, FilterArgs.filter_flag_col] = True
    mc_allmodelcluster_filtered.metadata.loc[mask_filter, FilterArgs.filter_flag_type_col] = mc_allmodelcluster_filtered.metadata.loc[mask_filter, LabelCols.label_readable_col]

    # Remove flagged clusters
    mc_allmodelcluster_filtered_removed = mc_allmodelcluster_filtered[mc_allmodelcluster_filtered[FilterArgs.filter_flag_col]]
    mc_allmodelcluster_filtered = mc_allmodelcluster_filtered[~mc_allmodelcluster_filtered[FilterArgs.filter_flag_col]]

    mc_allmodelcluster_filtered_removed.metadata = mc_allmodelcluster_filtered_removed.metadata[mc_allmodelcluster_removed.columns()]
    for img in mc_allmodelcluster_filtered_removed.images():
        if img not in mc_allmodelcluster_removed.images():
            mc_allmodelcluster_filtered_removed.delete_images(img)

    # Removed: Combine
    mc_allmodelcluster_removed = MotifCompendium.combine(
        [mc_allmodelcluster_removed, mc_allmodelcluster_filtered_removed],
        safe=args.safe,
    )


    # #### Annotate: Best label
    ### Annotate: Best label
    mc_allmodelcluster_filtered_metadata_updated = mc_allmodelcluster_filtered.metadata.set_index(MetadataCols.unique_id_col)
    mc_allmodelcluster_filtered_images_updated = pd.DataFrame(index=mc_allmodelcluster_filtered_metadata_updated.index)
    mc_allmodelcluster_filtered_images_existing = set(mc_allmodelcluster_filtered.images())
    mc_allmodelcluster_filtered_metadata_updates = []

    # Update Core, Core (Direct), Flank
    mc_allmodelcluster_filtered[LabelCols.label_core_col] = np.where(
        mc_allmodelcluster_filtered[LabelCols.label_col].str.contains("::", na=False),
        mc_allmodelcluster_filtered[LabelCols.label_col].str.split("::").str[0],
        mc_allmodelcluster_filtered[LabelCols.label_col]
    )
    mc_allmodelcluster_filtered[LabelCols.direct_label_core_col] = np.where(
        mc_allmodelcluster_filtered[DirectTypeArgs.direct_type_col].str.contains("|".join(DirectTypeArgs.direct_types[:4]), na=False),
        np.where(
            mc_allmodelcluster_filtered[LabelCols.label_col].str.contains("::", na=False),
            mc_allmodelcluster_filtered[LabelCols.label_col].str.split("::").str[0],
            mc_allmodelcluster_filtered[LabelCols.label_col]
        ),
        None
    )
    mc_allmodelcluster_filtered[LabelCols.label_flank_col] = np.where(
        mc_allmodelcluster_filtered[LabelCols.label_col].str.contains("::", na=False),
        mc_allmodelcluster_filtered[LabelCols.label_col].str.split("::").str[1],
        None
    )
    # A tri-composite's subflank: the label's third part
    mc_allmodelcluster_filtered[LabelCols.label_subflank_col] = np.where(
        mc_allmodelcluster_filtered[LabelCols.label_col].str.count("::").fillna(0) >= 2,
        mc_allmodelcluster_filtered[LabelCols.label_col].str.split("::").str[2],
        None
    )

    for i, row in mc_allmodelcluster_filtered.metadata.iterrows():
        # MotifCompendium: Subset
        mc_allmodelcluster_filtered_i = mc_allmodelcluster_filtered[[i]]
        label_core_i = re.split(r'[-/]', row[LabelCols.label_core_col]) if pd.notna(row[LabelCols.label_core_col]) else []
        direct_label_core_i = re.split(r'[-/]', row[LabelCols.direct_label_core_col]) if pd.notna(row[LabelCols.direct_label_core_col]) else []
        label_flank_i = re.split(r'[-/]', row[LabelCols.label_flank_col]) if pd.notna(row[LabelCols.label_flank_col]) else []
        label_subflank_i = re.split(r'[-/]', row[LabelCols.label_subflank_col]) if pd.notna(row[LabelCols.label_subflank_col]) else []
        composite_i = row[MetadataCols.composite_col]
        max_submotifs_i = (3 if label_subflank_i else 2) if composite_i else 1  # A tri-composite: 3
        direct_type_i = row[DirectTypeArgs.direct_type_col]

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
                target_mc=mc_allmodelcluster_filtered_i,
                direct_reference_mc=mc_ref_core_i,
                indirect_reference_mc=mc_ref_composite_i,
                save_col_prefix=LabelCols.best_label_ref_col,
                min_score=0,
                max_submotifs=max_submotifs_i if len(mc_ref_composite_i) > 0 else 1,
                label_unsigned=True,
                save_images=True,
                logo_trimming=0,
            )
    
        ## Update: Metadata (applied after the loop), Images
        mc_allmodelcluster_filtered_metadata_updates.append(mc_allmodelcluster_filtered_i.metadata.set_index(MetadataCols.unique_id_col))
        new_image_cols = [image_col for image_col in mc_allmodelcluster_filtered_i.images() if image_col.startswith(LabelCols.best_label_ref_col)]
        mc_allmodelcluster_filtered_i_new_images = pd.DataFrame({
            image_col: pd.Series(
                mc_allmodelcluster_filtered_i.get_images(image_col),
                index=mc_allmodelcluster_filtered_i.metadata.set_index(MetadataCols.unique_id_col).index,
            )
            for image_col in new_image_cols
        })
        mc_allmodelcluster_filtered_images_updated = mc_allmodelcluster_filtered_images_updated.combine_first(mc_allmodelcluster_filtered_i_new_images)
        mc_allmodelcluster_filtered_images_updated.update(mc_allmodelcluster_filtered_i_new_images)

    # Apply updates: Metadata (every column, None and NaN included), Images
    if mc_allmodelcluster_filtered_metadata_updates:
        mc_allmodelcluster_filtered_metadata_updates_df = pd.concat(mc_allmodelcluster_filtered_metadata_updates)
        mc_allmodelcluster_filtered_metadata_updated = assign_rows(
            mc_allmodelcluster_filtered_metadata_updated.combine_first(mc_allmodelcluster_filtered_metadata_updates_df),
            mc_allmodelcluster_filtered_metadata_updates_df)
        del mc_allmodelcluster_filtered_metadata_updates_df
    del mc_allmodelcluster_filtered_metadata_updates
    mc_allmodelcluster_filtered.metadata = mc_allmodelcluster_filtered_metadata_updated.reset_index()
    for image_col in mc_allmodelcluster_filtered_images_updated.columns:
        mc_allmodelcluster_filtered.set_images(
            image_name=image_col,
            images=[x if pd.notna(x) else None 
                for x in mc_allmodelcluster_filtered_images_updated[image_col]],
        )
    del mc_allmodelcluster_filtered_metadata_updated, mc_allmodelcluster_filtered_images_updated, mc_allmodelcluster_filtered_images_existing


    # #### Label confidence
    # Final rules
    mc_allmodelcluster_filtered[MetadataCols.composite_col] = mc_allmodelcluster_filtered[LabelCols.label_readable_col].str.contains("::")

    ## Set label readable type
    # Filtered
    label_conf_conditions = [
        mc_allmodelcluster_filtered[DirectTypeArgs.direct_type_col].str.contains(DirectTypeArgs.direct_types[0], na=False),  # High: A
        mc_allmodelcluster_filtered[DirectTypeArgs.direct_type_col].str.contains("|".join(DirectTypeArgs.direct_types[1:3]), na=False),  # Medium: B-NZ, B-Z
        ~mc_allmodelcluster_filtered[FilterArgs.filter_flag_col], # Low: Not flagged
        mc_allmodelcluster_filtered[FilterArgs.filter_flag_col],   # Flagged: Flagged
    ]
    mc_allmodelcluster_filtered[LabelCols.label_conf_col] = np.select(
        label_conf_conditions,  # High, Medium, low, Flagged
        LabelCols.label_confs, # High, Medium, low, Flagged
        default=LabelCols.label_confs[-1]  # Remaining: Flagged
    )

    # Removed
    mc_allmodelcluster_removed[LabelCols.label_conf_col] = LabelCols.label_confs[-1]


    # #### Apply: QC - Low quality
    if args.mc_qc_lowq:
        # Load QC MotifCompendium: ENCODE QC Filters
        mc_qc_lowq = MotifCompendium.load(args.mc_qc_lowq, safe=args.safe)

        # Scale: Off
        ic_scale = False
        MotifCompendium.set_compute_options(
            max_chunk=args.max_chunk,
            max_cpus=args.max_cpus,
            use_gpu=args.use_gpu,
            ic_scale=ic_scale,
            fast_plotting=args.fast_plot,
        )

        # Assign label: From QC Filtered
        utils_analysis.assign_label_from_other_compendium(
            assign_to_mc=mc_allmodelcluster_filtered,
            assign_from_mc=mc_qc_lowq,
            from_label_col=LabelCols.label_readable_col,  # After v21: Change to prename_col to label_readable_col,
            save_col_prefix=MetadataCols.qc_col,
            min_score=FilterArgs.qc_min_score_filtered,
            max_submotifs=1,
            label_unsigned=False,
            save_images=False,
        )

        # Scale: back to the user's choice (--no-ic: off)
        ic_scale = args.ic
        MotifCompendium.set_compute_options(
            max_chunk=args.max_chunk,
            max_cpus=args.max_cpus,
            use_gpu=args.use_gpu,
            ic_scale=ic_scale,
            fast_plotting=args.fast_plot,
        )

        # Update label
        mask_qc = mc_allmodelcluster_filtered[f'{MetadataCols.qc_col}_score0'] > FilterArgs.qc_min_score_filtered
        mc_allmodelcluster_filtered.metadata.loc[mask_qc, MetadataCols.checked_col] = True
        mc_allmodelcluster_filtered.metadata.loc[mask_qc, LabelCols.label_conf_col] = LabelCols.label_confs[2]



    # #### Naming (initial prename before Bellman-Ford; finalized after Bellman-Ford and post-MBF filtering below)
    mc_allmodelcluster_removed[LabelCols.label_readable_col] = mc_allmodelcluster_removed[FilterArgs.filter_flag_type_col]

    #### Update original MotifCompendium
    logging.info("Propagating allmodelcluster labels to all levels...")
    ### (5) allmodelcluster:
    # Combine: Update columns
    mc_allmodelclusters = [mc_allmodelcluster_filtered, mc_allmodelcluster_removed]

    mc_allmodelcluster.metadata.set_index(MetadataCols.unique_id_col, inplace=True)
    mc_allmodelcluster_images_updated = pd.DataFrame(index=mc_allmodelcluster.metadata.index)
    mc_allmodelcluster_images_existing = set(mc_allmodelcluster.images())

    # Build updates: Metadata (every column of each, None and NaN included), Images
    for mc_allmodelcluster_i in mc_allmodelclusters:
        # Metadata
        mc_allmodelcluster_i_metadata = mc_allmodelcluster_i.metadata.set_index(MetadataCols.unique_id_col)
        mc_allmodelcluster.metadata = assign_rows(mc_allmodelcluster.metadata.combine_first(mc_allmodelcluster_i_metadata), mc_allmodelcluster_i_metadata)
        # Images
        new_image_cols = [image_col for image_col in mc_allmodelcluster_i.images() if image_col not in mc_allmodelcluster_images_existing]
        mc_allmodelcluster_i_new_images = pd.DataFrame({
            image_col: pd.Series(
                mc_allmodelcluster_i.get_images(image_col),
                index=mc_allmodelcluster_i[MetadataCols.unique_id_col],
            )
            for image_col in new_image_cols
        })
        mc_allmodelcluster_images_updated = mc_allmodelcluster_images_updated.combine_first(mc_allmodelcluster_i_new_images)
        mc_allmodelcluster_images_updated.update(mc_allmodelcluster_i_new_images)

    # Apply updates: Metadata, Images
    mc_allmodelcluster.metadata.reset_index(inplace=True)
    # Flag type: none for a kept allmodelcluster (a filter's that an override undid, a QC match's of a direct TF)
    mc_allmodelcluster.metadata.loc[~mc_allmodelcluster[FilterArgs.filter_flag_col].to_numpy(dtype=bool), FilterArgs.filter_flag_type_col] = None
    for image_col in mc_allmodelcluster_images_updated.columns:
        mc_allmodelcluster.set_images(
            image_name=image_col,
            images=[x if pd.notna(x) else None 
                for x in mc_allmodelcluster_images_updated[image_col]],
        )
    del mc_allmodelcluster_images_updated, mc_allmodelcluster_images_existing

    # #### Composites: Modified Bellman-Ford
    # Decompose each kept allmodelcluster into direct reference monomers, then apply the post-Bellman-Ford low-evidence
    # filter (unmatched by Bellman-Ford, non-Direct, < 250 seqlets) and finalize names before identifying composites
    # and exporting every level below.
    recompile_allmodelcluster_metadata(args, mc_allmodelcluster)
    logging.info("Composites: decomposing the filtered allmodelclusters into reference monomers (modified Bellman-Ford)...")
    mc_ref_composite, mc_ref_qc_cluster_name_dict, _ = prepare_composite_reference(mc_ref_direct, args.ref_clustered_hr_metadata)
    filtered_mask = ~mc_allmodelcluster[FilterArgs.filter_flag_col].to_numpy(dtype=bool)
    filtered_rows = np.flatnonzero(filtered_mask)
    # By mask: none filtered gives an empty compendium (v1's MotifCompendium refuses an empty list of positions)
    mc_allmodelcluster_filtered = mc_allmodelcluster[filtered_mask.tolist()]
    assign_mbf_composites(mc_allmodelcluster_filtered, mc_ref_composite, ic_scale=args.ic, verbose=args.verbose,
                          processes=args.max_cpus)
    write_back_rows(
        mc_allmodelcluster, mc_allmodelcluster_filtered, filtered_rows,
        columns=[
            CompositeArgs.bellman_score_col, CompositeArgs.bellman_sim_col, CompositeArgs.bellman_orient_col,
            CompositeArgs.bellman_align_col, CompositeArgs.bellman_name_col, CompositeArgs.bellman_label_col,
            MetadataCols.composite_col, MetadataCols.num_subunit_col,
            LabelCols.label_core_col, LabelCols.label_core_readable_col, LabelCols.label_flank_col, LabelCols.label_subflank_col,
            LabelCols.label_col, LabelCols.label_readable_col,  # A low-confidence motif's readable label follows the decomposition
        ] + ([LabelCols.direct_label_col] if LabelCols.direct_label_col in mc_allmodelcluster_filtered.columns() else []),  # demote_to_own_core()
        image_names=[CompositeArgs.bellman_logo_col],
    )

    # #### Filter: Post-Bellman-Ford low-evidence (< 250 seqlets, unmatched by Bellman-Ford, non-Direct)
    n_post_mbf_removed = apply_post_mbf_low_evidence_filter(mc_allmodelcluster)
    logging.info(f"Post-Bellman-Ford low-evidence filter removed {n_post_mbf_removed} allmodelclusters "
                 f"(unmatched by Bellman-Ford, non-Direct, < {FilterArgs.min_unmatched_seqlets} seqlets)")

    # #### Assign final names (after Bellman-Ford decomposition and post-Bellman-Ford filtering)
    modelcluster2allmodelcluster_name_map, modelcluster2allmodelcluster_simple_map = assign_allmodelcluster_names(
        mc_allmodelcluster, mc_modelcluster_combined, allmodelcluster_cluster_col
    )

    # Re-slice kept allmodelclusters with final filter flags and names before composite identification & export
    filtered_mask = ~mc_allmodelcluster[FilterArgs.filter_flag_col].to_numpy(dtype=bool)
    mc_allmodelcluster_filtered = mc_allmodelcluster[filtered_mask.tolist()]

    # #### Composites: Identify
    # The composites of the filtered allmodelclusters, with their reference subunits: the inputs of the ISM
    # cooperativity runs (pipeline_encode_composite_ism.py), in --composite-dir. A core or flank label without a short
    # enough monomer in the composite reference takes its long ones (mc_ref_composite_all)
    logging.info("Composites: identifying the composite allmodelclusters and their reference subunits...")
    composite_paths_ns = composite_paths(getattr(args, "composite_dir", None) or default_composite_dir(args.output_dir))
    mc_ref_composite_all, _, _ = prepare_composite_reference(mc_ref_direct, args.ref_clustered_hr_metadata, length_filter=False)
    mc_encode_composite = identify_composites(mc_allmodelcluster_filtered, mc_ref_composite, mc_ref_qc_cluster_name_dict, mc_ref_composite_all,
                                              ic_scale=args.ic)
    del mc_ref_composite_all
    export_composites(mc_allmodelcluster_filtered, mc_encode_composite, composite_paths_ns, getattr(args, "all_paths_tsv", None), html_column_desc_dict)
    del mc_encode_composite


    # #### Export: the ENCODE compendia; every level below and the motif indexes (--update-constituents now)
    export_allmodelcluster_level(args, mc_allmodelcluster, mc_modelcluster_combined, html_column_desc_dict)
    if args.update_constituents == "now":
        export_allmodelcluster_constituents(
            args,
            mc_allmodelcluster,
            mc_modelcluster_combined,
            modelcluster2allmodelcluster_name_map,
            modelcluster2allmodelcluster_simple_map,
            allmodelcluster_cluster_col,
            html_column_desc_dict,
        )
    else:
        logging.info("The levels below the allmodelclusters: not updated (--update-constituents defer; later: --update-constituents only)")

    # Args JSON
    args_record = {
        # --- Full provenance (added 2026-09-10) ---------------------------------
        # Every parser argument, verbatim
        "parser_args": vars(args),
        # Upstream provenance: every per-head / combined run this ENCODE combine consumes
        "previous_args": collect_previous_args([
            ("tf_counts", args.tf_counts_dir),
            ("tf_profile", args.tf_profile_dir),
            ("tf_combined", args.tf_all_heads_dir),
            ("chrom_counts", args.chrom_counts_dir),
            ("chrom_profile", args.chrom_profile_dir),
            ("chrom_combined", args.chrom_all_heads_dir),
            ("procap_counts", args.procap_counts_dir),
            ("procap_profile", args.procap_profile_dir),
            ("procap_combined", args.procap_all_heads_dir),
            ("previous_run_this_output_dir", args.output_dir),
        ]),
        # Every dataclass in configs.py as used by this run
        "configs": collect_configs_snapshot(),
        # --- Curated summary (pre-existing keys) --------------------------------
        # Compute options
        "max_chunk": args.max_chunk,
        "max_cpus": args.max_cpus,
        "use_gpu": args.use_gpu,
        "safe": args.safe,
        "ic_scale": args.ic,
        "fast_plot": args.fast_plot,

        # Parameters: Column names
        "name_col": MetadataCols.name_col,
        "simple_name_col": MetadataCols.simple_name_col,
        "prename_col": MetadataCols.prename_col,
        "name_new_col": MetadataCols.name_new_col,
        "label_col": LabelCols.label_col,
        "direct_label_col": LabelCols.direct_label_col,
        "name_constituents_col": MetadataCols.name_constituents_col,
        "name_unknown": MetadataCols.name_unknown,
        "counter_col": MetadataCols.counter_col,
        "qc_col": MetadataCols.qc_col,
        "unique_id_col": MetadataCols.unique_id_col,
        "unique_id_initial": unique_id_initial,

        # Experiment
        "id_col": MetadataCols.id_col,
        "tf_col": MetadataCols.tf_col,
        "tf_encode_col": MetadataCols.tf_encode_col,
        "model_col": MetadataCols.model_col,
        "head_col": MetadataCols.head_col,
        "accession_col": MetadataCols.accession_col,
        "biosample_col": MetadataCols.biosample_col,
        "assay_col": MetadataCols.assay_col,
        "znf_col": MetadataCols.znf_col,

        # Composites
        "composite_col": MetadataCols.composite_col,
        "num_subunit_col": MetadataCols.num_subunit_col,
        "num_subunit_direct_col": MetadataCols.num_subunit_direct_col,

        # TF-MoDISco
        "num_seqlet_col": MetadataCols.num_seqlet_col,
        "num_constituents_col": MetadataCols.num_constituents_col,
        "posneg_col": MetadataCols.posneg_col,
        "avgcontrib_score_col": MetadataCols.avgcontrib_score_col,
        "total_contrib_score_col": MetadataCols.total_contrib_score_col,
        "group_total_contrib_score_col": MetadataCols.group_total_contrib_score_col,
        "total_contrib_score_ratio_col": MetadataCols.total_contrib_score_ratio_col,
        "avgdist_summit_col": MetadataCols.avgdist_summit_col,

        # Parameters: TF annotation
        "family_col": TFAnnotationCols.family_col,
        "tfclass_family_name_col": TFAnnotationCols.tfclass_family_name_col,
        "tfclass_family_id_col": TFAnnotationCols.tfclass_family_id_col,
        "humantf_dbd_col": TFAnnotationCols.humantf_dbd_col,

        # Parameters: Tissue annotation
        "tissue_col": TissueCols.tissue_col,
        "organ_col": TissueCols.organ_col,
        "slim_cell_col": TissueCols.slim_cell_col,
        "slim_organ_col": TissueCols.slim_organ_col,
        "slim_dev_col": TissueCols.slim_dev_col,
        "slim_system_col": TissueCols.slim_system_col,

        # Annotation
        # "label_initial": label_initial,
        "label_col": LabelCols.label_col,
        "label_readable_col": LabelCols.label_readable_col,
        "label_constit_1_col": LabelCols.label_constit_1_col,
        "label_constit_all_col": LabelCols.label_constit_all_col,
        "direct_label_constit_1_col": LabelCols.direct_label_constit_1_col,
        "direct_label_constit_all_col": LabelCols.direct_label_constit_all_col,
        "label_core_col": LabelCols.label_core_col,
        "label_core_col_set": LabelCols.label_core_col_set,
        "label_core_constit_1_col": LabelCols.label_core_constit_1_col,
        "label_core_constit_all_col": LabelCols.label_core_constit_all_col,
        "direct_label_core_col": LabelCols.direct_label_core_col,
        "direct_label_core_col_set": LabelCols.direct_label_core_col_set,
        "direct_label_core_constit_1_col": LabelCols.direct_label_core_constit_1_col,
        "direct_label_core_constit_all_col": LabelCols.direct_label_core_constit_all_col,
        "label_flank_col": LabelCols.label_flank_col,
        "label_flank_col_set": LabelCols.label_flank_col_set,
        "label_flank_constit_1_col": LabelCols.label_flank_constit_1_col,
        "label_flank_constit_all_col": LabelCols.label_flank_constit_all_col,
        "label_subflank_col": LabelCols.label_subflank_col,
        "label_subflank_col_set": LabelCols.label_subflank_col_set,
        "label_subflank_constit_1_col": LabelCols.label_subflank_constit_1_col,
        "label_subflank_constit_all_col": LabelCols.label_subflank_constit_all_col,
        "label_conf_col": LabelCols.label_conf_col,
        "label_confs": LabelCols.label_confs,
        "best_label_ref_col": LabelCols.best_label_ref_col,

        # Parameters: Reference / Direct
        "ref_tf_col": ReferenceMatchCols.ref_tf_col,
        "ref_family_col": ReferenceMatchCols.ref_family_col,
        "ref_col": ReferenceMatchCols.ref_col,
        "ref_name_col": ReferenceMatchCols.ref_name_col,
        "ref_name_constit_1_col": ReferenceMatchCols.ref_name_constit_1_col,
        "ref_name_constit_all_col": ReferenceMatchCols.ref_name_constit_all_col,
        "best_ref_constit_col": ReferenceMatchCols.best_ref_constit_col,
        "ref_readable_col": ReferenceMatchCols.ref_readable_col,
        # "ref_readable_name_col": ref_readable_name_col,
        # "ref_readable_name_constit_1_col": ref_readable_name_constit_1_col,
        # "ref_readable_name_constit_all_col": ref_readable_name_constit_all_col,
        "direct_ref_col": ReferenceMatchCols.direct_ref_col,
        "direct_ref_name_col": ReferenceMatchCols.direct_ref_name_col,
        "direct_ref_name_constit_1_col": ReferenceMatchCols.direct_ref_name_constit_1_col,
        "direct_ref_name_constit_all_col": ReferenceMatchCols.direct_ref_name_constit_all_col,
        "best_direct_ref_constit_col": ReferenceMatchCols.best_direct_ref_constit_col,
        "direct_ref_readable_col": ReferenceMatchCols.direct_ref_readable_col,
        # "direct_ref_readable_name_col": direct_ref_readable_name_col,
        # "direct_ref_readable_name_constit_1_col": direct_ref_readable_name_constit_1_col,
        # "direct_ref_readable_name_constit_all_col": direct_ref_readable_name_constit_all_col,
        "znf_ref_name_col": ReferenceMatchCols.znf_ref_name_col,
        "znf_ref_name_constit_1_col": ReferenceMatchCols.znf_ref_name_constit_1_col,
        "znf_ref_name_constit_all_col": ReferenceMatchCols.znf_ref_name_constit_all_col,
        "nonznf_ref_col": ReferenceMatchCols.nonznf_ref_col,
        "nonznf_ref_readable_col": ReferenceMatchCols.nonznf_ref_readable_col,
        "min_single_score": MotifMatchArgs.min_single_score,
        "min_composite_score": MotifMatchArgs.min_composite_score,
        "max_submotifs": MotifMatchArgs.max_submotifs,
        "min_composite_subunit": MotifMatchArgs.min_composite_subunit,
        "direct_type_col": DirectTypeArgs.direct_type_col,
        "tf_direct_col": DirectTypeArgs.tf_direct_col,
        "family_direct_col": DirectTypeArgs.family_direct_col,
        "direct_types": DirectTypeArgs.direct_types,

        # Parameters: Filtering
        "filter_flag_col": FilterArgs.filter_flag_col,
        "filter_flag_type_col": FilterArgs.filter_flag_type_col,
        "flag_type_low_evidence": FilterArgs.flag_type_low_evidence,
        "min_unmatched_seqlets": FilterArgs.min_unmatched_seqlets,
        "filter_trim_importance": FilterArgs.filter_trim_importance,
        "filter_trim_length": FilterArgs.filter_trim_length,
        "filter_ic_scale": FilterArgs.filter_ic_scale,
        "filter_flag_types": FilterArgs.filter_flag_types,
        "qc_min_score_removed": FilterArgs.qc_min_score_removed,
        "qc_min_score_filtered": FilterArgs.qc_min_score_filtered,

        # Parameters: Clustering
        "cluster_algorithm_main": ClusterArgs.cluster_algorithm_main,
        "cluster_algorithm_force": ClusterArgs.cluster_algorithm_force,
        "cluster_algorithm_kmeans": ClusterArgs.cluster_algorithm_kmeans,
        "cluster_sim_threshold": ClusterArgs.cluster_sim_threshold,
        "cluster_sim_threshold_force": ClusterArgs.cluster_sim_threshold_force,
        "cluster_force_density": ClusterArgs.cluster_force_density,
        "cluster_sim_assignment_threshold_kmeans": ClusterArgs.cluster_sim_assignment_threshold_kmeans,
        "cluster_max_iter_main": ClusterArgs.cluster_max_iter_main,
        "cluster_max_iter_force": ClusterArgs.cluster_max_iter_force,
        "allmodelcluster_cluster_col": allmodelcluster_cluster_col,
        "average_weight_col": ClusterArgs.average_weight_col,
        "source_cluster_col": ClusterArgs.source_cluster_col,
        "n_iterations": ClusterArgs.n_iterations,
        "seeds": ClusterArgs.seeds,

        # Parameters: HTML
        "html_logo_trim": VisualizeArgs.html_logo_trim,
        "motif_string_col": VisualizeArgs.motif_string_col,
        "motif_string_importance": VisualizeArgs.motif_string_importance,
        "motif_string_specificity": VisualizeArgs.motif_string_specificity,

        # Cluster names
        "cluster_name_col": VisualizeArgs.cluster_name_col,
        "contribcluster_name_col": VisualizeArgs.contribcluster_name_col,
        "modelcluster_name_col": VisualizeArgs.modelcluster_name_col,
        "allmodelcluster_name_col": VisualizeArgs.allmodelcluster_name_col,
        "atlas_col": VisualizeArgs.atlas_col,
        "sort_col": VisualizeArgs.sort_col,
        "max_major_family_frac": VisualizeArgs.max_major_family_frac,
        "major_family_increment": VisualizeArgs.major_family_increment,
        "max_major_family_count": VisualizeArgs.max_major_family_count,

        # Aggregation
        "aggregations": ClusterArgs.aggregations,
        "weighted_aggregations": ClusterArgs.weighted_aggregations,

        # Motif index
        "motif_index_cols": VisualizeArgs.motif_index_cols,

        # Composites
        "composite_dir": composite_paths_ns.composite_dir,

        # Run log
        "log_path": log_path,
    }

    os.makedirs(os.path.dirname(args_json_path), exist_ok=True)
    with open(args_json_path, "w") as f:
        json.dump(args_record, f, indent=2, default=str)

    logging.info(f"Completed run: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")


#### MAIN ----------------------------------------------------------------------
if __name__ == "__main__":
    args = setup_parser()
    set_default_configs()

    # Pipeline-level logging (stdout only); run_encode_combine() sets up the same logging again
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    logging.info("ENCODE pipeline: run started.")
    if args.hg38_fasta or args.gencode_gtf:
        logging.info("--hg38-fasta, --gencode-gtf: not used by this stage; the hits are annotated by pipeline_encode_hits.py.")

    # Inputs: the atlas pipelines' stage directories
    stage_dir_args = atlas_stage_dir_args(args.tfatlas_dir, args.chromatlas_dir, args.procapatlas_dir)

    os.makedirs(args.output_dir, exist_ok=True)
    if args.time:
        start_time = time.time()
    if args.update_constituents == "only":
        run_allmodelcluster_constituents(stage_args(args, **stage_dir_args))
    else:
        run_encode_combine(stage_args(args, **stage_dir_args))
    if args.time:
        logging.info(f"Time taken: {time.time() - start_time:.2f}s")
    logging.info(f'ENCODE pipeline: run completed: {time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())}')
