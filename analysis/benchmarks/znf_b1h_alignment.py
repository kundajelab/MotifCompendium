#!/usr/bin/env python
"""ZNF B1H finger alignment benchmark: does aligning a zinc-finger TF's B1H finger motifs to its CWMs single out the
TF's direct motifs?

For each C2H2 zinc-finger (ZNF) TF with B1H recognition motifs (one PFM per protein isoform: a chain of 3 bp finger
motifs) and TF-MoDISco CWMs (ENCODE ChIP-seq BPNet models, other ZNF ChIP-seq / ChIP-exo models), every CWM of the TF
is aligned to each of its isoforms with the modified Bellman-Ford finger alignment
(MotifCompendium.utils.composite.run_modified_bellman_ford_alignment: the B1H PFM IC-scaled, both motifs without
their all-zero flanks), and keeps its best alignment over the isoforms (a later isoform replaces it only with a higher
score; nothing is kept from a score <= 0). The scores should rank the TF's direct CWMs above the others (cofactor and
partner motifs, low-quality patterns).

Labels: a CWM is direct when it matches a reference motif of its own TF (the reference and in vitro collections,
similarity > --min-match-score, 0.85), and relabelled indirect at evaluation when its best match in the reference
collection is < --min-match-score. Test TFs: those with a direct CWM. Test sets: "passed filter" (the test TFs' CWMs
not flagged by the quality filters) and "no main filters" (all of them).

Scores: smith-waterman_score, the alignment score: over the matched fingers, the energy of their CWM window (its share
of the L2-normalized CWM's sum of squares) times its cosine similarity to the finger, minus the penalties, in the same
units: an overlap of o bp between consecutive fingers costs overlap_f1 + (o - 1) overlap_f2, a gap of G bp skip_l1 +
(G - 1) skip_l2, a run of g skipped fingers skip_f1 + (g - 1) skip_f2. swm-cwm-similarity: the MotifCompendium
similarity of the aligned fingers (summed) to the CWM. Each also "_nonznf" adjusted: 0 where the CWM matches a motif
of the non-ZNF reference subset > --min-match-score. That subset is the reference motifs whose TFClass family, HumanTF
DBD and family name do not mark a zinc finger, plus every CTCF- and REST-family motif (CTCF, CTCFL, REST), so the
adjustment also zeroes those TFs' own direct CWMs.

Metrics, per test set and score: AUROC, AUPR (average precision) and the best F1 over 100 thresholds evenly spaced from
the lowest to the highest score (with its threshold).

Default penalties and similarity threshold: run_modified_bellman_ford_alignment's own defaults (read from its
signature). The defaults before the 2026-11 penalty sweep were --overlap-f1 0.02 --overlap-f2 0.1 --skip-f1 0.1
--skip-f2 0.1 --skip-l1 0.02 --skip-l2 0.1.

Subcommands:
  prepare    The labeled CWM compendium and the B1H compendium (output-dir/raw):
             1. B1H compendium: the isoform PFMs of --b1h-paths (one path per line, .../<isoform>/<file>; TF: the
                isoform up to its first "-"); paths missing or <= 150 bytes are skipped and listed.
             2. CWM compendium: --encode-mc (motifs renamed as TF-MoDISco names them: <posneg>_patterns.<ID>_ChIP_
                <target>_<biosample>_<bpnet_accession>_<head>_pattern_<n>; source ENCODE) and the motifs of --znf-mc
                whose source is not ENCODE, their modisco paths (--encode-paths, --znf-paths: model, path), the
                metadata columns one has and the other lacks filled per target from the ENCODE motifs (or empty);
                only the TFs with B1H motifs.
             3. Contribution scores (avg_contrib_score: the CWM's sum; total, per-ID total and ratio), the filter
                metrics (MotifCompendium.utils.analysis.calculate_filters, flanks trimmed at 0).
             4. Labels (assign_label_from_other_compendium, one submotif, unsigned, > --min-match-score): the reference
                collection (multimers, names with "::", removed; IC-scaled) as reference_*, its non-ZNF subset as
                reference-nonznf_*, their human-readable names from --reference-clusters-tsv.
             5. Quality filters (flag_remove, flag_type): the hard filters; then the soft filters, the soft override
                (no flag where the reference match is > --min-match-score), the moderate and the hard filters.
             6. Direct motifs: per TF, the CWMs matching the TF's own motifs of the reference and in vitro collections
                (both IC-scaled) > --min-match-score (reference-direct_*, tf_direct, direct); the compendium is then
                ordered as the direct CWMs, TF by TF, then the others, TF by TF.
  evaluate   The alignment of every CWM to each B1H isoform of its TF (in parallel: --processes, --gpus), the per-pair
             and per-motif exports and the metrics. Optional: --pngs (per-pair logos), --html (per-TF summary
             tables), --save-compendium (the CWM compendium with the alignment columns and logos).
  sweep      The metrics of a grid of penalty sets (the test TFs' CWMs only; no logos or compendiums); a set already
             in the output directory is not run again. Diagnostics of each set's best alignments: the spacing of
             consecutive matched fingers (3: adjacent; 1, 2: overlapping by 2, 1 bp; 4+: a gap), the fraction of
             scores > 1 (only overlapping fingers, which count energy twice, reach them), the fingers matched, the
             median score; for all aligned CWMs and for the direct ones.
  summarize  A sweep's wide table and heatmaps.

Inputs:
  prepare    --b1h-paths            text file: one B1H PFM (or MEME) path per line, no header
             --encode-mc            ENCODE BPNet CWM compendium (name, posneg, ID, target, biosample, bpnet_accession,
                                    head, model, family, ...)
             --encode-paths         TSV, no header: model, modisco file path
             --znf-mc, --znf-paths  the other ZNF CWM compendium (source column; its ENCODE motifs are dropped) and its
                                    modisco paths
             --reference-mc         reference motif collection (name, TF, family, TFClass_family_name, HumanTF_DBD)
             --invitro-reference-mc in vitro motif collection (name, TF)
             --reference-clusters-tsv
                                    the reference collection's clusters: name (human-readable, "_<n>" suffix dropped),
                                    motifs (comma-separated member names)
  evaluate, sweep
             --cwm-mc, --b1h-mc     prepare's raw/motifcompendium_znf_labeled.mc and raw/motifcompendium_b1h.mc
  summarize  --sweep-dir            a sweep's output directory

Outputs:
  prepare    raw/b1h_paths_missing.txt, raw/motifcompendium_b1h.mc, raw/motifcompendium_znf.mc,
             raw/metadata_modisco_znf.tsv (per TF-MoDISco ID), raw/motifcompendium_znf_labeled.mc
  evaluate   export/eval_metrics.tsv          test_set, score, n, n_direct, auroc, aupr, f1, f1_threshold
             export/eval_scores.tsv.gz        per CWM: its labels and best alignment (score, similarity, orientation,
                                              isoform, actions)
             export/znf_b1h_alignment.tsv     per (B1H isoform, CWM) pair: names, paths, indices, score, similarity,
                                              orientation, alignment tracks, finger scales, actions, CWM seqlets
             export/znf_b1h_alignment.txt     the same pairs as MEME-style blocks: the B1H motif (IC-scaled, times its
                                              finger scales) and the CWM, then the alignment
             pngs/<TF>/                       (--pngs) CWM, B1H and per-pair aligned-finger logos
             html/, html/unknown/             (--html) per-TF summary tables (TFs with a direct CWM, the others)
             motifcompendium_znf_aligned{,_encode,_nonencode}.mc
                                              (--save-compendium) the CWMs with the alignment columns and logos: all,
                                              source ENCODE, the others
  sweep      sweep_metrics.tsv (per penalty set x test set x score: eval_metrics.tsv's columns), sweep_diagnostics.tsv
             (per set), scores/<tag>.tsv.gz (per test CWM, as eval_scores.tsv.gz)
  summarize  sweep_summary.tsv (per set: smith-waterman_score's AUROC, AUPR, best F1 and threshold on "passed filter"
             (pf_) and "no main filters" (nmf_), the diagnostics, ranked by the mean of pf_aupr, pf_f1, nmf_aupr and
             nmf_f1), sweep_<x>_<y>.{png,svg} (per --pairs x:y: heatmaps of the sets varying only x and y, the other
             penalties at their most common combination; the default set outlined if they are at their defaults)

GPU: the alignments run on CuPy when it sees a GPU (the devices of --gpus, numbered within CUDA_VISIBLE_DEVICES, one
per worker in turn), else on NumPy; --cpu forces NumPy (and CPU similarities in prepare).

Usage:
  python znf_b1h_alignment.py prepare --b1h-paths <txt> --encode-mc <mc> --encode-paths <tsv> --znf-mc <mc> \\
      --znf-paths <tsv> --reference-mc <mc> --invitro-reference-mc <mc> --reference-clusters-tsv <tsv> \\
      --output-dir <dir>
  python znf_b1h_alignment.py evaluate --cwm-mc <dir>/raw/motifcompendium_znf_labeled.mc \\
      --b1h-mc <dir>/raw/motifcompendium_b1h.mc --output-dir <dir> [--overlap-f1 0.5 ...] [--processes 16] \\
      [--gpus 0] [--pngs] [--html] [--save-compendium]
  python znf_b1h_alignment.py sweep --cwm-mc <...> --b1h-mc <...> --output-dir <sweep dir> \\
      --overlap-f1 0.02 0.1 0.5 --overlap-f2 0.1 0.5 [--skip-f 0.1 0.2] [--skip-l1 ...] [--skip-l2 ...]
  python znf_b1h_alignment.py summarize --sweep-dir <sweep dir> [--output-dir <dir>] [--pairs overlap_f1:overlap_f2]
"""

import argparse
import inspect
import itertools
import logging
import multiprocessing as mp
import operator
import os
import re
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import MotifCompendium
import MotifCompendium.utils.analysis as utils_analysis
import MotifCompendium.utils.composite as utils_composite
import MotifCompendium.utils.motif as utils_motif
import MotifCompendium.utils.plotting as utils_plotting

LOG = logging.getLogger("znf_b1h_alignment")
SAFE = False  # MotifCompendium objects built and loaded without validation

# Metadata columns
NAME, ID, TF, REF_TF, PATH, ISOFORM, SOURCE, MODEL = "name", "ID", "target", "TF", "path", "isoform", "source", "model"
POSNEG, NUM_SEQLETS, FAMILY, EXISTS = "posneg", "num_seqlets", "family", "exists"
SOURCE_COMPENDIUM = "source_compendium"
DIRECT, DIRECT_TF, FLAG, FLAG_TYPE = "direct", "tf_direct", "flag_remove", "flag_type"
REF, REF_READABLE = "reference", "reference-readable"
REF_NONZNF, REF_NONZNF_READABLE = "reference-nonznf", "reference-nonznf-readable"
REF_DIRECT = "reference-direct"
REF_SCORE, NONZNF_SCORE = f"{REF}_score0", f"{REF_NONZNF}_score0"
AVG_CONTRIB, TOTAL_CONTRIB = "avg_contrib_score", "total_contrib_score"
GROUP_TOTAL_CONTRIB, CONTRIB_RATIO = "group_total_contrib_score", "total_contrib_score_ratio"
# Alignment columns
SCORE, SIM = "smith-waterman_score", "swm-cwm-similarity"
ORIENT, ALIGN = "smith-waterman_orientation", "smith-waterman_alignment"
SCALE, ACTION, LOGO = "smith-waterman_scale", "smith-waterman_action", "smith-waterman_logo"
SCORE_COLS = [NAME, TF, DIRECT, FLAG, REF_SCORE, NONZNF_SCORE]  # per-motif score tables: label columns
TEST_SETS = ("passed filter", "no main filters")
F1_THRESHOLDS = 100
MIN_PFM_BYTES = 150  # B1H files of this size or less hold no motif
ENCODE = "ENCODE"
NONZNF_KEEP_FAMILIES = ["CTCF", "REST"]  # in the non-ZNF reference subset although zinc fingers
HTML_COLUMNS = [
    NAME, FLAG, TF, SCORE, SIM, LOGO, ALIGN, ACTION,
    f"{REF_DIRECT}_logo0", f"{REF_DIRECT}_name0", f"{REF_DIRECT}_score0",
    f"{REF_NONZNF}_logo0", f"{REF_NONZNF}_name0", f"{REF_NONZNF}_score0",
    f"{REF}_logo0", f"{REF}_name0", f"{REF}_score0",
    "motif_string", NUM_SEQLETS, "biosample",
]

# Penalties: the sweep's tag order and run_modified_bellman_ford_alignment's argument names and defaults
PENALTY_ARGS = {"overlap_f1": "overlap_penalty_f1", "overlap_f2": "overlap_penalty_f2",
                "skip_f1": "skip_penalty_f1", "skip_f2": "skip_penalty_f2",
                "skip_l1": "skip_penalty_l1", "skip_l2": "skip_penalty_l2"}
_ALIGN_DEFAULTS = inspect.signature(utils_composite.run_modified_bellman_ford_alignment).parameters
DEFAULT_PENALTIES = {k: float(_ALIGN_DEFAULTS[v].default) for k, v in PENALTY_ARGS.items()}
DEFAULT_SIM_THRESHOLD = float(_ALIGN_DEFAULTS["sim_threshold"].default)
DEFAULT_FINGER_LENGTH = int(_ALIGN_DEFAULTS["finger_length"].default)

# Quality filters: (name, metric, operation, threshold, flag type)
MOTIF_METRICS = (
    "motif_entropy", "weighted_base_entropy", "weighted_position_entropy", "posbase_entropy_score",
    "copair_entropy_score", "copair_composition", "dinuc_entropy_score", "dinuc_composition", "dinuc_score",
    "posneg_inverted", "possum_negsum_ratio", "posmax_negmax_ratio", "maxmean_ratio", "truncated",
)
LOW_EVIDENCE, LOW_COMPLEXITY, GC_AT, REPEATS = "low-evidence", "low-complexity", "high-GC/AT", "tandem-repeats"
SOFT_FILTERS = (
    ("1_minseqlets", NUM_SEQLETS, "<", 100, LOW_EVIDENCE),
    ("2_truncated", "truncated", "==", True, LOW_EVIDENCE),
    ("3_posneg_inverted", "posneg_inverted", "==", True, LOW_EVIDENCE),
    ("3_posneg_ratio_1", "possum_negsum_ratio", "<", 2.0, LOW_EVIDENCE),
    ("3_posneg_ratio_2", "posmax_negmax_ratio", "<", 2.5, LOW_EVIDENCE),
    ("4_singlepeak", "motif_entropy", "<", 0.35, LOW_COMPLEXITY),
    ("5_noisemix", "motif_entropy", ">", 0.85, LOW_COMPLEXITY),
    ("6_noisypeaks", "weighted_base_entropy", ">", 0.7, LOW_COMPLEXITY),
    ("7_gcbias_1", "copair_entropy_score", ">", 0.3, GC_AT),
    ("7_gcbias_2", "copair_composition", ">", 0.4, GC_AT),
    ("8_broadsingle_1", "weighted_position_entropy", ">", 0.9, REPEATS),
    ("8_broadsingle_2", "posbase_entropy_score", ">", 0.4, REPEATS),
    ("9_dinucrepeat_1", "dinuc_entropy_score", ">", 0.4, REPEATS),
    ("9_dinucrepeat_2", "dinuc_composition", ">", 0.75, REPEATS),
    ("9_dinucrepeat_3", "dinuc_score", ">", 0.4, REPEATS),
)
MODERATE_FILTERS = (
    ("1_minseqlets", NUM_SEQLETS, "<", 100, LOW_EVIDENCE),
    ("2_truncated", "truncated", "==", True, LOW_EVIDENCE),
    ("3_posneg_inverted", "posneg_inverted", "==", True, LOW_EVIDENCE),
    ("3_posneg_ratio_1", "possum_negsum_ratio", "<", 2.0, LOW_EVIDENCE),
    ("3_posneg_ratio_2", "posmax_negmax_ratio", "<", 2.5, LOW_EVIDENCE),
    ("5_noisemix", "motif_entropy", ">", 0.9, LOW_COMPLEXITY),
    ("6_noisypeaks", "weighted_base_entropy", ">", 0.75, LOW_COMPLEXITY),
    ("7_gcbias_1", "copair_entropy_score", ">", 0.4, GC_AT),
    ("7_gcbias_2", "copair_composition", ">", 0.45, GC_AT),
    ("8_broadsingle_1", "weighted_position_entropy", ">", 0.925, REPEATS),
    ("8_broadsingle_2", "posbase_entropy_score", ">", 0.45, REPEATS),
    ("9_dinucrepeat_1", "dinuc_entropy_score", ">", 0.5, REPEATS),
    ("9_dinucrepeat_2", "dinuc_composition", ">", 0.775, REPEATS),
    ("9_dinucrepeat_3", "dinuc_score", ">", 0.425, REPEATS),
)
HARD_FILTERS = (
    ("1_minseqlets", NUM_SEQLETS, "<", 100, LOW_EVIDENCE),
    ("2_truncated", "truncated", "==", True, LOW_EVIDENCE),
    ("3_posneg_inverted", "posneg_inverted", "==", True, LOW_EVIDENCE),
    ("3_posneg_ratio_1", "possum_negsum_ratio", "<", 1.5, LOW_EVIDENCE),
    ("3_posneg_ratio_2", "posmax_negmax_ratio", "<", 2.0, LOW_EVIDENCE),
    ("2_noisemix", "motif_entropy", ">", 0.925, LOW_COMPLEXITY),
    ("3_noisypeaks", "weighted_base_entropy", ">", 0.8, LOW_COMPLEXITY),
    ("7_gcbias_1", "copair_entropy_score", ">", 0.45, GC_AT),
    ("7_gcbias_2", "copair_composition", ">", 0.6, GC_AT),
    ("8_broadsingle_1", "weighted_position_entropy", ">", 0.95, REPEATS),
    ("8_broadsingle_2", "posbase_entropy_score", ">", 0.55, REPEATS),
    ("9_dinucrepeat_1", "dinuc_entropy_score", ">", 0.55, REPEATS),
    ("9_dinucrepeat_2", "dinuc_composition", ">", 0.8, REPEATS),
    ("9_dinucrepeat_3", "dinuc_score", ">", 0.45, REPEATS),
)
OPERATIONS = {"<": operator.lt, ">": operator.gt, "==": operator.eq}


#### SETUP ---------------------------------------------------------------------------------------------------------
def set_compute_options(args) -> None:
    """MotifCompendium's compute options; --cpu hides the GPUs (before CuPy initializes CUDA)."""
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    MotifCompendium.set_compute_options(max_chunk=args.max_chunk, max_cpus=args.max_cpus, use_gpu=not args.cpu,
                                        ic_scale=True, fast_plotting=True)


def load(path: str):
    LOG.info(f"Loading {path}")
    return MotifCompendium.load(path, safe=SAFE)


def safe_name(name) -> str:
    return str(name).replace("/", "_")


#### PREPARE -------------------------------------------------------------------------------------------------------
def build_b1h(paths_file: str, raw_dir: str):
    """The B1H compendium: one motif per isoform PFM (name = isoform), with its path, isoform and TF."""
    paths = pd.read_csv(paths_file, sep="\t", header=None, names=[PATH])
    paths[EXISTS] = paths[PATH].apply(lambda p: os.path.exists(p) and os.path.getsize(p) > MIN_PFM_BYTES)
    missing = paths.loc[~paths[EXISTS], [PATH]]
    missing.to_csv(os.path.join(raw_dir, "b1h_paths_missing.txt"), sep="\t", index=False)
    LOG.info(f"B1H PFMs: {len(paths)} paths, {len(missing)} missing or empty")
    paths = paths[paths[EXISTS]].drop_duplicates().reset_index(drop=True)
    paths[ISOFORM] = paths[PATH].str.split("/").str[-2]
    paths[REF_TF] = paths[ISOFORM].str.split("-").str[0]
    mc = MotifCompendium.build_from_pfm(paths.set_index(ISOFORM)[PATH].to_dict(), safe=SAFE)  # source: the isoform
    mc[NAME] = mc[SOURCE]
    mc.metadata = pd.merge(mc.metadata, paths, how="left", left_on=NAME, right_on=ISOFORM, validate="1:1")
    return mc


def add_paths(mc, paths_tsv: str) -> None:
    """The modisco file path of each motif, by model."""
    paths = pd.read_csv(paths_tsv, sep="\t", header=None, names=[MODEL, PATH])
    metadata = mc.metadata.drop(columns=[PATH]) if PATH in mc.columns() else mc.metadata
    mc.metadata = pd.merge(metadata, paths, how="left", on=MODEL, validate="m:1")


def build_cwm(args, b1h_tfs: set):
    """The CWMs of the TFs with B1H motifs: the ENCODE compendium's, then the other ZNF compendium's non-ENCODE ones."""
    mc_encode, mc_other = load(args.encode_mc), load(args.znf_mc)
    add_paths(mc_encode, args.encode_paths)
    add_paths(mc_other, args.znf_paths)
    # The original TF-MoDISco names, e.g. pos_patterns.ENCSR828NCB_ChIP_GATAD2B_GM12878_ENCSR308RCC_profile_pattern_9
    mc_encode[NAME] = (
        mc_encode[POSNEG] + "_patterns." + mc_encode[ID] + "_ChIP_" + mc_encode[TF]
        + "_" + mc_encode["biosample"].str.replace(" ", "-") + "_" + mc_encode["bpnet_accession"]
        + "_" + mc_encode["head"] + "_pattern_" + mc_encode[NAME].str.split("_").str[-1]
    )
    mc_encode[SOURCE] = ENCODE
    per_target = mc_encode.metadata.drop(columns=[NAME, "file", ID]).drop_duplicates(subset=[TF]).set_index(TF)
    mc_other = mc_other[mc_other[SOURCE] != ENCODE]
    if "type" in mc_other.columns():
        mc_other.metadata = mc_other.metadata.drop(columns=["type"])
    # Columns one compendium lacks: from the target's (first) ENCODE motif, else empty
    for mc in (mc_encode, mc_other):
        all_columns = list(dict.fromkeys(mc_encode.columns() + mc_other.columns()))
        for col in all_columns:
            if col not in mc.columns():
                mc.metadata[col] = mc.metadata[TF].map(per_target[col]) if col in mc_encode.columns() else None
    # Only the TFs with B1H motifs (subsetting before combining gives the same compendium as after, at less cost)
    tfs = (set(mc_encode[TF].unique()) | set(mc_other[TF].unique())) & b1h_tfs
    parts = [mc[mc[TF].isin(tfs)] for mc in (mc_encode, mc_other) if mc[TF].isin(tfs).any()]
    LOG.info(f"CWMs of the {len(tfs)} TFs with B1H motifs: {sum(len(mc) for mc in parts)}")
    return MotifCompendium.combine(parts, safe=SAFE), tfs


def apply_filter(metadata: pd.DataFrame, metric: str, operation: str, threshold, flag_type=None, invert=False,
                 override=False) -> None:
    """flag_remove |= the filter (override: &= its negation, with invert); flag_type where the filter holds."""
    result = OPERATIONS[operation](metadata[metric], threshold)
    if invert:
        result = ~result
    metadata[FLAG] = (metadata[FLAG] & result) if override else (metadata[FLAG] | result)
    if flag_type is not None:
        metadata.loc[result, FLAG_TYPE] = flag_type


def apply_quality_filters(mc, min_match_score: float) -> None:
    """The hard filters; then the soft filters, the soft override (a reference match), the moderate and the hard."""
    for _, metric, operation, threshold, flag_type in HARD_FILTERS:
        apply_filter(mc.metadata, metric, operation, threshold, flag_type)
    for _, metric, operation, threshold, flag_type in SOFT_FILTERS:
        apply_filter(mc.metadata, metric, operation, threshold, flag_type)
    apply_filter(mc.metadata, REF_SCORE, ">", min_match_score, invert=True, override=True)
    for filters in (MODERATE_FILTERS, HARD_FILTERS):
        for _, metric, operation, threshold, flag_type in filters:
            apply_filter(mc.metadata, metric, operation, threshold, flag_type)


def annotate(mc, reference, prefix: str, min_match_score: float) -> None:
    """The best match (one submotif), unsigned, with logos trimmed at 0."""
    utils_analysis.assign_label_from_other_compendium(assign_to_mc=mc, assign_from_mc=reference, from_label_col=NAME,
                                                      save_col_prefix=prefix, min_score=min_match_score,
                                                      max_submotifs=1, label_unsigned=True, save_images=True,
                                                      logo_trimming=0)


def load_references(args):
    """The reference and in vitro collections without multimers, IC-scaled; combined; the non-ZNF subset of the
    reference collection; human-readable names of the reference motifs."""
    ref_qc, ref_invitro = load(args.reference_mc), load(args.invitro_reference_mc)
    ref_qc = ref_qc[~ref_qc[NAME].str.contains("::")]
    ref_invitro = ref_invitro[~ref_invitro[NAME].str.contains("::")]
    for ref in (ref_qc, ref_invitro):
        ref.motifs = utils_motif.ic_scale(ref.motifs)
        # combine() names the parts in source_compendium (it overwrites a collection's own; v1point1's refuses one)
        if SOURCE_COMPENDIUM in ref.columns():
            ref.metadata = ref.metadata.drop(columns=[SOURCE_COMPENDIUM])
    for col in dict.fromkeys(ref_qc.columns() + ref_invitro.columns()):
        for ref in (ref_qc, ref_invitro):
            if col not in ref.columns():
                ref[col] = None
    ref_all = MotifCompendium.combine([ref_qc, ref_invitro], ["reference-qc", "reference-invitro"], safe=SAFE)
    zinc = (ref_qc["TFClass_family_name"].astype(str).str.contains("zinc", case=False, na=False)
            | ref_qc["HumanTF_DBD"].astype(str).str.contains("C2H2", case=False, na=False)
            | ref_qc[FAMILY].astype(str).str.contains("ZNF|ZSCAN|ZKSCAN|ZBTB", case=False, na=False))
    ref_nonznf = ref_qc[~zinc | ref_qc[FAMILY].isin(NONZNF_KEEP_FAMILIES)]
    clusters = pd.read_csv(args.reference_clusters_tsv, sep="\t")
    clusters[NAME] = clusters[NAME].str.split("_").str[0]
    clusters = clusters.assign(member=clusters["motifs"].str.split(",")).explode("member")
    readable = dict(zip(clusters["member"], clusters[NAME]))
    LOG.info(f"References: {len(ref_qc)} reference ({len(ref_nonznf)} non-ZNF), {len(ref_invitro)} in vitro")
    return ref_qc, ref_nonznf, ref_all, readable


def label_direct(mc, ref_all, min_match_score: float):
    """Per TF, the CWMs matching the TF's own reference / in vitro motifs (reference-direct_*, tf_direct, direct);
    returns the compendium ordered as the direct CWMs, TF by TF, then the others, TF by TF."""
    metadata = mc.metadata
    metadata[DIRECT] = "indirect"
    tf_values = metadata[TF].to_numpy()
    positions = {tf: np.flatnonzero(tf_values == tf) for tf in metadata[TF].unique()}
    columns, images = {}, {}  # new column / image -> {position: value}
    for tf, pos in positions.items():
        ref_mask = ref_all[REF_TF] == tf
        if not ref_mask.any():
            continue
        mc_tf = mc[pos.tolist()]
        old_columns, old_images = set(mc_tf.columns()), set(mc_tf.images())
        annotate(mc_tf, ref_all[ref_mask], REF_DIRECT, min_match_score)
        direct = (mc_tf[f"{REF_DIRECT}_score0"] > min_match_score).to_numpy()
        mc_tf.metadata.loc[direct, DIRECT] = "direct"
        mc_tf.metadata.loc[direct, DIRECT_TF] = tf
        metadata.loc[pos, DIRECT] = mc_tf[DIRECT].to_numpy()
        for col in mc_tf.columns():
            if col not in old_columns:
                columns.setdefault(col, {}).update(zip(pos, mc_tf[col]))
        for image in mc_tf.images():
            if image not in old_images:
                images.setdefault(image, {}).update(zip(pos, mc_tf.get_images(image)))
    for col, values in columns.items():
        column = pd.Series([None] * len(metadata), dtype=object)
        column.iloc[list(values)] = list(values.values())
        metadata[col] = column.infer_objects()
    if images:  # CWMs without a direct annotation: the logo of an all-zero motif
        blank = utils_plotting.plot_motifs(np.zeros((1,) + mc.motifs.shape[1:]), trim=False, encode=True)[0]
        for image, values in images.items():
            mc.set_images(image, [values.get(p, blank) for p in range(len(mc))])
    is_direct = metadata[DIRECT_TF].notna().to_numpy() if DIRECT_TF in metadata else np.zeros(len(mc), dtype=bool)
    order = ([p for pos in positions.values() for p in pos if is_direct[p]]
             + [p for pos in positions.values() for p in pos if not is_direct[p]])
    LOG.info(f"Direct CWMs: {int(is_direct.sum())} of {len(mc)}, "
             f"{len({tf for tf, pos in positions.items() if is_direct[pos].any()})} TFs")
    return mc[order]


def cmd_prepare(args) -> int:
    set_compute_options(args)
    raw_dir = os.path.join(args.output_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    start = time.time()
    # 1. B1H compendium (all isoforms, also of TFs without CWMs)
    mc_b1h = build_b1h(args.b1h_paths, raw_dir)
    mc_b1h.save(os.path.join(raw_dir, "motifcompendium_b1h.mc"))
    # 2. CWM compendium
    mc, _ = build_cwm(args, set(mc_b1h[REF_TF].unique()))
    mc.save(os.path.join(raw_dir, "motifcompendium_znf.mc"))
    (mc.metadata.drop(columns=[NAME]).drop_duplicates(subset=[ID]).reset_index()
     .to_csv(os.path.join(raw_dir, "metadata_modisco_znf.tsv"), sep="\t", index=False))
    # 3. Contribution scores, filter metrics
    mc[AVG_CONTRIB] = mc.motifs.sum(axis=(1, 2))
    mc[TOTAL_CONTRIB] = mc[NUM_SEQLETS] * mc[AVG_CONTRIB]
    mc[GROUP_TOTAL_CONTRIB] = mc.metadata.groupby(ID)[TOTAL_CONTRIB].transform("sum")
    mc[CONTRIB_RATIO] = mc[TOTAL_CONTRIB] / mc[GROUP_TOTAL_CONTRIB]
    mc[FLAG] = False
    utils_analysis.calculate_filters(mc, list(MOTIF_METRICS), trim_importance=0, trim_length=None)
    # 4. Labels
    ref_qc, ref_nonznf, ref_all, readable = load_references(args)
    annotate(mc, ref_qc, REF, args.min_match_score)
    mc[f"{REF_READABLE}_name0"] = mc[f"{REF}_name0"].map(readable)
    annotate(mc, ref_nonznf, REF_NONZNF, args.min_match_score)
    mc[f"{REF_NONZNF_READABLE}_name0"] = mc[f"{REF_NONZNF}_name0"].map(readable)
    # 5. Quality filters
    apply_quality_filters(mc, args.min_match_score)
    LOG.info(f"Quality filters: {int(mc[FLAG].sum())} of {len(mc)} CWMs flagged")
    # 6. Direct motifs
    mc = label_direct(mc, ref_all, args.min_match_score)
    mc.save(os.path.join(raw_dir, "motifcompendium_znf_labeled.mc"))
    LOG.info(f"Wrote {raw_dir} ({(time.time() - start) / 60:.1f} min)")
    return 0


#### ALIGNMENT -----------------------------------------------------------------------------------------------------
_DATA = {}  # the alignment inputs, shared with the forked workers


def alignment_inputs(metadata: pd.DataFrame, motifs: np.ndarray, b1h_metadata: pd.DataFrame, b1h_motifs: np.ndarray,
                     tfs, finger_length: int) -> dict:
    """The (CWM, isoform) pairs in order (per isoform, B1H row order: its TF's CWMs, compendium order), the CWMs
    and the IC-scaled B1H motifs without their all-zero flanks."""
    keep = metadata[TF].isin(tfs) if tfs is not None else pd.Series(True, index=metadata.index)
    by_tf = metadata.index[keep].to_series().groupby(metadata.loc[keep, TF]).apply(list).to_dict()
    pairs = [(int(i), int(j)) for j, tf in enumerate(b1h_metadata[REF_TF]) for i in by_tf.get(tf, [])]
    b1h_ic = utils_motif.ic_scale(b1h_motifs)
    b1hs = {j: utils_motif.trim_motif(b1h_ic[j], 0) for j in sorted({j for _, j in pairs})}
    for j, b1h in b1hs.items():
        if b1h.shape[0] % finger_length:
            raise ValueError(f"B1H motif {b1h_metadata[NAME].iloc[j]}: {b1h.shape[0]} positions without its zero "
                             f"flanks, not a multiple of the finger length {finger_length}")
    cwms = {i: utils_motif.trim_motif(motifs[i], 0) for i in sorted({i for i, _ in pairs})}
    return {"pairs": pairs, "cwms": cwms, "b1hs": b1hs}


def _init_worker(gpus: list, counter) -> None:
    """A worker's GPU: the next of gpus, in turn (none: NumPy)."""
    if gpus:
        import cupy

        with counter.get_lock():
            k = counter.value
            counter.value += 1
        cupy.cuda.Device(gpus[k % len(gpus)]).use()


def _trim_stack(motifs: np.ndarray):
    """A motif stack without the positions that are zero in every motif at either end (None if all are)."""
    nonzero = np.flatnonzero(np.abs(motifs).sum(axis=(0, 2)) > 0)
    return motifs[:, nonzero[0]:nonzero[-1] + 1] if len(nonzero) else None


def _write_pngs(i: int, j: int, cwm: np.ndarray, b1h: np.ndarray, fingers: np.ndarray, scale_f: np.ndarray) -> None:
    """Logos of the CWM and the B1H motif (once each) and of the CWM over its aligned, scaled fingers."""
    png = _DATA["png"]
    tf_dir = os.path.join(png["dir"], safe_name(png["tfs"][i]))
    os.makedirs(tf_dir, exist_ok=True)
    cwm_name, b1h_name = safe_name(png["cwm_names"][i]), safe_name(png["b1h_names"][j])
    if (i, j) in png["first_cwm"]:
        utils_composite.visualize_motif(cwm, os.path.join(tf_dir, f"CWM_{cwm_name}.png"))
    if (i, j) in png["first_b1h"]:
        utils_composite.visualize_motif(b1h, os.path.join(tf_dir, f"B1H_{b1h_name}.png"))
    # The fingers are in the CWM's coordinates padded by finger_length - 1 on both sides; "rev" is the reverse
    # complemented finger chain
    pad = png["finger_length"] - 1
    cwm_padded = np.pad(cwm, ((pad, fingers.shape[1] - cwm.shape[0] - pad), (0, 0)))
    stack = _trim_stack(np.vstack([cwm_padded[np.newaxis], fingers * scale_f[:, None, None]]))
    if stack is not None:
        utils_composite.visualize_motifs_n(stack, os.path.join(tf_dir, f"{cwm_name}_VS_{b1h_name}.png"))


def _align_chunk(task) -> list:
    """Alignments of a chunk of pairs at one penalty set: (CWM, isoform, score, similarity, orientation, actions),
    with full: + (finger track, CWM track, finger scales, aligned fingers summed)."""
    chunk, penalties, sim_threshold, finger_length, full = task
    out = []
    for i, j in chunk:
        cwm, b1h = _DATA["cwms"][i], _DATA["b1hs"][j]
        score, sim, fingers, orient, align_f, align_l, scale_f, actions, _, _ = (
            utils_composite.run_modified_bellman_ford_alignment(
                target_motif=cwm, reference_motif=b1h, sim_threshold=sim_threshold,
                finger_length=finger_length, **{PENALTY_ARGS[k]: v for k, v in penalties.items()}))
        record = (i, j, score, sim, orient, ";".join(actions))
        if full:
            record += (align_f, align_l, scale_f, fingers.sum(axis=0))
            if _DATA.get("png"):
                _write_pngs(i, j, cwm, b1h, fingers, scale_f)
        out.append(record)
    return out


def make_pool(processes: int, gpus: list):
    """A pool of forked workers (None: align in this process), each on one GPU of gpus."""
    counter = mp.Value("i", 0)
    if processes <= 1:
        _init_worker(gpus, counter)
        return None
    return mp.get_context("fork").Pool(processes, initializer=_init_worker, initargs=(gpus, counter))


def align_pairs(pool, penalties: dict, args, full: bool, chunk_size: int):
    """All pairs of _DATA at one penalty set, in order."""
    pairs = _DATA["pairs"]
    tasks = [(pairs[k:k + chunk_size], penalties, args.sim_threshold, args.finger_length, full)
             for k in range(0, len(pairs), chunk_size)]
    results = pool.imap(_align_chunk, tasks) if pool is not None else map(_align_chunk, tasks)
    for chunk in results:  # in order: ties are resolved by the pair order
        yield from chunk


def best_per_motif(records, metadata: pd.DataFrame, b1h_names: list, keep: list):
    """Per CWM, its best alignment (the first of the highest scores, if > 0): a table (score, similarity,
    orientation, isoform, actions; 0 and empty without one) and the best records; all records, if keep."""
    best = {}
    for record in records:
        if record[2] > (best[record[0]][2] if record[0] in best else 0.0):
            best[record[0]] = record
        if keep is not None:
            keep.append(record)
    table = pd.DataFrame.from_dict({i: r[2:6] + (b1h_names[r[1]],) for i, r in best.items()}, orient="index",
                                   columns=[SCORE, SIM, "orientation", "actions", "isoform"])
    table = table.reindex(metadata.index)
    table[[SCORE, SIM]] = table[[SCORE, SIM]].fillna(0.0)
    table = pd.concat([metadata[SCORE_COLS], table[[SCORE, SIM, "orientation", "isoform", "actions"]]], axis=1)
    return table, best


#### METRICS -------------------------------------------------------------------------------------------------------
def test_tfs(metadata: pd.DataFrame) -> np.ndarray:
    """The TFs with a direct CWM."""
    return metadata.loc[metadata[DIRECT] == "direct", TF].unique()


def best_f1(y: np.ndarray, s: np.ndarray) -> tuple:
    """The best F1 (and its threshold) of score >= threshold, over F1_THRESHOLDS thresholds from min to max."""
    f1_best, threshold_best = 0.0, 0.0
    for threshold in np.linspace(s.min(), s.max(), num=F1_THRESHOLDS):
        pred = s >= threshold
        tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
        if tp + fp == 0 or tp + fn == 0:
            continue
        precision, recall = tp / (tp + fp), tp / (tp + fn)
        if precision + recall == 0:
            continue
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > f1_best:
            f1_best, threshold_best = f1, threshold
    return f1_best, threshold_best


def evaluation_metrics(scores: pd.DataFrame, min_match_score: float) -> list:
    """AUROC, AUPR and best F1 of the scores (raw and non-ZNF adjusted) of the test TFs' CWMs, per test set."""
    test = scores[scores[TF].isin(test_tfs(scores))].copy()
    relabel = (test[DIRECT] == "direct") & (test[REF_SCORE] < min_match_score)
    test.loc[relabel, DIRECT] = "indirect"
    test["true_label"] = test[DIRECT] == "direct"
    score_cols = []
    for col in (SCORE, SIM):
        test[f"{col}_nonznf"] = np.where(test[NONZNF_SCORE] > min_match_score, 0, test[col])
        score_cols += [f"{col}_nonznf", col]
    rows = []
    for test_set, frame in zip(TEST_SETS, (test[~test[FLAG].astype(bool)], test)):
        y = frame["true_label"].to_numpy()
        for col in score_cols:
            s = frame[col].to_numpy(dtype=float)
            f1, f1_threshold = best_f1(y, s)
            rows.append({"test_set": test_set, "score": col, "n": len(frame), "n_direct": int(y.sum()),
                         "auroc": roc_auc_score(y, s), "aupr": average_precision_score(y, s), "f1": f1,
                         "f1_threshold": f1_threshold})
    return rows


def diagnostics(scores: pd.DataFrame, min_match_score: float) -> dict:
    """Spacing of consecutive matched fingers, scores > 1, fingers matched, median score: all aligned CWMs and the
    direct ones."""
    out = {}
    direct = (scores[DIRECT] == "direct") & (scores[REF_SCORE] >= min_match_score)
    for tag, rows in (("all", scores[scores[SCORE] > 0]), ("direct", scores[direct & (scores[SCORE] > 0)])):
        spacings, n_matched = [], []
        for actions in rows["actions"].astype(str):
            ls = [int(m.group(2)) for a in actions.split(";") if (m := re.fullmatch(r"F(\d+)@match@L(-?\d+)", a))]
            spacings.append(np.diff(ls))
            n_matched.append(len(ls))
        sp = np.concatenate(spacings) if spacings else np.zeros(0)
        n = max(len(sp), 1)
        out.update({f"{tag}_n": len(rows), f"{tag}_spacing_1": (sp == 1).sum() / n,
                    f"{tag}_spacing_2": (sp == 2).sum() / n, f"{tag}_spacing_3": (sp == 3).sum() / n,
                    f"{tag}_spacing_4+": (sp >= 4).sum() / n, f"{tag}_score_gt1": (rows[SCORE] > 1).mean(),
                    f"{tag}_fingers_matched": float(np.mean(n_matched)) if n_matched else 0.0,
                    f"{tag}_score_median": float(rows[SCORE].median())})
    return out


def log_metrics(rows: list, label: str) -> None:
    r = {(x["test_set"], x["score"]): x for x in rows}
    LOG.info(f"{label} | " + " | ".join(
        f"{test_set} {SCORE}: auroc {r[(test_set, SCORE)]['auroc']:.4f} aupr {r[(test_set, SCORE)]['aupr']:.4f} "
        f"f1 {r[(test_set, SCORE)]['f1']:.4f}" for test_set in TEST_SETS))


#### EVALUATE ------------------------------------------------------------------------------------------------------
def write_alignment_txt(pairs: pd.DataFrame, b1h_motifs: np.ndarray, cwm_motifs: np.ndarray, finger_length: int,
                        path: str) -> None:
    """The pairs as MEME-style blocks: the B1H motif (IC-scaled, times its finger scales), the CWM, the alignment."""

    def block(f, motif, name, motif_path, label, orientation="for", num_seqlets=None):
        title = f"{name}.n={num_seqlets:.0f}" if num_seqlets else name
        f.write(f"{label}: {motif_path} [{title}]" + (" " if num_seqlets else "  ") + f"({orientation})\n")
        f.write("ALPHABET= ACGT\nstrands: + -\nBackground letter frequencies (from uniform background):\n"
                "A 0.25000 C 0.25000 G 0.25000 T 0.25000\n")
        f.write(f"MOTIF {title} ({orientation})\n")
        f.write(f"letter-probability matrix: alength=4 w={motif.shape[0]} nsites=1 E=0\n")
        for row in motif:
            f.write("  " + "        ".join(f"{v:.6f}" for v in row) + "\n")
        f.write("\n")

    with open(path, "w") as f:
        for row in pairs.to_dict("records"):
            i, j = row["index_b1h"], row["index_cwm"]
            b1h = utils_motif.trim_motif(b1h_motifs[i], 0) * row[SCALE].repeat(finger_length)[:, np.newaxis]
            block(f, b1h, row["name_b1h"], row["path_b1h"], "B1H")
            block(f, utils_motif.trim_motif(cwm_motifs[j], 0), row["name_cwm"], row["path_cwm"], "CWM",
                  row[ORIENT], row["num_seqlets_cwm"])
            f.write(f"Final Score: {row[SCORE]}\n")
            f.write(f"Final Alignment (B1H): {row[f'{ALIGN}_b1h']}\n")
            f.write(f"Final Alignment (CWM): {row[f'{ALIGN}_cwm']}\n")
            f.write(f"Final Action: {row[ACTION]}\n")
            f.write("\n" + "=" * 80 + "\n\n")


def pair_table(records: list, metadata: pd.DataFrame, b1h_metadata: pd.DataFrame) -> pd.DataFrame:
    """Per (isoform, CWM) pair: names, paths, indices, the alignment, the CWM's seqlets."""
    table = pd.DataFrame({
        f"{NAME}_b1h": [b1h_metadata[NAME].iat[r[1]] for r in records],
        f"{PATH}_b1h": [b1h_metadata[PATH].iat[r[1]] for r in records],
        "index_b1h": [r[1] for r in records],
        f"{NAME}_cwm": [metadata[NAME].iat[r[0]] for r in records],
        f"{PATH}_cwm": [metadata[PATH].iat[r[0]] for r in records],
        "index_cwm": [r[0] for r in records],
        SCORE: [r[2] for r in records],
        SIM: [r[3] for r in records],
        ORIENT: [r[4] for r in records],
        f"{ALIGN}_b1h": [r[6] for r in records],
        f"{ALIGN}_cwm": [r[7] for r in records],
        SCALE: [r[8] for r in records],
        ACTION: [r[5] for r in records],
    })
    table[f"{NUM_SEQLETS}_cwm"] = table[f"{NAME}_cwm"].map(metadata.set_index(NAME)[NUM_SEQLETS].to_dict())
    return table


def cmd_evaluate(args) -> int:
    set_compute_options(args)
    start = time.time()
    export_dir = os.path.join(args.output_dir, "export")
    os.makedirs(export_dir, exist_ok=True)
    mc, mc_b1h = load(args.cwm_mc), load(args.b1h_mc)
    if not mc.metadata[NAME].is_unique:
        raise ValueError(f"{args.cwm_mc}: motif names are not unique")
    b1h_ic = utils_motif.ic_scale(mc_b1h.motifs)
    _DATA.update(alignment_inputs(mc.metadata, mc.motifs, mc_b1h.metadata, mc_b1h.motifs, None, args.finger_length))
    if args.pngs:
        first_cwm, first_b1h = {}, {}
        for i, j in _DATA["pairs"]:
            first_cwm.setdefault(i, (i, j))
            first_b1h.setdefault(j, (i, j))
        _DATA["png"] = {"dir": os.path.join(args.output_dir, "pngs"), "tfs": mc[TF].tolist(),
                        "cwm_names": mc[NAME].tolist(), "b1h_names": mc_b1h[NAME].tolist(),
                        "first_cwm": set(first_cwm.values()), "first_b1h": set(first_b1h.values()),
                        "finger_length": args.finger_length}
    penalties = {k: getattr(args, k) for k in PENALTY_ARGS}
    LOG.info(f"{len(mc)} CWMs, {mc_b1h.metadata.shape[0]} B1H isoforms: {len(_DATA['pairs'])} pairs; penalties "
             + ", ".join(f"{k} {v:g}" for k, v in penalties.items()) + f"; {args.processes} processes, GPUs "
             + (str(args.gpus) if not args.cpu else "none"))
    pool = make_pool(args.processes, [] if args.cpu else args.gpus)
    records = []
    scores, best = best_per_motif(align_pairs(pool, penalties, args, True, args.chunk_size), mc.metadata,
                                  mc_b1h[NAME].tolist(), records)
    if pool is not None:
        pool.close()
        pool.join()
    LOG.info(f"Aligned in {(time.time() - start) / 60:.1f} min")
    scores.to_csv(os.path.join(export_dir, "eval_scores.tsv.gz"), sep="\t")

    # The best alignment of each CWM, in the compendium
    M = args.finger_length
    aligned = np.zeros((len(mc), mc.motifs.shape[1] + 2 * (M - 1), 4))
    orient, align, action = ([""] * len(mc) for _ in range(3))
    for i, r in best.items():
        orient[i], align[i], action[i] = r[4], f"{r[6]}\n{r[7]}", r[5]
        aligned[i, :r[9].shape[0]] = r[9]
    mc[SCORE], mc[SIM] = scores[SCORE].to_numpy(), scores[SIM].to_numpy()
    mc[ORIENT], mc[ALIGN], mc[ACTION] = orient, align, action

    # Exports
    pairs = pair_table(records, mc.metadata, mc_b1h.metadata)
    pairs.to_csv(os.path.join(export_dir, "znf_b1h_alignment.tsv"), sep="\t", index=False)
    write_alignment_txt(pairs, b1h_ic, mc.motifs, args.finger_length,
                        os.path.join(export_dir, "znf_b1h_alignment.txt"))
    del records, pairs

    # Metrics
    rows = evaluation_metrics(scores, args.min_match_score)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(export_dir, "eval_metrics.tsv"), sep="\t", index=False)
    log_metrics(rows, "metrics")
    with pd.option_context("display.width", 200):
        LOG.info("\n" + metrics.to_string(index=False))

    # Logos, compendiums and summary tables (optional)
    if args.html or args.save_compendium:
        mc.add_logos(aligned, LOGO, trim=0)
        mc.add_logos(mc.motifs, "logo (fwd)", trim=0)
        mc.add_logos(utils_motif.reverse_complement(mc.motifs), "logo (rev)", trim=0)
    if args.save_compendium:
        mc.save(os.path.join(args.output_dir, "motifcompendium_znf_aligned.mc"))
        for suffix, mask in (("encode", mc[SOURCE] == ENCODE), ("nonencode", mc[SOURCE] != ENCODE)):
            if mask.any():
                mc[mask].save(os.path.join(args.output_dir, f"motifcompendium_znf_aligned_{suffix}.mc"))
    if args.html:
        mc.sort(by=SCORE, ascending=False, inplace=True)
        html_dir = os.path.join(args.output_dir, "html")
        os.makedirs(os.path.join(html_dir, "unknown"), exist_ok=True)
        present = set(mc.columns()) | set(mc.images())
        columns = [c for c in HTML_COLUMNS if c in present]
        known = set(test_tfs(mc.metadata))
        for tf in mc[TF].unique():
            out_dir = html_dir if tf in known else os.path.join(html_dir, "unknown")
            mc[mc[TF] == tf].summary_table_html(os.path.join(out_dir, f"motifcompendium_table_{tf}.html"), columns,
                                                logo_trimming=0, editable=True)
    LOG.info(f"Wrote {args.output_dir} ({(time.time() - start) / 60:.1f} min)")
    return 0


#### SWEEP ---------------------------------------------------------------------------------------------------------
def tag_of(penalties: dict) -> str:
    return "_".join(f"{k}{penalties[k]:g}" for k in PENALTY_ARGS)


def penalty_grid(args) -> list:
    """The penalty sets: the product of the lists (--skip-f sets skip_f1 = skip_f2)."""
    grid = {k: getattr(args, k) for k in PENALTY_ARGS}
    if args.skip_f:
        grid["skip_f1"] = grid["skip_f2"] = [None]
    sets = []
    for values in itertools.product(*grid.values()):
        for skip_f in args.skip_f or [None]:
            p = dict(zip(PENALTY_ARGS, values))
            if skip_f is not None:
                p["skip_f1"] = p["skip_f2"] = skip_f
            sets.append(p)
    return sets


def cmd_sweep(args) -> int:
    set_compute_options(args)
    os.makedirs(os.path.join(args.output_dir, "scores"), exist_ok=True)
    metrics_path = os.path.join(args.output_dir, "sweep_metrics.tsv")
    diag_path = os.path.join(args.output_dir, "sweep_diagnostics.tsv")
    done = set(pd.read_csv(metrics_path, sep="\t")["tag"]) if os.path.exists(metrics_path) else set()
    sets = [p for p in penalty_grid(args) if tag_of(p) not in done]
    LOG.info(f"{len(sets)} penalty sets to run ({len(done)} done)")
    if not sets:
        return 0
    mc, mc_b1h = load(args.cwm_mc), load(args.b1h_mc)
    tfs = test_tfs(mc.metadata)
    if args.limit_tfs:
        tfs = tfs[:args.limit_tfs]
    _DATA.update(alignment_inputs(mc.metadata, mc.motifs, mc_b1h.metadata, mc_b1h.motifs, tfs, args.finger_length))
    metadata = mc.metadata[mc[TF].isin(tfs)]
    b1h_names = mc_b1h[NAME].tolist()
    del mc
    LOG.info(f"{len(metadata)} test CWMs ({len(tfs)} TFs), {len(_DATA['pairs'])} pairs; {args.processes} processes, "
             f"GPUs " + (str(args.gpus) if not args.cpu else "none"))
    pool = make_pool(args.processes, [] if args.cpu else args.gpus)
    try:
        for p in sets:
            start = time.time()
            scores, _ = best_per_motif(align_pairs(pool, p, args, False, args.chunk_size), metadata, b1h_names, None)
            tag = tag_of(p)
            scores.to_csv(os.path.join(args.output_dir, "scores", f"{tag}.tsv.gz"), sep="\t")
            rows = [{"tag": tag, **p, **r} for r in evaluation_metrics(scores, args.min_match_score)]
            diag = {"tag": tag, **p, **diagnostics(scores, args.min_match_score), "seconds": time.time() - start}
            for path, frame in ((metrics_path, pd.DataFrame(rows)), (diag_path, pd.DataFrame([diag]))):
                frame.to_csv(path, sep="\t", index=False, mode="a", header=not os.path.exists(path))
            log_metrics(rows, f"{tag}: {time.time() - start:.0f}s")
            LOG.info(f"  spacing 3: {diag['all_spacing_3']:.3f}, score > 1: {diag['all_score_gt1']:.3f}")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return 0


#### SUMMARIZE -----------------------------------------------------------------------------------------------------
PANELS = [("pf_aupr", "AUPR, passed filter"), ("pf_f1", "best F1, passed filter"),
          ("nmf_aupr", "AUPR, no main filters"), ("nmf_f1", "best F1, no main filters"),
          ("all_spacing_3", "adjacent fingers (spacing 3)"), ("all_score_gt1", "scores > 1")]


def sweep_summary(sweep_dir: str) -> pd.DataFrame:
    """Per penalty set: smith-waterman_score's metrics on both test sets, the diagnostics, ranked."""
    keys = list(PENALTY_ARGS)
    m = pd.read_csv(os.path.join(sweep_dir, "sweep_metrics.tsv"), sep="\t")
    m = m[m["score"] == SCORE]
    wide = []
    for tag, g in m.groupby("tag", sort=False):
        row = {"tag": tag, **g.iloc[0][keys].to_dict()}
        for prefix, test_set in zip(("pf", "nmf"), TEST_SETS):
            r = g[g["test_set"] == test_set].iloc[0]
            row.update({f"{prefix}_{k}": r[k] for k in ("auroc", "aupr", "f1", "f1_threshold")})
        wide.append(row)
    wide = pd.DataFrame(wide)
    diag = pd.read_csv(os.path.join(sweep_dir, "sweep_diagnostics.tsv"), sep="\t").drop(columns=keys)
    wide = wide.merge(diag, on="tag", how="left")
    wide["rank_score"] = wide[["pf_aupr", "pf_f1", "nmf_aupr", "nmf_f1"]].mean(axis=1)
    return wide.sort_values("rank_score", ascending=False).reset_index(drop=True)


def heatmaps(wide: pd.DataFrame, x: str, y: str, path_stem: str) -> None:
    """The sets varying only x and y (the other penalties at their most common combination): the PANELS metrics;
    the default set outlined, when the other penalties are at their defaults."""
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    others = [k for k in PENALTY_ARGS if k not in (x, y)]
    fixed = wide[others].value_counts().index[0]
    sub = wide[(wide[others] == pd.Series(dict(zip(others, fixed)))).all(axis=1)]
    xs, ys = sorted(sub[x].unique()), sorted(sub[y].unique())
    outline = (all(v == DEFAULT_PENALTIES[k] for k, v in zip(others, fixed))
               and DEFAULT_PENALTIES[x] in xs and DEFAULT_PENALTIES[y] in ys)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    for ax, (col, title) in zip(axes.ravel(), PANELS):
        grid = sub.pivot_table(index=y, columns=x, values=col).reindex(index=ys, columns=xs).to_numpy()
        im = ax.imshow(grid, cmap="viridis", aspect="auto", origin="lower")
        for (i, j), v in np.ndenumerate(grid):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if v < np.nanmean(grid) else "black")
        ax.set_xticks(range(len(xs)), [f"{v:g}" for v in xs])
        ax.set_yticks(range(len(ys)), [f"{v:g}" for v in ys])
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(title, fontsize=10)
        if outline:
            ax.add_patch(plt.Rectangle((xs.index(DEFAULT_PENALTIES[x]) - 0.5, ys.index(DEFAULT_PENALTIES[y]) - 0.5),
                                       1, 1, fill=False, edgecolor="red", linewidth=1.5))
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"{SCORE}: {x} x {y} (" + ", ".join(f"{k} {v:g}" for k, v in zip(others, fixed))
                 + ("; red: the default set" if outline else "") + ")", fontsize=10)
    for fmt in ("png", "svg"):
        fig.savefig(f"{path_stem}.{fmt}", dpi=200)
    plt.close(fig)


def cmd_summarize(args) -> int:
    output_dir = args.output_dir or args.sweep_dir
    os.makedirs(output_dir, exist_ok=True)
    wide = sweep_summary(args.sweep_dir)
    wide.to_csv(os.path.join(output_dir, "sweep_summary.tsv"), sep="\t", index=False)
    for pair in args.pairs:
        x, y = pair.split(":")
        heatmaps(wide, x, y, os.path.join(output_dir, f"sweep_{x}_{y}"))
    cols = list(PENALTY_ARGS) + ["pf_aupr", "pf_f1", "pf_f1_threshold", "nmf_auroc", "nmf_aupr", "nmf_f1",
                                 "all_spacing_3", "all_score_gt1", "direct_fingers_matched", "rank_score"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        LOG.info(f"Wrote {output_dir}; the best sets:\n" + wide[cols].head(15).round(4).to_string())
    return 0


#### COMMAND LINE --------------------------------------------------------------------------------------------------
def add_compute_args(p, alignment: bool) -> None:
    p.add_argument("--cpu", action="store_true", help="NumPy only: hide the GPUs")
    p.add_argument("--max-cpus", type=int, default=16, help="MotifCompendium's CPUs (logos, CPU similarities)")
    p.add_argument("--max-chunk", type=int, default=1600, help="MotifCompendium's similarity chunk size")
    if alignment:
        p.add_argument("--processes", type=int, default=16, help="alignment worker processes (1: in this process)")
        p.add_argument("--gpus", type=int, nargs="+", default=[0],
                       help="GPU device numbers (within CUDA_VISIBLE_DEVICES), one per worker in turn")
        p.add_argument("--chunk-size", type=int, default=100, help="pairs per worker task")


def add_alignment_args(p, sweep: bool) -> None:
    p.add_argument("--cwm-mc", required=True, help="labeled CWM compendium (prepare's motifcompendium_znf_labeled.mc)")
    p.add_argument("--b1h-mc", required=True, help="B1H compendium (prepare's motifcompendium_b1h.mc)")
    p.add_argument("--output-dir", required=True)
    for key, default in DEFAULT_PENALTIES.items():
        p.add_argument(f"--{key.replace('_', '-')}", type=float, nargs="+" if sweep else None,
                       default=[default] if sweep else default,
                       help=f"{PENALTY_ARGS[key]} (default: the function's, {default:g})")
    if sweep:
        p.add_argument("--skip-f", type=float, nargs="+", help="skip_f1 = skip_f2 values (instead of their lists)")
        p.add_argument("--limit-tfs", type=int, help="only the first n test TFs (timing, tests)")
    p.add_argument("--sim-threshold", type=float, default=DEFAULT_SIM_THRESHOLD,
                   help=f"minimum finger-window similarity of a match (default: the function's, "
                        f"{DEFAULT_SIM_THRESHOLD:g})")
    p.add_argument("--finger-length", type=int, default=DEFAULT_FINGER_LENGTH)
    p.add_argument("--min-match-score", type=float, default=0.85,
                   help="reference match of a direct CWM; non-ZNF match zeroing the _nonznf scores")
    add_compute_args(p, alignment=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="build the B1H and labeled CWM compendiums")
    p.add_argument("--b1h-paths", required=True, help="B1H PFM paths, one per line (.../<isoform>/<file>)")
    p.add_argument("--encode-mc", required=True, help="ENCODE BPNet CWM compendium")
    p.add_argument("--encode-paths", required=True, help="TSV, no header: model, modisco path (ENCODE)")
    p.add_argument("--znf-mc", required=True, help="other ZNF CWM compendium (its ENCODE motifs are dropped)")
    p.add_argument("--znf-paths", required=True, help="TSV, no header: model, modisco path (other ZNFs)")
    p.add_argument("--reference-mc", required=True, help="reference motif collection (TF, family, TFClass, HumanTF)")
    p.add_argument("--invitro-reference-mc", required=True, help="in vitro motif collection (TF)")
    p.add_argument("--reference-clusters-tsv", required=True, help="reference clusters: name, motifs")
    p.add_argument("--output-dir", required=True, help="writes <output-dir>/raw/")
    p.add_argument("--min-match-score", type=float, default=0.85, help="reference match of a label")
    add_compute_args(p, alignment=False)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("evaluate", help="align, export and evaluate at one penalty set")
    add_alignment_args(p, sweep=False)
    p.add_argument("--pngs", action="store_true", help="per-pair logos (pngs/)")
    p.add_argument("--html", action="store_true", help="per-TF summary tables (html/)")
    p.add_argument("--save-compendium", action="store_true", help="the aligned CWM compendiums (~5 GB each)")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("sweep", help="evaluate a grid of penalty sets (test TFs only)")
    add_alignment_args(p, sweep=True)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("summarize", help="a sweep's summary table and heatmaps")
    p.add_argument("--sweep-dir", required=True)
    p.add_argument("--output-dir", help="default: --sweep-dir")
    p.add_argument("--pairs", nargs="+", default=["overlap_f1:overlap_f2"], help="heatmaps: x:y penalty pairs")
    p.set_defaults(func=cmd_summarize)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
