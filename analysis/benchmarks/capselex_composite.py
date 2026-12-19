#!/usr/bin/env python
"""CAP-SELEX composite motifs: MotifCompendium's two composite annotators on the monomer subunits of CAP-SELEX motifs.

Can MotifCompendium name the two TFs of a CAP-SELEX heterodimer motif? The motifs are the CAP-SELEX PPMs (MEME, named
CAPSLX.<TF1>::<TF2>.<index>, or CAPSLX.<TF>.<index> for a single-TF motif); the ground truth is the TFs in the names.

Ground truth: the TFs in the motif name, upper-cased, outdated symbols renamed to the reference's (BHLHB2 -> BHLHE40,
BHLHB5 -> BHLHE22, BHLHB8 -> BHLHA15, FOXO3A -> FOXO3, ZNF238 -> ZBTB18; with JASPAR + HOCOMOCO also T -> TBXT). A
motif with '::' is a composite of 2 subunits, else single-TF. A TF without a monomer motif in the reference is
unlabeled: a prediction for it is neither right nor wrong.

Reference (--reference-set), the same for every motif:
  jasp_hoco_capselex  JASPAR + HOCOMOCO single-TF motifs (a MotifCompendium of PPMs: name, id, TF, HumanTF_DBD, source)
                      and the CAP-SELEX single-TF motifs (named as in --input-meme, source CAPSLX). Each CAP-SELEX
                      single-TF motif is annotated without its own copy (leave-one-out); a TF left with no motif is
                      unlabeled for it. Reference units: the motifs, one TF each (their IDs: id, or the name for
                      CAP-SELEX ones).
  jasp_hoco           JASPAR + HOCOMOCO alone.
  viestra             The Vierstra archetypes; each archetype's TFs and families are those of its source motifs.
  --select-reference gives each motif only the Vierstra monomer source motifs of its own TFs, instead.
The reference motifs are IC-scaled once on load; the CAP-SELEX PPMs once inside the methods. Both methods compare
absolute values, on both strands.
  Option A  MotifCompendium.utils.analysis.assign_label_from_other_compendium(): greedy residual matching.
            Each round matches the best reference motif and removes its component, for up to 3 rounds; the round-i
            score is sqrt(i + 1) x the residual's projection on it, and a round is kept if it scores >= --min-score.
            Composite: 2 or more rounds above --min-score; single: only the first, scoring > 0.8. Motifs with other
            reference motifs (leave-one-out, --select-reference) are annotated in groups that share them.
  Option B  MotifCompendium.utils.composite.run_modified_bellman_ford_composite(): the best placement of up to
            --match-count-max reference motifs, scored by the cosine of the motif with their collapsed sum. A further
            subunit is kept only if it raises the cosine by more than --match-count-penalty (and, with a
            --target-similarity, only while the best single subunit stays below it; default: no stop, as nearly every
            motif is a dimer).

Scoring:
  Task 1, single vs. composite (composite = 2 or more predicted subunits, the positive class), on the motifs given at
    least one reference motif: accuracy, precision, recall, F1, single-TF motifs called single, and AUROC / AUPRC of
    each method's composite score, which reproduces its own call at its own cutoff. Option A: min(score0, score1) of a
    rerun without --min-score (composite if > --min-score). Option B: the best penalized cosine with 2 or more subunits
    minus the best with at most 1 (and at most --target-similarity minus the best single subunit's cosine; composite
    if > 0).
  Task 2, annotation: predicted reference motifs and labeled TFs are paired one-to-one to match as many as possible;
    recall, precision and exact match (every labeled TF matched, nothing extra), at two levels: tf (the TF is a TF of
    the reference motif) and family (the TF's DNA-binding family is the reference motif's; not with
    --select-reference). Also: subunit counts, TFs found per composite, exact match per motif width, TF recall per DBD
    family, and the methods' exact-match agreement (McNemar exact test).
  label-levels: Task 2 at looser levels: similarity > x (x = 0.95, 0.92, 0.9, 0.85, 0.8, 0.75, 0.7: the
    MotifCompendium similarity of the IC-scaled reference motifs to one that matches at TF level, a motif's own copy
    excluded); with the Vierstra archetypes also cluster (same cluster, in a MotifCompendium clustering of the
    archetypes) and column Pearson >= 0.7 (DiConMotif's criterion). Chance (not with --select-reference): the share of
    all reference motifs that count as right for a labeled TF, averaged over the TFs.
  best-f1: each option's best-F1 cutoff t of its composite score (composite if score >= t, on the motifs Task 1
    scores) and a run cutoff c just below it; with --run, the evaluation and label-levels rerun at c (Option A:
    --min-score c; Option B: --match-count-penalty + c and, with one, --target-similarity - c, which shift its
    composite score by -c).

Inputs: --input-meme (CAP-SELEX PPMs); by reference set --reference-jasp-hoco and --reference-capselex-single
(MotifCompendium .mc files), or --reference-meme (archetype PPMs, MEME; names <archetype ID>:<name>:<DBD>) and
--reference-metadata (TSV, one row per source motif: motif_id, cluster, tf_name, family_name); --select-reference
--reference-source-meme (source motif PPMs, MEME, named by motif_id) and --reference-metadata; label-levels with the
archetypes also --clusters (TSV: name, and the --cluster-col cluster of each archetype).

Outputs (--output-dir):
  evaluate      CAPSLX-composite_eval_metadata.tsv (per motif: ground truth, both methods' subunits, scores and label
                scores), CAPSLX-composite_eval_metrics.tsv (method, level, metric, subset, value, n), plots/*.png,
                html/CAPSLX-composite_eval.html (every motif with both methods' subunits; not with --no-html)
  label-levels  label_levels.tsv (per motif and method: recall, precision and exact match at each level),
                label_levels_summary.tsv (exact match per group and method, and the chance, by level)
  best-f1       best_f1_cutoffs.tsv; with --run also eval/ (evaluate outputs at the cutoffs, no HTML) and the
                label-levels outputs

Compute: similarities on the CPU, or on the GPU with --gpu; Option B uses CuPy whenever a GPU is visible
(CUDA_VISIBLE_DEVICES), else NumPy.

Usage:
  python capselex_composite.py evaluate --input-meme <meme> --reference-jasp-hoco <mc> \\
      --reference-capselex-single <mc> --output-dir <dir> [-ms 0.7] [-mcp 0.05] [-ts none] [--no-html] [--gpu]
  python capselex_composite.py evaluate --input-meme <meme> --reference-set viestra --reference-meme <meme> \\
      --reference-metadata <tsv> --output-dir <dir>
  python capselex_composite.py label-levels <inputs as evaluate> --eval-dir <evaluate dir> --output-dir <dir> \\
      [--clusters <tsv> (viestra)]
  python capselex_composite.py best-f1 <inputs as evaluate> --eval-dir <evaluate dir> --output-dir <dir> [--run]
"""
import argparse
import copy
import itertools
import logging
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, average_precision_score, precision_recall_curve, precision_recall_fscore_support, roc_auc_score,
)

import MotifCompendium  # noqa: E402
import MotifCompendium.utils.config as utils_config  # noqa: E402
import MotifCompendium.utils.motif as utils_motif  # noqa: E402
import MotifCompendium.utils.similarity as utils_similarity  # noqa: E402
from MotifCompendium.utils.analysis import assign_label_from_other_compendium  # noqa: E402
from MotifCompendium.utils.composite import run_modified_bellman_ford_composite  # noqa: E402

logger = logging.getLogger("capselex_composite")

MODEL = "CAPSLX"
PREFIX = "CAPSLX-composite_eval"
NAME, WIDTH = "name", "width"

# Reference
ARCHETYPE_ID, ARCHETYPE_NAME, ARCHETYPE_DBD, ARCHETYPE = "archetype_id", "archetype_name", "archetype_dbd", "archetype"
REF_TF, REF_FAMILY = "TF", "family"
SOURCE_ID, SOURCE = "motif_id", "source_motif"  # MA0035.4, MA0035.4:GATA1

# Ground truth (motif names)
GT_PAIR, GT_COMPOSITE, GT_NUM_SUBUNIT, GT_LABEL = "gt_pair", "gt_composite", "gt_num_subunit", "gt_label"
GT_FAMILY, GT_NUM_LABELED, GT_NUM_GIVEN = "gt_family", "gt_num_labeled", "gt_num_given_monomers"
TF_ALIASES = {"BHLHB2": "BHLHE40", "BHLHB5": "BHLHE22", "BHLHB8": "BHLHA15", "FOXO3A": "FOXO3", "ZNF238": "ZBTB18"}
NOT_IN_REFERENCE = "not in reference"
OWN_ONLY = " (own motif only)"  # A single-TF motif's TF whose only reference motif is its own copy
WIDTH_BINS = [(0, 12, "<= 12"), (13, 16, "13-16"), (17, 20, "17-20"), (21, 1000, ">= 21")]

# Option A: per-round annotation
A = "annotation"
A_COMPOSITE, A_NUM_SUBUNIT, A_LABEL = "annotation_composite", "annotation_num_subunit", "annotation_label"
A_IDS, A_SCORE = "annotation_reference_ids", "annotation_composite_score"
A_ALL = "annotation_all"  # Prefix of the rerun without min_score (scores only)
MAX_ROUNDS = 3
MIN_SINGLE_SCORE = 0.8

# Option B: Bellman-Ford composite
B = "bellman_dp"
B_SCORE, B_NAME, B_SIM, B_ORIENT = "bellman_score", "bellman_dp_name", "bellman_dp_similarity", "bellman_dp_orientation"
B_ALIGN, B_LOGO, B_COMPOSITE = "bellman_dp_alignment", "bellman_dp_logo", "bellman_dp"
B_NUM_SUBUNIT, B_LABEL, B_IDS = "bellman_dp_num_subunit", "bellman_dp_label", "bellman_dp_reference_ids"
B_SCORE_COMPOSITE = "bellman_dp_composite_score"
MATCH_COUNT_FRACTION = 1
SUBUNIT_MOTIF_TRIM = True  # Each reference motif trimmed at 1/M

METHODS = {
    A: {"title": "Option A: assign_label_from_other_compendium", "composite": A_COMPOSITE, "composite_score": A_SCORE,
        "num_subunit": A_NUM_SUBUNIT, "label": A_LABEL, "ids": A_IDS},
    B: {"title": "Option B: modified Bellman-Ford", "composite": B_COMPOSITE, "composite_score": B_SCORE_COMPOSITE,
        "num_subunit": B_NUM_SUBUNIT, "label": B_LABEL, "ids": B_IDS},
}
RECALL, PRECISION, EXACT, FOUND = "label_recall", "label_precision", "label_exact", "found"  # f"{method}_{level}_..."
HTML_LOGO_TRIM = 1 / 100

# label-levels
SIM_LEVELS = [0.95, 0.92, 0.9, 0.85, 0.8, 0.75, 0.7]
PEARSON_MIN, PEARSON_OVERLAP = 0.7, 4

# Plot style: light surface, recessive axes, text in ink
SURFACE, INK, INK_2, INK_3 = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
METHOD_COLORS = {A: "#2a78d6", B: "#eb6834"}
FOUND_COLORS = {"both TFs": "#1c5cab", "one TF": "#86b6ef", "none": "#c3c2b7"}
OUTCOME_COLORS = {"both correct": "#c3c2b7", "only Option A correct": METHOD_COLORS[A],
                  "only Option B correct": METHOD_COLORS[B], "both wrong": "#52514e"}
BAR_WIDTH = 0.2


#### INPUTS --------------------------------------------------------------------------------------------------------
def set_compute(args):
    """MotifCompendium compute options: IC-scaled similarity, on the GPU with --gpu."""
    MotifCompendium.set_compute_options(max_chunk=args.max_chunk, max_cpus=args.cpus, use_gpu=args.gpu,
                                        ic_scale=True, fast_plotting=False)


def check_inputs(args):
    """The reference inputs that the reference set needs."""
    needed = {"jasp_hoco_capselex": ["reference_jasp_hoco", "reference_capselex_single"],
              "jasp_hoco": ["reference_jasp_hoco"], "viestra": ["reference_meme", "reference_metadata"]}
    needed = ["reference_source_meme", "reference_metadata"] if args.select_reference else needed[args.reference_set]
    missing = ["--" + x.replace("_", "-") for x in needed if not getattr(args, x)]
    if missing:
        raise SystemExit(f"--reference-set {args.reference_set}{' --select-reference' * args.select_reference} needs "
                         f"{', '.join(missing)}")


def load_motifs(input_meme):
    """The CAP-SELEX PPMs (not IC-scaled: the methods IC-scale them once), with their width."""
    mc = MotifCompendium.build_from_pfm({MODEL: input_meme}, safe=False)  # source: MODEL
    mc[NAME] = mc[NAME].str.replace(f"^{re.escape(MODEL)}-", "", regex=True)  # next_version: <set>-<name>
    mc[WIDTH] = (np.abs(mc.motifs).sum(axis=2) > 0).sum(axis=1)  # PPM width, before padding
    with open(input_meme) as f:
        num_motifs = sum(line.startswith("MOTIF") for line in f)
    if len(mc) != num_motifs:
        raise ValueError(f"Loaded {len(mc)} motifs from {input_meme}, which has {num_motifs}")
    logger.info(f"CAP-SELEX motifs: {len(mc)}, length {mc.motifs.shape[1]}")
    return mc


def parse_tfs(tfs):
    """"ATF4,ELK1::HOXA1" -> {ATF4}: a heterodimer motif is not evidence for either TF alone."""
    return {t.strip() for t in str(tfs).upper().split(",") if t.strip() and "::" not in t}


def parse_families(families):
    """"Homeodomain,POU" -> {homeodomain, pou}; TFClass-style names ("['Homeo domain factors']") and 'Unknown' are not
    families."""
    tokens = {f.strip().lower().replace("_", " ") for f in str(families).split(",")}
    return {f for f in tokens if f and not f.startswith(("[", "'")) and f not in ["unknown", "nan"]}


def load_reference(args):
    """The reference (IC-scaled once), its unit ID and label columns, each unit's TFs and families, the TFs with a
    monomer motif and each TF's DBD families, and the archetypes' PPMs as loaded (viestra; else None)."""
    jasp_hoco = args.reference_set in ["jasp_hoco", "jasp_hoco_capselex"] and not args.select_reference
    raw_motifs = None
    if not jasp_hoco:
        metadata = pd.read_csv(args.reference_metadata, sep="\t")
        monomer_metadata = metadata[~metadata["tf_name"].astype(str).str.contains("::", regex=False)]
    if jasp_hoco:  # JASPAR + HOCOMOCO single-TF motifs, one TF each (no heterodimers)
        ref = MotifCompendium.load(args.reference_jasp_hoco, safe=False)
        if args.reference_set == "jasp_hoco_capselex":  # + the CAP-SELEX single-TF motifs (shared columns only)
            ref_capselex = MotifCompendium.load(args.reference_capselex_single, safe=False)
            shared = [c for c in ref.columns() if c in ref_capselex.columns()]
            for part in [ref, ref_capselex]:
                part.delete_columns([c for c in part.columns() if c not in shared])
            ref = MotifCompendium.combine([ref, ref_capselex], safe=False)
        ref[REF_TF] = ref["TF"].astype(str).str.upper()
        ref[REF_FAMILY] = ref["HumanTF_DBD"].fillna("Unknown").astype(str)
        ref[SOURCE_ID] = np.where(ref["source"].astype(str).eq(MODEL), ref[NAME].astype(str), ref["id"].astype(str))
        if ref[SOURCE_ID].str.contains(":").any() or not ref[SOURCE_ID].is_unique:
            raise ValueError("Reference motif IDs must be unique and may not contain ':'")
        ref[SOURCE] = ref[SOURCE_ID] + ":" + ref[REF_TF]
        unit_id_col, unit_col = SOURCE_ID, SOURCE
        unit_tfs = {u: {tf} for u, tf in zip(ref[SOURCE_ID], ref[REF_TF])}
        unit_families = {u: parse_families(f) for u, f in zip(ref[SOURCE_ID], ref[REF_FAMILY])}
        reference_tfs = set(ref[REF_TF])
        tf_families = ref.metadata.groupby(REF_TF)[REF_FAMILY].agg(
            lambda x: set().union(*(parse_families(f) for f in x))).to_dict()
    elif not args.select_reference:  # Vierstra archetypes
        ref = MotifCompendium.build_from_pfm({"reference": args.reference_meme}, safe=False)
        ref[NAME] = ref[NAME].str.replace("^reference-", "", regex=True)  # next_version names them <set>-<name>
        id_rest = ref[NAME].str.split(":", n=1, expand=True)  # AC0001:DLX/LHX:Homeodomain (names may contain '::')
        name_dbd = id_rest[1].str.rsplit(":", n=1, expand=True)
        ref[ARCHETYPE_ID] = id_rest[0]
        ref[ARCHETYPE_NAME] = name_dbd[0]
        ref[ARCHETYPE_DBD] = name_dbd[1]
        ref[ARCHETYPE] = ref[ARCHETYPE_ID] + ":" + ref[ARCHETYPE_NAME]
        by_cluster = metadata.groupby("cluster")
        tfs = by_cluster["tf_name"].agg(lambda x: ",".join(sorted(set(x.dropna().astype(str).str.upper()))))
        families = by_cluster["family_name"].agg(lambda x: ",".join(sorted(set(x.dropna().astype(str)))))
        ref[REF_TF] = ref[ARCHETYPE_ID].map(tfs.to_dict())
        ref[REF_FAMILY] = ref[ARCHETYPE_ID].map(families.to_dict())
        raw_motifs = ref.motifs.copy()
        unit_id_col, unit_col = ARCHETYPE_ID, ARCHETYPE
        unit_tfs = {a: parse_tfs(t) for a, t in zip(ref[ARCHETYPE_ID], ref[REF_TF].fillna(""))}
        unit_families = {a: parse_families(d) for a, d in zip(ref[ARCHETYPE_ID], ref[ARCHETYPE_DBD])}
    else:  # Vierstra monomer source motifs with a TF (heterodimer motifs are not given)
        ref = MotifCompendium.build_from_pfm({"reference": args.reference_source_meme}, safe=False)
        ref[NAME] = ref[NAME].str.replace("^reference-", "", regex=True)  # next_version names them <set>-<name>
        source_tfs = dict(zip(metadata["motif_id"].astype(str), metadata["tf_name"].astype(str).str.upper()))
        ref[REF_TF] = ref[NAME].map(source_tfs)
        num_source = len(ref)
        ref = ref[(ref[REF_TF].notna() & ~ref[REF_TF].astype(str).str.contains("::", regex=False)).to_numpy()]
        ref[SOURCE_ID] = ref[NAME]
        ref[SOURCE] = ref[SOURCE_ID] + ":" + ref[REF_TF]
        if ref[SOURCE_ID].str.contains("::", regex=False).any():
            raise ValueError("Source motif IDs may not contain '::' (used to join IDs)")
        logger.info(f"Source motifs: {len(ref)} monomer motifs with a TF, of {num_source}")
        unit_id_col, unit_col = SOURCE_ID, SOURCE
        unit_tfs = {u: {tf} for u, tf in zip(ref[SOURCE_ID], ref[REF_TF])}
        unit_families = {}
    if not jasp_hoco:  # TFs with a monomer source motif; each TF's families: those of its monomer source motifs
        reference_tfs = set(monomer_metadata["tf_name"].astype(str).str.upper())
        tf_families = monomer_metadata.groupby(monomer_metadata["tf_name"].astype(str).str.upper())["family_name"].agg(
            lambda x: set().union(*(parse_families(f) for f in x))).to_dict()
    ref.motifs = utils_motif.ic_scale(ref.motifs)
    logger.info(f"Reference ({describe_reference(args)}): {len(ref)} motifs, length {ref.motifs.shape[1]}; without "
                f"TFs: {ref[REF_TF].isna().sum()}")
    return {"ref": ref, "unit_id_col": unit_id_col, "unit_col": unit_col, "unit_tfs": unit_tfs,
            "unit_families": unit_families, "reference_tfs": reference_tfs, "tf_families": tf_families,
            "raw_motifs": raw_motifs, "jasp_hoco": jasp_hoco}


def describe_reference(args):
    if args.select_reference:
        return "source motifs of the motif's own TFs"
    return {"jasp_hoco_capselex": "JASPAR + HOCOMOCO + CAP-SELEX single-TF motifs", "jasp_hoco": "JASPAR + HOCOMOCO "
            "motifs", "viestra": "Vierstra archetypes"}[args.reference_set]


def ground_truth(mc, reference, args):
    """Adds the ground-truth columns to mc; returns the TFs per motif, each motif's reference units (positions) and
    each motif's own copy in the reference (-1: none)."""
    ref, reference_tfs, tf_families = reference["ref"], reference["reference_tfs"], reference["tf_families"]
    aliases = dict(TF_ALIASES, T="TBXT") if reference["jasp_hoco"] else TF_ALIASES
    pairs = mc[NAME].str.split(".", n=1).str[1].str.rsplit(".", n=1).str[0]  # CAPSLX.ALX3::TBX20.0 -> ALX3::TBX20
    constituents = pairs.map(lambda p: [aliases.get(tf.upper(), tf.upper()) for tf in p.split("::")])

    def set_labels():
        mc[GT_LABEL] = constituents.map("::".join)
        mc[GT_FAMILY] = constituents.map(lambda x: "::".join("/".join(sorted(tf_families[tf])) if tf in reference_tfs
                                                             else NOT_IN_REFERENCE for tf in x))
        mc[GT_NUM_LABELED] = constituents.map(lambda x: sum(tf in reference_tfs for tf in x))

    mc[GT_PAIR] = pairs
    mc[GT_COMPOSITE] = pairs.str.contains("::", regex=False)
    mc[GT_NUM_SUBUNIT] = constituents.map(len)
    set_labels()
    if args.select_reference:  # The source motifs of the motif's TFs
        per_tf = defaultdict(list)
        for k, tf in enumerate(ref[REF_TF]):
            per_tf[tf].append(k)
        motif_units = [sorted({k for tf in x for k in per_tf.get(tf, [])}) for x in constituents]
        mc[GT_NUM_GIVEN] = [len(x) for x in motif_units]
    else:
        motif_units = [list(range(len(ref)))] * len(mc)
    self_index = np.full(len(mc), -1)
    if args.reference_set == "jasp_hoco_capselex" and not args.select_reference:  # Leave-one-out
        index_per_name = {nm: k for k, nm in enumerate(ref[NAME]) if str(nm).startswith(f"{MODEL}.")}
        self_index = np.array([index_per_name.get(nm, -1) for nm in mc[NAME]])
        if (self_index >= 0).sum() != len(index_per_name) or mc[GT_COMPOSITE].to_numpy()[self_index >= 0].any():
            raise ValueError("Each CAP-SELEX motif of the reference must be one single-TF motif of the evaluation")
        all_units = list(range(len(ref)))
        motif_units = [all_units if k < 0 else [u for u in all_units if u != k] for k in self_index]
        # A single-TF motif whose TF has no other motif in the reference cannot be matched: its TF is unlabeled for it
        tf_counts = ref[REF_TF].value_counts()
        own_only = {i for i, k in enumerate(self_index) if k >= 0 and tf_counts[ref[REF_TF].iloc[k]] == 1}
        constituents = pd.Series([[f"{tf}{OWN_ONLY}" for tf in x] if i in own_only else x
                                  for i, x in enumerate(constituents)], index=constituents.index)
        set_labels()
        logger.info(f"Leave-one-out: {int((self_index >= 0).sum())} single-TF motifs annotated without their own copy; "
                    f"unlabeled (no other motif of their TF): {sorted(mc[NAME].iloc[i] for i in own_only)}")
    composite = mc[GT_COMPOSITE].to_numpy()
    missing = sorted({tf for x in constituents for tf in x if tf not in reference_tfs and not tf.endswith(OWN_ONLY)})
    logger.info(f"Ground truth: {composite.sum()} composites ({mc[GT_PAIR][composite].nunique()} TF pairs), "
                f"{(~composite).sum()} single-TF; composites with 2 / 1 / 0 TFs in the reference: "
                f"{[int(((mc[GT_NUM_LABELED] == n) & composite).sum()) for n in [2, 1, 0]]}; TFs not in the "
                f"reference (unlabeled): {missing}")
    return constituents, motif_units, self_index


def score_labels(constituents, unit_ids, num_subunit, matches, reference_tfs):
    """Recall, precision, exact match and the TFs matched, of predicted reference motifs against the labeled TFs.

    The best one-to-one pairing (brute force: at most 3 x 2). A TF without a monomer motif in the reference is
    unlabeled; it may take one unmatched reference motif, without credit or penalty. Exact: every labeled TF matched,
    and every other reference motif taken by an unlabeled TF."""
    constituents = [c for c in constituents if c in reference_tfs]
    if len(constituents) == 0:
        return np.nan, np.nan, np.nan, None
    if len(unit_ids) == 0:
        return 0.0, np.nan, False, ""
    if len(constituents) >= len(unit_ids):
        pairings = [list(zip(p, unit_ids)) for p in itertools.permutations(constituents, len(unit_ids))]
    else:
        pairings = [list(zip(constituents, p)) for p in itertools.permutations(unit_ids, len(constituents))]
    matched = max(([c for c, a in pairing if matches(c, a)] for pairing in pairings), key=len)
    num_match = len(matched)
    num_unlabeled = min(max(num_subunit - len(constituents), 0), len(unit_ids) - num_match)
    return (num_match / len(constituents), num_match / max(len(unit_ids) - num_unlabeled, 1),
            num_match == len(constituents) and len(unit_ids) - num_unlabeled == num_match, "::".join(matched))


def level_matcher(reference, level):
    """Whether a TF matches a reference unit at the tf or family level."""
    unit_tfs, unit_families, tf_families = reference["unit_tfs"], reference["unit_families"], reference["tf_families"]
    if level == "tf":
        return lambda tf, unit_id: tf in unit_tfs[unit_id]
    return lambda tf, unit_id: len(tf_families.get(tf, set()) & unit_families[unit_id]) > 0


def prepare(args):
    """The motifs with their ground truth, and the reference."""
    check_inputs(args)
    set_compute(args)
    mc = load_motifs(args.input_meme)
    reference = load_reference(args)
    constituents, motif_units, self_index = ground_truth(mc, reference, args)
    levels = {"tf": "TF"} if args.select_reference else {"tf": "TF", "family": "DBD family"}
    return dict(reference, mc=mc, constituents=constituents, motif_units=motif_units, self_index=self_index,
                levels=levels, grouped=args.select_reference or args.reference_set == "jasp_hoco_capselex")


#### OPTION A: PER-ROUND ANNOTATION --------------------------------------------------------------------------------
def run_option_a(mc, inputs, min_score, save_images):
    """Option A: up to 3 rounds (per group of motifs with the same reference motifs, if grouped), the number of
    subunits and labels, and the composite score (from a rerun of 2 rounds without min_score: below it scores are
    saved as 0; the best match above min_score is the best match, so composite <=> min(score0, score1) > min_score)."""
    ref, unit_col, unit_id_col = inputs["ref"], inputs["unit_col"], inputs["unit_id_col"]
    groups = defaultdict(list)  # Reference units -> motifs (positions)
    for i, units in enumerate(inputs["motif_units"]):
        if len(units) > 0:
            groups[tuple(units)].append(i)
    if not inputs["grouped"]:
        assign_label_from_other_compendium(mc, ref, unit_col, A, min_score=min_score, max_submotifs=MAX_ROUNDS,
                                           label_unsigned=True, save_images=save_images, logo_trimming=0)
    else:
        round_cols = {f"{A}_{x}{i}": default for i in range(MAX_ROUNDS)
                      for x, default in [("score", 0.0), ("name", None), ("alignment_h", 0), ("alignment_rc", False)]}
        values = {col: np.full(len(mc), default, dtype=object) for col, default in round_cols.items()}
        for units, rows in groups.items():
            mc_group = mc[rows]
            assign_label_from_other_compendium(mc_group, ref[list(units)], unit_col, A, min_score=min_score,
                                               max_submotifs=MAX_ROUNDS, label_unsigned=True, save_images=False)
            for col in round_cols:
                values[col][rows] = mc_group.metadata[col].to_numpy()
        for col, value in values.items():
            mc[col] = value
        for i in range(MAX_ROUNDS):
            mc[f"{A}_score{i}"] = mc[f"{A}_score{i}"].astype(float)
        if save_images:  # The matched reference motif of each round (IC-scaled, as given)
            index_per_label = {label: k for k, label in enumerate(ref[unit_col])}
            for i in range(MAX_ROUNDS):
                matched = np.zeros((len(mc),) + ref.motifs.shape[1:])
                for row, label in enumerate(mc[f"{A}_name{i}"]):
                    if isinstance(label, str) and label in index_per_label:
                        matched[row] = ref.motifs[index_per_label[label]]
                mc.add_logos(matched, f"{A}_logo{i}", trim=0)
        logger.info(f"Option A: {len(groups)} groups of motifs with the same reference motifs")
    scores = mc.metadata[[f"{A}_score{i}" for i in range(MAX_ROUNDS)]].to_numpy(dtype=float)
    names = mc.metadata[[f"{A}_name{i}" for i in range(MAX_ROUNDS)]].to_numpy()
    # Single: score0 > 0.8 and no other round above min_score; composite: >= 2 rounds above it (rounds are consecutive)
    num_above = (scores > min_score).sum(axis=1)
    mc[A_NUM_SUBUNIT] = np.where(num_above >= 2, num_above,
                                 np.where((scores[:, 0] > MIN_SINGLE_SCORE) & (num_above == 1), 1, 0))
    mc[A_COMPOSITE] = mc[A_NUM_SUBUNIT] > 1
    unit_id_per_label = dict(zip(ref[unit_col], ref[unit_id_col]))
    matched = [list(names[i, :n]) for i, n in enumerate(mc[A_NUM_SUBUNIT])]
    mc[A_LABEL] = ["::".join(x) if len(x) > 0 else None for x in matched]
    mc[A_IDS] = ["::".join(unit_id_per_label[n] for n in x) if len(x) > 0 else None for x in matched]
    all_cols = [f"{A_ALL}_score{i}" for i in range(2)]
    if not inputs["grouped"]:
        assign_label_from_other_compendium(mc, ref, unit_col, A_ALL, min_score=0, max_submotifs=2,
                                           label_unsigned=True, save_images=False)
        all_scores = mc.metadata[all_cols].to_numpy(dtype=float)
        mc.delete_columns([c for c in mc.columns() if c.startswith(f"{A_ALL}_")])
    else:
        all_scores = np.full((len(mc), 2), -np.inf)  # No reference motif (no TF in the reference): no score
        for units, rows in groups.items():
            mc_group = mc[rows]
            assign_label_from_other_compendium(mc_group, ref[list(units)], unit_col, A_ALL, min_score=0,
                                               max_submotifs=2, label_unsigned=True, save_images=False)
            all_scores[rows] = mc_group.metadata[all_cols].to_numpy(dtype=float)
    mc[A_SCORE] = all_scores.min(axis=1)
    logger.info(f"Option A: calls inconsistent with {A_SCORE} > {min_score}: "
                f"{((mc[A_SCORE] > min_score) != mc[A_COMPOSITE]).sum()}")


#### OPTION B: BELLMAN-FORD COMPOSITE ------------------------------------------------------------------------------
def run_option_b(mc, inputs, args, logos):
    """Option B for every motif given reference motifs (trimmed of zero positions, zero-padded to the reference's
    length): subunits by descending scale, their orientations and starts, and the composite score; the collapsed
    alignment's logo."""
    ref, unit_col, unit_id_col = inputs["ref"], inputs["unit_col"], inputs["unit_id_col"]
    ref_motifs = ref.motifs  # (F, M, 4)
    ref_len = ref_motifs.shape[1]
    # Aligned subunits: 2*M + L - 2 columns, the motif starting at column M - 1
    aligned = np.zeros((len(mc), max(mc.motifs.shape[1], ref_len) + 2 * ref_len - 2, mc.motifs.shape[2]))
    results = []
    for i in range(len(mc)):
        units = np.asarray(inputs["motif_units"][i], dtype=int)  # Positions in the reference
        result = {B_SCORE_COMPOSITE: -np.inf, B_SCORE: 0.0, B_SIM: 0.0, B_ORIENT: None, B_ALIGN: None, B_NAME: None,
                  B_IDS: None, B_LABEL: None, B_NUM_SUBUNIT: 0, B_COMPOSITE: False}
        if len(units) == 0:  # --select-reference: no TF in the reference
            results.append(result)
            continue
        motif = utils_motif.trim_motif(mc.motifs[i], 0)
        if motif.shape[0] < ref_len:
            motif = np.pad(motif, ((0, ref_len - motif.shape[0]), (0, 0)))
        score, sim, stack, idx, rc, h, scale, profile = run_modified_bellman_ford_composite(
            target_motif=motif, subunit_motif_stack=ref_motifs[units], sim_threshold=args.sim_threshold,
            overlap_penalty_fraction=args.overlap_penalty_fraction, match_count_max=args.match_count_max,
            match_count_penalty=args.match_count_penalty, match_count_fraction=MATCH_COUNT_FRACTION,
            target_similarity=args.target_similarity, collapse=args.collapse, subunit_motif_trim=SUBUNIT_MOTIF_TRIM,
            return_match_profile=True, label_unsigned=True, allow_reverse_comp=True, ic_scale=True)
        # Composite (N >= 2) <=> both margins > 0 (-inf: no alignment with >= 2 subunits)
        penalized = profile - args.match_count_penalty * np.arange(len(profile))
        composite_score = ((MATCH_COUNT_FRACTION * penalized[2:].max() if len(penalized) > 2 else -np.inf)
                           - penalized[:2].max())
        if args.target_similarity is not None and np.isfinite(profile[1]):
            composite_score = min(composite_score, args.target_similarity - profile[1])
        result[B_SCORE_COMPOSITE] = composite_score
        if score > 0:
            matches = np.where(scale > 0)[0]  # One per match (a reference motif can match more than once)
            matches = matches[np.argsort(-scale[matches], kind="stable")]
            ref_idx = units[idx[matches]]
            result.update({
                B_SCORE: score,
                B_SIM: float(np.squeeze(sim)),
                B_ORIENT: "::".join("rev" if x else "for" for x in rc[matches]),
                B_ALIGN: "::".join(str(x - (ref_len - 1)) for x in h[matches]),  # Start in the trimmed motif
                B_NAME: "::".join(ref.metadata[NAME].iloc[ref_idx]),
                B_IDS: "::".join(ref.metadata[unit_id_col].iloc[ref_idx]),
                B_LABEL: "::".join(ref.metadata[unit_col].iloc[ref_idx]),
                B_NUM_SUBUNIT: len(ref_idx),
                B_COMPOSITE: len(ref_idx) > 1,
            })
            aligned[i] = utils_motif.pad_motif(stack.sum(axis=0)[np.newaxis, :, :], aligned.shape[1])[0]
        results.append(result)
        if (i + 1) % 100 == 0 or i + 1 == len(mc):
            logger.info(f"Option B: {i + 1} / {len(mc)} motifs")
    for col, values in pd.DataFrame(results).items():
        mc[col] = values.to_numpy()
    logger.info(f"Option B: calls inconsistent with {B_SCORE_COMPOSITE} > 0: "
                f"{((mc[B_SCORE_COMPOSITE] > 0) != mc[B_COMPOSITE]).sum()}")
    if logos:
        mc.add_logos(aligned, B_LOGO, trim=0)


#### EVALUATE ------------------------------------------------------------------------------------------------------
def write_html(mc, args, path):
    """The HTML table: ground truth, Option A's rounds and logos, Option B's subunits and collapsed alignment; the
    motifs as IC-scaled PPM logos."""
    reference = describe_reference(args)
    columns = ([NAME, GT_LABEL, GT_FAMILY, GT_NUM_LABELED, WIDTH] + ([GT_NUM_GIVEN] if args.select_reference else [])
               + [A_SCORE, A_NUM_SUBUNIT, A_LABEL] + [f"{A}_score{i}" for i in range(MAX_ROUNDS)]
               + [f"{A}_logo{i}" for i in range(MAX_ROUNDS)]
               + [f"{A}_tf_{RECALL}", f"{A}_tf_{EXACT}", B_SCORE_COMPOSITE, B_NUM_SUBUNIT, B_LABEL, B_SCORE, B_SIM,
                  B_ORIENT, B_ALIGN, B_LOGO, f"{B}_tf_{RECALL}", f"{B}_tf_{EXACT}"])
    descriptions = {
        NAME: "CAP-SELEX motif (logos: IC-scaled PPM)",
        GT_LABEL: "Ground truth TFs: the TFs in the motif name (outdated symbols renamed)",
        GT_FAMILY: "Ground truth DBD family per TF; 'not in reference': no monomer motif in the reference (unlabeled)",
        GT_NUM_LABELED: "Ground truth number of TFs with a monomer motif in the reference",
        GT_NUM_GIVEN: "Number of source motifs given (monomer motifs of the motif's TFs)",
        WIDTH: "Motif width (bp)",
        A_SCORE: "Option A composite score: min(score0, score1), matched without min_score; composite if > min_score",
        A_NUM_SUBUNIT: "Option A: number of subunits: 1 if score0 > 0.8, else the number of scores > min_score "
                       "(>= 2); 0: unlabeled",
        A_LABEL: f"Option A: matched {reference}, in matching order",
        f"{A}_tf_{RECALL}": "Option A: fraction of ground truth TFs matched by a predicted reference motif (TF level)",
        f"{A}_tf_{EXACT}": "Option A: all ground truth TFs matched, no extra reference motif (TF level)",
        B_SCORE_COMPOSITE: "Option B composite score: the smaller of the best penalized score with >= 2 subunits - "
                           "the best with <= 1, and target_similarity - the best single subunit's score; composite "
                           "if > 0",
        B_NUM_SUBUNIT: "Option B: number of aligned subunits",
        B_LABEL: f"Option B: aligned {reference}, by descending scale factor",
        B_SCORE: "Option B: modified Bellman-Ford score (minus match_count_penalty per subunit)",
        B_SIM: "Option B: similarity of the collapsed alignment to the motif",
        B_ORIENT: "Option B: orientation per subunit",
        B_ALIGN: "Option B: start in the (trimmed) motif per subunit",
        B_LOGO: "Option B: collapsed alignment of the subunits",
        f"{B}_tf_{RECALL}": "Option B: fraction of ground truth TFs matched by a predicted reference motif (TF level)",
        f"{B}_tf_{EXACT}": "Option B: all ground truth TFs matched, no extra reference motif (TF level)",
    }
    for i in range(MAX_ROUNDS):
        descriptions[f"{A}_score{i}"] = f"Option A: score of round {i} (similarity of the residual x sqrt({i + 1}))"
        descriptions[f"{A}_logo{i}"] = f"Option A: round {i} reference motif (IC-scaled PPM)"
    mc.add_logos(utils_motif.ic_scale(mc.motifs), "logo (fwd)", trim=HTML_LOGO_TRIM)
    mc.add_logos(utils_motif.reverse_complement(utils_motif.ic_scale(mc.motifs)), "logo (rev)", trim=HTML_LOGO_TRIM)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mc.summary_table_html(path, columns, logo_trimming=HTML_LOGO_TRIM, editable=True, column_desc_dict=descriptions)


def finite_scores(scores):
    """-inf (no alignment with >= 2 subunits, or no reference motif) below every finite score (ranks only)."""
    scores = np.asarray(scores, dtype=float)
    finite = scores[np.isfinite(scores)]
    return np.where(np.isfinite(scores), scores, (finite.min() if len(finite) > 0 else 0.0) - 1.0)


def mcnemar_pvalue(correct_a, correct_b):
    """McNemar exact test on the discordant motifs."""
    only_a, only_b = int((correct_a & ~correct_b).sum()), int((~correct_a & correct_b).sum())
    return binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b > 0 else 1.0


def compute_metrics(metadata, inputs, match_count_max):
    """Task 1 (motifs given >= 1 reference motif) and Task 2 metrics; returns the metrics table and the plot data."""
    levels, constituents, reference_tfs = inputs["levels"], inputs["constituents"], inputs["reference_tfs"]
    mask_composite = metadata[GT_COMPOSITE].to_numpy()
    mask_composite_scored = mask_composite & (metadata[GT_NUM_LABELED] > 0).to_numpy()  # >= 1 TF in the reference
    mask_composite_both = mask_composite & (metadata[GT_NUM_LABELED] == 2).to_numpy()  # Both TFs in the reference
    mask_single_scored = ~mask_composite & (metadata[GT_NUM_LABELED] > 0).to_numpy()
    width_labels = [label for _, _, label in WIDTH_BINS]
    width_bin = pd.Series(np.select([(metadata[WIDTH] >= lo) & (metadata[WIDTH] <= hi) for lo, hi, _ in WIDTH_BINS],
                                    width_labels, default=""), index=metadata.index)
    rows = []

    def add(method, level, metric, subset, value, n):
        rows.append({"method": method, "level": level, "metric": metric, "subset": subset, "value": value, "n": n})

    def mean_label_metrics(method, level, mask):  # Mean recall, mean precision (with a prediction), exact-match rate
        recall = metadata[f"{method}_{level}_{RECALL}"].to_numpy(dtype=float)[mask]
        precision = metadata[f"{method}_{level}_{PRECISION}"].to_numpy(dtype=float)[mask]
        exact = metadata[f"{method}_{level}_{EXACT}"][mask].dropna().astype(bool)
        return ((np.nanmean(recall), int(np.isfinite(recall).sum())),
                (np.nanmean(precision) if np.isfinite(precision).any() else np.nan, int(np.isfinite(precision).sum())),
                (exact.mean() if len(exact) > 0 else np.nan, len(exact)))

    # Composite vs. non-composite, on the motifs given >= 1 reference motif
    mask_classified = np.array([len(units) > 0 for units in inputs["motif_units"]])
    gt = mask_composite[mask_classified].astype(bool)
    n_classified = int(mask_classified.sum())
    add("ground_truth", "", "composite_fraction", "classified", gt.mean(), n_classified)  # AUPRC of a random ranking
    for method, cols in METHODS.items():
        pred = metadata[cols["composite"]].astype(bool).to_numpy()[mask_classified]
        scores = finite_scores(metadata[cols["composite_score"]].to_numpy(dtype=float)[mask_classified])
        precision, recall, f1, _ = precision_recall_fscore_support(gt, pred, average="binary", zero_division=0)
        add(method, "", "accuracy", "classified", accuracy_score(gt, pred), n_classified)
        add(method, "", "precision", "classified", precision, int(pred.sum()))
        add(method, "", "recall", "classified", recall, int(gt.sum()))
        add(method, "", "f1", "classified", f1, n_classified)
        add(method, "", "auroc", "classified", roc_auc_score(gt, scores), n_classified)
        add(method, "", "auprc", "classified", average_precision_score(gt, scores), n_classified)
        add(method, "", "single_called_single", "classified", (~pred[~gt]).mean(), int((~gt).sum()))

    # The TFs of composites: one row per TF in the reference, per motif
    composite_tfs = pd.DataFrame([{"motif": i, "tf": tf, "families": inputs["tf_families"][tf]}
                                  for i in np.flatnonzero(mask_composite) for tf in constituents.iloc[i]
                                  if tf in reference_tfs])
    family_counts = pd.Series([f for fs in composite_tfs["families"] for f in fs]).value_counts()
    top_families = family_counts.index[:10].to_list()

    label_exact = {level: {} for level in levels}
    for method, cols in METHODS.items():
        num_subunit = metadata[cols["num_subunit"]].to_numpy()  # A. Number of subunits (ground truth: 2)
        for n in range(max(MAX_ROUNDS, match_count_max) + 1):
            add(method, "", "num_subunit_fraction", f"composite: {n}", (num_subunit[mask_composite] == n).mean(),
                int(mask_composite.sum()))
        for level in levels:
            exact = metadata[f"{method}_{level}_{EXACT}"].fillna(False).astype(bool).to_numpy()
            label_exact[level][method] = exact
            recall = metadata[f"{method}_{level}_{RECALL}"].to_numpy(dtype=float)
            # B. TF labels: composites (>= 1 TF in the reference), single-TF motifs
            for subset, mask in [("composite", mask_composite_scored), ("single", mask_single_scored)]:
                for suffix, (value, n) in zip([RECALL, PRECISION, EXACT], mean_label_metrics(method, level, mask)):
                    add(method, level, suffix, subset, value, n)
            # C. TFs found, composites with both TFs in the reference
            for metric, value in [("both_found", 1.0), ("one_found", 0.5), ("none_found", 0.0)]:
                add(method, level, metric, "composite_both_in_reference", (recall[mask_composite_both] == value).mean(),
                    int(mask_composite_both.sum()))
            # D. Exact match per motif width
            for label in width_labels:
                mask = mask_composite_scored & (width_bin == label).to_numpy()
                add(method, level, EXACT, f"width {label}", exact[mask].mean() if mask.any() else np.nan,
                    int(mask.sum()))
            # E. TF recall per DBD family of the TF (composites)
            found_tfs = metadata[f"{method}_{level}_{FOUND}"]
            found = np.array([tf in str(found_tfs.iloc[i]).split("::")
                              for i, tf in zip(composite_tfs["motif"], composite_tfs["tf"])])
            for family in top_families:
                mask = composite_tfs["families"].map(lambda fs: family in fs).to_numpy()
                add(method, level, "tf_recall", f"family {family}", found[mask].mean(), int(mask.sum()))
            add(method, level, "tf_recall", "all TFs", found.mean(), len(found))

    # Option A vs. Option B: McNemar exact test on exact matches (composites, >= 1 TF in the reference)
    mcnemar = {}
    for level in levels:
        correct_a = label_exact[level][A][mask_composite_scored]
        correct_b = label_exact[level][B][mask_composite_scored]
        mcnemar[level] = mcnemar_pvalue(correct_a, correct_b)
        for subset, count in [("both", correct_a & correct_b), ("only Option A", correct_a & ~correct_b),
                              ("only Option B", ~correct_a & correct_b), ("neither", ~correct_a & ~correct_b)]:
            add(f"{A}_vs_{B}", level, "label_exact_agreement", subset, int(count.sum()),
                int(mask_composite_scored.sum()))
        add(f"{A}_vs_{B}", level, "mcnemar_pvalue_label_exact", "composite", mcnemar[level],
            int(mask_composite_scored.sum()))
    plot_data = {"mask_composite": mask_composite, "mask_composite_scored": mask_composite_scored,
                 "mask_composite_both": mask_composite_both, "width_bin": width_bin, "width_labels": width_labels,
                 "family_counts": family_counts, "top_families": top_families, "label_exact": label_exact,
                 "mcnemar": mcnemar}
    return pd.DataFrame(rows), plot_data


def evaluate(args, html=True):
    """Tasks 1-2: both methods on every motif, the metadata and metrics TSVs, plots and (html) the HTML table."""
    inputs = prepare(args)
    mc, constituents, reference_tfs = inputs["mc"], inputs["constituents"], inputs["reference_tfs"]
    run_option_a(mc, inputs, args.min_score, save_images=html)
    run_option_b(mc, inputs, args, logos=html)
    for method, cols in METHODS.items():
        for level in inputs["levels"]:
            matches = level_matcher(inputs, level)
            scores = [score_labels(cs, ids.split("::") if isinstance(ids, str) else [], n, matches, reference_tfs)
                      for cs, ids, n in zip(constituents, mc[cols["ids"]], mc[GT_NUM_SUBUNIT])]
            mc[f"{method}_{level}_{RECALL}"] = [x[0] for x in scores]
            mc[f"{method}_{level}_{PRECISION}"] = [x[1] for x in scores]
            mc[f"{method}_{level}_{EXACT}"] = pd.array([x[2] if x[2] is not np.nan else pd.NA for x in scores],
                                                       dtype="boolean")
            mc[f"{method}_{level}_{FOUND}"] = [x[3] for x in scores]
    os.makedirs(args.output_dir, exist_ok=True)
    if html:
        write_html(mc, args, os.path.join(args.output_dir, "html", f"{PREFIX}.html"))
    metadata_path = os.path.join(args.output_dir, f"{PREFIX}_metadata.tsv")
    mc.metadata.to_csv(metadata_path, sep="\t", index=False)

    metrics, plot_data = compute_metrics(mc.metadata, inputs, args.match_count_max)
    metrics_path = os.path.join(args.output_dir, f"{PREFIX}_metrics.tsv")
    metrics.to_csv(metrics_path, sep="\t", index=False)
    logger.info(f"Evaluation (composites: {int(plot_data['mask_composite'].sum())}; >= 1 TF in the reference: "
                f"{int(plot_data['mask_composite_scored'].sum())}):\n"
                f"{metrics.to_string(index=False, float_format=lambda x: f'{x:.3g}')}")
    write_plots(mc.metadata, metrics, plot_data, inputs["levels"], args, os.path.join(args.output_dir, "plots"))
    logger.info(f"Wrote {metadata_path}, {metrics_path}, plots/" + (", html/" if html else ""))


#### PLOTS ---------------------------------------------------------------------------------------------------------
def text_color_on(fill):
    """White or ink, whichever contrasts more with the fill (relative luminance)."""
    rgb = np.array(to_rgb(fill))
    rgb = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722])
    return "white" if 1.05 / (luminance + 0.05) > (luminance + 0.05) / 0.05 else INK


def plot_grouped_bars(ax, groups, values_per_method, ylabel, title, horizontal=False):
    x = np.arange(len(groups))
    for k, (method, values) in enumerate(values_per_method.items()):
        offset = x + (k - 0.5) * (BAR_WIDTH + 0.06)
        if horizontal:
            bars = ax.barh(offset, values, height=BAR_WIDTH, color=METHOD_COLORS[method],
                           label=METHODS[method]["title"])
        else:
            bars = ax.bar(offset, values, width=BAR_WIDTH, color=METHOD_COLORS[method], label=METHODS[method]["title"])
        ax.bar_label(bars, labels=[f"{v:.2f}" if np.isfinite(v) else "" for v in values], padding=2, color=INK_2,
                     fontsize=8)
    if horizontal:
        ax.set_yticks(x, groups)
        if not ax.yaxis_inverted():  # Once for shared y axes
            ax.invert_yaxis()
        ax.set_xlim(0, 1.1)
        ax.set_xlabel(ylabel)
        ax.xaxis.grid(True)
        ax.tick_params(axis="y", length=0)
    else:
        ax.set_xticks(x, groups)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel(ylabel)
        ax.yaxis.grid(True)
        ax.tick_params(axis="x", length=0)
    ax.set_title(title, loc="left")
    ax.set_axisbelow(True)


def plot_stacked_bars(ax, rows, colors, title, xlabel="Fraction of motifs"):
    """rows: {label: {segment: count}}, one horizontal bar per row."""
    for y, (row_label, counts) in enumerate(rows.items()):
        total = sum(counts.values())
        left = 0.0
        for segment, count in counts.items():
            fraction = count / total
            ax.barh(y, fraction, left=left, height=0.5, color=colors[segment], edgecolor=SURFACE, linewidth=1,
                    label=segment if y == 0 else None)
            if fraction >= 0.08:
                ax.text(left + fraction / 2, y, f"{count}", ha="center", va="center", fontsize=8,
                        color=text_color_on(colors[segment]))
            left += fraction
    ax.set_yticks(range(len(rows)), list(rows))
    if not ax.yaxis_inverted():  # Once for shared y axes
        ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.tick_params(axis="y", length=0)


def legend_right(ax):
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), handlelength=1, handleheight=1, borderaxespad=0)


def write_plots(metadata, metrics, data, levels, args, plot_dir):
    """Subunit counts, label metrics, TFs found, exact match per width, TF recall per family, and the methods'
    agreement."""
    os.makedirs(plot_dir, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_3, "grid.color": GRID, "grid.linewidth": 1, "text.color": INK, "font.size": 10,
        "legend.frameon": False, "legend.labelcolor": INK_2,
    })
    reference = ("given monomers" if args.select_reference else
                 {"jasp_hoco_capselex": "JASPAR + HOCOMOCO + CAP-SELEX", "jasp_hoco": "JASPAR + HOCOMOCO",
                  "viestra": "all archetypes"}[args.reference_set])

    def save(fig, file_name):
        fig.savefig(os.path.join(plot_dir, file_name), dpi=200, bbox_inches="tight")
        plt.close(fig)

    def metric(method, level, name, subset):
        sel = ((metrics["method"] == method) & (metrics["level"] == level) & (metrics["metric"] == name)
               & (metrics["subset"] == subset))
        return metrics[sel]["value"].iloc[0]

    def level_panels(width, height, sharey=True):  # One panel per level
        fig, axs = plt.subplots(1, len(levels), figsize=(width * len(levels), height), sharey=sharey, squeeze=False)
        return fig, axs[0]

    mask_composite, mask_scored = data["mask_composite"], data["mask_composite_scored"]
    mask_both, width_bin = data["mask_composite_both"], data["width_bin"]
    n_composite, n_scored, n_both = int(mask_composite.sum()), int(mask_scored.sum()), int(mask_both.sum())

    # A. Number of subunits (composites; ground truth: 2)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    labels = list(range(max(MAX_ROUNDS, args.match_count_max) + 1))
    plot_grouped_bars(ax, [f"{n}" + (" (0: unlabeled)" if n == 0 else "") for n in labels],
                      {method: [metric(method, "", "num_subunit_fraction", f"composite: {n}") for n in labels]
                       for method in METHODS}, "Fraction of composites",
                      f"Predicted number of subunits ({reference}; composites, n = {n_composite}; ground truth: 2)")
    ax.set_xlabel("Predicted number of subunits")
    legend_right(ax)
    save(fig, "subunit_count.png")

    # B. TF labels: recall, precision, exact match, per level
    fig, axs = level_panels(5, 3.6)
    for ax, (level, level_title) in zip(axs, levels.items()):
        plot_grouped_bars(ax, ["TF\nrecall", "TF\nprecision", "Exact\nmatch"],
                          {method: [metric(method, level, m, "composite") for m in [RECALL, PRECISION, EXACT]]
                           for method in METHODS}, "Mean over composites" if level == "tf" else "",
                          f"{level_title} level ({reference}; n = {n_scored})")
    legend_right(axs[-1])
    save(fig, "label_metrics.png")

    # C. TFs found (composites with both TFs in the reference)
    fig, axs = level_panels(5, 2.4)
    for ax, (level, level_title) in zip(axs, levels.items()):
        rows = {}
        for method in METHODS:
            recall = metadata[f"{method}_{level}_{RECALL}"].to_numpy(dtype=float)[mask_both]
            rows[METHODS[method]["title"]] = {"both TFs": int((recall == 1).sum()),
                                              "one TF": int((recall == 0.5).sum()), "none": int((recall == 0).sum())}
        plot_stacked_bars(ax, rows, FOUND_COLORS, f"TFs found, {level_title} level ({reference}; n = {n_both})")
    legend_right(axs[-1])
    save(fig, "tfs_found.png")

    # D. Exact match per motif width (TF level)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    plot_grouped_bars(ax, [f"{b} bp\n(n = {int((mask_scored & (width_bin == b).to_numpy()).sum())})"
                           for b in data["width_labels"]],
                      {method: [metric(method, "tf", EXACT, f"width {b}") for b in data["width_labels"]]
                       for method in METHODS}, "Exact match (TF level)",
                      f"Exact match per CAP-SELEX motif width ({reference})")
    legend_right(ax)
    save(fig, "label_exact_by_width.png")

    # E. TF recall per DBD family of the TF (composites)
    fig, axs = level_panels(5.5, 5.2)
    for ax, (level, level_title) in zip(axs, levels.items()):
        plot_grouped_bars(ax, [f"{f} (n = {int(data['family_counts'][f])})" for f in data["top_families"]],
                          {method: [metric(method, level, "tf_recall", f"family {f}") for f in data["top_families"]]
                           for method in METHODS}, "Fraction of TFs found", f"{level_title} level", horizontal=True)
    fig.suptitle(f"TF recall per DBD family of the TF ({reference}; composites; top 10 families)", x=0.02, ha="left")
    fig.tight_layout()
    legend_right(axs[-1])  # After tight_layout(), which would shrink the axes to fit the legend
    save(fig, "tf_recall_by_family.png")

    # Option A vs. Option B: exact-match agreement, per level
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.6 * len(levels)))
    rows = {}
    for level, level_title in levels.items():
        correct_a, correct_b = data["label_exact"][level][A][mask_scored], data["label_exact"][level][B][mask_scored]
        rows[f"{level_title} level\n(McNemar p = {data['mcnemar'][level]:.2g})"] = {
            "both correct": int((correct_a & correct_b).sum()),
            "only Option A correct": int((correct_a & ~correct_b).sum()),
            "only Option B correct": int((~correct_a & correct_b).sum()),
            "both wrong": int((~correct_a & ~correct_b).sum())}
    plot_stacked_bars(ax, rows, OUTCOME_COLORS, f"Exact match, Option A vs. Option B ({reference}; composites, "
                      f"n = {n_scored})")
    legend_right(ax)
    save(fig, "method_agreement.png")


#### LABEL LEVELS --------------------------------------------------------------------------------------------------
def read_metadata(eval_dir):
    """An evaluate run's metadata TSV (strings as written; empty cells as NaN)."""
    path = os.path.join(eval_dir, f"{PREFIX}_metadata.tsv")
    return pd.read_csv(path, sep="\t", keep_default_na=False, na_values=[""], low_memory=False)


def archetype_ids_of(names):
    """Archetype IDs from compendium motif names: the name up to its first ':', without a '<set>-' prefix."""
    return pd.Series(names).astype(str).str.split(":").str[0].str.rsplit("-", n=1).str[-1].tolist()


def reference_similarity(ref_motifs):
    """MotifCompendium similarity of the reference motifs to each other, as given (already IC-scaled: no IC scaling)."""
    setting = utils_config.get_ic_scale()
    utils_config.set_ic_scale(False)
    try:
        similarity = utils_similarity.compute_similarities([ref_motifs, ref_motifs], [(0, 1)])[0][0]
    finally:
        utils_config.set_ic_scale(setting)
    return np.asarray(similarity)


def column_pearson(ppms):
    """DiConMotif's column Pearson between PPMs (trimmed to their nonzero columns): the mean Pearson correlation,
    across the 4 bases, of the aligned columns, at the best offset and strand with >= 4 overlapping columns."""
    def unit_columns(x):  # Each column centred on its mean, unit norm (0 for a constant column): dot = Pearson
        c = x - x.mean(axis=-1, keepdims=True)
        norm = np.linalg.norm(c, axis=-1, keepdims=True)
        return np.divide(c, norm, out=np.zeros_like(c), where=norm > 1e-12)

    F, M = ppms.shape[:2]
    spans = [(int(np.flatnonzero(m.sum(axis=1) > 0)[0]), int(np.flatnonzero(m.sum(axis=1) > 0)[-1]) + 1)
             for m in ppms]
    strands = []
    for rc, stack in [(False, ppms), (True, ppms[:, ::-1, ::-1])]:
        real = np.zeros((F, M), dtype=bool)
        for f, (s0, e0) in enumerate(spans):
            if rc:
                real[f, M - e0:M - s0] = True
            else:
                real[f, s0:e0] = True
        strands.append((unit_columns(stack), real))
    P = np.full((F, F), -1.0)
    for a, (s0, e0) in enumerate(spans):
        columns = unit_columns(ppms[a, s0:e0])  # (La, 4)
        La = len(columns)
        for units, real in strands:
            corr = np.einsum("ld,fmd->flm", columns, units)  # (F, La, M)
            for o in range(-(M - 1), La):  # Column l of a aligns column l - o of the other
                l0, l1 = max(0, o), min(La, M + o)
                if l1 - l0 < PEARSON_OVERLAP:
                    continue
                ls = np.arange(l0, l1)
                ok = real[:, ls - o]  # (F, n): the other's column is real
                n = ok.sum(axis=1)
                mean = np.where(n >= PEARSON_OVERLAP, (corr[:, ls, ls - o] * ok).sum(axis=1) / np.maximum(n, 1), -1.0)
                P[a] = np.maximum(P[a], mean)
    return P


def label_levels(args):
    """Task 2 at the TF and similarity levels (and, with the archetypes, the cluster and column-Pearson levels), from
    an evaluate run's subunits."""
    inputs = prepare(args)
    mc, ref, constituents, reference_tfs = inputs["mc"], inputs["ref"], inputs["constituents"], inputs["reference_tfs"]
    archetypes = args.reference_set == "viestra" and not args.select_reference
    recorded = read_metadata(args.eval_dir)
    if len(recorded) != len(mc) or not (recorded[NAME].astype(str).to_numpy() == mc[NAME].to_numpy()).all():
        raise ValueError(f"{args.eval_dir}: its motifs are not those of --input-meme")
    if not (recorded[GT_LABEL].astype(str).to_numpy() == mc[GT_LABEL].astype(str).to_numpy()).all():
        raise ValueError(f"{args.eval_dir}: its ground truth differs (run with other reference options?)")

    ref_ids = list(ref[inputs["unit_id_col"]])
    index = {a: k for k, a in enumerate(ref_ids)}
    S = reference_similarity(ref.motifs)
    tf_level = level_matcher(inputs, "tf")
    levels = {"tf": tf_level}
    correct_cache = {}

    def correct(c):  # Reference units (positions) that match TF c at TF level
        if c not in correct_cache:
            correct_cache[c] = [index[a] for a in ref_ids if tf_level(c, a)]
        return correct_cache[c]

    exclude = [-1]  # A motif's own copy in the reference (leave-one-out) is not a motif of its TF while it is scored

    def correct_for(c):
        return [k for k in correct(c) if k != exclude[0]] if exclude[0] >= 0 else correct(c)

    def match_similarity(x):
        return lambda c, a: bool(correct_for(c)) and float(S[index[a], correct_for(c)].max()) > x

    if archetypes:
        if args.clustering_mc:
            mc_clustering = MotifCompendium.load(args.clustering_mc, safe=False)
            clustering_ids = archetype_ids_of(mc_clustering[NAME])
            perm = [clustering_ids.index(a) for a in ref_ids]
            difference = np.abs(S - np.asarray(mc_clustering.similarity)[np.ix_(perm, perm)])
            logger.info(f"Similarity vs. the clustering's matrix: max |difference| {difference.max():.2e}")
        P = column_pearson(inputs["raw_motifs"])
        logger.info(f"Column Pearson: symmetric to {np.abs(P - P.T).max():.2e}; median off-diagonal "
                    f"{np.median(P[~np.eye(len(P), dtype=bool)]):.2f}")
        clusters = pd.read_csv(args.clusters, sep="\t")
        cluster_of = dict(zip(archetype_ids_of(clusters[NAME]), clusters[args.cluster_col]))
        levels["cluster"] = lambda c, a: cluster_of[a] in {cluster_of[ref_ids[k]] for k in correct(c)}
    levels.update({f"sim{x}": match_similarity(x) for x in SIM_LEVELS})
    if archetypes:
        levels["pearson0.7"] = lambda c, a: bool(correct(c)) and float(P[index[a], correct(c)].max()) >= PEARSON_MIN

    rows = {}
    for level, fn in levels.items():
        for method, cols in METHODS.items():
            scores = []
            for cs, ids, n, own in zip(constituents, recorded[cols["ids"]], mc[GT_NUM_SUBUNIT], inputs["self_index"]):
                exclude[0] = int(own)
                scores.append(score_labels(cs, ids.split("::") if isinstance(ids, str) else [], n, fn, reference_tfs))
            exclude[0] = -1
            for k, kind in enumerate(["recall", "precision", "exact"]):
                rows[f"{method}_{level}_{kind}"] = [s[k] for s in scores]
    table = pd.DataFrame(rows)
    table.insert(0, "motif", mc[NAME].to_numpy())
    gt_composite = mc[GT_COMPOSITE].astype(bool).to_numpy()
    groups = {"composites": gt_composite, "single-TF motifs": ~gt_composite & (mc[GT_NUM_LABELED] > 0).to_numpy()}
    os.makedirs(args.output_dir, exist_ok=True)
    table.to_csv(os.path.join(args.output_dir, "label_levels.tsv"), sep="\t", index=False)

    # Check: the TF level reproduces the evaluation's own exact matches
    for method in METHODS:
        own = recorded[f"{method}_tf_{EXACT}"].astype(str).eq("True").to_numpy()
        mine = table[f"{method}_tf_exact"].astype(str).eq("True").to_numpy()
        sel = groups["composites"]
        logger.info(f"TF-level check, {method}: {int((own[sel] == mine[sel]).sum())} of {int(sel.sum())} composites "
                    f"agree with {args.eval_dir}")

    def exact_rate(sel, method, level):
        return table.loc[sel, f"{method}_{level}_exact"].astype(str).eq("True").mean()

    summary = pd.DataFrame({f"{g}, {method}": {lv: exact_rate(sel, method, lv) for lv in levels}
                            for g, sel in groups.items() for method in METHODS}).T

    def tfs_of(sel):
        return [c for i in np.flatnonzero(sel) for c in constituents.iloc[i] if c in reference_tfs]

    if not args.select_reference:
        share = {}  # (TF, level) -> share of the reference motifs that count as right

        def chance(tfs):
            counts = pd.Series(tfs).value_counts()
            for c in counts.index:
                for lv, fn in levels.items():
                    if (c, lv) not in share:
                        if lv.startswith("sim"):  # Vectorized: similarity to the nearest right motif above x
                            share[(c, lv)] = float((S[:, correct(c)].max(axis=1) > float(lv[3:])).mean()) \
                                if correct(c) else 0.0
                        else:
                            share[(c, lv)] = np.mean([fn(c, a) for a in ref_ids])
            return {lv: float(np.average([share[(c, lv)] for c in counts.index], weights=counts.to_numpy()))
                    for lv in levels}

        summary.loc["chance per constituent (random archetype)"] = pd.Series(chance(tfs_of(groups["composites"])))
        for g, sel in dict(groups, all=np.logical_or.reduce(list(groups.values()))).items():
            if tfs_of(sel):
                summary.loc[f"chance per constituent (random archetype), {g}"] = pd.Series(chance(tfs_of(sel)))
    summary.to_csv(os.path.join(args.output_dir, "label_levels_summary.tsv"), sep="\t")
    family = "".join(f"\n  composites, {method}, family level (for comparison): "
                     f"{recorded[f'{method}_family_{EXACT}'].astype(str).eq('True')[groups['composites']].mean():.3f}"
                     for method in METHODS if f"{method}_family_{EXACT}" in recorded)
    logger.info(f"Exact match by level:\n{summary.round(3).to_string()}{family}\nWrote {args.output_dir}/"
                f"label_levels.tsv, label_levels_summary.tsv")


#### BEST F1 -------------------------------------------------------------------------------------------------------
def best_cutoff(y, score):
    """The best-F1 cutoff t (composite if score >= t), a run cutoff c just below it (by 1e-4, or half the gap to the
    next lower score, so that score > c gives the same calls as score >= t), and the F1."""
    score = np.where(np.isfinite(score), score, np.nanmin(score[np.isfinite(score)]) - 1)
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0)[:-1]
    k = int(np.argmax(f1))
    lower = score[score < thresholds[k]]
    run = thresholds[k] - min(1e-4, (thresholds[k] - lower.max()) / 2) if len(lower) else thresholds[k] - 1e-4
    assert ((score > run) == (score >= thresholds[k])).all()
    return thresholds[k], run, f1[k]


def best_f1(args):
    """Each option's best-F1 cutoff, from an evaluate run; with --run, evaluate and label-levels at it."""
    metadata = read_metadata(args.eval_dir)
    if args.select_reference:  # The motifs Task 1 scores: those given a reference motif
        metadata = metadata[metadata[GT_NUM_GIVEN] > 0]
    y = metadata[GT_COMPOSITE].astype(str).eq("True").to_numpy()
    cutoffs = {method: best_cutoff(y, metadata[f"{method}_composite_score"].to_numpy(float)) for method in METHODS}
    c_a, c_b = cutoffs[A][1], cutoffs[B][1]
    if not (c_a > 0 and args.match_count_penalty + c_b > 0):
        raise ValueError(f"The cutoffs give a min_score ({c_a}) or cost ({args.match_count_penalty + c_b}) <= 0")
    # The parameters as evaluate options, rounded to 6 decimals (the rerun uses the rounded values)
    run = {"min_score": f"{c_a:.6f}", "match_count_penalty": f"{args.match_count_penalty + c_b:.6f}"}
    if args.target_similarity is not None:
        run["target_similarity"] = f"{args.target_similarity - c_b:.6f}"
    flags = ["--select-reference"] if args.select_reference else []
    for dest, flag, default in [("reference_set", "-rf", "jasp_hoco_capselex"), ("sim_threshold", "-st", 0.0),
                                ("match_count_max", "-mcm", 2), ("collapse", "-co", "sum_norm"),
                                ("overlap_penalty_fraction", "-op", 0.0)]:
        if getattr(args, dest) != default:
            flags += [flag, str(getattr(args, dest))]
    flags += ["-ms", run["min_score"], "-mcp", run["match_count_penalty"]]
    if "target_similarity" in run:
        flags += ["-ts", run["target_similarity"]]
    dataset = "capselect" if args.select_reference else "capall"
    os.makedirs(args.output_dir, exist_ok=True)
    table = pd.DataFrame([{"dataset": dataset, "method": method, "best_cutoff": t, "run_cutoff": c, "best_f1": f1,
                           "eval_args": " ".join(flags)} for method, (t, c, f1) in cutoffs.items()])
    table.to_csv(os.path.join(args.output_dir, "best_f1_cutoffs.tsv"), sep="\t", index=False)
    logger.info(f"Best-F1 cutoffs:\n{table.to_string(index=False)}")
    if not args.run:
        return
    rerun = copy.copy(args)
    for dest, value in run.items():
        setattr(rerun, dest, float(value))
    rerun.output_dir = os.path.join(args.output_dir, "eval")
    evaluate(rerun, html=False)
    rerun.eval_dir, rerun.output_dir = rerun.output_dir, args.output_dir
    label_levels(rerun)
    # Check: the rerun's calls are the best-F1 calls
    calls = read_metadata(rerun.eval_dir).set_index(NAME).loc[metadata[NAME]]
    for method, cols in METHODS.items():
        best = metadata[f"{method}_composite_score"].to_numpy(float) >= cutoffs[method][0]
        same = int((calls[cols["composite"]].astype(str).eq("True").to_numpy() == best).sum())
        logger.info(f"Rerun check, {method}: {same} of {len(best)} calls are the best-F1 calls")


#### CLI -----------------------------------------------------------------------------------------------------------
def none_or_float(value):
    return None if value.lower() == "none" else float(value)


def add_inputs(parser):
    group = parser.add_argument_group("inputs")
    group.add_argument("--input-meme", required=True,
                       help="CAP-SELEX motifs, PPMs in MEME format (CAPSLX.<TF1>::<TF2>.<index>)")
    group.add_argument("-rf", "--reference-set", default="jasp_hoco_capselex",
                       choices=["jasp_hoco_capselex", "jasp_hoco", "viestra"],
                       help="Reference for every motif (default jasp_hoco_capselex: JASPAR + HOCOMOCO + the CAP-SELEX "
                            "single-TF motifs, leave-one-out; jasp_hoco: without the CAP-SELEX motifs; viestra: the "
                            "Vierstra archetypes)")
    group.add_argument("--reference-jasp-hoco", help="JASPAR + HOCOMOCO single-TF motifs (PPMs), MotifCompendium .mc")
    group.add_argument("--reference-capselex-single",
                       help="CAP-SELEX single-TF motifs (PPMs), MotifCompendium .mc (jasp_hoco_capselex)")
    group.add_argument("--reference-meme", help="Vierstra archetypes (PPMs), MEME (viestra)")
    group.add_argument("--reference-source-meme", help="Vierstra source motifs (PPMs), MEME (--select-reference)")
    group.add_argument("--reference-metadata",
                       help="Vierstra metadata TSV, one row per source motif (motif_id, cluster, tf_name, family_name; "
                            "viestra and --select-reference)")
    group.add_argument("-sr", "--select-reference", action="store_true",
                       help="Give each motif only the Vierstra monomer source motifs of its own TFs")


def add_methods(parser):
    group = parser.add_argument_group("methods (defaults: the main run's)")
    group.add_argument("-ms", "--min-score", type=float, default=0.7,
                       help="Option A: minimum score to keep a round, and the composite cutoff (default 0.7)")
    group.add_argument("-mcp", "--match-count-penalty", type=float, default=0.05,
                       help="Option B: cost per subunit, in cosine units (default 0.05)")
    group.add_argument("-ts", "--target-similarity", type=none_or_float, default=None,
                       help="Option B: stop adding subunits once the best alignment reaches this cosine (default "
                            "'none': no stop, as nearly every CAP-SELEX motif is a dimer; the package default is 0.9)")
    group.add_argument("-st", "--sim-threshold", type=float, default=0.0,
                       help="Option B: minimum cosine of a subunit to its window to place it there (default 0)")
    group.add_argument("-mcm", "--match-count-max", type=int, default=2,
                       help="Option B: most subunits (default 2; more needs --collapse sum_norm or none)")
    group.add_argument("-co", "--collapse", default="sum_norm", choices=["sum_norm", "lsq_norm", "max_norm", "none"],
                       help="Option B: how overlapping subunits are collapsed (default sum_norm: their sum; lsq_norm: "
                            "their sum with both scales refit by non-negative least squares; max_norm: their maximum; "
                            "none: their scores add, charged only by --overlap-penalty-fraction)")
    group.add_argument("-op", "--overlap-penalty-fraction", type=float, default=0.0,
                       help="Option B: fraction of an incoming subunit's own match score taken back where earlier "
                            "subunits cover it (default 0: none)")


def add_compute(parser):
    group = parser.add_argument_group("compute")
    group.add_argument("--gpu", action="store_true", help="Compute similarities on the GPU (CuPy)")
    group.add_argument("--cpus", type=int, default=8, help="CPUs for similarities on the CPU (default 8)")
    group.add_argument("--max-chunk", type=int, default=1200,
                       help="Most motifs per similarity chunk (default 1200; smaller on a busy GPU, same results; "
                            "-1: no chunking)")


def add_label_level_options(parser, required):
    group = parser.add_argument_group("label levels")
    group.add_argument("--clusters", required=required,
                       help="TSV of a MotifCompendium clustering of the archetypes: name, and --cluster-col")
    group.add_argument("--cluster-col", default="cpm_leiden-0.9_clean0.1_force0.92",
                       help="The cluster column of --clusters (default cpm_leiden-0.9_clean0.1_force0.92)")
    group.add_argument("--clustering-mc", help="Optional: that clustering's .mc, to check the similarities against")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("evaluate", help="Tasks 1-2: both methods, metadata and metrics TSVs, plots, HTML")
    add_inputs(p)
    add_methods(p)
    add_compute(p)
    p.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p.add_argument("--no-html", action="store_true", help="No HTML table and no logos (the slow part)")
    p = sub.add_parser("label-levels", help="Task 2 at the TF and similarity levels (archetypes: also cluster, "
                                            "column Pearson)")
    add_inputs(p)
    add_compute(p)
    p.add_argument("--eval-dir", required=True, help="The evaluate output directory to score")
    add_label_level_options(p, required=False)
    p.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p = sub.add_parser("best-f1", help="Best-F1 cutoffs of the composite scores; --run: rerun at them")
    add_inputs(p)
    add_methods(p)
    add_compute(p)
    p.add_argument("--eval-dir", required=True,
                   help="The evaluate output directory (run with the reference and method options given here)")
    p.add_argument("--run", action="store_true", help="Run evaluate (into OUTPUT_DIR/eval) and label-levels at them")
    add_label_level_options(p, required=False)
    p.add_argument("-o", "--output-dir", required=True, help="Output directory")
    return parser


def main():
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    archetypes = args.reference_set == "viestra" and not args.select_reference
    if args.command != "evaluate" and (args.command == "label-levels" or args.run) and archetypes and not args.clusters:
        raise SystemExit(f"{args.command}{' --run' * (args.command == 'best-f1')} with the Vierstra archetypes needs "
                         f"--clusters")
    if args.command == "evaluate":
        evaluate(args, html=not args.no_html)
    elif args.command == "label-levels":
        label_levels(args)
    else:
        best_f1(args)


if __name__ == "__main__":
    main()
