#!/usr/bin/env python
"""HDMA composite motifs: MotifCompendium's two composite annotators against the HDMA motif lexicon.

Can MotifCompendium tell composite motifs from single motifs, and name their subunits? The motifs are the HDMA patterns
(the pattern-level CWMs of a TF-MoDISco HDF5 file); the ground truth is the HDMA motif lexicon (Table S6).

Ground truth (Table S6 rows matched to the patterns by merged_pattern):
  category base: single (1 subunit); base_with_flank, homocomposite, heterocomposite: composite (--flank-single:
  base_with_flank is single, its base only); partial, repeat, unresolved, and patterns not in the table: not
  evaluated. Subunits: the annotation without its "#n" suffix, split on "_" (BHLH:ATOH/NEUROD_HD:DLX/LHX#1 ->
  BHLH:ATOH/NEUROD, HD:DLX/LHX); a composite has at least 2. The flank of a base_with_flank motif and subunits named
  "unresolved" have no label: a prediction there is neither right nor wrong.

Reference: the Vierstra archetypes (PPMs, IC-scaled once on load); each archetype's TFs and families are those of its
source motifs. Both methods compare absolute values, on both strands.
  Option A  MotifCompendium.utils.analysis.assign_label_from_other_compendium(): greedy residual matching.
            Each round matches the best archetype and removes its component, for up to 3 rounds; the round-i score is
            sqrt(i + 1) x the residual's projection on the archetype, and a round is kept if it scores >= --min-score.
            Composite: 2 or more rounds above --min-score; single: only the first, scoring > 0.8.
  Option B  MotifCompendium.utils.composite.run_modified_bellman_ford_composite(): the best placement of up to
            --match-count-max archetypes, scored by the cosine of the motif with their collapsed sum. A further
            subunit is kept only if it raises the cosine by more than --match-count-penalty, and only while the best
            single subunit stays below --target-similarity.

Scoring:
  Task 1, single vs. composite (composite = 2 or more predicted subunits, the positive class): accuracy, precision,
    recall, F1, call rate per category, and AUROC / AUPRC of each method's composite score, which reproduces its own
    call at its own cutoff. Option A: min(score0, score1) of a rerun without --min-score (composite if > --min-score).
    Option B: the best penalized cosine with 2 or more subunits minus the best with at most 1, and at most
    --target-similarity minus the best single subunit's cosine (composite if > 0). McNemar exact tests compare them.
  Task 2, annotation: predicted and true subunits are paired one-to-one to match as many as possible; recall,
    precision and exact match (every labeled subunit matched, nothing extra predicted). A true subunit matches an
    archetype (TF level) by the first rule that applies: it is the annotation of Table S6 base / base_with_flank /
    partial motifs and their best-match TFs overlap the archetype's TFs; a bare family name (BHLH, ETS, NR, p53)
    matches by the archetype's DNA-binding domain; else an archetype TF starts with a part of it (IRF/STAT -> IRF*,
    STAT*).
  label-levels: Task 2 at looser levels: cluster (same cluster, in a MotifCompendium clustering of the archetypes, as
    an archetype that matches at TF level), similarity > x (x = 0.95, 0.92, 0.9, 0.85, 0.8, 0.75, 0.7: the
    MotifCompendium similarity of the IC-scaled archetypes to such an archetype) and column Pearson >= 0.7
    (DiConMotif's criterion: the mean Pearson correlation of the archetypes' aligned PPM columns, at the best offset
    and strand with at least 4 overlapping columns). Chance: the share of all archetypes that count as right for a
    labeled subunit, averaged over the subunits.
  best-f1: each option's best-F1 cutoff t of its composite score (composite if score >= t, on the evaluated motifs)
    and a run cutoff c just below it; with --run, the evaluation and label-levels rerun at c (Option A: --min-score c;
    Option B: --match-count-penalty + c and --target-similarity - c, which shift its composite score by -c).

Inputs: --modisco-h5 (HDMA patterns), --table-s6 (TSV: merged_pattern, idx_uniq, motif_name, annotation, category,
best_match_TF, best_match_TFs_in_Vierstra_archetype, total_seqlets_across_celltypes), --reference-meme (archetype PPMs,
MEME; names <archetype ID>:<name>:<DBD>), --reference-metadata (TSV, one row per source motif: cluster, tf_name,
family_name); label-levels also --clusters (TSV: name, and the --cluster-col cluster of each archetype).

Outputs (--output-dir):
  evaluate      HDMA-composite_eval_metadata.tsv (per motif: ground truth, both methods' subunits, scores and label
                scores; Table S6 order), HDMA-composite_eval_metrics.tsv (method, metric, subset, value, n),
                plots/*.png, html/HDMA-composite_eval.html (every motif with both methods' subunits; not with
                --no-html)
  label-levels  label_levels.tsv (per motif and method: recall, precision and exact match at each level),
                label_levels_summary.tsv (exact match per group and method, and the chance, by level)
  best-f1       best_f1_cutoffs.tsv; with --run also eval/ (evaluate outputs at the cutoffs, no HTML) and the
                label-levels outputs

Compute: similarities on the CPU, or on the GPU with --gpu; Option B uses CuPy whenever a GPU is visible
(CUDA_VISIBLE_DEVICES), else NumPy.

Usage:
  python hdma_composite.py evaluate --modisco-h5 <h5> --table-s6 <tsv> --reference-meme <meme> \\
      --reference-metadata <tsv> --output-dir <dir> [-ms 0.7] [-mcp 0.05] [-ts 0.9] [-fs] [--no-html] [--gpu]
  python hdma_composite.py label-levels <inputs as evaluate> --eval-dir <evaluate dir> --clusters <tsv> \\
      [--cluster-col <col>] [--clustering-mc <mc>] --output-dir <dir>
  python hdma_composite.py best-f1 <inputs as evaluate> --eval-dir <evaluate dir> --output-dir <dir> \\
      [--run --clusters <tsv> ...]
"""
import argparse
import copy
import itertools
import logging
import os
import re

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, average_precision_score, confusion_matrix, precision_recall_curve,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)

import MotifCompendium  # noqa: E402
import MotifCompendium.utils.config as utils_config  # noqa: E402
import MotifCompendium.utils.motif as utils_motif  # noqa: E402
import MotifCompendium.utils.similarity as utils_similarity  # noqa: E402
from MotifCompendium.utils.analysis import assign_label_from_other_compendium  # noqa: E402
from MotifCompendium.utils.composite import run_modified_bellman_ford_composite  # noqa: E402

logger = logging.getLogger("hdma_composite")

MODEL = "HDMA"
PREFIX = "HDMA-composite_eval"
NAME, PATTERN = "name", "merged_pattern"

# Reference (Vierstra archetypes)
ARCHETYPE_ID, ARCHETYPE_NAME, ARCHETYPE_DBD, ARCHETYPE = "archetype_id", "archetype_name", "archetype_dbd", "archetype"
REF_TF, REF_FAMILY = "TF", "family"

# Ground truth (Table S6)
GT_IDX, GT_NAME, GT_ANNOTATION, GT_CATEGORY = "idx_uniq", "motif_name", "annotation", "category"
GT_BEST_TF, GT_BEST_TFS = "best_match_TF", "best_match_TFs_in_Vierstra_archetype"
GT_NUM_SEQLETS = "total_seqlets_across_celltypes"
GT_COLS = [GT_IDX, GT_NAME, GT_ANNOTATION, GT_CATEGORY, GT_BEST_TF, GT_BEST_TFS, GT_NUM_SEQLETS]
GT_COMPOSITE, GT_NUM_SUBUNIT, GT_LABEL = "gt_composite", "gt_num_subunit", "gt_label"
CATEGORIES_LOOKUP = ["base", "base_with_flank", "partial"]  # Rows whose best-match TFs define a subunit's TFs
UNRESOLVED = "unresolved"  # A subunit without a TF: not scored
FAMILY_DBD = {"BHLH": "bhlh", "ETS": "ets", "NR": "nuclear_receptor", "p53": "p53"}  # Bare family -> DBD keyword

# Option A: per-round annotation
A = "annotation"
A_COMPOSITE, A_NUM_SUBUNIT, A_LABEL = "annotation_composite", "annotation_num_subunit", "annotation_label"
A_IDS, A_SCORE = "annotation_archetype_ids", "annotation_composite_score"
A_ALL = "annotation_all"  # Prefix of the rerun without min_score (scores only)
MAX_ROUNDS = 3
MIN_SINGLE_SCORE = 0.8

# Option B: Bellman-Ford composite
B = "bellman_dp"
B_SCORE, B_NAME, B_SIM, B_ORIENT = "bellman_score", "bellman_dp_name", "bellman_dp_similarity", "bellman_dp_orientation"
B_ALIGN, B_LOGO, B_COMPOSITE = "bellman_dp_alignment", "bellman_dp_logo", "bellman_dp"
B_NUM_SUBUNIT, B_LABEL, B_IDS = "bellman_dp_num_subunit", "bellman_dp_label", "bellman_dp_archetype_ids"
B_SCORE_COMPOSITE = "bellman_dp_composite_score"
MATCH_COUNT_FRACTION = 1
SUBUNIT_MOTIF_TRIM = True  # Each archetype trimmed at 1/M

METHODS = {
    A: {"title": "Option A: assign_label_from_other_compendium", "composite": A_COMPOSITE, "composite_score": A_SCORE,
        "num_subunit": A_NUM_SUBUNIT, "label": A_LABEL, "ids": A_IDS},
    B: {"title": "Option B: modified Bellman-Ford", "composite": B_COMPOSITE, "composite_score": B_SCORE_COMPOSITE,
        "num_subunit": B_NUM_SUBUNIT, "label": B_LABEL, "ids": B_IDS},
}
RECALL, PRECISION, EXACT = "label_recall", "label_precision", "label_exact"  # Suffixes: f"{method}_{suffix}"
HTML_LOGO_TRIM = 1 / 100

# label-levels
SIM_LEVELS = [0.95, 0.92, 0.9, 0.85, 0.8, 0.75, 0.7]
PEARSON_MIN, PEARSON_OVERLAP = 0.7, 4

# Plot style: light surface, recessive axes, text in ink
SURFACE, INK, INK_2, INK_3 = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
METHOD_COLORS = {A: "#2a78d6", B: "#eb6834"}
OUTCOME_COLORS = {"both correct": "#c3c2b7", "only Option A correct": METHOD_COLORS[A],
                  "only Option B correct": METHOD_COLORS[B], "both wrong": "#52514e"}
SEQUENTIAL = LinearSegmentedColormap.from_list("sequential_blue",
                                               [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
BAR_WIDTH = 0.2


#### INPUTS --------------------------------------------------------------------------------------------------------
def set_compute(args):
    """MotifCompendium compute options: IC-scaled similarity, on the GPU with --gpu."""
    MotifCompendium.set_compute_options(max_chunk=args.max_chunk, max_cpus=args.cpus, use_gpu=args.gpu,
                                        ic_scale=True, fast_plotting=False)


def load_motifs(modisco_h5):
    """The HDMA patterns: pattern-level CWMs (contrib_scores) of the modisco file, positive then negative patterns.

    The file stores only the patterns' CWMs (its seqlets are placeholders), so the compendium is built from them
    directly rather than by MotifCompendium.build_from_modisco()."""
    motifs, rows = [], []
    with h5py.File(modisco_h5, "r") as f:
        for pattern_type in ["pos_patterns", "neg_patterns"]:
            if pattern_type not in f:
                continue
            for pattern in f[pattern_type]:
                motifs.append(f[pattern_type][pattern]["contrib_scores"][()])
                rows.append({NAME: f"{MODEL}-{pattern}", PATTERN: pattern, "model": MODEL,
                             "posneg": pattern_type.split("_")[0]})
    mc = MotifCompendium.build(np.stack(motifs, axis=0).astype(float), pd.DataFrame(rows), safe=False)
    logger.info(f"HDMA motifs: {len(mc)}, length {mc.motifs.shape[1]}")
    return mc


def load_reference(reference_meme, reference_metadata):
    """The archetypes, IC-scaled once, with their ID, name, DBD, TFs and families; and their PPMs as loaded."""
    ref = MotifCompendium.build_from_pfm({"reference": reference_meme}, safe=False)
    ref[NAME] = ref[NAME].str.replace("^reference-", "", regex=True)  # next_version names them <set>-<name>
    # AC0001:DLX/LHX:Homeodomain (names may contain '::', e.g. AC0076:ERF::FIGLA/ETV2::FIGLA:...)
    id_rest = ref[NAME].str.split(":", n=1, expand=True)
    name_dbd = id_rest[1].str.rsplit(":", n=1, expand=True)
    ref[ARCHETYPE_ID] = id_rest[0]
    ref[ARCHETYPE_NAME] = name_dbd[0]
    ref[ARCHETYPE_DBD] = name_dbd[1]
    ref[ARCHETYPE] = ref[ARCHETYPE_ID] + ":" + ref[ARCHETYPE_NAME]
    metadata = pd.read_csv(reference_metadata, sep="\t")
    by_cluster = metadata.groupby("cluster")
    tfs = by_cluster["tf_name"].agg(lambda x: ",".join(sorted(set(x.dropna().astype(str).str.upper()))))
    families = by_cluster["family_name"].agg(lambda x: ",".join(sorted(set(x.dropna().astype(str)))))
    ref[REF_TF] = ref[ARCHETYPE_ID].map(tfs.to_dict())
    ref[REF_FAMILY] = ref[ARCHETYPE_ID].map(families.to_dict())
    raw_motifs = ref.motifs.copy()
    ref.motifs = utils_motif.ic_scale(ref.motifs)
    logger.info(f"Reference: {len(ref)} archetypes, length {ref.motifs.shape[1]}; without TFs: "
                f"{ref[REF_TF].isna().sum()}")
    return ref, raw_motifs


def strip_index(annotation):
    return re.sub(r"#\d+$", "", annotation)


def ground_truth(mc, table_s6, flank_single):
    """Adds the Table S6 columns and gt_composite / gt_num_subunit / gt_label to mc; returns the subunits per motif
    and the single / composite categories."""
    gt = mc.metadata[[PATTERN]].merge(table_s6[[PATTERN] + GT_COLS], on=PATTERN, how="left")
    if len(gt) != len(mc):
        raise ValueError("Table S6 lists a merged_pattern more than once")
    for col in GT_COLS:
        mc[col] = gt[col].astype("Int64").values if col in [GT_IDX, GT_NUM_SEQLETS] else gt[col].values
    constituents = mc[GT_ANNOTATION].map(lambda x: strip_index(x).split("_") if isinstance(x, str) else [])
    if flank_single:  # base_with_flank is single: its base only (119|BZIP:CEBP_ETS names its flank, ETS)
        flank = mc[GT_CATEGORY].fillna("").eq("base_with_flank").to_numpy()
        constituents = pd.Series([x[:1] if f else x for x, f in zip(constituents, flank)], index=constituents.index)
    single = ["base", "base_with_flank"] if flank_single else ["base"]
    composite = ["homocomposite", "heterocomposite"] if flank_single else ["base_with_flank", "homocomposite",
                                                                            "heterocomposite"]
    mask_single, mask_composite = mc[GT_CATEGORY].isin(single), mc[GT_CATEGORY].isin(composite)
    mc[GT_COMPOSITE] = pd.Series(pd.NA, index=mc.metadata.index, dtype="boolean")
    mc.metadata.loc[mask_single, GT_COMPOSITE] = False
    mc.metadata.loc[mask_composite, GT_COMPOSITE] = True
    mc[GT_NUM_SUBUNIT] = pd.Series(pd.NA, index=mc.metadata.index, dtype="Int64")
    mc.metadata.loc[mask_single, GT_NUM_SUBUNIT] = 1
    # A composite has >= 2 subunits: base_with_flank (base + flank), 2|ATF4/CEBPG (heterocomposite without '_')
    mc.metadata.loc[mask_composite, GT_NUM_SUBUNIT] = constituents[mask_composite].map(len).clip(lower=2)
    mc[GT_LABEL] = constituents.map(lambda x: "::".join(x) if len(x) > 0 else None)
    logger.info(f"Ground truth (Table S6): {mc[GT_NAME].notna().sum()} of {len(mc)} motifs in the table; evaluated "
                f"{int(mc[GT_COMPOSITE].notna().sum())} (composite {int(mask_composite.sum())}, single "
                f"{int(mask_single.sum())}); categories {mc[GT_CATEGORY].value_counts(dropna=False).to_dict()}")
    return constituents, single, composite


def parse_tfs(tfs):
    """"ATF4,ELK1::HOXA1" -> {ATF4}: a heterodimer motif is not evidence for either TF alone."""
    return {t.strip() for t in str(tfs).upper().split(",") if t.strip() and "::" not in t}


class SubunitMatcher:
    """Whether a ground-truth subunit matches an archetype at TF level (see the module docstring for the rules)."""

    def __init__(self, table_s6, ref):
        self.lookup = {}  # Subunit -> TFs of the Table S6 base / base_with_flank / partial motifs it names
        for _, row in table_s6[table_s6[GT_CATEGORY].isin(CATEGORIES_LOOKUP)].iterrows():
            tfs = parse_tfs(row[GT_BEST_TFS].split(":", 1)[-1]) | parse_tfs(row[GT_BEST_TF])
            self.lookup.setdefault(strip_index(row[GT_ANNOTATION]), set()).update(tfs)
        self.archetype_tfs = {a: parse_tfs(t) for a, t in zip(ref[ARCHETYPE_ID], ref[REF_TF].fillna(""))}
        self.archetype_dbd = dict(zip(ref[ARCHETYPE_ID], ref[ARCHETYPE_DBD].str.lower()))

    def rule(self, constituent):
        if constituent in self.lookup:
            return "table_s6"
        if constituent in FAMILY_DBD:
            return "family_dbd"
        return "tf_prefix"

    def __call__(self, constituent, archetype_id):
        rule = self.rule(constituent)
        if rule == "table_s6":
            return len(self.lookup[constituent] & self.archetype_tfs[archetype_id]) > 0
        if rule == "family_dbd":
            return FAMILY_DBD[constituent] in self.archetype_dbd[archetype_id]
        prefixes = constituent.split(":", 1)[-1].upper().split("/")
        return any(tf.startswith(p) for tf in self.archetype_tfs[archetype_id] for p in prefixes)


def score_labels(constituents, archetype_ids, num_subunit, matches):
    """Recall, precision and exact match of predicted archetypes against ground-truth subunits.

    The best one-to-one pairing (brute force: at most 3 x 3). A subunit without a label ('unresolved', the flank of a
    base_with_flank motif) may take one unmatched archetype, without credit or penalty. Exact: every labeled subunit
    matched, and every other archetype taken by an unlabeled subunit."""
    constituents = [c for c in constituents if c != UNRESOLVED]
    if len(constituents) == 0:
        return np.nan, np.nan, np.nan
    if len(archetype_ids) == 0:
        return 0.0, np.nan, False
    if len(constituents) >= len(archetype_ids):
        pairings = [list(zip(p, archetype_ids)) for p in itertools.permutations(constituents, len(archetype_ids))]
    else:
        pairings = [list(zip(constituents, p)) for p in itertools.permutations(archetype_ids, len(constituents))]
    num_match = max(sum(matches(c, a) for c, a in pairing) for pairing in pairings)
    num_unlabeled = min(max(num_subunit - len(constituents), 0), len(archetype_ids) - num_match)
    return (num_match / len(constituents), num_match / max(len(archetype_ids) - num_unlabeled, 1),
            num_match == len(constituents) and len(archetype_ids) - num_unlabeled == num_match)


def prepare(args):
    """The motifs with their ground truth, the reference and the TF-level matcher."""
    set_compute(args)
    mc = load_motifs(args.modisco_h5)
    ref, raw_motifs = load_reference(args.reference_meme, args.reference_metadata)
    table_s6 = pd.read_csv(args.table_s6, sep="\t")
    constituents, single, composite = ground_truth(mc, table_s6, args.flank_single)
    return {"mc": mc, "ref": ref, "raw_motifs": raw_motifs, "constituents": constituents, "single": single,
            "composite": composite, "matcher": SubunitMatcher(table_s6, ref),
            "mask_eval": mc[GT_COMPOSITE].notna().to_numpy()}


#### OPTION A: PER-ROUND ANNOTATION --------------------------------------------------------------------------------
def run_option_a(mc, ref, min_score, save_images):
    """Option A: up to 3 rounds, the number of subunits and labels, and the composite score (from a rerun of 2
    rounds without min_score: below it scores are saved as 0; the best match above min_score is the best match, so
    composite <=> min(score0, score1) > min_score)."""
    assign_label_from_other_compendium(mc, ref, ARCHETYPE, A, min_score=min_score, max_submotifs=MAX_ROUNDS,
                                       label_unsigned=True, save_images=save_images, logo_trimming=0)
    scores = mc.metadata[[f"{A}_score{i}" for i in range(MAX_ROUNDS)]].to_numpy()
    names = mc.metadata[[f"{A}_name{i}" for i in range(MAX_ROUNDS)]].to_numpy()
    # Single: score0 > 0.8 and no other round above min_score; composite: >= 2 rounds above it (rounds are consecutive)
    num_above = (scores > min_score).sum(axis=1)
    mc[A_NUM_SUBUNIT] = np.where(num_above >= 2, num_above,
                                 np.where((scores[:, 0] > MIN_SINGLE_SCORE) & (num_above == 1), 1, 0))
    mc[A_COMPOSITE] = mc[A_NUM_SUBUNIT] > 1
    matched = [list(names[i, :n]) for i, n in enumerate(mc[A_NUM_SUBUNIT])]
    mc[A_LABEL] = ["::".join(x) if len(x) > 0 else None for x in matched]
    mc[A_IDS] = ["::".join(n.split(":")[0] for n in x) if len(x) > 0 else None for x in matched]
    assign_label_from_other_compendium(mc, ref, ARCHETYPE, A_ALL, min_score=0, max_submotifs=2, label_unsigned=True,
                                       save_images=False)
    mc[A_SCORE] = mc.metadata[[f"{A_ALL}_score0", f"{A_ALL}_score1"]].min(axis=1)
    mc.delete_columns([c for c in mc.columns() if c.startswith(f"{A_ALL}_")])
    logger.info(f"Option A: calls inconsistent with {A_SCORE} > {min_score}: "
                f"{((mc[A_SCORE] > min_score) != mc[A_COMPOSITE]).sum()}")


#### OPTION B: BELLMAN-FORD COMPOSITE ------------------------------------------------------------------------------
def run_option_b(mc, ref, args, logos):
    """Option B for every motif (trimmed of zero positions, zero-padded to the archetypes' length): subunits by
    descending scale, their orientations and starts, and the composite score; the collapsed alignment's logo."""
    ref_motifs = ref.motifs  # (F, M, 4)
    ref_len = ref_motifs.shape[1]
    # Aligned subunits: 2*M + L - 2 columns, the motif starting at column M - 1
    aligned = np.zeros((len(mc), max(mc.motifs.shape[1], ref_len) + 2 * ref_len - 2, mc.motifs.shape[2]))
    masked_logo = args.collapse == "none" and args.overlap_penalty_fraction > 0  # Drawn as scored
    results = []
    for i in range(len(mc)):
        motif = utils_motif.trim_motif(mc.motifs[i], 0)
        if motif.shape[0] < ref_len:
            motif = np.pad(motif, ((0, ref_len - motif.shape[0]), (0, 0)))
        score, sim, stack, idx, rc, h, scale, profile = run_modified_bellman_ford_composite(
            target_motif=motif, subunit_motif_stack=ref_motifs, sim_threshold=args.sim_threshold,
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
        result = {B_SCORE_COMPOSITE: composite_score, B_SCORE: 0.0, B_SIM: 0.0, B_ORIENT: None, B_ALIGN: None,
                  B_NAME: None, B_IDS: None, B_LABEL: None, B_NUM_SUBUNIT: 0, B_COMPOSITE: False}
        if score > 0:
            matches = np.where(scale > 0)[0]  # One per match (an archetype can match more than once)
            matches = matches[np.argsort(-scale[matches], kind="stable")]
            ref_idx = idx[matches]
            result.update({
                B_SCORE: score,
                B_SIM: float(np.squeeze(sim)),
                B_ORIENT: "::".join("rev" if x else "for" for x in rc[matches]),
                B_ALIGN: "::".join(str(x - (ref_len - 1)) for x in h[matches]),  # Start in the trimmed motif
                B_NAME: "::".join(ref.metadata[NAME].iloc[ref_idx]),
                B_IDS: "::".join(ref.metadata[ARCHETYPE_ID].iloc[ref_idx]),
                B_LABEL: "::".join(ref.metadata[ARCHETYPE].iloc[ref_idx]),
                B_NUM_SUBUNIT: len(ref_idx),
                B_COMPOSITE: len(ref_idx) > 1,
            })
            collapsed = stack.sum(axis=0)
            if masked_logo:  # Each incoming subunit, times the penalty, taken out where it covers the previous one
                extent = [np.flatnonzero(np.abs(x).sum(axis=1) > 0) for x in stack]
                for k in range(1, len(extent)):
                    if len(extent[k]) and len(extent[k - 1]):
                        lo, hi = extent[k][0], min(extent[k - 1][-1], extent[k][-1]) + 1
                        if hi > lo:
                            collapsed[lo:hi] -= args.overlap_penalty_fraction * stack[k, lo:hi]
            aligned[i] = utils_motif.pad_motif(collapsed[np.newaxis, :, :], aligned.shape[1])[0]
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
def write_html(mc_html, path):
    """The HTML table: ground truth, Option A's rounds and logos, Option B's subunits and collapsed alignment."""
    columns = ([NAME, GT_NAME, GT_CATEGORY, GT_LABEL, GT_COMPOSITE, GT_NUM_SUBUNIT, A_COMPOSITE, A_SCORE,
                A_NUM_SUBUNIT, A_LABEL] + [f"{A}_score{i}" for i in range(MAX_ROUNDS)]
               + [f"{A}_logo{i}" for i in range(MAX_ROUNDS)]
               + [f"{A}_{RECALL}", B_COMPOSITE, B_SCORE_COMPOSITE, B_NUM_SUBUNIT, B_LABEL, B_SCORE, B_SIM, B_ORIENT,
                  B_ALIGN, B_LOGO, f"{B}_{RECALL}"])
    descriptions = {
        NAME: "Motif (modisco pattern)",
        GT_NAME: "Ground truth HDMA motif name (Table S6)",
        GT_CATEGORY: "Ground truth HDMA category (Table S6)",
        GT_LABEL: "Ground truth HDMA subunits: annotation without #index, split on '_'",
        GT_COMPOSITE: "Ground truth composite: base_with_flank/homocomposite/heterocomposite (True), base (False), "
                      "otherwise not evaluated",
        GT_NUM_SUBUNIT: "Ground truth number of subunits (base_with_flank: base + flank)",
        A_COMPOSITE: "Option A composite: >= 2 rounds with score > min_score",
        A_SCORE: "Option A composite score: min(score0, score1), matched without min_score; composite if > min_score",
        A_NUM_SUBUNIT: "Option A: number of subunits: 1 if score0 > 0.8, else the number of scores > min_score "
                       "(>= 2); 0: unlabeled",
        A_LABEL: "Option A: matched Vierstra archetypes, in matching order",
        f"{A}_{RECALL}": "Option A: fraction of ground truth subunits matched by a predicted archetype (TFs)",
        B_COMPOSITE: "Option B composite: >= 2 subunits aligned",
        B_SCORE_COMPOSITE: "Option B composite score: the smaller of the best penalized score with >= 2 subunits - "
                           "the best with <= 1, and target_similarity - the best single subunit's score; composite "
                           "if > 0",
        B_NUM_SUBUNIT: "Option B: number of aligned subunits",
        B_LABEL: "Option B: aligned Vierstra archetypes, by descending scale factor",
        B_SCORE: "Option B: modified Bellman-Ford score (minus match_count_penalty per subunit)",
        B_SIM: "Option B: similarity of the collapsed alignment to the motif",
        B_ORIENT: "Option B: orientation per subunit",
        B_ALIGN: "Option B: start in the (trimmed) motif per subunit",
        B_LOGO: "Option B: collapsed alignment of the subunits",
        f"{B}_{RECALL}": "Option B: fraction of ground truth subunits matched by a predicted archetype (TFs)",
    }
    for i in range(MAX_ROUNDS):
        descriptions[f"{A}_score{i}"] = f"Option A: score of round {i} (similarity of the residual x sqrt({i + 1}))"
        descriptions[f"{A}_logo{i}"] = f"Option A: round {i} archetype"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mc_html.summary_table_html(path, columns, logo_trimming=HTML_LOGO_TRIM, editable=True,
                               column_desc_dict=descriptions)


def finite_scores(scores):
    """-inf (no alignment with >= 2 subunits, or no reference motif) below every finite score (ranks only)."""
    scores = np.asarray(scores, dtype=float)
    finite = scores[np.isfinite(scores)]
    return np.where(np.isfinite(scores), scores, (finite.min() if len(finite) > 0 else 0.0) - 1.0)


def mcnemar_pvalue(correct_a, correct_b):
    """McNemar exact test on the discordant motifs."""
    only_a, only_b = int((correct_a & ~correct_b).sum()), int((~correct_a & correct_b).sum())
    return binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b > 0 else 1.0


def compute_metrics(metadata_eval, categories):
    """Task 1 and Task 2 metrics on the evaluated motifs; returns the metrics table and, per method, the composite
    calls' correctness, composite scores and exact matches."""
    gt = metadata_eval[GT_COMPOSITE].astype(bool).to_numpy()
    gt_classes = {"non-composite": ~gt, "composite": gt}
    rows = []

    def add(method, metric, subset, value, n):
        rows.append({"method": method, "metric": metric, "subset": subset, "value": value, "n": n})

    add("ground_truth", "composite_fraction", "all", gt.mean(), len(gt))  # AUPRC of a random ranking
    correct, scores, exact = {}, {}, {}
    for method, cols in METHODS.items():
        pred = metadata_eval[cols["composite"]].astype(bool).to_numpy()
        correct[method] = pred == gt
        scores[method] = finite_scores(metadata_eval[cols["composite_score"]])
        exact[method] = metadata_eval[f"{method}_{EXACT}"].fillna(False).astype(bool).to_numpy()
        # A. Composite vs. non-composite
        precision, recall, f1, _ = precision_recall_fscore_support(gt, pred, average="binary", zero_division=0)
        add(method, "accuracy", "all", accuracy_score(gt, pred), len(gt))
        add(method, "precision", "all", precision, int(pred.sum()))
        add(method, "recall", "all", recall, int(gt.sum()))
        add(method, "f1", "all", f1, len(gt))
        add(method, "auroc", "all", roc_auc_score(gt, scores[method]), len(gt))
        add(method, "auprc", "all", average_precision_score(gt, scores[method]), len(gt))
        for category in categories:
            mask = (metadata_eval[GT_CATEGORY] == category).to_numpy()
            add(method, "composite_call_rate", category, pred[mask].mean(), int(mask.sum()))
        # B. Number of subunits
        pred_num = metadata_eval[cols["num_subunit"]].to_numpy()
        gt_num = metadata_eval[GT_NUM_SUBUNIT].astype(int).to_numpy()
        for gt_class, mask in gt_classes.items():
            add(method, "num_subunit_accuracy", gt_class, (pred_num == gt_num)[mask].mean(), int(mask.sum()))
        # C. TF labels
        for gt_class, mask in gt_classes.items():
            for suffix in [RECALL, PRECISION]:
                values = metadata_eval[f"{method}_{suffix}"].to_numpy(dtype=float)[mask]
                add(method, suffix, gt_class, np.nanmean(values), int(np.isfinite(values).sum()))
            values = metadata_eval[f"{method}_{EXACT}"][mask].dropna().astype(bool)  # NA: no subunit with TFs
            add(method, EXACT, gt_class, values.mean() if len(values) > 0 else np.nan, len(values))
    mcnemar = {}
    for outcome, outcome_correct in [("composite", correct), ("label_exact", exact)]:
        mcnemar[outcome] = mcnemar_pvalue(outcome_correct[A], outcome_correct[B])
        add(f"{A}_vs_{B}", f"mcnemar_pvalue_{outcome}", "all", mcnemar[outcome], len(gt))
    return pd.DataFrame(rows), correct, scores, exact, mcnemar


def evaluate(args, html=True):
    """Tasks 1-2: both methods on every motif, the metadata and metrics TSVs, plots and (html) the HTML table."""
    inputs = prepare(args)
    mc, ref, constituents, mask_eval = inputs["mc"], inputs["ref"], inputs["constituents"], inputs["mask_eval"]
    run_option_a(mc, ref, args.min_score, save_images=html)
    run_option_b(mc, ref, args, logos=html)

    matcher = inputs["matcher"]
    evaluated = pd.Series([c for x in constituents[mask_eval] for c in x if c != UNRESOLVED])
    per_rule = evaluated.map(matcher.rule).value_counts().to_dict()
    unmatchable = [c for c in evaluated.unique() if not any(matcher(c, a) for a in matcher.archetype_tfs)]
    num_unresolved = sum(c == UNRESOLVED for x in constituents[mask_eval] for c in x)
    logger.info(f"TF matching: subunits of evaluated motifs per rule {per_rule} ('{UNRESOLVED}' not scored: "
                f"{num_unresolved}); matching no archetype: {unmatchable}")
    for method, cols in METHODS.items():
        scores = [score_labels(cs, ids.split("::") if isinstance(ids, str) else [], n, matcher) if ev
                  else (np.nan, np.nan, np.nan)
                  for cs, ids, n, ev in zip(constituents, mc[cols["ids"]], mc[GT_NUM_SUBUNIT], mask_eval)]
        mc[f"{method}_{RECALL}"] = [x[0] for x in scores]
        mc[f"{method}_{PRECISION}"] = [x[1] for x in scores]
        mc[f"{method}_{EXACT}"] = pd.array([x[2] if x[2] is not np.nan else pd.NA for x in scores], dtype="boolean")

    # Table S6 order, motifs not in Table S6 last
    os.makedirs(args.output_dir, exist_ok=True)
    mc_html = mc[mc.metadata.sort_values(GT_IDX, na_position="last", kind="stable").index.to_list()]
    if html:
        write_html(mc_html, os.path.join(args.output_dir, "html", f"{PREFIX}.html"))
    metadata_path = os.path.join(args.output_dir, f"{PREFIX}_metadata.tsv")
    mc_html.metadata.to_csv(metadata_path, sep="\t", index=False)

    metadata_eval = mc.metadata[mask_eval].reset_index(drop=True)
    categories = inputs["single"] + inputs["composite"]
    metrics, correct, scores, exact, mcnemar = compute_metrics(metadata_eval, categories)
    metrics_path = os.path.join(args.output_dir, f"{PREFIX}_metrics.tsv")
    metrics.to_csv(metrics_path, sep="\t", index=False)
    logger.info(f"Evaluation (n = {len(metadata_eval)}):\n"
                f"{metrics.to_string(index=False, float_format=lambda x: f'{x:.3g}')}")
    write_plots(metadata_eval, metrics, categories, correct, scores, exact, mcnemar, args.match_count_max,
                os.path.join(args.output_dir, "plots"))
    logger.info(f"Wrote {metadata_path}, {metrics_path}, plots/" + (", html/" if html else ""))


#### PLOTS ---------------------------------------------------------------------------------------------------------
def text_color_on(fill):
    """White or ink, whichever contrasts more with the fill (relative luminance)."""
    rgb = np.array(to_rgb(fill))
    rgb = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722])
    return "white" if 1.05 / (luminance + 0.05) > (luminance + 0.05) / 0.05 else INK


def plot_confusion(ax, matrix, row_labels, col_labels, title):
    vmax = max(matrix.max(), 1)
    ax.imshow(matrix, cmap=SEQUENTIAL, vmin=0, vmax=vmax)
    for (r, c), value in np.ndenumerate(matrix):
        ax.text(c, r, f"{value}", ha="center", va="center", color=text_color_on(SEQUENTIAL(value / vmax)))
    ax.set_xticks(range(len(col_labels)), [str(x) for x in col_labels])
    ax.set_yticks(range(len(row_labels)), [str(x) for x in row_labels])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth (HDMA)")
    ax.set_title(title)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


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


def legend_right(ax):
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), handlelength=1, handleheight=1, borderaxespad=0)


def write_plots(metadata_eval, metrics, categories, correct, scores, exact, mcnemar, match_count_max, plot_dir):
    """Confusion matrices, metrics, ROC / PR curves, call rate per category, subunit counts, label accuracy and the
    methods' agreement."""
    os.makedirs(plot_dir, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_3, "grid.color": GRID, "grid.linewidth": 1, "text.color": INK, "font.size": 10,
        "legend.frameon": False, "legend.labelcolor": INK_2,
    })

    def save(fig, file_name):
        fig.savefig(os.path.join(plot_dir, file_name), dpi=200, bbox_inches="tight")
        plt.close(fig)

    def metric(method, name, subset):
        sel = (metrics["method"] == method) & (metrics["metric"] == name) & (metrics["subset"] == subset)
        return metrics[sel]["value"].iloc[0]

    gt = metadata_eval[GT_COMPOSITE].astype(bool).to_numpy()
    gt_classes = {"non-composite": ~gt, "composite": gt}
    n = len(gt)

    # Composite vs. non-composite: confusion matrices
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, (method, cols) in zip(axs, METHODS.items()):
        matrix = confusion_matrix(gt, metadata_eval[cols["composite"]].astype(bool).to_numpy(), labels=[False, True])
        plot_confusion(ax, matrix, ["non-composite", "composite"], ["non-composite", "composite"], cols["title"])
    fig.suptitle(f"Composite vs. non-composite (n = {n})", x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "composite_confusion.png")

    # Composite vs. non-composite: metrics
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = ["accuracy", "precision", "recall", "f1", "auroc", "auprc"]
    plot_grouped_bars(ax, ["Accuracy", "Precision", "Recall", "F1", "AUROC", "AUPRC"],
                      {method: [metric(method, m, "all") for m in names] for method in METHODS}, "Score",
                      f"Composite calls vs. HDMA (n = {n}; AUPRC of a random ranking: {gt.mean():.2f})")
    legend_right(ax)
    save(fig, "composite_metrics.png")

    # ROC and precision-recall curves of the composite scores (dot: the call)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    axs[0].plot([0, 1], [0, 1], color=AXIS, linewidth=1, zorder=1)
    axs[0].text(0.80, 0.76, "random", ha="left", va="top", fontsize=8, color=INK_3)
    axs[1].axhline(gt.mean(), color=AXIS, linewidth=1, zorder=1)
    axs[1].text(0.02, gt.mean() - 0.015, f"random ({gt.mean():.2f})", ha="left", va="top", fontsize=8, color=INK_3)
    for method, cols in METHODS.items():
        tn, fp, fn, tp = confusion_matrix(gt, metadata_eval[cols["composite"]].astype(bool).to_numpy(),
                                          labels=[False, True]).ravel()
        fpr, tpr, _ = roc_curve(gt, scores[method])
        curve_precision, curve_recall, _ = precision_recall_curve(gt, scores[method])
        axs[0].plot(fpr, tpr, color=METHOD_COLORS[method], linewidth=1.75, zorder=2,
                    label=f"{cols['title']}: {metric(method, 'auroc', 'all'):.2f}")
        axs[1].plot(curve_recall, curve_precision, color=METHOD_COLORS[method], linewidth=1.75, zorder=2,
                    label=f"{cols['title']}: {metric(method, 'auprc', 'all'):.2f}")
        for ax, (x, y) in zip(axs, [(fp / (fp + tn), tp / (tp + fn)), (tp / (tp + fn), tp / max(tp + fp, 1))]):
            ax.plot(x, y, "o", markersize=7, color=METHOD_COLORS[method], markeredgecolor=SURFACE,
                    markeredgewidth=1.5, zorder=3)
    for ax, (xlabel, ylabel, title, loc) in zip(axs, [
        ("False positive rate", "True positive rate", "ROC (legend: AUROC)", "lower right"),
        ("Recall", "Precision", "Precision-recall (legend: AUPRC)", "lower left"),
    ]):
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.02)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.legend(loc=loc, handlelength=1.5, fontsize=8)
    fig.suptitle(f"Composite score vs. HDMA (n = {n}; dot: the composite call)", x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "composite_roc_pr.png")

    # Fraction called composite, per Table S6 category
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    plot_grouped_bars(ax, [f"{c}\n(n = {int((metadata_eval[GT_CATEGORY] == c).sum())})" for c in categories],
                      {method: [metric(method, "composite_call_rate", c) for c in categories] for method in METHODS},
                      "Fraction called composite", "Composite calls per HDMA category")
    legend_right(ax)
    save(fig, "composite_call_rate_by_category.png")

    # Number of subunits: confusion matrices (rows: ground truth, columns: predicted 0-3)
    gt_labels = sorted(metadata_eval[GT_NUM_SUBUNIT].astype(int).unique())
    pred_labels = list(range(max(MAX_ROUNDS, match_count_max) + 1))
    labels = sorted(set(gt_labels) | set(pred_labels))
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, (method, cols) in zip(axs, METHODS.items()):
        matrix = confusion_matrix(metadata_eval[GT_NUM_SUBUNIT].astype(int).to_numpy(),
                                  metadata_eval[cols["num_subunit"]].to_numpy(), labels=labels)
        matrix = matrix[np.ix_([labels.index(x) for x in gt_labels], [labels.index(x) for x in pred_labels])]
        plot_confusion(ax, matrix, gt_labels, pred_labels, cols["title"])
    fig.suptitle(f"Number of subunits (n = {n}; 0: unlabeled)", x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "num_subunit_confusion.png")

    # TF labels: subunits matched, per ground-truth class
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, gt_class in zip(axs, gt_classes):
        plot_grouped_bars(ax, ["Constituent\nrecall", "Constituent\nprecision", "Exact\nmatch"],
                          {method: [metric(method, m, gt_class) for m in [RECALL, PRECISION, EXACT]]
                           for method in METHODS},
                          "Mean over motifs" if gt_class == "non-composite" else "",
                          f"GT {gt_class} (n = {int(gt_classes[gt_class].sum())})")
    legend_right(axs[-1])
    save(fig, "label_accuracy.png")

    # Option A vs. Option B: agreement, per ground-truth class
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True)
    for ax, (outcome, outcome_correct, title) in zip(axs, [("composite", correct, "Composite call"),
                                                           ("label_exact", exact, "TF label (exact match)")]):
        correct_a, correct_b = outcome_correct[A], outcome_correct[B]
        for y, (gt_class, mask) in enumerate(gt_classes.items()):
            counts = {"both correct": (correct_a & correct_b)[mask].sum(),
                      "only Option A correct": (correct_a & ~correct_b)[mask].sum(),
                      "only Option B correct": (~correct_a & correct_b)[mask].sum(),
                      "both wrong": (~correct_a & ~correct_b)[mask].sum()}
            left = 0.0
            for name, count in counts.items():
                fraction = count / mask.sum()
                ax.barh(y, fraction, left=left, height=0.5, color=OUTCOME_COLORS[name], edgecolor=SURFACE,
                        linewidth=1, label=name if y == 0 else None)
                if fraction >= 0.08:
                    ax.text(left + fraction / 2, y, f"{count}", ha="center", va="center", fontsize=8,
                            color=text_color_on(OUTCOME_COLORS[name]))
                left += fraction
        ax.set_yticks(range(len(gt_classes)), [f"GT {c}\n(n = {int(m.sum())})" for c, m in gt_classes.items()])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Fraction of motifs")
        ax.set_title(f"{title}: McNemar p = {mcnemar[outcome]:.2g}", loc="left")
        ax.tick_params(axis="y", length=0)
    legend_right(axs[-1])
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
    """Task 2 at the TF, cluster, similarity and column-Pearson levels, from an evaluate run's subunits."""
    inputs = prepare(args)
    mc, ref, constituents = inputs["mc"], inputs["ref"], inputs["constituents"]
    mask_eval, matcher = inputs["mask_eval"], inputs["matcher"]
    recorded = read_metadata(args.eval_dir)
    if not recorded[NAME].is_unique or set(recorded[NAME]) != set(mc[NAME]):
        raise ValueError(f"{args.eval_dir}: its motifs are not those of --modisco-h5")
    recorded = recorded.set_index(NAME).loc[mc[NAME]].reset_index()  # Input order
    if not (recorded[GT_LABEL].fillna("").astype(str).to_numpy() == mc[GT_LABEL].fillna("").astype(str).to_numpy()
            ).all():
        raise ValueError(f"{args.eval_dir}: its ground truth differs (was it run with --flank-single as here?)")

    ref_ids = list(ref[ARCHETYPE_ID])
    index = {a: k for k, a in enumerate(ref_ids)}
    S = reference_similarity(ref.motifs)
    if args.clustering_mc:
        mc_clustering = MotifCompendium.load(args.clustering_mc, safe=False)
        clustering_ids = archetype_ids_of(mc_clustering[NAME])
        perm = [clustering_ids.index(a) for a in ref_ids]
        difference = np.abs(S - np.asarray(mc_clustering.similarity)[np.ix_(perm, perm)])
        logger.info(f"Similarity vs. the clustering's matrix: max |difference| {difference.max():.2e}")
    P = column_pearson(inputs["raw_motifs"])  # The archetypes' PPMs as loaded, in reference order
    logger.info(f"Column Pearson: symmetric to {np.abs(P - P.T).max():.2e}; median off-diagonal "
                f"{np.median(P[~np.eye(len(P), dtype=bool)]):.2f}")
    clusters = pd.read_csv(args.clusters, sep="\t")
    cluster_of = dict(zip(archetype_ids_of(clusters[NAME]), clusters[args.cluster_col]))

    correct_cache = {}

    def correct(c):  # Archetypes (positions) that match subunit c at TF level
        if c not in correct_cache:
            correct_cache[c] = [index[a] for a in ref_ids if matcher(c, a)]
        return correct_cache[c]

    def match_cluster(c, a):
        return cluster_of[a] in {cluster_of[ref_ids[k]] for k in correct(c)}

    def match_similarity(x):
        return lambda c, a: bool(correct(c)) and float(S[index[a], correct(c)].max()) > x

    def match_pearson(c, a):
        return bool(correct(c)) and float(P[index[a], correct(c)].max()) >= PEARSON_MIN

    levels = {"tf": matcher, "cluster": match_cluster, **{f"sim{x}": match_similarity(x) for x in SIM_LEVELS},
              "pearson0.7": match_pearson}
    rows = {}
    for level, fn in levels.items():
        for method, cols in METHODS.items():
            scores = [score_labels(cs, ids.split("::") if isinstance(ids, str) else [], n, fn) if ev
                      else (np.nan, np.nan, np.nan)
                      for cs, ids, n, ev in zip(constituents, recorded[cols["ids"]], mc[GT_NUM_SUBUNIT], mask_eval)]
            for k, kind in enumerate(["recall", "precision", "exact"]):
                rows[f"{method}_{level}_{kind}"] = [s[k] for s in scores]
    table = pd.DataFrame(rows)
    table.insert(0, "motif", mc[GT_NAME].to_numpy())
    gt_composite = mc[GT_COMPOSITE].astype(str)
    table.insert(1, "gt_composite", gt_composite.to_numpy())
    groups = {"composites": gt_composite.eq("True").to_numpy(), "base motifs": gt_composite.eq("False").to_numpy()}
    os.makedirs(args.output_dir, exist_ok=True)
    table.to_csv(os.path.join(args.output_dir, "label_levels.tsv"), sep="\t", index=False)

    # Check: the TF level reproduces the evaluation's own exact matches
    for method in METHODS:
        own = recorded[f"{method}_{EXACT}"].astype(str).eq("True").to_numpy()
        mine = table[f"{method}_tf_exact"].astype(str).eq("True").to_numpy()
        sel = groups["composites"]
        logger.info(f"TF-level check, {method}: {int((own[sel] == mine[sel]).sum())} of {int(sel.sum())} composites "
                    f"agree with {args.eval_dir}")

    def exact_rate(sel, method, level):
        return table.loc[sel, f"{method}_{level}_exact"].astype(str).eq("True").mean()

    summary = pd.DataFrame({f"{g}, {method}": {lv: exact_rate(sel, method, lv) for lv in levels}
                            for g, sel in groups.items() for method in METHODS}).T
    share = {}  # (subunit, level) -> share of the archetypes that count as right

    def chance(subunits):
        counts = pd.Series(subunits).value_counts()
        for c in counts.index:
            for lv, fn in levels.items():
                if (c, lv) not in share:
                    if lv.startswith("sim"):  # Vectorized: similarity to the nearest right archetype above x
                        share[(c, lv)] = float((S[:, correct(c)].max(axis=1) > float(lv[3:])).mean()) if correct(c) \
                            else 0.0
                    else:
                        share[(c, lv)] = np.mean([fn(c, a) for a in ref_ids])
        return {lv: float(np.average([share[(c, lv)] for c in counts.index], weights=counts.to_numpy()))
                for lv in levels}

    def subunits_of(sel):
        return [c for i in np.flatnonzero(sel) for c in constituents.iloc[i] if c != UNRESOLVED]

    summary.loc["chance per constituent (random archetype)"] = pd.Series(chance(subunits_of(groups["composites"])))
    for g, sel in dict(groups, all=np.logical_or.reduce(list(groups.values()))).items():
        if subunits_of(sel):
            summary.loc[f"chance per constituent (random archetype), {g}"] = pd.Series(chance(subunits_of(sel)))
    summary.to_csv(os.path.join(args.output_dir, "label_levels_summary.tsv"), sep="\t")
    logger.info(f"Exact match by level:\n{summary.round(3).to_string()}\nWrote {args.output_dir}/label_levels.tsv, "
                f"label_levels_summary.tsv")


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
    metadata = metadata[metadata[GT_COMPOSITE].astype(str).isin(["True", "False"])]
    y = metadata[GT_COMPOSITE].astype(str).eq("True").to_numpy()
    cutoffs = {method: best_cutoff(y, metadata[f"{method}_composite_score"].to_numpy(float)) for method in METHODS}
    c_a, c_b = cutoffs[A][1], cutoffs[B][1]
    if not (c_a > 0 and args.match_count_penalty + c_b > 0):
        raise ValueError(f"The cutoffs give a min_score ({c_a}) or cost ({args.match_count_penalty + c_b}) <= 0")
    # The parameters as evaluate options, rounded to 6 decimals (the rerun uses the rounded values)
    run = {"min_score": f"{c_a:.6f}", "match_count_penalty": f"{args.match_count_penalty + c_b:.6f}"}
    if args.target_similarity is not None:
        run["target_similarity"] = f"{args.target_similarity - c_b:.6f}"
    flags = (["-fs"] if args.flank_single else [])
    for dest, flag, default in [("sim_threshold", "-st", 0.0), ("match_count_max", "-mcm", 2),
                                ("collapse", "-co", "sum_norm"), ("overlap_penalty_fraction", "-op", 0.0)]:
        if getattr(args, dest) != default:
            flags += [flag, str(getattr(args, dest))]
    flags += ["-ms", run["min_score"], "-mcp", run["match_count_penalty"]]
    if "target_similarity" in run:
        flags += ["-ts", run["target_similarity"]]
    dataset = "hdma_flank_single" if args.flank_single else "hdma"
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
    group.add_argument("--modisco-h5", required=True, help="HDMA patterns, TF-MoDISco HDF5 (pattern-level CWMs)")
    group.add_argument("--table-s6", required=True, help="HDMA Table S6 (motif lexicon), TSV: the ground truth")
    group.add_argument("--reference-meme", required=True, help="Reference archetypes (PPMs), MEME")
    group.add_argument("--reference-metadata", required=True,
                       help="Reference metadata TSV, one row per source motif (cluster, tf_name, family_name)")
    group.add_argument("-fs", "--flank-single", action="store_true",
                       help="Ground truth: base_with_flank motifs are single (their base only); default: composite, "
                            "the flank an unlabeled subunit")


def add_methods(parser):
    group = parser.add_argument_group("methods (defaults: the package defaults, as the main run)")
    group.add_argument("-ms", "--min-score", type=float, default=0.7,
                       help="Option A: minimum score to keep a round, and the composite cutoff (default 0.7)")
    group.add_argument("-mcp", "--match-count-penalty", type=float, default=0.05,
                       help="Option B: cost per subunit, in cosine units (default 0.05)")
    group.add_argument("-ts", "--target-similarity", type=none_or_float, default=0.9,
                       help="Option B: stop adding subunits once the best alignment reaches this cosine (default 0.9; "
                            "'none': no stop; 0 stops every motif at one subunit)")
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
    p = sub.add_parser("label-levels", help="Task 2 at the TF, cluster, similarity and column-Pearson levels")
    add_inputs(p)
    add_compute(p)
    p.add_argument("--eval-dir", required=True, help="The evaluate output directory to score")
    add_label_level_options(p, required=True)
    p.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p = sub.add_parser("best-f1", help="Best-F1 cutoffs of the composite scores; --run: rerun at them")
    add_inputs(p)
    add_methods(p)
    add_compute(p)
    p.add_argument("--eval-dir", required=True,
                   help="The evaluate output directory (run with the method options given here)")
    p.add_argument("--run", action="store_true", help="Run evaluate (into OUTPUT_DIR/eval) and label-levels at them")
    add_label_level_options(p, required=False)
    p.add_argument("-o", "--output-dir", required=True, help="Output directory")
    return parser


def main():
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "evaluate":
        evaluate(args, html=not args.no_html)
    elif args.command == "label-levels":
        label_levels(args)
    else:
        if args.run and not args.clusters:
            raise SystemExit("best-f1 --run needs --clusters")
        best_f1(args)


if __name__ == "__main__":
    main()
