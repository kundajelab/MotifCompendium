#!/usr/bin/env python
# coding: utf-8
"""
ENCODE MotifCompendium: ISM cooperativity of the composite motifs, per model (composite/ism_composite_models.py).

For each model, every composite motif it is tested in (--run-metadata: the per-model composite metadata of
pipeline_encode.py): its two subunits are inserted into background sequences of each fold at every spacing and
orientation (spacing ISM) and alone (solo ISM), and the contributions are computed at the best arrangement
(DeepLIFT/SHAP). Per (motif, model), in <output-dir>/<motif>/<ID>/: results.tsv, the mean-reduced predictions and
contributions, and the figures; pipeline_encode_composite.py reads results.tsv and contribs_mean.h5.

A tri-composite (composite_reference_motif_string2 a non-empty string: subunits A core, B flank, C subflank) gets that
same run for its core + flank pair (motif_string0/1, composite_reference_spacing: exactly a di-composite's run, so a
finished one can be reused), and the tri test at its discovered arrangement in <motif>/<ID>/tri/ (run_tri_ism): the
three subunits, each pair and each single inserted where they sit in the composite motif (no sweep), ABC against each
pair plus the remaining single, an intersection-union test (p = the largest split p-value). tri/ holds config.tsv,
results.tsv, contribs_mean.h5 (DeepLIFT/SHAP on the ABC sequences), predictions_tri_mean.h5,
summarized_effects_tri.tsv, effect_boxplot_tri.pdf and .done (last). A tri-composite's run is done once both <ID>/.done
and <ID>/tri/.done exist.

Runs in a torch environment with bpnetlite and tangermeme (not MotifCompendium's). The ISM helpers are
utils_composite_ism.py (HDMA's tangermeme_utils, copied). A SLURM array runs one model per task (--model-idx N);
without --model-idx, every model of --run-metadata is run, one after the other (a model that fails, e.g. a missing
model file, is logged and the next one run; the exit status is then 1).

--recompute-pvalues: a second mode, which runs no model (formerly pipeline_encode_composite_ism_pvalues.py). It
recomputes the cooperativity p-values of finished runs with the selection-adjusted Wilcoxon test (utils_ism_stats.py)
from the mean-reduced predictions each run saved (predictions_mean.h5, predictions_solo_mean.h5,
summarized_effects_per_spacing.tsv). It needs only numpy, pandas, scipy and h5py: it exits before the ISM's torch /
bpnetlite / tangermeme imports.

    python pipeline_encode_composite_ism.py --recompute-pvalues --ism-dir <run>/encode/ism [--processes 16]
        [--n-flips 10000] [--overwrite] [--dry-run] [--limit N] [--summary <tsv>]

Each run's results.tsv gets joint_vs_sum_p_value = the adjusted p-value, joint_vs_sum_p_value_naive = the earlier one
(the field as it was), joint_vs_sum_p_value_method and joint_vs_sum_n_flips, and the sanity check of its saved
predictions (prediction_stats): max_abs_log_counts and baseline_spread, which pipeline_encode_composite.py reads to
leave out the runs a faulty GPU corrupted; every other field is kept as written. The
new results.tsv is written to a temporary file and renamed over the old one, so a hard link it shares with another
run directory (reused ISM runs) is split and only this --ism-dir's copy changes. Runs already recomputed
(joint_vs_sum_p_value_method and the sanity check's fields present) are skipped unless --overwrite. A tri-composite's tri test (<motif>/<ID>/tri/,
run_tri_ism) is never read: it is written with its final p-value (joint_vs_sum_p_value_method signflip_fixed_iut) and
has no sweep to recompute it from. --summary (default
<ism-dir>/../export/motifcompendium_encodecluster_composite_ism_pvalues.tsv): per run the earlier and the adjusted
p-value, and checks (the stored best arrangement is the largest mean saved effect; the earlier p-value recomputed).
"""
import argparse
import contextlib
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import datetime
import gc
import logging
import importlib.util
import socket

RECOMPUTE_PVALUES_FLAG = "--recompute-pvalues"
if RECOMPUTE_PVALUES_FLAG in sys.argv[1:]:
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker process
        os.environ.setdefault(_var, "1")

import h5py
import numpy as np
import pandas as pd


def _load_sibling(name, file_name):
    """Import a module of this directory by its path (pipeline/encode has no package)."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), file_name))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# The cooperativity test (selection-adjusted Wilcoxon), of the ISM and of --recompute-pvalues
utils_ism_stats = _load_sibling("utils_ism_stats", "utils_ism_stats.py")
from utils_ism_stats import P_VALUE_METHOD, N_FLIPS, excess_matrix, wilcoxon_selection_adjusted
from utils_ism_stats import TRI_P_VALUE_METHOD, TRI_SPLITS, tri_test

# The ENCODE configs: a light module (no torch), so --recompute-pvalues reads its thresholds too
configs = _load_sibling("configs_encode", "configs.py")
CompositeArgs = configs.Encode_CompositeArgs


#### P-VALUE RECOMPUTATION (--recompute-pvalues) ----------------------------------------------------------------
def find_runs(ism_dir):
    """Finished di runs: <ism-dir>/<motif>/<ID>/ with .done and results.tsv (never a tri test, <motif>/<ID>/tri/)."""
    runs = []
    for motif in sorted(os.listdir(ism_dir)):
        motif_dir = os.path.join(ism_dir, motif)
        if not os.path.isdir(motif_dir):
            continue
        for encid in sorted(os.listdir(motif_dir)):
            run = os.path.join(motif_dir, encid)
            if os.path.exists(os.path.join(run, ".done")) and os.path.exists(os.path.join(run, "results.tsv")):
                runs.append(run)
    return runs


def load_reduced(run):
    """The saved per-background log-count predictions, as the ISM holds them: spacing[key][stage]['counts_foldmean'],
    solo[m][stage]['counts_foldmean']; the orientation keys and their spacings, in the ISM's order."""
    spacing_df = pd.read_csv(os.path.join(run, "summarized_effects_per_spacing.tsv"), sep="\t")
    keys = list(dict.fromkeys(spacing_df["key"]))
    spacings = {key: spacing_df.loc[spacing_df["key"] == key, "spacing"].astype(int).tolist() for key in keys}
    stages = ("y_before", "y_after")
    with h5py.File(os.path.join(run, "predictions_mean.h5"), "r") as h:
        spacing = {key: {stage: {"counts_foldmean": h[key][stage]["counts_foldmean"][...]} for stage in stages} for key in keys}
    with h5py.File(os.path.join(run, "predictions_solo_mean.h5"), "r") as h:
        solo = {m: {stage: {"counts_foldmean": h[m][stage]["counts_foldmean"][...]} for stage in stages} for m in ("A", "B")}
    return spacing, solo, keys, spacings


def prediction_stats(spacing, solo):
    """
    The sanity check of a run's saved predictions ({key: {stage: {"counts_foldmean": array}}}, as load_reduced reads
    them), without torch: the largest |log count| saved, and how much the repeated predictions of the backgrounds
    (y_before: the same backgrounds and models in every orientation and solo key) differ. A faulty GPU that corrupts
    predictions silently (no CUDA error) blows up one or both; check_predictions (utils_composite_ism.py) is the same
    check inside the ISM run, against ISM_MAX_ABS_LOG_COUNTS and ISM_MAX_BASELINE_SPREAD.
    """
    largest, baselines = 0.0, []
    for reduced in (spacing, solo):
        for key, stages in reduced.items():
            if key.startswith("_"):
                continue
            for stage in ("y_before", "y_after"):
                counts = np.asarray(stages.get(stage, {}).get("counts_foldmean"), dtype=np.float64)
                if counts.size == 0:
                    continue
                if not np.isfinite(counts).all():
                    return np.inf, np.inf
                largest = max(largest, float(np.abs(counts).max()))
                if stage == "y_before":
                    baselines.append(counts.reshape(-1))
    spread = 0.0
    if len(baselines) > 1 and len({len(b) for b in baselines}) == 1:
        stack = np.stack(baselines)
        spread = float((stack.max(axis=0) - stack.min(axis=0)).max())
    return largest, spread


PREDICTION_STAT_COLS = ("max_abs_log_counts", "baseline_spread")  # results.tsv: prediction_stats


def recompute(task):
    """One run's selection-adjusted p-value from its saved predictions; results.tsv rewritten unless dry_run."""
    run, n_flips, overwrite, dry_run = task
    out = {"run": run}
    try:
        path = os.path.join(run, "results.tsv")
        results = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        if len(results) != 1:
            raise ValueError(f"{len(results)} rows in results.tsv")
        if "mode" in results.columns and results.iloc[0]["mode"] == "tri":  # a tri test's results.tsv: its final p-value
            out["status"] = "skipped (tri test)"
            return out
        if (("joint_vs_sum_p_value_method" in results.columns and all(c in results.columns for c in PREDICTION_STAT_COLS))
                and not overwrite):
            out["status"] = "skipped (already recomputed)"
            return out
        row = results.iloc[0]
        spacing, solo, keys, spacings = load_reduced(run)
        excess, columns = excess_matrix(spacing, solo, keys)
        best_key, best_spacing = row["best_orientation"], int(row["best_spacing"])
        best = columns.index((best_key, spacings[best_key].index(best_spacing)))
        test = wilcoxon_selection_adjusted(excess, best, n_flips=n_flips)
        max_abs_log_counts, baseline_spread = prediction_stats(spacing, solo)
        naive = row["joint_vs_sum_p_value_naive"] if "joint_vs_sum_p_value_naive" in results.columns else row["joint_vs_sum_p_value"]
        out.update({
            "motif_name": row["motif_name"], "ENCID": row["ENCID"],
            "p_value_naive": float(naive), "p_value_naive_recomputed": test["p_value_naive"], "p_value": test["p_value"],
            "best_is_column_max": bool(np.argmax(excess.mean(axis=0)) == best),
            "max_abs_log_counts": max_abs_log_counts, "baseline_spread": baseline_spread,
        })
        new = results.copy()
        new["joint_vs_sum_p_value"] = repr(float(test["p_value"]))
        new["joint_vs_sum_p_value_naive"] = naive
        new["joint_vs_sum_p_value_method"] = P_VALUE_METHOD
        new["joint_vs_sum_n_flips"] = str(test["n_flips"])
        new["max_abs_log_counts"] = repr(max_abs_log_counts)
        new["baseline_spread"] = repr(baseline_spread)
        if not dry_run:
            tmp = path + ".tmp"
            new.to_csv(tmp, sep="\t", index=False)
            os.chmod(tmp, os.stat(path).st_mode & 0o7777)
            os.replace(tmp, path)  # a new inode: a hard link to another run directory keeps the old file
        out["status"] = "dry run" if dry_run else "recomputed"
    except Exception as error:
        out["status"] = f"error: {type(error).__name__}: {error}"
    return out


def recompute_pvalues_main(argv=None):
    """--recompute-pvalues: every finished run of --ism-dir, in --processes worker processes; returns the exit status."""
    parser = argparse.ArgumentParser(
        description="Recompute the cooperativity p-values of finished ISM runs from their saved predictions (no model "
                    "is run); see the module docstring.")
    parser.add_argument(RECOMPUTE_PVALUES_FLAG, action="store_true", required=True, help="This mode")
    parser.add_argument("--ism-dir", required=True, help="The ISM runs (<run>/encode/ism)")
    parser.add_argument("--processes", type=int, default=16)
    parser.add_argument("--n-flips", type=int, default=N_FLIPS, help=f"Sign flips per test (default {N_FLIPS})")
    parser.add_argument("--overwrite", action="store_true", help="Recompute runs that already have the adjusted p-value")
    parser.add_argument("--dry-run", action="store_true", help="Compute and summarize, write no results.tsv")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N runs (a test)")
    parser.add_argument("--summary", default=None, help="Per-run summary TSV (default: <ism-dir>/../export/"
                        "motifcompendium_encodecluster_composite_ism_pvalues.tsv)")
    args = parser.parse_args(argv)

    ism_dir = os.path.abspath(args.ism_dir)
    runs = find_runs(ism_dir)[: args.limit]
    print(f"{len(runs)} finished ISM runs in {ism_dir}; {args.n_flips} sign flips per test"
          f"{' (dry run)' if args.dry_run else ''}", flush=True)
    start = time.time()
    rows = []
    # fork: the workers start from this process, which has not imported the ISM's torch / tangermeme modules
    with ProcessPoolExecutor(args.processes, mp_context=multiprocessing.get_context("fork")) as pool:
        tasks = [(run, args.n_flips, args.overwrite, args.dry_run) for run in runs]
        for i, row in enumerate(pool.map(recompute, tasks, chunksize=16), 1):
            rows.append(row)
            if i % 1000 == 0 or i == len(runs):
                print(f"  {i}/{len(runs)} ({time.time() - start:.0f} s)", flush=True)
    summary = pd.DataFrame(rows, columns=["run"] if not rows else None)
    summary_path = args.summary or os.path.join(os.path.dirname(ism_dir), "export", "motifcompendium_encodecluster_composite_ism_pvalues.tsv")
    os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
    summary.to_csv(summary_path, sep="\t", index=False)

    if "status" in summary.columns:
        print(summary["status"].value_counts().to_string())
        done = summary[summary["status"].isin(["recomputed", "dry run"])]
    else:
        done = summary.iloc[:0]
    if len(done):
        mismatch = ~np.isclose(done["p_value_naive"], done["p_value_naive_recomputed"], rtol=1e-3, atol=1e-300)
        print(f"earlier p-value reproduced: {len(done) - int(mismatch.sum())} of {len(done)}; stored best arrangement = "
              f"largest mean saved effect: {int(done['best_is_column_max'].sum())} of {len(done)}")
        for threshold in (1e-3, 1e-2, 5e-2):
            print(f"  p < {threshold:g}: earlier {int((done['p_value_naive'] < threshold).sum())}, "
                  f"adjusted {int((done['p_value'] < threshold).sum())}")
        corrupted = ((done["max_abs_log_counts"] > CompositeArgs.ism_max_abs_log_counts)
                     | (done["baseline_spread"] > CompositeArgs.ism_max_baseline_spread))
        print(f"predictions failing the sanity check (|log counts| > {CompositeArgs.ism_max_abs_log_counts:g} or "
              f"backgrounds differing by > {CompositeArgs.ism_max_baseline_spread:g}, a faulty GPU: "
              f"pipeline_encode_composite.py leaves them out): {int(corrupted.sum())} of {len(done)}"
              + (f", e.g. {done.loc[corrupted, 'run'].iloc[0]}" if corrupted.any() else ""))
    print(f"summary: {summary_path}")
    return 0


if __name__ == "__main__" and RECOMPUTE_PVALUES_FLAG in sys.argv[1:]:
    sys.exit(recompute_pvalues_main())


#### ISM: torch, bpnetlite, tangermeme (not imported by --recompute-pvalues, which has exited above) --------------
import torch
from pyfaidx import Fasta

from bpnetlite import BPNet
from bpnetlite.bpnet import BasePairNet, CountWrapper
from bpnetlite.attribute import deep_lift_shap

from tangermeme.io import extract_loci
from tangermeme.utils import reverse_complement
from tangermeme.ersatz import multisubstitute, substitute
from tangermeme.predict import predict
from tangermeme.space import space

import matplotlib.figure
import matplotlib.pyplot as plt

# The HDMA ChromBPNet/tangermeme ISM helpers (fold wrapping, tensor summarization, spacing-experiment plotting),
# copied into utils_composite_ism.py
utils_composite_ism = _load_sibling("utils_composite_ism", "utils_composite_ism.py")
from utils_composite_ism import MIDPOINT, CHAR_IGNORE
from utils_composite_ism import BPNetWrapper, ChromBPNetWrapper, ZeroControlWrapper, reshape_folds
from utils_composite_ism import summarize_across_folds, mean_across_sequences
from utils_composite_ism import (
    save_pred_dict_h5, save_array_h5, load_array_h5, load_h5_attrs,
    reduce_pred_dict, save_nested_h5, load_nested_h5, replacing,
    check_predictions,
)
from utils_composite_ism import (
    is_palindrome, calc_effect_Z_score, calc_effect_entropy,
    plot_effect_zscores, plot_effect_spacing, plot_effect_spacing_lines,
    plot_effect_solo, plot_profiles_spacing, plot_profiles_solo,
    plot_mean_contributions, plot_contributions_heatmap, plot_profile_heatmap_z,
    plot_effect_boxplot, plot_effect_boxplot_tri,
)

# Column names: the ENCODE configs (configs.py, loaded above)
name_col = configs.Encode_MetadataCols.name_col
id_col = configs.Encode_MetadataCols.id_col
composite_ref_col = configs.Encode_CompositeArgs.composite_ref_col
motif_string_col = configs.Encode_VisualizeArgs.motif_string_col


#### ARGUMENTS ------------------------------------------------------
def setup_parser():
    parser = argparse.ArgumentParser(description="Run in silico mutagenesis (ISM) for composite motifs in ENCODE GRAMMAR. "
                                     f"The other mode, {RECOMPUTE_PVALUES_FLAG} (its options: {RECOMPUTE_PVALUES_FLAG} --help), "
                                     "recomputes the p-values of finished runs.")

    parser.add_argument("--motif-metadata", type=str, required=True, help="Path to the motif metadata file, per motif: CSV, TSV format (pipeline_encode.py: <composite-dir>/export/motifcompendium_encodecluster_composite_metadata.tsv).")
    parser.add_argument("--model-metadata", type=str, required=True, help="Path to the ENCID/model file metadata (model + background paths per fold), per ENCID: CSV, TSV format, e.g. the pipeline's raw/all_paths.tsv (composite/build_all_paths.py) or a v23-style raw/encid_metadata.tsv.")
    parser.add_argument("--run-metadata", type=str, required=True, help="Path to the run metadata file, per model: one row per model (ID), with name_col holding a comma-separated aggregation of every motif name that model should run. CSV, TSV format (pipeline_encode.py: <composite-dir>/export/motifcompendium_encodecluster_composite_metadata_model.tsv).")
    parser.add_argument("--output-dir", type=str, required=True, help="Path to the output directory (<composite-dir>/ism).")
    parser.add_argument("--genome-fa", type=str, required=True, help="Genome FASTA (hg38) of the background sequences.")
    parser.add_argument("--model-idx", type=int, nargs="*", default=None, help="Index(es) of the model(s) to process (for all relevant motifs), rows of --run-metadata. Default: every model.")

    parser.add_argument("--n-spaces", type=int, default=201, help="Number of spacings swept per orientation (default: 201), consecutive from minus the largest overlap (--max-overlap-fraction): e.g. -5 to 195 bp for two 10 bp motifs.")
    parser.add_argument("--max-overlap-fraction", type=float, default=MAX_OVERLAP_FRACTION, help=f"Largest overlap of the two motifs swept (negative spacings, the front of the second motif shaved off), as a fraction of the shorter motif's length: floor(fraction x min(len A, len B)) bp, and less than the second motif's length (default: {MAX_OVERLAP_FRACTION}: no overlaps, both motifs always whole, the sweep from 0 bp; 0.5: overlaps of up to half the shorter motif, as runs of 2026-11-18 to 11-25; a large value, e.g. 1000, sweeps down to one base of the second motif, as runs before 2026-11-18).")
    parser.add_argument("--n-background-seqs", type=int, default=100, help="Number of background sequences to sample for ISM (default: 100).")
    parser.add_argument("--n-flips", type=int, default=N_FLIPS, help=f"Sign flips of the cooperativity test's null distribution (default: {N_FLIPS}; p-values down to 1 / (n_flips + 1)).")

    parser.add_argument("--seed", type=int, default=100, help="Random seed for reproducibility (default: 100).")
    parser.add_argument("--overwrite-all", action="store_true", help="Overwrite existing output files (every step recomputed, the contributions included). Without it, a saved run (finished, or the saved steps of an unfinished one) is reused only if its config.tsv has this run's inputs (motif_name, ENCID, seqA, seqB, observed_spacing, n_spaces and the swept overlaps); else it is recomputed. The same for a tri-composite's tri test, in tri/ (its inputs: the three subunits and their starts, the backgrounds and the folds).")
    parser.add_argument("--skip-done", action="store_true", help="With --overwrite-all: still skip motifs whose .done exists (with this run's inputs in config.tsv), and recompute every step of the others instead of reusing their saved files (reruns of failed runs, whose partial files may be truncated, e.g. by a full disk). A tri-composite's di run and tri test (tri/.done) are skipped or recomputed each on its own.")
    parser.add_argument("--save-all", action="store_true", help="Additionally save the full per-fold/per-sequence arrays (contribs.h5, predictions.h5, predictions_solo.h5). The mean-reduced files are always written; these are much larger and are not needed by anything downstream.")

    parser.add_argument("--skip-interpret", dest="run_interpret", action="store_false", help="Skip model interpretation step.")
    parser.add_argument("--overwrite-interpret", action="store_true", help="Overwrite existing interpretation output files only. They are also recomputed whenever the spacing ISM is, or when the saved ones were computed at another best orientation/spacing.")

    args = parser.parse_args()
    if args.max_overlap_fraction < 0:
        parser.error("--max-overlap-fraction must be >= 0")
    return args


plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# logging: INFO+ progress narration to stdout, WARNING+ to stderr, for all
# motifs/ENCIDs, plus a per-(motif, ENCID) file handler added/removed inside
# the main loop
ism_logger = logging.getLogger("ism_cooperativity")
ism_logger.setLevel(logging.INFO)
ism_log_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

ism_ch_out = logging.StreamHandler(sys.stdout)
ism_ch_out.setLevel(logging.INFO)
ism_ch_out.addFilter(lambda record: record.levelno < logging.WARNING)
ism_ch_out.setFormatter(ism_log_formatter)
ism_logger.addHandler(ism_ch_out)

ism_ch_err = logging.StreamHandler(sys.stderr)
ism_ch_err.setLevel(logging.WARNING)
ism_ch_err.setFormatter(ism_log_formatter)
ism_logger.addHandler(ism_ch_err)

#### FUNCTIONS --------------------------------------------------------------------
# ISM Cooperativity: Helpers
def load_background_seqs(negatives_bed_path, genome_fa, n_seqs, seed):
    """
    Load a reproducible random subset of background (negative) sequences for one fold,
    skipping windows that contain ambiguous bases (N in hg38, i.e. assembly gaps).

    one_hot_encode maps an N to an all-zero column, which is not a valid one-hot
    input: tangermeme rejects it downstream (substitute/multisubstitute/space and
    deep_lift_shap all validate with allow_N=False, raising "X must be one-hot
    encoded. and cannot have unknown characters."), and even if it were accepted it
    would be out-of-distribution for the model -- deep_lift_shap's default
    dinucleotide_shuffle reference would silently read each all-zero column as an 'A'.
    Since negatives files hold far more candidate regions than we sample, extra
    candidates are drawn so that n_seqs clean sequences are still returned.
    """
    negatives_df = pd.read_csv(negatives_bed_path, sep="\t", header=None)

    # shuffle once (reproducibly), then walk it in chunks keeping only N-free windows
    negatives_df = negatives_df.sample(frac=1, random_state=seed)

    kept, n_kept, n_skipped = [], 0, 0
    for start in range(0, len(negatives_df), n_seqs):
        X_chunk = extract_loci(negatives_df.iloc[start:start + n_seqs], genome_fa, ignore=CHAR_IGNORE)

        # an ambiguous base is an all-zero column along the alphabet axis, so a
        # clean window is one whose every position sums to exactly 1
        is_clean = (X_chunk.sum(dim=1) == 1).all(dim=-1)

        n_skipped += int((~is_clean).sum())
        kept.append(X_chunk[is_clean])
        n_kept += int(is_clean.sum())

        if n_kept >= n_seqs:
            break

    X = torch.cat(kept)[:n_seqs]

    if n_skipped > 0:
        ism_logger.warning(
            f"Skipped {n_skipped} background region(s) containing ambiguous bases (N) "
            f"in {negatives_bed_path}")

    if len(X) < n_seqs:
        ism_logger.warning(
            f"Only {len(X)} of {n_seqs} requested N-free background sequences available "
            f"in {negatives_bed_path}")

    return X.float()

MAX_OVERLAP_FRACTION = 0.0  # --max-overlap-fraction: 0, both motifs whole in every arrangement (user, 2026-11-25)


def spacing_offset_for(motifs, max_overlap_fraction=MAX_OVERLAP_FRACTION):
    """
    The spacing value at position 0 of test_spacing_per_fold's swept spacing
    axis for this motif pair: minus the largest overlap swept,
    floor(max_overlap_fraction x the shorter motif's length) bp (default 0: no
    overlap, the motifs end to end at the first spacing), and less than len(motifs[1]): tangermeme's multisubstitute() shaves
    the overlap off the front of motifs[1] for negative spacing, so a deeper
    overlap would compare the joint effect of A and a fragment of B with the
    independent effects of A and all of B.
    """
    max_overlap = int(np.floor(max_overlap_fraction * min(len(motifs[0]), len(motifs[1])) + 1e-9))
    return -min(max_overlap, len(motifs[1]) - 1)


def motif_coords(len1, len2, spacing, length=2 * MIDPOINT):
    """
    Where multisubstitute (start=None) puts the two motifs in a sequence of
    `length`: the arrangement, len1 + spacing + len2 bp (a negative spacing
    shaves that many bases off the front of motif 2), starts at
    length // 2 - (len1 + len2 + spacing) // 2. Returns 0-based [start, end)
    of motif 1 and of motif 2's full length (for a negative spacing it overlaps
    the end of motif 1, whose bases are kept).
    """
    start_1 = length // 2 - (len1 + len2 + spacing) // 2
    start_2 = start_1 + len1 + spacing
    return {"start_A": start_1, "end_A": start_1 + len1, "start_B": start_2, "end_B": start_2 + len2}


def saved_config_matches(path_config, config_df, input_motifs, max_overlap_fraction):
    """
    Whether the run saved in a directory, as its config.tsv records it, had this run's inputs (config_df): the same
    motif_name, ENCID, seqA, seqB and observed_spacing, and the same spacing sweep: n_spaces and the swept overlaps of
    each orientation (a config.tsv without max_overlap_fraction is from before that option: motif 2 shaved down to one
    base). False when config.tsv is missing or cannot be read, and for a tri test's config.tsv (mode "tri"; a di run's
    has no mode column).
    """
    try:
        saved = pd.read_csv(path_config, sep="\t", dtype=str, keep_default_na=False).iloc[0]
        new = config_df.iloc[0]
        if "mode" in saved.index and saved["mode"] != "di":
            return False
        if any(saved[col] != str(new[col]) for col in ("motif_name", "ENCID", "seqA", "seqB")):
            return False
        spacings = pd.to_numeric(pd.Series([saved["observed_spacing"], new["observed_spacing"]], dtype=object), errors="coerce")
        if not (spacings.isna().all() or spacings.iloc[0] == spacings.iloc[1]) or int(saved["n_spaces"]) != int(new["n_spaces"]):
            return False
        if "max_overlap_fraction" in saved.index:
            saved_offsets = [spacing_offset_for(motifs, float(saved["max_overlap_fraction"])) for motifs in input_motifs.values()]
        else:
            saved_offsets = [-(len(motifs[1]) - 1) for motifs in input_motifs.values()]
        return saved_offsets == [spacing_offset_for(motifs, max_overlap_fraction) for motifs in input_motifs.values()]
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError, KeyError, IndexError, ValueError):
        return False

def test_spacing_per_fold(model_seq_pairs, motifs, key, n_spaces, spacing_offset):
    """
    Run the spacing experiment for one motif pair and save the outputs as a
    dataframe. Unlike the HDMA version, each fold uses its own held-out
    (model, background sequences) pair instead of a background shared across folds.

    Spacings are swept from spacing_offset for this pair (spacing_offset_for)
    through spacing_offset + n_spaces - 1: still n_spaces total values /
    n_spaces-1 bp of range, just shifted so the negative end covers motifs[1]
    overlapping the back of motifs[0] rather than always starting at 0 bp.
    """
    spacings = torch.arange(spacing_offset, spacing_offset + n_spaces)

    y_before_list, y_after_list = [], []
    for model, seqs in model_seq_pairs:
        y_before, y_after = space(model, seqs, motifs, spacing=spacings[:, None])
        y_before_list.append(y_before)
        y_after_list.append(y_after)

    y_before = reshape_folds(y_before_list)
    y_after = reshape_folds(y_after_list)

    y_after_mean, y_after_sd = summarize_across_folds(mean_across_sequences(y_after[1]))

    # y_before has no spacing axis (the baseline doesn't depend on spacing);
    # broadcast it against every spacing in y_after explicitly, since torch's
    # implicit broadcasting would otherwise align y_after's spacing axis
    # against y_before's batch axis and raise a shape-mismatch error
    y_effect = y_after[1] - y_before[1].unsqueeze(2)
    y_effect_mean, y_effect_sd = summarize_across_folds(mean_across_sequences(y_effect))

    df = pd.DataFrame({
        "key": [key] * n_spaces,
        "spacing": spacings.numpy(),
        "counts_after_mean": y_after_mean.squeeze(),
        "counts_after_sd": y_after_sd.squeeze(),
        "effect_mean": y_effect_mean.squeeze(),
        "effect_sd": y_effect_sd.squeeze(),
    })

    return y_before, y_after, df

class ProCapNetWrapper(torch.nn.Module):
    """
    A wrapper class that returns counts and transformed profiles from a ProCapNet
    model (bpnetlite BPNet: two stranded profile outputs, one total-count output,
    no control track), like BPNetWrapper/ChromBPNetWrapper.

    ProCapNet is trained with a single multinomial over both strands and all
    positions (bpnetlite _mixture_loss flattens the strands before the
    log-softmax), so the profile is softmaxed jointly over (strand, position) and
    scaled by the one predicted total count, matching count_scaled_profile in
    ayhe/procap-atlas src/modeling/profile.py (a per-strand softmax would give
    each strand the full predicted total). BPNetWrapper does the same for the
    TF ChIP BPNets, behind their ZeroControlWrapper.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, X):
        y_profile, y_counts = self.model(X)

        y_profile = torch.nn.functional.softmax(y_profile.reshape(y_profile.shape[0], -1), dim=-1).reshape(y_profile.shape)
        y_profile = y_profile * torch.exp(y_counts).unsqueeze(2)  # (N, 1) -> (N, 1, 1)

        return y_profile, y_counts

def model_folds_for(encid_metadata_j):
    """
    The folds of one model: those with a background (negatives) path in its model
    metadata row, i.e. 0-4 for BPNet/ChromBPNet and 0-6 for ProCapNet in
    all_paths.tsv (0-4 in a v23 encid_metadata.tsv).
    """
    return sorted(
        int(col[len("negatives_fold"):]) for col in encid_metadata_j.columns
        if col.startswith("negatives_fold") and pd.notna(encid_metadata_j[col].values[0])
    )

def load_model_seq_pairs(encid_metadata_j, n_background_seqs, seed, genome_fa):
    """
    Load one (wrapped model, background sequences) pair per fold of one model: the
    fold's bias-free model and its own background (negative) sequences.
    """
    model_j = encid_metadata_j['model'].values[0]

    model_seq_pairs = []
    for fold in model_folds_for(encid_metadata_j):
        negatives_bed_k = encid_metadata_j[f'negatives_fold{fold}'].values[0]

        if model_j == "chrombpnet":
            # bias-free submodel; the raw model_fold{N} still includes the Tn5/DNase bias track
            model_path_k = encid_metadata_j[f'nobias_fold{fold}'].values[0]
            model_k = BPNet.from_chrombpnet(filename=model_path_k)
            model_wrapper_k = ChromBPNetWrapper(model_k)
        elif model_j == "bpnet":
            # bpnet ChIP models have no nobias/bias split; model_fold{N} is the only model file
            model_path_k = encid_metadata_j[f'model_fold{fold}'].values[0]
            model_k = BasePairNet.from_bpnet(filename=model_path_k)
            model_k = ZeroControlWrapper(model_k)  # no real control track for synthetic ISM sequences
            model_wrapper_k = BPNetWrapper(model_k)
        elif model_j == "procapnet":
            # PRO-cap BPNet saved whole by bpnetlite's fit ({ID}.fold{N}.torch, the
            # best-validation checkpoint); trained without a control track
            model_path_k = encid_metadata_j[f'model_fold{fold}'].values[0]
            model_k = torch.load(model_path_k, weights_only=False, map_location=torch.device("cpu"))
            model_wrapper_k = ProCapNetWrapper(model_k)
        else:
            raise ValueError(f"Unknown model type '{model_j}' (expected bpnet, chrombpnet or procapnet)")
        seqs_k = load_background_seqs(negatives_bed_k, genome_fa, n_background_seqs, seed)

        model_seq_pairs.append((model_wrapper_k, seqs_k))

    # the folds' predictions are stacked (reshape_folds), so every fold keeps as many
    # sequences as the fold with the fewest N-free ones
    n_seqs = min(len(seqs_k) for _, seqs_k in model_seq_pairs)
    if n_seqs == 0:
        raise ValueError("A fold has no N-free background sequences")
    if any(len(seqs_k) > n_seqs for _, seqs_k in model_seq_pairs):
        ism_logger.warning(f"The folds have {[len(seqs_k) for _, seqs_k in model_seq_pairs]} N-free background sequences: {n_seqs} of each are used")
        model_seq_pairs = [(model_k, seqs_k[:n_seqs]) for model_k, seqs_k in model_seq_pairs]

    return model_seq_pairs


def fold_summarize_profiles(reduced):
    """
    Replace each stage's sequence-averaged profile, kept per fold (`profile_seqmean`,
    shape (folds, ...)), with its mean and SD across folds (`profile_foldmean`,
    `profile_foldsd`). Those are the only things the plots compute from it, so the
    reduced h5s no longer grow with the number of folds (5 BPNet/ChromBPNet, 7
    ProCapNet). It is the same summarize_across_folds call the plots made on the
    loaded file, so the plotted values are unchanged. Files written before this change
    hold `profile_seqmean` and are converted the same way when loaded.
    """
    for stages in reduced.values():
        for values in stages.values():
            # "_best" holds a tensor, not a stage dict
            if isinstance(values, dict) and "profile_seqmean" in values:
                values["profile_foldmean"], values["profile_foldsd"] = summarize_across_folds(values.pop("profile_seqmean"))
    return reduced

def write_tsv(df, path):
    """Write df as a TSV to a temporary file renamed over path (replacing): a hard-linked path is not rewritten in place."""
    with replacing(path) as tmp:
        df.to_csv(tmp, sep="\t", index=False)


@contextlib.contextmanager
def rasterized_plot_data(zorder=2.5, dpi=150):
    """
    While active, every figure save (Figure.savefig, which plt.savefig and plotnine's
    ggplot.save both call, so it covers the tangermeme_utils plotting helpers with their
    own dpi/bbox settings) first rasterizes each axes' data layers -- artists below
    `zorder`: heatmap cells, lines, error bands, points, bars, logo glyphs -- and keeps
    the spines, ticks, text and legends (zorder >= 2.5) as vector. Otherwise the PDFs
    store every heatmap cell and profile point as its own shape (a 100 x 1000 profile
    heatmap is 100,000 rectangles). `dpi` sets the resolution of the rasterized layers
    in place of the helper's own (150: indistinguishable from vector on screen).

    Used only for the figures it shrinks: the two heatmaps, the profile panels and the
    Z-score dot plot. The sparse line/bar/box plots are smaller as vector, and the
    contribution logo would blur.
    """
    savefig = matplotlib.figure.Figure.savefig

    def savefig_rasterized(fig, *args, **kwargs):
        for ax in fig.axes:
            ax.set_rasterization_zorder(zorder)
        if dpi is not None:
            kwargs["dpi"] = dpi
        return savefig(fig, *args, **kwargs)

    matplotlib.figure.Figure.savefig = savefig_rasterized
    try:
        yield
    finally:
        matplotlib.figure.Figure.savefig = savefig



#### ISM: TRI-COMPOSITES --------------------------------------------------------
# A tri-composite (tri_subunits: three subunits, A core, B flank and C subflank) gets the usual di run of its core +
# flank pair in <motif>/<ID>/ and, in <motif>/<ID>/tri/, the tri test at its discovered arrangement (run_tri_ism), on the
# same models and backgrounds. Its run is done once both .done files exist.
TRI_SUBSETS = ("ABC", "AB", "AC", "BC", "A", "B", "C")  # every subset of the three subunits inserted
# The inputs of a tri test, as its config.tsv records them: a saved one is reused only with all of them the same
TRI_CONFIG_COLUMNS = ("mode", "motif_name", "ENCID", "seqA", "seqB", "seqC", "startA", "startB", "startC",
                      "n_background_seqs", "seed", "folds")


def is_tri_composite(metadata_row):
    """Whether a composite (its metadata row) is a tri-composite: composite_reference_motif_string2 a non-empty string
    (a di-composite: no such column, or an empty one: NaN, None)."""
    seqC = metadata_row.get(f"{composite_ref_col}_{motif_string_col}2")
    return isinstance(seqC, str) and bool(seqC.strip())


def tri_subunits(metadata_row):
    """
    The subunits of a tri-composite in role order, {"A": (motif string, start), "B": ..., "C": ...} (A core, B flank,
    C subflank: composite_reference_motif_string{0,1,2}, each oriented as it matched, and composite_reference_start{j},
    its first column in the composite motif).
    """
    return {role: (str(metadata_row[f"{composite_ref_col}_{motif_string_col}{j}"]),
                   int(float(metadata_row[f"{composite_ref_col}_start{j}"])))
            for j, role in enumerate("ABC")}


def tri_frame(subunits, length=2 * MIDPOINT):
    """
    Where the tri test puts the subunits in a sequence of `length`: their span, [min start, max end) in the composite
    motif's columns (end = start + the string's length), as one block centred as multisubstitute centres a di
    arrangement (its first base at length // 2 - span // 2). Returns (frame_start, frame_end, {role: (start, end)}),
    0-based [start, end) in the sequence.
    """
    first = min(start for _, start in subunits.values())
    span = max(start + len(seq) for seq, start in subunits.values()) - first
    frame_start = length // 2 - span // 2
    coords = {role: (frame_start + start - first, frame_start + start - first + len(seq))
              for role, (seq, start) in subunits.items()}
    return frame_start, frame_start + span, coords


def tri_insert(seqs, subunits, members, frame_start):
    """
    The background sequences with the subunits of `members` (e.g. "AC") inserted at their positions in the frame
    (tri_frame), every other position kept. The members are written in order of start, a later-starting one
    overwriting the bases it overlaps (also when it is nested in an earlier one), into one frame-long string with N
    where no member is, which substitute keeps from the background. multisubstitute cannot express this: it places
    motifs end to end and, for an overlap, shaves the front off the later motif instead.
    """
    first = min(start for _, start in subunits.values())
    span = max(start + len(seq) for seq, start in subunits.values()) - first
    frame = ["N"] * span
    for role in sorted(members, key=lambda role: (subunits[role][1], role)):
        seq, start = subunits[role]
        frame[start - first:start - first + len(seq)] = seq
    return substitute(seqs, "".join(frame), start=frame_start)


def tri_config_matches(path_config, config_df):
    """
    Whether the tri test saved in a tri/ directory, as its config.tsv records it, had this run's inputs (config_df):
    every TRI_CONFIG_COLUMNS the same (mode "tri", so never a di run's config.tsv). False when config.tsv is missing or
    cannot be read.
    """
    try:
        saved = pd.read_csv(path_config, sep="\t", dtype=str, keep_default_na=False).iloc[0]
        new = config_df.iloc[0]
        return all(saved[col] == str(new[col]) for col in TRI_CONFIG_COLUMNS)
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError, KeyError, IndexError, ValueError):
        return False


HOST = socket.gethostname().split(".")[0]


class PredictionCheckError(RuntimeError):
    """Predictions that fail check_predictions (utils_composite_ism.py): not finite, |log counts| above
    ISM_MAX_ABS_LOG_COUNTS, or repeats of the backgrounds' predictions that disagree. Some GPUs corrupt predictions
    silently (no CUDA error), so nothing of the run is saved and this model stops: its motifs stay unfinished for a
    rerun elsewhere."""


def check_or_raise(label, *reduced_dicts, **bounds):
    """check_predictions of reduced_dicts; PredictionCheckError naming the host if they fail, else the stats."""
    problems, stats = check_predictions(*reduced_dicts, **bounds)
    if problems:
        raise PredictionCheckError(f"ISM predictions failed the sanity check on {HOST} (a faulty GPU?): {label}: "
                                   + "; ".join(problems[:4]))
    return stats


def run_tri_ism(args, name_i, encid_j, metadata_row, out_dir, folds, get_model_seq_pairs):
    """
    The tri test of one tri-composite (metadata_row: its composite metadata row, read by tri_subunits) and model, in
    <out_dir>/tri/ (out_dir: its di run's directory, whose files it does not touch), at the discovered arrangement (no
    sweep): each subset of the three subunits (TRI_SUBSETS) inserted into the backgrounds at its members' positions
    (tri_frame, tri_insert), with the models and backgrounds of the di run (get_model_seq_pairs(), the (model,
    backgrounds) pair of each fold); per background, its effect on the log counts, averaged over folds; ABC against
    each pair plus the remaining single, by sign flips per split and the intersection-union test over the splits
    (utils_ism_stats.tri_test); and DeepLIFT/SHAP on the ABC sequences.

    Writes config.tsv (its inputs), predictions_tri_mean.h5 (per subset, the fold-averaged log counts per background
    before and after the insertion: [subset][y_before|y_after]['counts_foldmean'], as predictions_solo_mean.h5),
    summarized_effects_tri.tsv, contribs_mean.h5 (as the di run's: (backgrounds, 4, length), float16, folds averaged;
    with --save-all also contribs.h5, per fold), results.tsv, effect_boxplot_tri.pdf, then .done. A saved tri test is
    reused or recomputed as a di run is (tri_config_matches, --overwrite-all, --skip-done, --overwrite-interpret). An
    error is logged as "Error processing <name> in <ID>: tri test: ..." (as ism_failures.py reads di errors) and leaves
    no .done; the di run goes on.
    """
    tri_dir = os.path.join(out_dir, "tri")
    os.makedirs(tri_dir, exist_ok=True)

    datetimenow = datetime.datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
    tri_ch = logging.FileHandler(os.path.join(tri_dir, f'{encid_j}--{name_i.replace("/", ".")}--tri--{datetimenow}.log'))
    tri_ch.setLevel(logging.INFO)
    tri_ch.setFormatter(logging.Formatter('%(asctime)s %(levelname)-8s %(message)s'))
    ism_logger.addHandler(tri_ch)

    try:
        path_done = os.path.join(tri_dir, ".done")
        path_config = os.path.join(tri_dir, "config.tsv")
        path_predictions_hdf5 = os.path.join(tri_dir, "predictions_tri_mean.h5")
        path_effects_df = os.path.join(tri_dir, "summarized_effects_tri.tsv")
        path_contribs_mean_hdf5 = os.path.join(tri_dir, "contribs_mean.h5")
        path_contribs_all_hdf5 = os.path.join(tri_dir, "contribs.h5")
        path_results_df = os.path.join(tri_dir, "results.tsv")

        subunits = tri_subunits(metadata_row)
        frame_start, frame_end, coords = tri_frame(subunits)
        config_df = pd.DataFrame([{
            "motif_name": name_i,
            "ENCID": encid_j,
            "mode": "tri",
            **{f"seq{role}": seq for role, (seq, _) in subunits.items()},
            **{f"start{role}": start for role, (_, start) in subunits.items()},
            "n_background_seqs": args.n_background_seqs,
            "seed": args.seed,
            "folds": ",".join(map(str, folds)),
            # where the subunits are inserted, 0-based [start, end) in the input window (derived, not compared)
            "frame_start": frame_start,
            "frame_end": frame_end,
        }])

        # A saved tri test (finished, or the saved files of an unfinished one) is reused only with this run's inputs
        same_inputs = tri_config_matches(path_config, config_df)
        saved_outputs = [path_done, path_predictions_hdf5, path_effects_df, path_contribs_mean_hdf5, path_contribs_all_hdf5, path_results_df]
        if not same_inputs and any(os.path.exists(path) for path in saved_outputs):
            ism_logger.info(f"{name_i} ({encid_j}): the saved tri test has other inputs or no readable config.tsv, recomputing it")
            for path in saved_outputs:
                if os.path.exists(path):
                    os.remove(path)
        elif (args.skip_done or not args.overwrite_all) and os.path.exists(path_done):
            ism_logger.info(f"{name_i} ({encid_j}) tri test already done, skipping")
            return
        overwrite = args.overwrite_all or not same_inputs

        if os.path.exists(path_done):
            os.remove(path_done)
        write_tsv(config_df, path_config)

        ism_logger.info(f"{name_i} ({encid_j}): tri test, " + ", ".join(f"{role}={seq} at {start}" for role, (seq, start) in subunits.items())
                        + f"; inserted at [{frame_start}, {frame_end})")

        # Every subset inserted -------------------------------------------
        tri_reduced, tri_check = None, None
        if not overwrite and os.path.exists(path_predictions_hdf5) and os.path.exists(path_effects_df):
            ism_logger.info("\tLoading precomputed tri ISM...")
            tri_reduced = load_nested_h5(path_predictions_hdf5)
            problems, tri_check = check_predictions(tri_reduced)
            if problems:
                ism_logger.info(f"\tThe saved tri ISM fails the sanity check ({problems[0]}), rerunning it")
                tri_reduced, tri_check = None, None
        if tri_reduced is None:
            ism_logger.info("\tRunning tri ISM...")
            y_before_list, y_after_lists = [], {subset: [] for subset in TRI_SUBSETS}
            with torch.no_grad():
                for model, seqs in get_model_seq_pairs():
                    # log counts only: the test reads nothing else
                    y_before_list.append(predict(model, seqs)[1])
                    for subset in TRI_SUBSETS:
                        X_subset = tri_insert(seqs, subunits, subset, frame_start)
                        y_after_lists[subset].append(predict(model, X_subset)[1])
                        del X_subset
            torch.cuda.empty_cache()

            y_before = torch.stack(y_before_list)  # (folds, backgrounds, 1)
            tri_reduced, effects_rows = {}, []
            for subset in TRI_SUBSETS:
                y_after = torch.stack(y_after_lists[subset])
                y_after_mean, y_after_sd = summarize_across_folds(mean_across_sequences(y_after))
                y_effect_mean, y_effect_sd = summarize_across_folds(mean_across_sequences(y_after - y_before))
                # averaged over folds, per background, as reduce_pred_dict's counts_foldmean
                tri_reduced[subset] = {
                    "y_before": {"counts_foldmean": y_before.mean(dim=0)},
                    "y_after": {"counts_foldmean": y_after.mean(dim=0)},
                }
                effects_rows.append({
                    "key": subset,
                    "counts_after_mean": y_after_mean.squeeze().item(),
                    "counts_after_sd": y_after_sd.squeeze().item(),
                    "effect_mean": y_effect_mean.squeeze().item(),
                    "effect_sd": y_effect_sd.squeeze().item(),
                })
            tri_check = check_or_raise("tri ISM", tri_reduced)  # before it is saved
            save_nested_h5(path_predictions_hdf5, tri_reduced)
            write_tsv(pd.DataFrame(effects_rows), path_effects_df)

        # DeepLIFT/SHAP contributions on the ABC sequences --------------------
        if args.run_interpret:
            if not (overwrite or args.overwrite_interpret or not os.path.exists(path_contribs_mean_hdf5)):
                ism_logger.info("\tKeeping the precomputed deep lift shap values")
            else:
                ism_logger.info("\tRunning deep lift shap...")
                tri_attrs = {
                    "mode": "tri", "frame_start": frame_start, "frame_end": frame_end,
                    **{f"seq{role}": seq for role, (seq, _) in subunits.items()},
                    # each subunit's [start, end) in the input window
                    **{f"{side}_{role}": coord for role, (start, end) in coords.items() for side, coord in (("start", start), ("end", end))},
                }
                contributions_list = []
                for model, seqs in get_model_seq_pairs():
                    X_abc = tri_insert(seqs, subunits, "ABC", frame_start)
                    contributions_list.append(deep_lift_shap(CountWrapper(model.model), X_abc.float(), random_state=0, batch_size=16))
                contributions = torch.stack(contributions_list, dim=0)

                # folds averaged, sequences kept, as the di run's
                save_array_h5(path_contribs_mean_hdf5, contributions.mean(dim=0), dtype=np.float16, attrs=tri_attrs)
                if args.save_all:
                    save_array_h5(path_contribs_all_hdf5, contributions, dtype=np.float16, attrs=tri_attrs)

                del contributions_list, contributions
                torch.cuda.empty_cache()

        # The test: ABC against each pair plus the remaining single, every split must pass (utils_ism_stats.tri_test)
        test = tri_test(tri_reduced, n_flips=args.n_flips)
        results_dict = {
            "motif_name": name_i,
            "ENCID": encid_j,
            "mode": "tri",
            # role order (core, flank, subflank), at their starts in the composite motif
            "seq1": subunits["A"][0],
            "seq2": subunits["B"][0],
            "seq3": subunits["C"][0],
            "start1": subunits["A"][1],
            "start2": subunits["B"][1],
            "start3": subunits["C"][1],
            # no sweep: one arrangement, the discovered one
            "best_orientation": "fixed",
            "best_spacing": np.nan,
            "max_Z": np.nan,
            "entropy": np.nan,
            "joint_vs_ind_med_distance": np.nan,
            # the mean ABC effect over backgrounds, from the saved per-background predictions (the same when reloaded)
            "joint_effect": (tri_reduced["ABC"]["y_after"]["counts_foldmean"].double() - tri_reduced["ABC"]["y_before"]["counts_foldmean"].double()).mean().item(),
        }
        for split in TRI_SPLITS:
            results_dict[f"excess_{split}"] = test[f"excess_{split}"]
            results_dict[f"p_value_{split}"] = test[f"p_value_{split}"]
            results_dict[f"p_value_naive_{split}"] = test[f"p_value_naive_{split}"]
        results_dict.update({
            "joint_vs_ind_max": test["effect"],
            "joint_vs_sum_p_value": test["p_value"],
            "joint_vs_sum_p_value_naive": test["p_value_naive"],
            "joint_vs_sum_p_value_method": TRI_P_VALUE_METHOD,
            "joint_vs_sum_n_flips": test["n_flips"],
            # sanity check of the predictions (check_predictions): recorded as in di results.tsv
            "max_abs_log_counts": tri_check["max_abs_log_counts"],
            "baseline_spread": tri_check["baseline_spread"],
            # where the subunits were inserted, 0-based [start, end) in the input window (the contributions' footprint)
            "frame_start": frame_start,
            "frame_end": frame_end,
        })
        ism_logger.info(results_dict)
        write_tsv(pd.DataFrame([results_dict]), path_results_df)

        # plot: per background, ABC, each pair plus the remaining single, the pairs and the singles
        effects = {
            subset: (tri_reduced[subset]["y_after"]["counts_foldmean"] - tri_reduced[subset]["y_before"]["counts_foldmean"]).reshape(-1).numpy()
            for subset in TRI_SUBSETS
        }
        df_pred_effect = pd.DataFrame({
            "example": np.arange(len(effects["ABC"])),
            "ABC": effects["ABC"],
            **{f"{pair} + {single}": effects[pair] + effects[single] for pair, single in TRI_SPLITS.values()},
            **{subset: effects[subset] for subset in TRI_SUBSETS[1:]},
        })
        plot_effect_boxplot_tri(df_pred_effect, f"Tri test at the discovered arrangement: p = {test['p_value']:.3g}, "
                                f"smallest mean excess {test['effect']:.3f}", fig_path=os.path.join(tri_dir, "effect_boxplot_tri.pdf"))
        plt.close("all")

        open(path_done, 'a').close()
        ism_logger.info(f"\tDone with the tri test of {name_i} in {encid_j}.")

    except PredictionCheckError as e:
        ism_logger.error(f"Error processing {name_i} in {encid_j}: tri test: {e}")
        raise

    except Exception as e:
        ism_logger.error(f"Error processing {name_i} in {encid_j}: tri test: {e}")

    finally:
        ism_logger.removeHandler(tri_ch)
        tri_ch.close()
        torch.cuda.empty_cache()


#### ISM: ONE MODEL -------------------------------------------------------------
def run_composite_ism_model(args, model_idx, mc_encode_composite_metadata_df, mc_encode_composite_metadata_model_df,
                            encid_metadata_df, genome_fa):
    """ISM cooperativity of every composite motif of one model (row model_idx of the run metadata)."""
    # Select the model [j] to process, then load it once and run every motif
    # experiment it appears in -- rather than indexing per motif and reloading
    # every model each time that motif's ENCID list is walked.
    if model_idx >= len(mc_encode_composite_metadata_model_df):
        # lets an array job span more indices than there are models
        ism_logger.warning(f"Model index {model_idx} is past the last of {len(mc_encode_composite_metadata_model_df)} models in {args.run_metadata}, nothing to run.")
        return

    mc_encode_composite_metadata_model_df_j = mc_encode_composite_metadata_model_df.iloc[[model_idx]]
    encid_j = mc_encode_composite_metadata_model_df_j[id_col].values[0]
    names_j = mc_encode_composite_metadata_model_df_j[name_col].values[0].split(",")

    # all_paths.tsv holds one row per head (counts, profile) of each model; the model
    # and negatives paths are the same in both, so the first row is used
    encid_metadata_j = encid_metadata_df[encid_metadata_df['experiment'] == encid_j].iloc[:1]
    if len(encid_metadata_j) == 0:
        ism_logger.warning(f"No metadata found for {encid_j}, skipping.")
        return

    model_j = encid_metadata_j['model'].values[0]
    ism_logger.info(f"{encid_j}: {model_j} model, folds {model_folds_for(encid_metadata_j)}")
    ism_logger.info(f"{encid_j}: host {HOST}, GPU {torch.cuda.get_device_name() if torch.cuda.is_available() else 'none'}")

    # Perform forward pass through each fold once for this model: load the fold's
    # bias-free model and its own held-out background (negative) sequences. Every
    # motif experiment below reuses these loaded models/sequences.
    model_seq_pairs = load_model_seq_pairs(encid_metadata_j, args.n_background_seqs, args.seed, genome_fa)

    # Run ISM cooperativity analysis per motif [i] that this model appears in
    for i, name_i in enumerate(names_j):

        mc_encode_composite_metadata_df_i = mc_encode_composite_metadata_df[mc_encode_composite_metadata_df[name_col] == name_i]
        if len(mc_encode_composite_metadata_df_i) == 0:
            ism_logger.warning(f"No motif metadata found for {name_i}, skipping.")
            continue

        name_i_safe = name_i.replace("/", ".")
        seqA = mc_encode_composite_metadata_df_i[f'{composite_ref_col}_{motif_string_col}0'].values[0]
        seqB = mc_encode_composite_metadata_df_i[f'{composite_ref_col}_{motif_string_col}1'].values[0]
        observed_spacing = mc_encode_composite_metadata_df_i[f'{composite_ref_col}_spacing'].values[0]

        # A pair of motifs can be tested in four orientations:
        # - A> B>: A, B, head-to-tail   - A> B<: head-to-head
        # - B> A>: B, A, head-to-tail   - A< B>: tail-to-tail
        input_motifs = {
            "A,B HT": [seqA, seqB],
            "B,A HT": [seqB, seqA],
            "HH": [seqA, reverse_complement(seqB)],
            "TT": [reverse_complement(seqA), seqB],
        }

        out_dir = os.path.join(args.output_dir, name_i_safe, encid_j)
        os.makedirs(out_dir, exist_ok=True)

        # A tri-composite: first its tri test, in out_dir/tri/ (own config.tsv, log and .done; errors logged there), with
        # this model's loaded folds; then, as for every composite, the di run of its core + flank pair below
        if is_tri_composite(mc_encode_composite_metadata_df_i.iloc[0]):
            run_tri_ism(args, name_i, encid_j, mc_encode_composite_metadata_df_i.iloc[0], out_dir, model_folds_for(encid_metadata_j),
                        lambda: model_seq_pairs)

        datetimenow = datetime.datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
        ism_ch2 = logging.FileHandler(os.path.join(out_dir, f'{encid_j}--{name_i_safe}--{datetimenow}.log'))
        ism_ch2.setLevel(logging.INFO)
        ism_ch2.setFormatter(logging.Formatter('%(asctime)s %(levelname)-8s %(message)s'))
        ism_logger.addHandler(ism_ch2)

        try:
            path_done = os.path.join(out_dir, ".done")
            path_config = os.path.join(out_dir, "config.tsv")

            # mean-reduced files are always written and are what everything
            # downstream reads; the full per-fold/per-sequence arrays are only
            # written under --save-all
            path_spacing_mean_hdf5 = os.path.join(out_dir, "predictions_mean.h5")
            path_solo_mean_hdf5 = os.path.join(out_dir, "predictions_solo_mean.h5")
            path_contribs_mean_hdf5 = os.path.join(out_dir, "contribs_mean.h5")
            path_contribs_mean_motif_hdf5 = os.path.join(out_dir, "contribs_mean_motif.h5")

            path_spacing_hdf5 = os.path.join(out_dir, "predictions.h5")
            path_solo_hdf5 = os.path.join(out_dir, "predictions_solo.h5")
            path_contribs_all_hdf5 = os.path.join(out_dir, "contribs.h5")

            path_spacing_df = os.path.join(out_dir, "summarized_effects_per_spacing.tsv")
            path_solo_df = os.path.join(out_dir, "summarized_effects_solo.tsv")
            path_results_df = os.path.join(out_dir, "results.tsv")

            config_df = pd.DataFrame({
                "motif_name": [name_i],
                "ENCID": [encid_j],
                "n_spaces": [args.n_spaces],
                "seqA": [seqA],
                "seqB": [seqB],
                "observed_spacing": [observed_spacing],
                "max_overlap_fraction": [args.max_overlap_fraction],
            })
            for key, motif in input_motifs.items():
                config_df[key] = [f"{motif[0]}_{motif[1]}"]

            # spacing_offset converts a true (possibly negative) spacing value into
            # its position along the swept spacing axis, for indexing into predictions
            spacing_offsets = {key: spacing_offset_for(motifs, args.max_overlap_fraction) for key, motifs in input_motifs.items()}

            # A saved run (finished, or the saved files of an unfinished one) is reused only if its config.tsv has
            # this run's inputs; else its outputs are removed (only this directory's links) and every step recomputed
            same_inputs = saved_config_matches(path_config, config_df, input_motifs, args.max_overlap_fraction)
            saved_outputs = [
                path_done, path_spacing_mean_hdf5, path_spacing_df, path_solo_mean_hdf5, path_solo_df,
                path_contribs_mean_hdf5, path_contribs_mean_motif_hdf5, path_results_df, os.path.join(out_dir, "Z_scores.tsv"),
                path_spacing_hdf5, path_solo_hdf5, path_contribs_all_hdf5,
            ]
            if not same_inputs and any(os.path.exists(path) for path in saved_outputs):
                ism_logger.info(f"{name_i} ({encid_j}): the saved run has other inputs or no readable config.tsv, recomputing every step")
                for path in saved_outputs:
                    if os.path.exists(path):
                        os.remove(path)
            elif (args.skip_done or not args.overwrite_all) and os.path.exists(path_done):
                ism_logger.info(f"{name_i} ({encid_j}) already done, skipping")
                ism_logger.removeHandler(ism_ch2)
                continue
            overwrite = args.overwrite_all or not same_inputs

            # a rerun over a finished run (--overwrite-all) drops its .done first: a rerun stopped midway is not done
            if os.path.exists(path_done):
                os.remove(path_done)

            # config.tsv records the inputs of the files saved from here on
            write_tsv(config_df, path_config)

            ism_logger.info(f"{name_i} ({encid_j}): seqA={seqA}, seqB={seqB}, observed spacing={observed_spacing}")

            # Spacing ISM ----------------------------------------------------
            spacing_recomputed = overwrite or not (os.path.exists(path_spacing_mean_hdf5) and os.path.exists(path_spacing_df))
            if not spacing_recomputed:
                spacing_dfs = pd.read_csv(path_spacing_df, sep="\t")
                saved_spacings = {key: spacing_dfs.loc[spacing_dfs.key == key, "spacing"].tolist() for key in input_motifs}
                if saved_spacings != {key: list(range(offset, offset + args.n_spaces)) for key, offset in spacing_offsets.items()}:
                    # config.tsv said the same sweep, but the saved arrays index other spacings
                    ism_logger.info("\tThe saved spacing ISM swept other spacings (--n-spaces, --max-overlap-fraction), rerunning it")
                    spacing_recomputed = True

            if not spacing_recomputed:
                ism_logger.info("\tLoading precomputed spacing ISM...")
                spacing_reduced = fold_summarize_profiles(load_nested_h5(path_spacing_mean_hdf5))
                spacing_preds = None
                problems, _ = check_predictions(spacing_reduced)
                if problems:
                    ism_logger.info(f"\tThe saved spacing ISM fails the sanity check ({problems[0]}), rerunning it")
                    spacing_recomputed = True
            if spacing_recomputed:
                ism_logger.info("\tRunning spacing ISM...")
                spacing_dfs, spacing_preds = [], {}
                for key, motifs in input_motifs.items():
                    ism_logger.info(f"\t\t{key}")
                    y_before, y_after, df = test_spacing_per_fold(model_seq_pairs, motifs, key, n_spaces=args.n_spaces, spacing_offset=spacing_offsets[key])
                    spacing_preds[key] = {"y_before": y_before, "y_after": y_after}
                    spacing_dfs.append(df)

                # reset index: concatenating dfs would otherwise retain each
                # df's original index, corrupting idxmax() below
                spacing_dfs = pd.concat(spacing_dfs, ignore_index=True)

                # saving is deferred until best_position is known below, since the
                # per-sequence profile is only kept at the winning spacing
                spacing_reduced = fold_summarize_profiles(reduce_pred_dict(spacing_preds))
                check_or_raise("spacing ISM", spacing_reduced)  # before anything is saved

            # profiles averaged across sequences, then summarized across folds
            profile_preds_summarized = {}
            for key in input_motifs.keys():
                profile_preds_summarized[key] = {
                    "y_before_means": spacing_reduced[key]["y_before"]["profile_foldmean"],
                    "y_before_sd": spacing_reduced[key]["y_before"]["profile_foldsd"],
                    "y_after_means": spacing_reduced[key]["y_after"]["profile_foldmean"],
                    "y_after_sd": spacing_reduced[key]["y_after"]["profile_foldsd"],
                }

            # find the spacing/orientation with the strongest cooperative effect
            max_idx = spacing_dfs.effect_mean.idxmax()
            max_row = spacing_dfs.iloc[max_idx]
            best_spacing = int(max_row.spacing)
            best_orientation = max_row.key

            best_spacing_offset = spacing_offsets[best_orientation]
            best_position = best_spacing - best_spacing_offset

            ism_logger.info(f"Best: {best_orientation} {best_spacing} bp, mean effect: {max_row['effect_mean']}")

            if spacing_preds is not None:
                # per-sequence profile at the winning spacing only: the z-scored
                # profile heatmap is the sole consumer of per-sequence profiles,
                # and it only ever looks at best_position
                spacing_reduced["_best"] = {
                    "profile_foldmean_at_best":
                        spacing_preds[best_orientation]["y_after"][0][:, :, best_position, :].mean(dim=0)
                }

                save_nested_h5(path_spacing_mean_hdf5, spacing_reduced)
                write_tsv(spacing_dfs, path_spacing_df)
                if args.save_all:
                    save_pred_dict_h5(path_spacing_hdf5, spacing_preds)

            # Solo motif ISM ---------------------------------------------------
            input_motifs_solo = {"A": seqA, "B": seqB}

            solo_loaded = False
            if not overwrite and os.path.exists(path_solo_mean_hdf5) and os.path.exists(path_solo_df):
                ism_logger.info("\tLoading precomputed solo ISM...")
                solo_reduced = fold_summarize_profiles(load_nested_h5(path_solo_mean_hdf5))
                solo_dfs = pd.read_csv(path_solo_df, sep="\t")
                problems, _ = check_predictions(solo_reduced)
                solo_loaded = not problems
                if problems:
                    ism_logger.info(f"\tThe saved solo ISM fails the sanity check ({problems[0]}), rerunning it")
            if not solo_loaded:
                ism_logger.info("\tRunning solo motif ISM...")
                solo_dfs, solo_preds = [], {}

                with torch.no_grad():
                    for key, motif in input_motifs_solo.items():
                        ism_logger.info(f"\t\t{key}")

                        y_before_list, y_after_list = [], []
                        for model, seqs in model_seq_pairs:
                            X_after_solo = substitute(seqs, motif)
                            y_before_fold = predict(model, seqs)
                            y_after_fold = predict(model, X_after_solo)
                            y_before_list.append((y_before_fold[0], y_before_fold[1]))
                            y_after_list.append((y_after_fold[0], y_after_fold[1]))
                            del X_after_solo

                        torch.cuda.empty_cache()

                        y_before = reshape_folds(y_before_list)
                        y_after = reshape_folds(y_after_list)

                        y_after_mean, y_after_sd = summarize_across_folds(mean_across_sequences(y_after[1]))
                        y_effect = y_after[1] - y_before[1]
                        y_effect_mean, y_effect_sd = summarize_across_folds(mean_across_sequences(y_effect))

                        solo_preds[key] = {"y_before": y_before, "y_after": y_after}

                        solo_dfs.append(pd.DataFrame({
                            "key": [key],
                            "counts_after_mean": y_after_mean.squeeze().tolist(),
                            "counts_after_sd": y_after_sd.squeeze().tolist(),
                            "effect_mean": y_effect_mean.squeeze().tolist(),
                            "effect_sd": y_effect_sd.squeeze().tolist(),
                        }))

                # combine independent effects of A and B on the same background (A's and B's
                # y_before are the same predictions): changes added to the background, in
                # counts for the profile, in log counts for the counts (multiplicative model)
                y_before_profile_mult = solo_preds['A']['y_before'][0]
                y_after_profile_mult = solo_preds['A']['y_after'][0] + solo_preds['B']['y_after'][0] - solo_preds['A']['y_before'][0]

                y_before_counts_mult = solo_preds['A']['y_before'][1]
                y_after_counts_mult = solo_preds['A']['y_after'][1] + solo_preds['B']['y_after'][1] - solo_preds['A']['y_before'][1]

                y_after_counts_mean, y_after_counts_sd = summarize_across_folds(mean_across_sequences(y_after_counts_mult))

                solo_preds['A + B'] = {
                    "y_before": [y_before_profile_mult, y_before_counts_mult],
                    "y_after": [y_after_profile_mult, y_after_counts_mult],
                }

                y_effect_mult = solo_preds['A']['y_after'][1] + solo_preds['B']['y_after'][1] - solo_preds['A']['y_before'][1] - solo_preds['B']['y_before'][1]
                y_effect_mult_mean, y_effect_mult_sd = summarize_across_folds(mean_across_sequences(y_effect_mult))

                solo_dfs.append(pd.DataFrame({
                    "key": ["A + B"],
                    "counts_after_mean": y_after_counts_mean.squeeze().tolist(),
                    "counts_after_sd": y_after_counts_sd.squeeze().tolist(),
                    "effect_mean": y_effect_mult_mean.squeeze().tolist(),
                    "effect_sd": y_effect_mult_sd.squeeze().tolist(),
                }))
                solo_dfs = pd.concat(solo_dfs, ignore_index=True)

                solo_reduced = fold_summarize_profiles(reduce_pred_dict(solo_preds))
                check_or_raise("solo ISM", solo_reduced)  # before it is saved

                save_nested_h5(path_solo_mean_hdf5, solo_reduced)
                write_tsv(solo_dfs, path_solo_df)
                if args.save_all:
                    save_pred_dict_h5(path_solo_hdf5, solo_preds)

            # The spacing and solo ISM predicted the same backgrounds (y_before): they must agree. If not, their
            # saved files go too (one of them is wrong), so a rerun predicts both again
            try:
                prediction_check = check_or_raise("spacing vs solo ISM", spacing_reduced, solo_reduced)
            except PredictionCheckError:
                for path in (path_spacing_mean_hdf5, path_spacing_df, path_solo_mean_hdf5, path_solo_df):
                    if os.path.exists(path):
                        os.remove(path)
                raise

            # solo profiles averaged across sequences, then summarized across folds
            solo_profile_preds_summarized = {}
            for key in solo_reduced.keys():
                solo_profile_preds_summarized[key] = {
                    "y_before_means": solo_reduced[key]["y_before"]["profile_foldmean"],
                    "y_before_sd": solo_reduced[key]["y_before"]["profile_foldsd"],
                    "y_after_means": solo_reduced[key]["y_after"]["profile_foldmean"],
                    "y_after_sd": solo_reduced[key]["y_after"]["profile_foldsd"],
                }

            # DeepLIFT/SHAP contributions at the best spacing/orientation -----
            if args.run_interpret:
                # recomputed with every step (--overwrite-all) and whenever the spacing ISM, which picks the
                # arrangement, was rerun here. A saved file records its arrangement; files without it (before
                # the attributes) are kept, as their spacing ISM was not rerun either
                best_attrs = {"best_orientation": best_orientation, "best_spacing": best_spacing}
                interpret_recomputed = overwrite or args.overwrite_interpret or spacing_recomputed or not os.path.exists(path_contribs_mean_hdf5)
                if not interpret_recomputed:
                    saved_attrs = load_h5_attrs(path_contribs_mean_hdf5)
                    if "best_orientation" in saved_attrs and (str(saved_attrs["best_orientation"]), int(saved_attrs["best_spacing"])) != (best_orientation, best_spacing):
                        ism_logger.info(f"\tThe saved deep lift shap values are at {saved_attrs['best_orientation']} {saved_attrs['best_spacing']} bp, rerunning them")
                        interpret_recomputed = True

                if not interpret_recomputed:
                    ism_logger.info("\tLoading precomputed deep lift shap values...")
                    contribs_mean = load_array_h5(path_contribs_mean_hdf5).float()
                else:
                    ism_logger.info("\tRunning deep lift shap...")
                    contributions_list = []
                    for model, seqs in model_seq_pairs:
                        X_best = multisubstitute(seqs, input_motifs[best_orientation], [best_spacing])
                        contributions_fold = deep_lift_shap(CountWrapper(model.model), X_best.float(), random_state=0, batch_size=16)
                        contributions_list.append(contributions_fold)
                    contributions = torch.stack(contributions_list, dim=0)

                    # folds averaged, sequences kept: every consumer averages over
                    # folds first, and the per-sequence heatmap needs the sequences
                    contribs_mean = contributions.mean(dim=0)

                    save_array_h5(path_contribs_mean_hdf5, contribs_mean, dtype=np.float16, attrs=best_attrs)
                    if args.save_all:
                        save_array_h5(path_contribs_all_hdf5, contributions, dtype=np.float16, attrs=best_attrs)

                    del contributions_list, contributions
                    torch.cuda.empty_cache()

                # fully collapsed mean track (was mean_contribs.h5), now derived
                contributions_mean = contribs_mean.mean(dim=0)

            # effects per sequence, mean across folds, at the best spacing/orientation.
            # y_before has no spacing axis (the baseline doesn't depend on spacing), so
            # selecting a single spacing from y_after already gives a matching shape
            # counts_foldmean is already averaged over folds, so these are the same
            # per-sequence effect vectors the full arrays produced
            y_effect_joint = (
                spacing_reduced[best_orientation]['y_after']['counts_foldmean'][:, best_position, :]
                - spacing_reduced[best_orientation]['y_before']['counts_foldmean']
            )

            y_effect_mult = (
                solo_reduced['A']['y_after']['counts_foldmean'] + solo_reduced['B']['y_after']['counts_foldmean']
                - solo_reduced['A']['y_before']['counts_foldmean'] - solo_reduced['B']['y_before']['counts_foldmean']
            )

            # Z-scores & entropy over spacings/orientations -------------------
            effects = spacing_dfs.effect_mean.values
            Z = calc_effect_Z_score(effects)
            S = calc_effect_entropy(effects)

            df_z = pd.DataFrame({"orientation": spacing_dfs.key, "spacing": spacing_dfs.spacing, "Z": Z})
            write_tsv(df_z, os.path.join(out_dir, "Z_scores.tsv"))

            # Joint-vs-independent effect comparisons, matching HDMA's 04c-plot_cooperativity_results.Rmd
            # ("hard" vs "soft" syntax classification is done downstream from these two quantities).
            sum_effect = solo_dfs.loc[solo_dfs.key == "A + B", "effect_mean"].values[0]

            # how much stronger the joint prediction is than the independent sum, at the global optimum
            joint_vs_ind_max = max_row.effect_mean - sum_effect

            # does synergy persist broadly across a medium-distance spacing window (20-150bp) at the
            # best orientation, rather than only at the single best (possibly very close-range) spacing?
            med_distance_df = spacing_dfs[(spacing_dfs.key == best_orientation) & (spacing_dfs.spacing.between(20, 150))]
            if len(med_distance_df) > 0:
                med_distance_row = med_distance_df.loc[med_distance_df.effect_mean.idxmax()]
                joint_vs_ind_med_distance = med_distance_row.effect_mean - sum_effect
            else:
                joint_vs_ind_med_distance = np.nan

            # Wilcoxon signed-rank test, H1: joint effect > sum of the independent effects, at the best arrangement.
            # That arrangement is the largest of all tested ones on these same backgrounds, so the null distribution
            # comes from sign flips of whole backgrounds that repeat the choice (utils_ism_stats.py); the textbook
            # one assumes the arrangement fixed in advance and gives too small p-values (joint_vs_sum_p_value_naive)
            excess, excess_columns = excess_matrix(spacing_reduced, solo_reduced, list(input_motifs.keys()))
            cooperativity_test = wilcoxon_selection_adjusted(
                excess, excess_columns.index((best_orientation, best_position)), n_flips=args.n_flips)
            results_dict = {
                "motif_name": name_i,
                "ENCID": encid_j,
                # NOTE: seq1/seq2 are ordered per the best arrangement, which may not equal seqA/seqB
                "seq1": input_motifs[best_orientation][0],
                "seq2": input_motifs[best_orientation][1],
                "seq1_palindrome": is_palindrome(input_motifs[best_orientation][0]),
                "seq2_palindrome": is_palindrome(input_motifs[best_orientation][1]),
                "best_orientation": best_orientation,
                "best_spacing": best_spacing,
                "best_seq": (
                    f"{input_motifs[best_orientation][0]}{'N' * best_spacing}{input_motifs[best_orientation][1]}"
                    if best_spacing >= 0 else
                    f"{input_motifs[best_orientation][0]}{input_motifs[best_orientation][1][-best_spacing:]}"
                ),
                "joint_effect": max_row.effect_mean,
                "joint_vs_ind_max": joint_vs_ind_max,
                "joint_vs_ind_med_distance": joint_vs_ind_med_distance,
                "joint_vs_sum_p_value": cooperativity_test["p_value"],
                "joint_vs_sum_p_value_naive": cooperativity_test["p_value_naive"],
                "joint_vs_sum_p_value_method": P_VALUE_METHOD,
                "joint_vs_sum_n_flips": cooperativity_test["n_flips"],
                "max_Z": Z.max(),
                "entropy": S,
                # the sanity check of the predictions (check_predictions): largest |log counts|, and how much the
                # repeated predictions of the backgrounds differ (spacing ISM orientations and solo ISM)
                "max_abs_log_counts": prediction_check["max_abs_log_counts"],
                "baseline_spread": prediction_check["baseline_spread"],
            }
            results_dict["dist_centers"] = len(input_motifs[best_orientation][0]) / 2 + best_spacing + len(input_motifs[best_orientation][1]) / 2

            ism_logger.info(results_dict)
            results = pd.DataFrame([results_dict])  # one row (every value is a scalar)

            # save outputs -----------------------------------------------------
            write_tsv(results, path_results_df)

            # plots --------------------------------------------------------------
            ism_logger.info("\tBeginning plotting...")

            # sum over the strand/task axis (e.g. +/- strand bpnet profiles) rather than
            # squeeze, since squeeze(1) is a no-op whenever that axis has size > 1
            spacing_preds_mean_across_folds = spacing_reduced["_best"]["profile_foldmean_at_best"].sum(1)

            # z-score the predicted profile per background sequence
            spacing_preds_mean_across_folds_z = []
            for k in range(spacing_preds_mean_across_folds.shape[0]):
                spacing_preds_mean_across_folds_z.append(
                    (spacing_preds_mean_across_folds[k] - spacing_preds_mean_across_folds[k].mean(0)) / spacing_preds_mean_across_folds[k].std(0)
                )
            spacing_preds_mean_across_folds_z = torch.stack(spacing_preds_mean_across_folds_z)

            with rasterized_plot_data():
                plot_effect_zscores(df_z, input_motifs, fig_path=os.path.join(out_dir, "Z_scores_dotplot.pdf"))
            plot_effect_spacing(spacing_dfs, input_motifs, fig_path=os.path.join(out_dir, "effect_spacing.pdf"), n_spaces=args.n_spaces)
            plot_effect_spacing_lines(spacing_dfs, solo_dfs, name_i, fig_path=os.path.join(out_dir, "effect_spacing_lines.pdf"))
            plot_effect_solo(solo_dfs, best_orientation, best_spacing, fig_path=os.path.join(out_dir, "effect_solo.pdf"))
            # profiles are predicted counts per bp, whose absolute scale varies by orders of
            # magnitude across models (BPNet TF ChIP over nonpeak background sits far below
            # ChromBPNet ATAC), so let each figure auto-scale to one clean tick above its own
            # largest displayed value rather than pinning a model-dependent floor
            with rasterized_plot_data():
                plot_profiles_spacing(profile_preds_summarized, input_motifs, fig_path=os.path.join(out_dir, "profiles_per_spacing.pdf"), spacing_offsets=spacing_offsets, y_max_sig_figs=1)
            with rasterized_plot_data():
                plot_profiles_solo(solo_profile_preds_summarized, profile_preds_summarized, best_orientation, best_spacing, fig_path=os.path.join(out_dir, "profiles_solo.pdf"), spacing_offset=best_spacing_offset, y_max_sig_figs=1)

            # windows for highlighting the two motifs, 0-based [start, end) in the 2114 bp input window, where
            # multisubstitute put them (motif 2's full length: for a negative spacing it overlaps motif 1)
            coords = {
                "zoom_start": MIDPOINT - 50,
                "zoom_end": MIDPOINT + 50,
                **motif_coords(len(input_motifs[best_orientation][0]), len(input_motifs[best_orientation][1]), best_spacing),
            }

            if args.run_interpret:
                # the contribution matrix actually drawn as the logo (third row) of
                # contributions_mean.pdf: fold- and sequence-averaged scores over the
                # +/-50 bp zoom window, at the best orientation/spacing. Saved with the
                # motif coordinates so the matrix can be interpreted standalone.
                save_array_h5(
                    path_contribs_mean_motif_hdf5,
                    contributions_mean[:, coords['zoom_start']:coords['zoom_end']],
                    attrs={
                        "best_orientation": best_orientation,
                        "best_spacing": best_spacing,
                        "seqA": input_motifs[best_orientation][0],
                        "seqB": input_motifs[best_orientation][1],
                        # inserted-motif bounds, 0-based [start, end) relative to the start of this matrix
                        "start_A": coords['start_A'] - coords['zoom_start'],
                        "end_A": coords['end_A'] - coords['zoom_start'],
                        "start_B": coords['start_B'] - coords['zoom_start'],
                        "end_B": coords['end_B'] - coords['zoom_start'],
                        # and the window this was sliced from, in the 2114 bp input frame
                        "zoom_start": coords['zoom_start'],
                        "zoom_end": coords['zoom_end'],
                    },
                )

                plot_mean_contributions(profile_preds_summarized, contributions_mean, coords, input_motifs, best_spacing, best_orientation,
                    fig_path=os.path.join(out_dir, "contributions_mean.pdf"), spacing_offset=best_spacing_offset)

                contribs_sum_mean_across_folds = contribs_mean.sum(1)
                with rasterized_plot_data():
                    plot_contributions_heatmap(contribs_sum_mean_across_folds, coords, best_orientation, best_spacing, fig_path=os.path.join(out_dir, "contributions_heatmap.pdf"))

            with rasterized_plot_data():
                plot_profile_heatmap_z(spacing_preds_mean_across_folds_z, coords, best_orientation, best_spacing, fig_path=os.path.join(out_dir, "profile_heatmap.pdf"))

            df_pred_effect = pd.DataFrame({
                "example": np.arange(y_effect_joint.shape[0]),
                "Joint": y_effect_joint.squeeze(),
                "A + B": y_effect_mult.squeeze(),
                "A": (solo_reduced['A']['y_after']['counts_foldmean'] - solo_reduced['A']['y_before']['counts_foldmean']).squeeze(),
                "B": (solo_reduced['B']['y_after']['counts_foldmean'] - solo_reduced['B']['y_before']['counts_foldmean']).squeeze(),
            })
            plot_effect_boxplot(df_pred_effect, best_orientation, best_spacing, fig_path=os.path.join(out_dir, "effect_boxplot.pdf"))

            plt.close("all")

            open(path_done, 'a').close()
            ism_logger.info(f"\tDone with {name_i} in {encid_j}.")
            ism_logger.removeHandler(ism_ch2)

        except PredictionCheckError as e:
            # this GPU may corrupt every prediction: the model's remaining motifs are left for a rerun elsewhere
            ism_logger.error(f"Error processing {name_i} in {encid_j}: {e}")
            ism_logger.removeHandler(ism_ch2)
            raise

        except Exception as e:
            ism_logger.error(f"Error processing {name_i} in {encid_j}: {e}")
            ism_logger.removeHandler(ism_ch2)
            continue

        finally:
            torch.cuda.empty_cache()
            gc.collect()

    del model_seq_pairs
    torch.cuda.empty_cache()
    gc.collect()


#### MAIN -----------------------------------------------------------------------
if __name__ == "__main__":
    args = setup_parser()

    torch.manual_seed(args.seed)
    ism_logger.info(f"GPU available: {torch.cuda.is_available()}")
    genome_fa = Fasta(args.genome_fa)

    ## ISM Cooperativity
    # Load MotifCompendium: ENCODE composite (per motif)
    mc_encode_composite_metadata_df = pd.read_csv(args.motif_metadata, sep="\t", header=0)

    # Load MotifCompendium: ENCODE composite (per model). One row per model (ID),
    # with name_col holding a comma-separated aggregation of every motif name that
    # model should run.
    mc_encode_composite_metadata_model_df = pd.read_csv(args.run_metadata, sep="\t", header=0)

    # Load ENCID metadata
    encid_metadata_df = pd.read_csv(args.model_metadata, sep="\t", header=0)

    model_idxs = args.model_idx if args.model_idx else range(len(mc_encode_composite_metadata_model_df))
    failed_model_idxs = []
    for model_idx in model_idxs:
        # one model that cannot be run (e.g. a missing or corrupt model file) does not stop the others
        try:
            run_composite_ism_model(args, model_idx, mc_encode_composite_metadata_df, mc_encode_composite_metadata_model_df,
                                    encid_metadata_df, genome_fa)
        except PredictionCheckError as e:
            ism_logger.error(f"Stopping on {HOST} after {e.__class__.__name__} in model index {model_idx}; "
                             "remaining models are left unfinished for a rerun elsewhere")
            sys.exit(4)
        except Exception:
            ism_logger.exception(f"Error processing model index {model_idx}, continuing with the next model")
            failed_model_idxs.append(model_idx)
        finally:
            torch.cuda.empty_cache()
            gc.collect()

    print(f"Completed ISM cooperativity: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if failed_model_idxs:
        ism_logger.error(f"{len(failed_model_idxs)} of {len(model_idxs)} models failed (model indexes {failed_model_idxs}), see the errors above")
        sys.exit(1)
