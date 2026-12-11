#!/usr/bin/env python3
"""
Recompute the cooperativity p-values of finished ISM runs with the selection-adjusted Wilcoxon test
(utils_ism_stats.py), from the mean-reduced predictions each run saved (predictions_mean.h5,
predictions_solo_mean.h5, summarized_effects_per_spacing.tsv): no model is run.

Each run's results.tsv gets joint_vs_sum_p_value = the adjusted p-value, joint_vs_sum_p_value_naive = the earlier one
(the field as it was), joint_vs_sum_p_value_method and joint_vs_sum_n_flips; every other field is kept as written. The
new results.tsv is written to a temporary file and renamed over the old one, so a hard link it shares with another
run directory (reused ISM runs) is split and only this --ism-dir's copy changes.

    python pipeline_encode_composite_ism_pvalues.py --ism-dir <run>/encode/ism [--processes 16] [--n-flips 10000]
        [--overwrite] [--dry-run] [--summary <tsv>]

Runs already recomputed (joint_vs_sum_p_value_method present) are skipped unless --overwrite. A tri-composite's tri
test (<motif>/<ID>/tri/, pipeline_encode_composite_ism.py run_tri_ism) is never read: it is written with its final
p-value (joint_vs_sum_p_value_method signflip_fixed_iut) and has no sweep to recompute it from. --summary (default
<ism-dir>/../export/motifcompendium_encodecluster_composite_ism_pvalues.tsv): per run the earlier and the adjusted
p-value, and checks (the stored best arrangement is the largest mean saved effect; the earlier p-value recomputed).
"""
import argparse
import importlib.util
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per process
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


utils_ism_stats = _load_sibling("utils_ism_stats", "utils_ism_stats.py")
from utils_ism_stats import P_VALUE_METHOD, N_FLIPS, excess_matrix, wilcoxon_selection_adjusted

NEW_COLUMNS = ["joint_vs_sum_p_value_naive", "joint_vs_sum_p_value_method", "joint_vs_sum_n_flips"]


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


def recompute(task):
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
        if "joint_vs_sum_p_value_method" in results.columns and not overwrite:
            out["status"] = "skipped (already recomputed)"
            return out
        row = results.iloc[0]
        spacing, solo, keys, spacings = load_reduced(run)
        excess, columns = excess_matrix(spacing, solo, keys)
        best_key, best_spacing = row["best_orientation"], int(row["best_spacing"])
        best = columns.index((best_key, spacings[best_key].index(best_spacing)))
        test = wilcoxon_selection_adjusted(excess, best, n_flips=n_flips)
        naive = row["joint_vs_sum_p_value_naive"] if "joint_vs_sum_p_value_naive" in results.columns else row["joint_vs_sum_p_value"]
        out.update({
            "motif_name": row["motif_name"], "ENCID": row["ENCID"],
            "p_value_naive": float(naive), "p_value_naive_recomputed": test["p_value_naive"], "p_value": test["p_value"],
            "best_is_column_max": bool(np.argmax(excess.mean(axis=0)) == best),
        })
        new = results.copy()
        new["joint_vs_sum_p_value"] = repr(float(test["p_value"]))
        new["joint_vs_sum_p_value_naive"] = naive
        new["joint_vs_sum_p_value_method"] = P_VALUE_METHOD
        new["joint_vs_sum_n_flips"] = str(test["n_flips"])
        if not dry_run:
            tmp = path + ".tmp"
            new.to_csv(tmp, sep="\t", index=False)
            os.chmod(tmp, os.stat(path).st_mode & 0o7777)
            os.replace(tmp, path)  # a new inode: a hard link to another run directory keeps the old file
        out["status"] = "dry run" if dry_run else "recomputed"
    except Exception as error:
        out["status"] = f"error: {type(error).__name__}: {error}"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ism-dir", required=True, help="The ISM runs (<run>/encode/ism)")
    parser.add_argument("--processes", type=int, default=16)
    parser.add_argument("--n-flips", type=int, default=N_FLIPS, help=f"Sign flips per test (default {N_FLIPS})")
    parser.add_argument("--overwrite", action="store_true", help="Recompute runs that already have the adjusted p-value")
    parser.add_argument("--dry-run", action="store_true", help="Compute and summarize, write no results.tsv")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N runs (a test)")
    parser.add_argument("--summary", default=None, help="Per-run summary TSV (default: <ism-dir>/../export/"
                        "motifcompendium_encodecluster_composite_ism_pvalues.tsv)")
    args = parser.parse_args()

    ism_dir = os.path.abspath(args.ism_dir)
    runs = find_runs(ism_dir)[: args.limit]
    print(f"{len(runs)} finished ISM runs in {ism_dir}; {args.n_flips} sign flips per test"
          f"{' (dry run)' if args.dry_run else ''}", flush=True)
    start = time.time()
    rows = []
    with ProcessPoolExecutor(args.processes) as pool:
        tasks = [(run, args.n_flips, args.overwrite, args.dry_run) for run in runs]
        for i, row in enumerate(pool.map(recompute, tasks, chunksize=16), 1):
            rows.append(row)
            if i % 1000 == 0 or i == len(runs):
                print(f"  {i}/{len(runs)} ({time.time() - start:.0f} s)", flush=True)
    summary = pd.DataFrame(rows)
    summary_path = args.summary or os.path.join(os.path.dirname(ism_dir), "export", "motifcompendium_encodecluster_composite_ism_pvalues.tsv")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    summary.to_csv(summary_path, sep="\t", index=False)

    print(summary["status"].value_counts().to_string())
    done = summary[summary["status"].isin(["recomputed", "dry run"])]
    if len(done):
        mismatch = ~np.isclose(done["p_value_naive"], done["p_value_naive_recomputed"], rtol=1e-3, atol=1e-300)
        print(f"earlier p-value reproduced: {len(done) - int(mismatch.sum())} of {len(done)}; stored best arrangement = "
              f"largest mean saved effect: {int(done['best_is_column_max'].sum())} of {len(done)}")
        for threshold in (1e-3, 1e-2, 5e-2):
            print(f"  p < {threshold:g}: earlier {int((done['p_value_naive'] < threshold).sum())}, "
                  f"adjusted {int((done['p_value'] < threshold).sum())}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
