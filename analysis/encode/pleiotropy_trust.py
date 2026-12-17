#!/usr/bin/env python3
"""
The trust whitelist of the pleiotropy analysis: per (cCRE, model), whether the model predicted the observed signal there
well enough for its attributions to be trusted, per head, packed as the bit matrix pleiotropy_categorize.py and
pleiotropy_render.py take (--whitelist-dir). A port of Pooja's build_trust_whitelist.py and
build_whitelist_bitmatrix.py.

Per model, on its predicted=<variant> (raw: bias included, the prediction matched to the observed signal) metrics: rows
with pred_sum > --max-pred-sum (overflow) are dropped; signal = obs_sum >= --min-obs-sum (50);
  profile_pass = signal and jsd <= --max-jsd (0.5)
  counts_pass  = signal and |z(log pred counts) - z(log obs counts)| <= --max-counts-z-err (0.75), z per model over the
                 rows with obs_sum >= --counts-std-floor (10)  (--counts-metric z; abs: |log1p pred - log1p obs| <=
                 --max-counts-err; both: both)
Models in --exclude-file are skipped (her ChromBPNet run: 9 overflowing + 11 replicate-issue models; ProCapNet: none).

Inputs:
  --dataset  per-model prediction-error parquets <dataset>/predicted=<variant>/<EXP>.parquet with columns ccre_id,
             obs_sum, jsd, counts_log_obs, counts_log_pred, counts_log_abs_err, pred_sum (her
             compute_prediction_error[_procap].py over observed and predicted bigWigs; not in this repository)
  or --from-whitelist  an existing whitelist directory (<EXP>.parquet with ccre_id, profile_pass, counts_pass): only
             pack it
Outputs (--output-dir):
  trust_whitelist/<EXP>.parquet   rows passing >= 1 head: ccre_id, obs_sum, jsd, counts_log_abs_err, counts_z_abs_err,
                                  profile_pass, counts_pass (zstd; thresholds in the schema metadata)
  trust_whitelist_summary.tsv     per model: n_total, n_signal, n_profile_pass, n_counts_pass, n_either,
                                  n_artifact_dropped, counts_pearson
  trust_bitmatrix/                experiments.txt (column order), ccre_index.npy (sorted cCRE ids, row order),
                                  profile_bits.npy, counts_bits.npy (np.packbits over the experiments), meta.json

  python pleiotropy_trust.py --dataset <prediction_error>/dataset --output-dir <dir> [--exclude-file exclude_models.txt]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def build_whitelist(args, outdir: str, summary_path: str) -> None:
    """build_trust_whitelist.py: one parquet per model + the summary TSV."""
    exclude = set()
    if args.exclude_file and os.path.exists(args.exclude_file):
        exclude = {line.strip() for line in open(args.exclude_file) if line.strip()}
    vdir = os.path.join(args.dataset, f"predicted={args.variant}")
    files = sorted(glob.glob(os.path.join(vdir, "*.parquet")))
    if not files:
        sys.exit(f"no parquet files under {vdir}")
    os.makedirs(outdir, exist_ok=True)

    cols = ["ccre_id", "obs_sum", "jsd", "counts_log_obs", "counts_log_pred", "counts_log_abs_err", "pred_sum"]
    tot = dict(models=0, rows=0, signal=0, profile=0, counts=0, either=0, skipped=len(exclude))
    processed = 0
    with open(summary_path, "w") as sm:
        sm.write("experiment\tn_total\tn_signal\tn_profile_pass\tn_counts_pass\tn_either\tn_artifact_dropped\t"
                 "counts_pearson\n")
        for f in files:
            exp = os.path.basename(f)[:-len(".parquet")]
            if exp in exclude:
                continue
            t = pq.read_table(f, columns=cols)
            ccre = t.column("ccre_id").to_numpy(zero_copy_only=False)
            obs = t.column("obs_sum").to_numpy()
            jsd = t.column("jsd").to_numpy()
            clo = t.column("counts_log_obs").to_numpy()
            clp = t.column("counts_log_pred").to_numpy()
            cerr = t.column("counts_log_abs_err").to_numpy()
            psum = t.column("pred_sum").to_numpy()

            ok = psum <= args.max_pred_sum  # drop overflow rows
            n_art = int((~ok).sum())
            sig = ok & (obs >= args.min_obs_sum)

            # per-model standardisation of the log counts over a stable signal set (removes a global calibration
            # offset: a Pearson-style counts error)
            std_set = ok & (obs >= args.counts_std_floor)
            czerr = np.full(obs.shape, np.inf)
            cpearson = float("nan")
            if std_set.sum() >= 2:
                mo, so = clo[std_set].mean(), clo[std_set].std()
                mp, sp = clp[std_set].mean(), clp[std_set].std()
                if so > 0 and sp > 0:
                    czerr = np.abs((clp - mp) / sp - (clo - mo) / so)
                    cpearson = float(np.corrcoef(clo[std_set], clp[std_set])[0, 1])

            gate_abs = np.isfinite(cerr) & (cerr <= args.max_counts_err)
            gate_z = np.isfinite(czerr) & (czerr <= args.max_counts_z_err)
            if args.counts_metric == "abs":
                counts_gate = gate_abs
            elif args.counts_metric == "both":
                counts_gate = gate_abs & gate_z
            else:  # "z" (default)
                counts_gate = gate_z

            profile_pass = sig & np.isfinite(jsd) & (jsd <= args.max_jsd)
            counts_pass = sig & counts_gate
            keep = profile_pass | counts_pass

            out = pa.table({
                "ccre_id": pa.array(ccre[keep], pa.string()),
                "obs_sum": pa.array(obs[keep], pa.float64()),
                "jsd": pa.array(jsd[keep], pa.float64()),
                "counts_log_abs_err": pa.array(cerr[keep], pa.float64()),
                "counts_z_abs_err": pa.array(czerr[keep], pa.float64()),
                "profile_pass": pa.array(profile_pass[keep], pa.bool_()),
                "counts_pass": pa.array(counts_pass[keep], pa.bool_()),
            }).replace_schema_metadata({
                b"experiment": exp.encode(),
                b"variant": args.variant.encode(),
                b"min_obs_sum": str(args.min_obs_sum).encode(),
                b"max_jsd": str(args.max_jsd).encode(),
                b"counts_metric": args.counts_metric.encode(),
                b"max_counts_z_err": str(args.max_counts_z_err).encode(),
                b"max_counts_err": str(args.max_counts_err).encode(),
                b"counts_pearson": str(cpearson).encode(),
            })
            pq.write_table(out, os.path.join(outdir, f"{exp}.parquet"), compression="zstd")

            n_sig, n_p, n_c, n_e = int(sig.sum()), int(profile_pass.sum()), int(counts_pass.sum()), int(keep.sum())
            sm.write(f"{exp}\t{len(obs)}\t{n_sig}\t{n_p}\t{n_c}\t{n_e}\t{n_art}\t{cpearson:.4f}\n")
            tot["models"] += 1
            tot["rows"] += len(obs)
            tot["signal"] += n_sig
            tot["profile"] += n_p
            tot["counts"] += n_c
            tot["either"] += n_e
            processed += 1
            if args.limit and processed >= args.limit:
                break

    print(f"models processed: {tot['models']} (excluded {tot['skipped']})")
    print(f"total (cCRE,model) rows scanned: {tot['rows']:,}")
    cg = (f"z_err<={args.max_counts_z_err:g}" if args.counts_metric == "z"
          else f"abs<={args.max_counts_err:g}" if args.counts_metric == "abs"
          else f"z<={args.max_counts_z_err:g} & abs<={args.max_counts_err:g}")
    print(f"  with signal (obs>={args.min_obs_sum:g}):   {tot['signal']:,}")
    print(f"  profile_pass (jsd<={args.max_jsd:g}):       {tot['profile']:,}")
    print(f"  counts_pass  ({cg}): {tot['counts']:,}")
    print(f"  kept (pass >=1 head):                 {tot['either']:,}")
    print(f"whitelist -> {outdir}/<EXP>.parquet ; summary -> {summary_path}")


def build_bitmatrix(whitelist_dir: str, out_dir: str) -> None:
    """build_whitelist_bitmatrix.py: (n_ccre, n_exp) trust masks per head, bit-packed along the experiments."""
    files = sorted(glob.glob(os.path.join(whitelist_dir, "*.parquet")))
    if not files:
        raise SystemExit(f"no whitelist parquets under {whitelist_dir}")
    experiments = [os.path.basename(f)[:-len(".parquet")] for f in files]
    exp_col = {e: i for i, e in enumerate(experiments)}
    n_exp = len(experiments)
    os.makedirs(out_dir, exist_ok=True)

    # pass 1: the cCREs with >= 1 kept row
    ccre_set = set()
    for f in files:
        ids = pq.read_table(f, columns=["ccre_id"]).column("ccre_id").to_numpy(zero_copy_only=False)
        ccre_set.update(ids.tolist())
    ccre_sorted = np.array(sorted(ccre_set))
    n_ccre = len(ccre_sorted)
    row_of = {c: i for i, c in enumerate(ccre_sorted.tolist())}
    print(f"{n_ccre:,} unique cCREs x {n_exp} experiments")

    # pass 2: the per-head masks
    prof = np.zeros((n_ccre, n_exp), dtype=bool)
    cnts = np.zeros((n_ccre, n_exp), dtype=bool)
    n_prof = n_cnts = 0
    for f, e in zip(files, experiments):
        col = exp_col[e]
        t = pq.read_table(f, columns=["ccre_id", "profile_pass", "counts_pass"])
        ids = t.column("ccre_id").to_numpy(zero_copy_only=False)
        pp = t.column("profile_pass").to_numpy(zero_copy_only=False)
        cp = t.column("counts_pass").to_numpy(zero_copy_only=False)
        rows = np.fromiter((row_of[c] for c in ids.tolist()), dtype=np.int64, count=len(ids))
        prof[rows[pp], col] = True
        cnts[rows[cp], col] = True
        n_prof += int(pp.sum())
        n_cnts += int(cp.sum())

    np.save(os.path.join(out_dir, "ccre_index.npy"), ccre_sorted)
    with open(os.path.join(out_dir, "experiments.txt"), "w") as fh:
        fh.write("\n".join(experiments) + "\n")
    np.save(os.path.join(out_dir, "profile_bits.npy"), np.packbits(prof, axis=1))
    np.save(os.path.join(out_dir, "counts_bits.npy"), np.packbits(cnts, axis=1))
    meta = dict(n_ccre=n_ccre, n_exp=n_exp, profile_true=n_prof, counts_true=n_cnts,
                whitelist_dir=os.path.abspath(whitelist_dir))
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"profile pairs={n_prof:,} counts pairs={n_cnts:,} -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="Prediction-error dataset dir (predicted=<variant>/<EXP>.parquet)")
    source.add_argument("--from-whitelist", help="An existing whitelist dir: only build the bit matrix")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--variant", default="raw", choices=["raw", "bias_corrected"])
    parser.add_argument("--exclude-file", help="Models to skip, one per line")
    parser.add_argument("--min-obs-sum", type=float, default=50.0)
    parser.add_argument("--max-jsd", type=float, default=0.5)
    parser.add_argument("--counts-metric", choices=["z", "abs", "both"], default="z",
                        help="Counts gate: z = per-model standardised log-counts error, abs = |log1p diff|, both")
    parser.add_argument("--max-counts-z-err", type=float, default=0.75, help="|z_pred - z_obs| threshold")
    parser.add_argument("--max-counts-err", type=float, default=0.69, help="|log1p(pred) - log1p(obs)| threshold")
    parser.add_argument("--counts-std-floor", type=float, default=10.0,
                        help="obs_sum floor of the rows the per-model counts standardisation is fitted on")
    parser.add_argument("--max-pred-sum", type=float, default=1e6, help="Drop non-physical overflow rows")
    parser.add_argument("--limit", type=int, default=0, help="At most N models (smoke tests)")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    whitelist_dir = args.from_whitelist
    if args.dataset:
        whitelist_dir = os.path.join(args.output_dir, "trust_whitelist")
        build_whitelist(args, whitelist_dir, os.path.join(args.output_dir, "trust_whitelist_summary.tsv"))
    build_bitmatrix(whitelist_dir, os.path.join(args.output_dir, "trust_bitmatrix"))


if __name__ == "__main__":
    main()
