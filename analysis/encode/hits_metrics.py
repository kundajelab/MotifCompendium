#!/usr/bin/env python3
"""
Per-peak motif-hit metrics of the ENCODE models (TF ChIP-seq, DNase-seq, ATAC-seq, PRO-cap) and of all of them combined,
by the categories of an ENCODE MotifCompendium run's motif index: cleaned up from vir's
manuscripts/atlas_flagship/scripts/encode_flagship_analysis/hits_metrics/*_v23.py (what changed and why:
motifcompendium/encode/src/analysis/hits_metrics/README.md, of which this is hits_metrics.py and hits_metrics_plots.py
in one script).

    python hits_metrics.py tables   --run-dir <run> [--assays ...] [--processes N]   per-hit tables (needs pyBigWig; done
                                                                                     ones kept)
    python hits_metrics.py validate --run-dir <run>                                  the tables' signed sums against vir's
    python hits_metrics.py metrics  --run-dir <run> [--processes N]                  per-experiment stats, pooled histograms
    python hits_metrics.py plots    --run-dir <run> [--contribution abs|signed]      figures

Outputs (--out-dir, by default <run-dir>/analysis/hits_metrics): tables/, metrics/, figures/.

1. tables: per experiment (counts head), from its hits (--hits run: the run's hits stage's copies,
   <run>/encode/export/hits_indexed/<ENCID>.counts.hits.indexed.bed.gz; finemo: the FiNeMo files they were copied from,
   raw/finemo_paths_*_counts.tsv), the peaks they were called in and its counts-head contribution bigWig, as the hits_with_shap_scores files were made (vir/tfatlas/hits/.../calculate_distance_shaps.sh,
   cmyun/sherlock/runs/chromatlas/finemo/summary/finemo_summary_260505.sh): hits overlapping by >= 5 bp merged into one
   row (names comma-joined); each row assigned to the peak summit nearest its midpoint; distance = |midpoint - summit|;
   SHAP summed over the row's bases and over the summit's 2114-bp window, both signed (as those files) and absolute.
2. metrics: each row's category from the motif index (TF: cognate = direct; non-cognate = indirect, validated or
   unvalidated, if not cognate; passed = either; failed = neither. Other assays: passed = direct, indirect, validated or
   unvalidated; failed = neither); per experiment and category: the fraction of peaks with such a row (and with none),
   the per-peak minimum distance, rows per peak, and four contribution ratios (per motif: row / window; total: all rows
   of the peak / window; cat_total: the category's rows / window; cat_share: the category's rows / all rows).
3. plots: per assay and combined, and the two composite figures (figure3.pdf, supplementary_figure7.pdf).
"""
import argparse
import glob
import gzip
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

DEFAULT_FONT = "/oak/stanford/groups/akundaje/cmyun/visualization/font/arial.ttf"
CHROM_IDS = "/oak/stanford/groups/akundaje/cmyun/sherlock/ids/chromatlas/finemo/finemo_summary.txt"  # col 11: counts bigWig
TF_BIGWIG = "/oak/stanford/groups/akundaje/vir/tfatlas/shap/release_run_1/meanshap/{encid}/counts_mean_shap_scores.bw"
PROCAP_BIGWIG = "/oak/stanford/groups/akundaje/ayhe/procap-atlas/attributions/bpnet/bigwigs/{encid}_count.bigWig"

ASSAYS = ["ChIP", "DNASE", "ATAC", "PROCAP"]
ASSAY_LABEL = {"ChIP": "TF ChIP-seq", "DNASE": "DNase-seq", "ATAC": "ATAC-seq", "PROCAP": "PRO-cap", "combined": "combined"}
WINDOW_HALF = 1057          # the 2114-bp hit-calling / contribution window, summit +/- 1057
MERGE_MIN_OVERLAP = 5       # bedtools merge -d -5
PASSED_TYPES = {"direct", "indirect", "validated", "unvalidated"}
NON_COGNATE_TYPES = {"indirect", "validated", "unvalidated"}
CATEGORIES = {"ChIP": ["passed", "cognate", "non_cognate", "failed"]}
CATEGORIES_DEFAULT = ["passed", "failed"]
DBINS = np.r_[np.arange(0, WINDOW_HALF + 2), np.inf]   # 1-bp distance bins 0..1057, then > 1057 (the last bin)
NBINS = np.r_[np.arange(0, 102), np.inf]                # rows per peak 0..100, then > 100 (the last bin)
CBINS = np.linspace(0, 1, 1001)                         # contribution 0..1 by 0.001 (> 1: counted at 1, and apart)
COLORS = {"passed": "#8a5fa8", "cognate": "#6f0429", "non_cognate": "#418890", "failed": "#648d3d", "no_motif": "#9e9e9e"}
STATUS_OK = "ok"
STATUS_NO_SHAP = "ok: no SHAP sums (bigWig not readable)"
TABLE_COLS = ["chrom", "start", "end", "name", "strand", "summit", "distance",
              "motif_shap", "motif_shap_abs", "window_shap", "window_shap_abs"]


HITS_INDEXED = "{hits_dir}/{encid}.counts.hits.indexed.bed.gz"  # the hits stage's copy: FiNeMo's hits, indexed
HITS_INDEXED_NAME_COL = 12  # its pattern's full name (pos_patterns.<model>_pattern_N); FiNeMo's own files: col 3


#### EXPERIMENTS --------------------------------------------------------------------------------
def experiments(run_dir, hits_source="finemo", hits_dir=None):
    """Every counts-head model of the run: its assay, hits (the run's copies, hits_source "run", else FiNeMo's), peaks
    and counts-head contribution bigWig."""
    chrom_bigwigs = {}
    with open(CHROM_IDS) as f:
        for line in f:
            fields = line.split()
            chrom_bigwigs[fields[0]] = fields[10]
    rows = []
    for atlas in ("tfatlas", "chromatlas", "procapatlas"):
        hits = pd.read_csv(f"{run_dir}/raw/finemo_paths_{atlas}_counts.tsv", sep="\t", header=None, names=["model", "hits"])
        peaks = pd.read_csv(f"{run_dir}/raw/peaks_paths_{atlas}_counts.tsv", sep="\t", header=None, names=["model", "peaks"])
        df = hits.merge(peaks, on="model", how="outer")
        df["encid"] = df["model"].str.replace("_counts", "", regex=False)
        if atlas == "tfatlas":
            df["assay"] = "ChIP"
            df["bigwig"] = df["encid"].map(lambda e: TF_BIGWIG.format(encid=e))
        elif atlas == "chromatlas":
            df["assay"] = np.where(df["hits"].str.contains("/ATAC/"), "ATAC", "DNASE")
            df["bigwig"] = df["encid"].map(chrom_bigwigs)
        else:
            df["assay"] = "PROCAP"
            df["bigwig"] = df["encid"].map(lambda e: PROCAP_BIGWIG.format(encid=e))
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    if hits_source == "run":  # the assay above from the FiNeMo path (/ATAC/); the hits: the run's copies
        df["hits"] = df["encid"].map(lambda e: HITS_INDEXED.format(hits_dir=hits_dir, encid=e))
    return df[["encid", "assay", "hits", "peaks", "bigwig"]]


#### 1. TABLES ----------------------------------------------------------------------------------
def read_bed(path, usecols, names):
    if os.path.getsize(path) == 0:
        return pd.DataFrame(columns=names)
    return pd.read_csv(path, sep="\t", header=None, usecols=usecols, names=names, keep_default_na=False,
                       dtype={names[0]: str})


def read_hits(path):
    """chrom, start, end, name, strand of a hits BED: FiNeMo's (name: col 3) or the hits stage's indexed copy (col 12)."""
    name_col = HITS_INDEXED_NAME_COL if path.endswith(".hits.indexed.bed.gz") else 3
    cols = ["chrom", "start", "end", "name", "strand"]
    try:
        hits = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2, name_col, 5], keep_default_na=False,
                           dtype={0: str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=cols)
    return hits.rename(columns={0: "chrom", 1: "start", 2: "end", name_col: "name", 5: "strand"})[cols]


def peak_summits(path):
    """Summits of the peaks the hits were called in: start + col 10 (narrowPeak / bed10), else the centre (bed3)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        n_cols = len(f.readline().rstrip("\n").split("\t"))
    if n_cols >= 10:
        peaks = read_bed(path, [0, 1, 9], ["chrom", "start", "summit_offset"])
        summits = peaks["start"].astype(np.int64) + peaks["summit_offset"].astype(np.int64)
    else:
        peaks = read_bed(path, [0, 1, 2], ["chrom", "start", "end"])
        summits = (peaks["start"].astype(np.int64) + peaks["end"].astype(np.int64)) // 2
    return pd.DataFrame({"chrom": peaks["chrom"].to_numpy(), "summit": summits.to_numpy()}).drop_duplicates()


def merge_hits(hits):
    """bedtools merge -d -5 -c 4,6 -o collapse: hits overlapping by >= 5 bp, one row (names, strands comma-joined)."""
    hits = hits.sort_values(["chrom", "start", "end"], kind="stable").reset_index(drop=True)
    prev_end = hits.groupby("chrom", sort=False)["end"].cummax().groupby(hits["chrom"], sort=False).shift(1)
    new = prev_end.isna() | (hits["start"] > prev_end - MERGE_MIN_OVERLAP)
    group = new.cumsum()
    return hits.groupby(group, sort=False).agg(
        chrom=("chrom", "first"), start=("start", "min"), end=("end", "max"),
        name=("name", ",".join), strand=("strand", ",".join),
    ).reset_index(drop=True)


def nearest_summits(rows, summits):
    """Each row's nearest summit (to its midpoint int((start + end) / 2); ties: the upstream one) and the distance."""
    mid = (rows["start"].to_numpy() + rows["end"].to_numpy()) // 2
    nearest = np.full(len(rows), -1, dtype=np.int64)
    for chrom, idx in rows.groupby("chrom", sort=False).indices.items():
        s = np.sort(summits.loc[summits["chrom"] == chrom, "summit"].to_numpy())
        if not len(s):
            continue
        i = np.searchsorted(s, mid[idx])
        left, right = s[np.clip(i - 1, 0, len(s) - 1)], s[np.clip(i, 0, len(s) - 1)]
        nearest[idx] = np.where(np.abs(mid[idx] - left) <= np.abs(right - mid[idx]), left, right)
    return nearest, np.abs(mid - nearest)


def bigwig_sums(bw, chrom, length, starts, ends, gap=10_000):
    """Signed and absolute sums of a bigWig (uncovered bases: 0) over [starts, ends) on one chromosome: the queries
    grouped into segments (sorted, split where the next one starts > gap bp after the segment's end), each segment read
    once and its queries answered from its cumulative sums."""
    out = np.zeros((len(starts), 2))
    starts, ends = np.clip(starts, 0, length), np.clip(ends, 0, length)
    ends = np.maximum(ends, starts)
    order = np.argsort(starts, kind="stable")
    s, e = starts[order], ends[order]
    seg_end = np.maximum.accumulate(e)
    new = np.r_[True, s[1:] > seg_end[:-1] + gap]
    bounds = np.r_[np.flatnonzero(new), len(order)]
    for b, b_next in zip(bounds[:-1], bounds[1:]):
        q = order[b:b_next]
        s0, s1 = int(s[b]), int(seg_end[b_next - 1])
        if s1 <= s0:
            continue
        values = np.nan_to_num(np.asarray(bw.values(chrom, s0, s1, numpy=True), dtype=np.float64))
        signed, absolute = np.r_[0.0, np.cumsum(values)], np.r_[0.0, np.cumsum(np.abs(values))]
        qs, qe = starts[q] - s0, ends[q] - s0
        out[q, 0], out[q, 1] = signed[qe] - signed[qs], absolute[qe] - absolute[qs]
    return out


def build_table(exp):
    """One experiment's per-row table (TABLE_COLS), its peak and hit counts, and whether it has the SHAP sums (a bigWig
    that cannot be opened, e.g. not readable: NaN sums; the experiment then counts in every metric but the contribution)."""
    import pyBigWig
    summits = peak_summits(exp["peaks"])
    hits = read_hits(exp["hits"])
    if not len(hits):
        return pd.DataFrame(columns=TABLE_COLS), len(summits), 0, True
    n_raw = len(hits)
    hits["start"], hits["end"] = hits["start"].astype(np.int64), hits["end"].astype(np.int64)
    rows = merge_hits(hits)
    rows["summit"], rows["distance"] = nearest_summits(rows, summits)
    rows = rows[rows["summit"] >= 0].reset_index(drop=True)
    # SHAP sums over each row's bases and its summit's window: signed and absolute, from the bigWig read in blocks
    starts = np.r_[rows["start"].to_numpy(), rows["summit"].to_numpy() - WINDOW_HALF]
    ends = np.r_[rows["end"].to_numpy(), rows["summit"].to_numpy() + WINDOW_HALF]
    chroms = np.r_[rows["chrom"].to_numpy(), rows["chrom"].to_numpy()]
    try:
        bw = pyBigWig.open(exp["bigwig"])
    except RuntimeError:
        bw = None
    if bw is None:
        out = np.full((len(starts), 2), np.nan)
    else:
        lengths = bw.chroms()
        out = np.zeros((len(starts), 2))
        for chrom in np.unique(chroms):
            idx = np.flatnonzero(chroms == chrom)
            if chrom in lengths:
                out[idx] = bigwig_sums(bw, chrom, lengths[chrom], starts[idx], ends[idx])
        bw.close()
    motif, window = out[:len(rows)], out[len(rows):]
    rows["motif_shap"], rows["motif_shap_abs"] = motif[:, 0], motif[:, 1]
    rows["window_shap"], rows["window_shap_abs"] = window[:, 0], window[:, 1]
    return rows[TABLE_COLS], len(summits), n_raw, bw is not None


def _table_task(exp, out_path, overwrite):
    """One experiment's table and its counts (<table>.json); done ones (both files, with the SHAP sums, from the same
    hits file) kept unless overwrite."""
    counts_path = out_path.replace(".tsv.gz", ".json")
    if not overwrite and os.path.exists(out_path) and os.path.exists(counts_path):
        with open(counts_path) as f:
            done = json.load(f)
        if done["status"] == STATUS_OK and done.get("hits") == exp["hits"]:
            return done
    try:
        table, n_peaks, n_raw, has_shap = build_table(exp)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        table.to_csv(out_path + ".tmp.gz", sep="\t", index=False, compression="gzip", float_format="%.6g")
        os.replace(out_path + ".tmp.gz", out_path)
        result = {"encid": exp["encid"], "n_peaks": n_peaks, "n_hits": n_raw, "n_rows": len(table),
                  "status": STATUS_OK if has_shap else STATUS_NO_SHAP, "hits": exp["hits"]}
        with open(counts_path, "w") as f:
            json.dump(result, f)
        return result
    except Exception as e:  # recorded, not fatal: one experiment's missing file must not stop the others
        return {"encid": exp["encid"], "n_peaks": None, "n_hits": None, "n_rows": None, "status": f"error: {e}"}


def cmd_tables(args):
    exps = experiments(args.run_dir, args.hits, args.hits_dir)
    exps = exps[exps["assay"].isin(args.assays)]
    if args.limit:
        exps = exps.groupby("assay").head(args.limit)
    missing = exps[exps[["hits", "peaks", "bigwig"]].isna().any(axis=1)
                   | ~exps["hits"].fillna("").map(os.path.exists) | ~exps["bigwig"].fillna("").map(os.path.exists)]
    if len(missing):
        print(f"{len(missing)} experiments without hits, peaks or bigWig (skipped):", missing["encid"].tolist()[:10])
    exps = exps.drop(missing.index)
    results = []
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        futures = {pool.submit(_table_task, exp, f"{args.out_dir}/tables/{exp['assay']}/{exp['encid']}.tsv.gz", args.overwrite): exp["encid"]
                   for exp in exps.to_dict("records")}
        for n, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if n % 100 == 0 or n == len(futures):
                print(f"[{n}/{len(futures)}] tables", flush=True)
    summary = exps.merge(pd.DataFrame(results).drop(columns="hits", errors="ignore"), on="encid", how="left")
    summary = pd.concat([summary, missing.assign(status="missing input")], ignore_index=True)
    path = f"{args.out_dir}/tables/experiments.tsv"
    if os.path.exists(path):  # other assays' rows of an earlier run kept
        earlier = pd.read_csv(path, sep="\t")
        summary = pd.concat([earlier[~earlier["encid"].isin(summary["encid"])], summary], ignore_index=True)
    summary.to_csv(path, sep="\t", index=False)
    print(summary.groupby("assay")["status"].value_counts().to_string())


def cmd_validate(args):
    """The signed sums and distances against vir's hits_with_shap_scores (TF, DNase/ATAC), for a few experiments."""
    summary = pd.read_csv(f"{args.out_dir}/tables/experiments.tsv", sep="\t")
    for assay in ("ChIP", "DNASE", "ATAC"):
        for exp in summary[(summary["assay"] == assay) & (summary["status"] == STATUS_OK)].head(args.limit or 3).to_dict("records"):
            old_path = exp["hits"].replace("hits.bed", "hits_with_shap_scores.bed")
            if not os.path.exists(old_path):
                print(f"{assay} {exp['encid']}: no {old_path}")
                continue
            n = 12 if assay == "ChIP" else 11
            cols = ["chrom", "start", "end", "name", "x", "strand"] + (["peak_chr"] if n == 12 else []) + [
                "peak_start", "peak_end", "distance", "motif_shap", "peak_shap"]
            old = pd.read_csv(old_path, sep="\t", header=None, names=cols, dtype={"chrom": str})
            old = old.drop_duplicates(["chrom", "start", "end", "name"])
            new = pd.read_csv(f"{args.out_dir}/tables/{assay}/{exp['encid']}.tsv.gz", sep="\t", dtype={"chrom": str})
            m = old.merge(new, on=["chrom", "start", "end", "name"], suffixes=("_vir", ""))
            print(f"{assay} {exp['encid']}: rows vir {len(old)}, here {len(new)}, matched {len(m)} | "
                  f"distance equal {(m['distance_vir'] == m['distance']).mean():.4f} | "
                  f"motif_shap max |diff| {np.abs(m['motif_shap_vir'] - m['motif_shap']).max():.2e} | "
                  f"window_shap max |diff| {np.abs(m['peak_shap'] - m['window_shap']).max():.2e} "
                  f"(same summit: {((m['peak_start'] + WINDOW_HALF) == m['summit']).mean():.4f})")


#### 2. METRICS ---------------------------------------------------------------------------------
def pattern_atoms(name):
    """The <posneg>_patterns.pattern_N atoms of a row's comma-joined names (long or short form; biosamples may hold
    commas, so not split on ",")."""
    return [f"{m.group(1)}_patterns.{m.group(2)}" for m in re.finditer(r"(pos|neg)_patterns\.(?:.*?_)?(pattern_\d+)", name)]


def motif_types(motif_index_path):
    """(ID, <posneg>_patterns.pattern_N) -> category type, for the counts head."""
    mi = pd.read_csv(motif_index_path, sep="\t", keep_default_na=False, na_values=[""], low_memory=False,
                     usecols=["name", "ID", "head", "posneg", "type"])
    mi = mi[mi["head"] == "counts"]
    key = mi["posneg"].astype(str) + "_patterns." + mi["name"].str.extract(r"(pattern_\d+)$")[0]
    return dict(zip(zip(mi["ID"], key), mi["type"]))


def row_flags(table, encid, assay, types):
    """Per row: its categories (non-exclusive per peak, exclusive per row as vir's: cognate > non-cognate > failed)."""
    atoms = table["name"].map(pattern_atoms)
    atom_types = atoms.map(lambda a: [types.get((encid, x)) for x in a])
    flags = pd.DataFrame(index=table.index)
    if assay == "ChIP":
        flags["cognate"] = atom_types.map(lambda t: "direct" in t)
        flags["non_cognate"] = atom_types.map(lambda t: any(x in NON_COGNATE_TYPES for x in t)) & ~flags["cognate"]
        flags["passed"] = flags["cognate"] | flags["non_cognate"]
    else:
        flags["passed"] = atom_types.map(lambda t: any(x in PASSED_TYPES for x in t))
    flags["failed"] = ~flags["passed"]
    return flags


def contribution_values(table, flags, categories, kind):
    """The four ratios per category: per motif (rows), total, cat_total and cat_share (peaks with such a row).
    signed: vir's (rows with motif_shap >= 0 and window_shap > 0 only); abs: every row, |SHAP| sums."""
    motif = table["motif_shap_abs" if kind == "abs" else "motif_shap"]
    window = table["window_shap_abs" if kind == "abs" else "window_shap"]
    keep = (window > 0) if kind == "abs" else ((motif >= 0) & (window > 0))
    t = pd.DataFrame({"summit": table["chrom"] + ":" + table["summit"].astype(str), "motif": motif, "window": window})[keep]
    f = flags[keep]
    peak = t.groupby("summit").agg(motif_all=("motif", "sum"), window=("window", "first"))
    out = {}
    for c in categories:
        rows = t[f[c]]
        cat_sum = rows.groupby("summit")["motif"].sum()
        out[f"motif_{c}"] = (rows["motif"] / rows["window"]).to_numpy()
        # total: the peaks with such a row; failed: the peaks without a passed one (vir's)
        total_peaks = peak.index.difference(t.loc[f["passed"], "summit"].unique()) if c == "failed" else cat_sum.index
        out[f"total_{c}"] = (peak.loc[total_peaks, "motif_all"] / peak.loc[total_peaks, "window"]).to_numpy()
        out[f"cat_total_{c}"] = (cat_sum / peak.loc[cat_sum.index, "window"]).to_numpy()
        out[f"cat_share_{c}"] = np.divide(cat_sum.to_numpy(), peak.loc[cat_sum.index, "motif_all"].to_numpy(),
                                          out=np.full(len(cat_sum), np.nan), where=peak.loc[cat_sum.index, "motif_all"].to_numpy() > 0)
    return out


def hist(values, bins):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return np.histogram(values, bins=bins)[0]


def experiment_metrics(exp, types, kinds):
    table = pd.read_csv(exp["table"], sep="\t", dtype={"chrom": str})
    categories = CATEGORIES.get(exp["assay"], CATEGORIES_DEFAULT)
    stats, hists = {"encid": exp["encid"], "assay": exp["assay"], "n_peaks": exp["n_peaks"], "n_rows": len(table)}, {}
    n_peaks = exp["n_peaks"]
    if not len(table):
        stats["no_motif"] = 1.0
        return stats, hists
    flags = row_flags(table, exp["encid"], exp["assay"], types)
    summit = table["chrom"] + ":" + table["summit"].astype(str)
    stats["no_motif"] = 1 - summit.nunique() / n_peaks
    for c in categories:
        peaks_c = summit[flags[c]]
        stats[f"proportion_{c}"] = peaks_c.nunique() / n_peaks
        dist = table.loc[flags[c]].groupby(summit[flags[c]])["distance"].min()
        count = peaks_c.value_counts()
        stats[f"distance_{c}"] = dist.median() if len(dist) else np.nan
        stats[f"count_{c}"] = count.median() if len(count) else np.nan
        hists[f"distance_{c}"] = hist(dist.to_numpy(), DBINS)
        hists[f"count_{c}"] = hist(count.to_numpy(), NBINS)
    for kind in kinds:
        values = contribution_values(table, flags, categories, kind)
        for key, v in values.items():
            v = v[np.isfinite(v)]
            stats[f"{kind}_{key}"] = float(np.median(v)) if len(v) else np.nan
            stats[f"{kind}_{key}_gt1"] = int((v > 1).sum())
            hists[f"{kind}_{key}"] = hist(np.clip(v, 0, 1), CBINS)
    return stats, hists


_TYPES = {}


def _init_types(types):
    _TYPES.update(types)


def _metrics_task(exp, kinds):
    try:
        return experiment_metrics(exp, _TYPES, kinds)
    except Exception as e:
        return {"encid": exp["encid"], "assay": exp["assay"], "error": str(e)}, {}


def cmd_metrics(args):
    summary = pd.read_csv(f"{args.out_dir}/tables/experiments.tsv", sep="\t")
    summary = summary[summary["status"].str.startswith(STATUS_OK)].copy()
    summary["table"] = [f"{args.out_dir}/tables/{a}/{e}.tsv.gz" for a, e in zip(summary["assay"], summary["encid"])]
    types = motif_types(args.motif_index)
    kinds = ["abs", "signed"]
    stats, pooled = [], {a: {} for a in ASSAYS + ["combined"]}
    with ProcessPoolExecutor(max_workers=args.processes, initializer=_init_types, initargs=(types,)) as pool:
        futures = [pool.submit(_metrics_task, exp, kinds) for exp in summary.to_dict("records")]
        for n, future in enumerate(as_completed(futures), start=1):
            s, h = future.result()
            stats.append(s)
            for key, counts in h.items():
                for group in (s["assay"], "combined"):
                    if group == "combined" and not (key.endswith("_passed") or key.endswith("_failed")):
                        continue  # combined: passed / failed only (cognate is TF ChIP-seq's)
                    pooled[group][key] = pooled[group].get(key, 0) + counts
            if n % 200 == 0 or n == len(futures):
                print(f"[{n}/{len(futures)}] metrics", flush=True)
    stats_df = pd.DataFrame(stats)
    os.makedirs(f"{args.out_dir}/metrics", exist_ok=True)
    stats_df.to_csv(f"{args.out_dir}/metrics/hits_metrics_per_experiment.tsv", sep="\t", index=False)
    for group, h in pooled.items():
        np.savez(f"{args.out_dir}/metrics/hits_metrics_pooled_{group}.npz", DBINS=DBINS, NBINS=NBINS, CBINS=CBINS, **h)
    if "error" in stats_df.columns:
        print("errors:", stats_df["error"].notna().sum(), stats_df.loc[stats_df["error"].notna(), ["encid", "error"]].head().to_string())
    cols = [c for c in stats_df.columns if c.startswith(("proportion_", "no_motif", "distance_", "count_", "abs_motif", "abs_cat_total"))]
    print(stats_df.groupby("assay")[cols].median().T.round(3).to_string())


#### 3. PLOTS -----------------------------------------------------------------------------------
GROUPS = ASSAYS + ["combined"]
CONTRIBUTIONS = [("motif", "per-motif contribution"), ("total", "total contribution (all motifs of the peak)"),
                 ("cat_total", "category total contribution"), ("cat_share", "category share of the motifs' contribution")]


def categories(group):
    return CATEGORIES.get(group, CATEGORIES_DEFAULT)


def style(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", top=False, right=False)


def violins(ax, data, labels, colors, ylabel, log2=False, annotate=True):
    """Per-experiment values per category: violin + box, the median written above."""
    data = [np.asarray(d, dtype=float)[np.isfinite(np.asarray(d, dtype=float))] for d in data]
    keep = [i for i, d in enumerate(data) if len(d)]
    if not keep:
        return
    data, labels, colors = [data[i] for i in keep], [labels[i] for i in keep], [colors[i] for i in keep]
    plot_data = [np.log2(np.maximum(d, 0.5)) for d in data] if log2 else data
    parts = ax.violinplot(plot_data, showextrema=False, widths=0.8)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_alpha(0.5)
    ax.boxplot(plot_data, widths=0.15, showfliers=False, medianprops={"color": "black"})
    if annotate:
        top = max(np.max(d) for d in plot_data)
        for i, d in enumerate(data, start=1):
            ax.text(i, top, f"{np.median(d):.3g}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    if log2:
        ticks = [1, 5, 10, 25, 50, 100, 200, 500, 1000]
        ax.set_yticks(np.log2(ticks))
        ax.set_yticklabels(ticks)
    ax.set_ylabel(ylabel, fontsize=8)
    style(ax)


def cdf(ax, pooled, key_of, bins, cats, xlabel, complementary=False, integer=False, xlim="auto", intercept=None):
    """Pooled per-peak (or per-motif) distribution per category: CDF, or 1 - CDF. integer: steps at each integer value
    (bins [k, k+1) hold k). xlim "auto": up to where every category's CDF reaches 0.999. intercept: each category's
    value there, in the legend."""
    x_hi = 0.0
    for c in cats:
        counts = pooled.get(key_of(c))
        if counts is None or counts.sum() == 0:
            continue
        cum = np.cumsum(counts) / counts.sum()
        x = bins[:-1] if integer else bins[1:]
        y = 1 - cum if complementary else cum
        finite = np.isfinite(x)
        x_hi = max(x_hi, float(x[finite][min(np.searchsorted(cum[finite], 0.999), finite.sum() - 1)]))
        label = c if intercept is None else f"{c} ({float(np.interp(intercept, x[finite], y[finite])):.2f} at {intercept:g})"
        if integer:
            ax.step(x[finite], y[finite], where="post", label=label, color=COLORS[c])
        else:
            ax.plot(x[finite], y[finite], label=label, color=COLORS[c])
    if intercept is not None:
        ax.axvline(intercept, color="gray", linestyle="--", linewidth=0.8)
    if xlim == "auto":
        x_hi = max(x_hi * 1.05, (intercept or 0) * 1.1)
        if x_hi > 0:
            ax.set_xlim(0, x_hi)
    elif xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("1 - CDF" if complementary else "CDF", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    style(ax)


def count_box(ax, pooled, bins, cats):
    """Pooled rows per peak: box (weighted quantiles) and a half-violin, log y (vir's motif-total box plot)."""
    values = bins[:-1]
    for i, c in enumerate(cats, start=1):
        w = pooled.get(f"count_{c}")
        if w is None or w.sum() == 0:
            continue
        w = w.astype(float)
        cum = np.cumsum(w)
        q1, med, q3 = (values[np.searchsorted(cum, q * cum[-1])] for q in (0.25, 0.5, 0.75))
        present = values[w > 0]
        iqr = q3 - q1
        whi, wlo = present[present <= q3 + 1.5 * iqr].max(), present[present >= q1 - 1.5 * iqr].min()
        color = COLORS[c]
        ax.fill_between([i - 0.15, i + 0.15], q1, q3, facecolor=color, edgecolor="black", alpha=0.85, zorder=3)
        ax.hlines(med, i - 0.15, i + 0.15, color="black", zorder=4)
        ax.vlines(i, wlo, q1, color="black", zorder=2)
        ax.vlines(i, q3, whi, color="black", zorder=2)
        grid = np.linspace(1, 45, 2000)
        sel = (values >= 1) & (w > 0)
        dens = sum(wt * np.exp(-((grid - k) ** 2) / (2 * 0.18 ** 2)) for k, wt in zip(values[sel], w[sel]))
        if np.max(dens) > 0:
            ax.fill_betweenx(grid, i - dens / np.max(dens) * 0.32, i, facecolor=color, alpha=0.5, linewidth=0, zorder=1)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 3, 4, 5, 10, 20, 40])
    ax.set_yticklabels([1, 2, 3, 4, 5, 10, 20, 40])
    ax.set_ylim(0.9, 45)
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels(cats, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("motifs per peak", fontsize=8)
    style(ax)


def plot_all(stats, pooled, kind, out_dir, plt):
    os.makedirs(out_dir, exist_ok=True)
    groups = [g for g in GROUPS if g in pooled]
    by_group = {g: (stats if g == "combined" else stats[stats["assay"] == g]) for g in groups}
    written = []

    def save(fig, name):
        fig.tight_layout()
        path = f"{out_dir}/{name}"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    for g in groups:
        s, p, cats = by_group[g], pooled[g], categories(g)
        title = f"{ASSAY_LABEL[g]} ({len(s)} experiments)"
        # Proportion of peaks
        fig, ax = plt.subplots(figsize=(5, 3.5))
        violins(ax, [s.get(f"proportion_{c}", []) for c in cats] + [s["no_motif"]], cats + ["no_motif"],
                [COLORS[c] for c in cats] + [COLORS["no_motif"]], "fraction of peaks with a motif")
        ax.set_title(title, fontsize=9)
        save(fig, f"proportion_{g}.pdf")
        # Distance
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        violins(axes[0], [s.get(f"distance_{c}", []) for c in cats], cats, [COLORS[c] for c in cats],
                "per-experiment median of per-peak min distance (bp)", log2=True)
        cdf(axes[1], p, lambda c: f"distance_{c}", p["DBINS"], cats, "per-peak min motif distance to the summit (bp)", integer=True)
        fig.suptitle(title, fontsize=9)
        save(fig, f"distance_{g}.pdf")
        # Contribution
        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        for j, (metric, label) in enumerate(CONTRIBUTIONS):
            violins(axes[0, j], [s.get(f"{kind}_{metric}_{c}", []) for c in cats], cats, [COLORS[c] for c in cats],
                    f"per-experiment median {label}")
            cdf(axes[1, j], p, lambda c, m=metric: f"{kind}_{m}_{c}", p["CBINS"], cats, label, complementary=True, intercept=0.5)
        fig.suptitle(f"{title}: {'|SHAP|' if kind == 'abs' else 'signed SHAP'} sums", fontsize=9)
        save(fig, f"contribution_{kind}_{g}.pdf")
        # Motifs per peak
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        violins(axes[0], [s.get(f"count_{c}", []) for c in cats], cats, [COLORS[c] for c in cats], "per-experiment median motifs per peak")
        cdf(axes[1], p, lambda c: f"count_{c}", p["NBINS"], cats, "motifs per peak", integer=True)
        count_box(axes[2], p, p["NBINS"], cats)
        fig.suptitle(title, fontsize=9)
        save(fig, f"motifs_per_peak_{g}.pdf")

    # Composite figures: one column per group
    fig, axes = plt.subplots(2, len(groups), figsize=(4.2 * len(groups), 7), squeeze=False)
    for j, g in enumerate(groups):
        s, cats = by_group[g], categories(g)
        violins(axes[0, j], [s.get(f"proportion_{c}", []) for c in cats] + [s["no_motif"]], cats + ["no_motif"],
                [COLORS[c] for c in cats] + [COLORS["no_motif"]], "fraction of peaks with a motif")
        axes[0, j].set_title(ASSAY_LABEL[g], fontsize=10)
        count_box(axes[1, j], pooled[g], pooled[g]["NBINS"], cats)
    save(fig, "figure3.pdf")
    fig, axes = plt.subplots(3, len(groups), figsize=(4.2 * len(groups), 11), squeeze=False)
    for j, g in enumerate(groups):
        p, cats = pooled[g], categories(g)
        cdf(axes[0, j], p, lambda c: f"distance_{c}", p["DBINS"], cats, "per-peak min motif distance (bp)", integer=True)
        cdf(axes[1, j], p, lambda c: f"{kind}_motif_{c}", p["CBINS"], cats, "per-motif contribution", complementary=True, intercept=0.5)
        cdf(axes[2, j], p, lambda c: f"{kind}_cat_total_{c}", p["CBINS"], cats, "category total contribution", complementary=True, intercept=0.5)
        axes[0, j].set_title(ASSAY_LABEL[g], fontsize=10)
    save(fig, "supplementary_figure7.pdf" if kind == "abs" else f"supplementary_figure7_{kind}.pdf")
    print(f"{len(written)} figures in {out_dir}")


def cmd_plots(args):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    if os.path.exists(args.font_path):
        fm.fontManager.addfont(args.font_path)
        name = fm.FontProperties(fname=args.font_path).get_name()
        plt.rcParams["font.family"] = name
        plt.rcParams["font.sans-serif"] = [name]
    else:
        print(f"Font not found, matplotlib's default used: {args.font_path}")
    stats = pd.read_csv(f"{args.out_dir}/metrics/hits_metrics_per_experiment.tsv", sep="\t")
    pooled = {g: dict(np.load(f"{args.out_dir}/metrics/hits_metrics_pooled_{g}.npz")) for g in ASSAYS + ["combined"]
              if os.path.exists(f"{args.out_dir}/metrics/hits_metrics_pooled_{g}.npz")}
    plot_all(stats, pooled, args.contribution, f"{args.out_dir}/figures", plt)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["tables", "validate", "metrics", "plots"])
    parser.add_argument("--run-dir", required=True, help="ENCODE MotifCompendium run (its raw/ manifests).")
    parser.add_argument("--motif-index", default=None,
                        help="Motif index with each motif's category (default: the encodecluster level's, by which the hits "
                             "stage labels the hits: <run-dir>/encode/metadata/motifcompendium_encodecluster_motif_index.tsv, else the "
                             "earlier motifcompendium_encode_motif_index.tsv).")
    parser.add_argument("--hits", default="run", choices=["run", "finemo"],
                        help="tables: the run's copies of the hits (its hits stage's, --hits-dir), or FiNeMo's own files "
                             "(raw/finemo_paths_*_counts.tsv), from which they were copied.")
    parser.add_argument("--hits-dir", default=None,
                        help="The hits stage's indexed hits (default: <run-dir>/encode/export/hits_indexed).")
    parser.add_argument("--out-dir", default=None, help="Default: <run-dir>/analysis/hits_metrics.")
    parser.add_argument("--assays", nargs="+", default=ASSAYS, choices=ASSAYS)
    parser.add_argument("--processes", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true", help="tables: rebuild the experiments already done.")
    parser.add_argument("--limit", type=int, default=0, help="tables: the first N experiments per assay (test); validate: N per assay.")
    parser.add_argument("--font-path", default=DEFAULT_FONT, help="plots: the figures' font (Arial).")
    parser.add_argument("--contribution", default="abs", choices=["abs", "signed"], help="plots: |SHAP| sums, or vir's signed ones.")
    args = parser.parse_args()
    args.motif_index = args.motif_index or next(
        (p for p in (f"{args.run_dir}/encode/metadata/motifcompendium_encodecluster_motif_index.tsv",
                     f"{args.run_dir}/encode/metadata/motifcompendium_encode_motif_index.tsv") if os.path.exists(p)),
        f"{args.run_dir}/encode/metadata/motifcompendium_encodecluster_motif_index.tsv")
    args.hits_dir = args.hits_dir or f"{args.run_dir}/encode/export/hits_indexed"
    args.out_dir = args.out_dir or f"{args.run_dir}/analysis/hits_metrics"
    {"tables": cmd_tables, "validate": cmd_validate, "metrics": cmd_metrics, "plots": cmd_plots}[args.command](args)


if __name__ == "__main__":
    main()
