#!/usr/bin/env python3
"""
Genomic overlap of an ENCODE MotifCompendium run's FiNeMo hits by C6 cluster (encodecluster): genome-wide tracks and
the positions where hits of different clusters stack up. From the run's hits stage outputs
(<run>/encode/export/hits_annotated/<ENCID>.hits.annotated.tsv.gz: every hit with its cluster, hits_bed_cluster), every
hit mapped to a final C6 cluster:
  - its overlaps: the other hits of its cluster sharing >= 1 bp with it (any experiment; pipeline/encode/hits_overlap.py);
  - tracks (bigWig, hits per bp): all_hits (A), overlapping_hits (B: those with at least one overlap),
    nonoverlapping_hits (A - B: those overlapped by no hit of their own cluster), distinct_clusters (clusters with a
    hit there);
  - regions where A - B > t (--thresholds; default 2, 5): more than t hits stacked, none overlapped by a hit of its own
    cluster, so the hits of more than t different clusters (two such hits of one cluster on the same bp would overlap
    each other): regions/nonoverlapping_gt{t}.bed (+ .tsv: the clusters, hits, experiments), the cluster pairs most often
    together in them (cluster_pairs_gt{t}.tsv);
  - per cluster: the overlap columns the hits stage adds (cluster_overlap.tsv) and a preliminary C6 HTML with them
    (motifcompendium_encode_overlap.html; the run's own HTML is not touched).
    python hits_overlap.py --run-dir <run> [--out-dir <run>/analysis/hits_overlap] [--processes 6] [--thresholds 2 5]
The hits as compact arrays (shards): the hits stage's when it kept them (--keep-hits-shards), else built in
<out-dir>/shards (removed unless --keep-shards).
"""
import argparse
import glob
import importlib.util
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE_ENCODE = os.path.normpath(os.path.join(HERE, "..", "..", "pipeline", "encode"))
TRACKS = ("all_hits", "overlapping_hits", "nonoverlapping_hits", "distinct_clusters")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ho = load_module("hits_overlap", os.path.join(PIPELINE_ENCODE, "hits_overlap.py"))


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def first_existing(*paths):
    for path in paths:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"none of {paths}")


#### SHARDS ------------------------------------------------------------------
def _shard_file(annotated_path, shard_path, cluster_codes, chrom_codes, experiment):
    if os.path.exists(shard_path) and os.path.exists(shard_path + ".offsets.npy"):
        return experiment, None  # done earlier
    # The cluster column: encodecluster_name (since the level rename, 2026-11-19), else hits_bed_cluster; as
    # hits_bed_cluster for pipeline/encode/hits_overlap.py
    header = pd.read_csv(annotated_path, sep="\t", nrows=0).columns
    cluster_col = "encodecluster_name" if "encodecluster_name" in header else "hits_bed_cluster"
    df = pd.read_csv(annotated_path, sep="\t", usecols=["chrom", "start", "end", cluster_col],
                     dtype={"chrom": str, cluster_col: str}).rename(columns={cluster_col: "hits_bed_cluster"})
    return experiment, ho.write_shard(df, cluster_codes, chrom_codes, experiment, shard_path)


def build_shards(annotated_paths, cluster_names, chroms, shard_dir, processes):
    os.makedirs(shard_dir, exist_ok=True)
    cluster_codes = {name: code for code, name in enumerate(cluster_names)}
    chrom_codes = {chrom: code for code, chrom in enumerate(chroms)}
    paths = [os.path.join(shard_dir, f"{experiment:05d}.npy") for experiment in range(len(annotated_paths))]
    n_hits = n_unplaced = 0
    with ProcessPoolExecutor(max_workers=processes, mp_context=multiprocessing.get_context("fork")) as ex:
        futures = [ex.submit(_shard_file, a, p, cluster_codes, chrom_codes, e) for e, (a, p) in enumerate(zip(annotated_paths, paths))]
        for n_done, future in enumerate(as_completed(futures), start=1):
            _, result = future.result()
            if result is not None:
                n_hits += result[0]
                n_unplaced += result[1]
            if n_done % 500 == 0 or n_done == len(futures):
                log(f"  shards: {n_done}/{len(futures)} files")
    return paths, n_hits, n_unplaced


#### PER CHROMOSOME ------------------------------------------------------------
def coverage(start, end, length):
    """Hits per bp (int32, length): the [start, end) intervals stacked."""
    diff = np.bincount(start, minlength=length + 1).astype(np.int32)
    diff -= np.bincount(end, minlength=length + 1).astype(np.int32)
    return np.cumsum(diff[:length], dtype=np.int32)


def write_bedgraph(path, chrom, values):
    """values (per bp) as bedGraph runs, zero runs left out. Returns the runs written."""
    change = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(values)]))
    vals = values[starts]
    nonzero = vals != 0
    pd.DataFrame({"chrom": chrom, "start": starts[nonzero], "end": ends[nonzero], "value": vals[nonzero]}).to_csv(
        path, sep="\t", header=False, index=False)
    return int(nonzero.sum())


def cluster_blocks(start, end, cluster):
    """Each cluster's hits merged where they overlap: the blocks' starts and ends (so that stacking the blocks counts
    the distinct clusters per bp)."""
    if len(start) == 0:
        return start, end
    order = np.lexsort((start, cluster))
    s = start[order].astype(np.int64)
    c = cluster[order].astype(np.int64) << ho.POSITION_BITS
    run_max = np.maximum.accumulate(c | end[order].astype(np.int64))  # per cluster: the furthest end so far
    new = np.ones(len(s), dtype=bool)
    new[1:] = (c[1:] | s[1:]) >= run_max[:-1]  # another cluster (a larger key), or past every earlier hit's end
    first = np.flatnonzero(new)
    last = np.concatenate((first[1:] - 1, [len(s) - 1]))
    return s[first], run_max[last] & ((1 << ho.POSITION_BITS) - 1)


def run_ranges(mask):
    """Runs of True: their [start, end)."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def range_max(values, starts, ends):
    """The maximum of values over each [start, end) (non-empty)."""
    if len(starts) == 0:
        return np.zeros(0, dtype=values.dtype)
    extended = np.concatenate((values, [values.min()]))
    idx = np.empty(2 * len(starts), dtype=np.int64)
    idx[0::2], idx[1::2] = starts, ends
    return np.maximum.reduceat(extended, idx)[0::2]


def region_hits(region_starts, region_ends, start, end, cluster, experiment):
    """The hits overlapping each region: (region, cluster, experiment) rows."""
    if len(region_starts) == 0 or len(start) == 0:
        return pd.DataFrame({"region": [], "cluster": [], "experiment": []}, dtype=np.int64)
    order = np.argsort(start, kind="stable")
    s, e, c, x = start[order], end[order], cluster[order], experiment[order]
    max_len = int((e - s).max())
    lo = np.searchsorted(s, region_starts - max_len, side="left")
    hi = np.searchsorted(s, region_ends, side="left")
    n = hi - lo
    region = np.repeat(np.arange(len(region_starts)), n)
    idx = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
    keep = (e[idx] > region_starts[region]) & (s[idx] < region_ends[region])
    return pd.DataFrame({"region": region[keep], "cluster": c[idx][keep], "experiment": x[idx][keep]})


def do_chromosome(code, chrom, length, shard_paths, allowed, n_clusters, thresholds, tmp_dir):
    t0 = time.time()
    start, end, cluster, experiment = ho.load_chromosome(shard_paths, code)
    if allowed is not None and len(cluster):
        keep = allowed[cluster]
        start, end, cluster, experiment = start[keep], end[keep], cluster[keep], experiment[keep]
    counts = ho.overlap_counts(start, end, cluster)
    histogram = ho.overlap_histogram(counts, cluster, n_clusters)
    stats = {"chrom": chrom, "hits": len(start), "hits_nonoverlapping": int((counts == 0).sum())}
    runs = {}
    if len(start) == 0:
        return code, histogram, stats, {t: None for t in thresholds}, runs, time.time() - t0
    solo = counts == 0
    all_hits = coverage(start, end, length)
    nonoverlapping = coverage(start[solo], end[solo], length)
    runs["all_hits"] = write_bedgraph(os.path.join(tmp_dir, "all_hits", f"{chrom}.bedGraph"), chrom, all_hits)
    runs["nonoverlapping_hits"] = write_bedgraph(os.path.join(tmp_dir, "nonoverlapping_hits", f"{chrom}.bedGraph"), chrom, nonoverlapping)
    runs["overlapping_hits"] = write_bedgraph(os.path.join(tmp_dir, "overlapping_hits", f"{chrom}.bedGraph"), chrom, all_hits - nonoverlapping)
    block_start, block_end = cluster_blocks(start, end, cluster)
    distinct = coverage(block_start, block_end, length)
    runs["distinct_clusters"] = write_bedgraph(os.path.join(tmp_dir, "distinct_clusters", f"{chrom}.bedGraph"), chrom, distinct)
    stats.update({"bp_hits": int((all_hits > 0).sum()), "bp_distinct_ge2": int((distinct >= 2).sum()),
                  "bp_distinct_ge3": int((distinct >= 3).sum())})
    regions = {}
    s_solo, e_solo, c_solo, x_solo = start[solo], end[solo], cluster[solo], experiment[solo]
    for t in thresholds:
        rs, re_ = run_ranges(nonoverlapping > t)
        table = pd.DataFrame({"chrom": chrom, "start": rs, "end": re_,
                              "max_nonoverlapping": range_max(nonoverlapping, rs, re_),
                              "max_all": range_max(all_hits, rs, re_),
                              "max_distinct": range_max(distinct, rs, re_)})
        regions[t] = (table, region_hits(rs, re_, s_solo, e_solo, c_solo, x_solo))
        stats[f"bp_nonoverlapping_gt{t}"] = int((nonoverlapping > t).sum())
    return code, histogram, stats, regions, runs, time.time() - t0


#### REGIONS -------------------------------------------------------------------
def describe_regions(table, hits, names, labels, top=10):
    """Per region: its hits (those overlapped by no hit of their own cluster), clusters, experiments, and the clusters
    with their hits ("name:hits", most first, the first `top`)."""
    if len(table) == 0:
        return table.assign(n_hits=[], n_clusters=[], n_experiments=[], clusters=[], labels=[])
    per = hits.groupby("region").agg(n_hits=("cluster", "size"), n_clusters=("cluster", "nunique"),
                                     n_experiments=("experiment", "nunique"))
    by_cluster = hits.groupby(["region", "cluster"]).size().rename("n").reset_index()
    by_cluster = by_cluster.sort_values(["region", "n", "cluster"], ascending=[True, False, True])
    by_cluster["text"] = names[by_cluster["cluster"].to_numpy()] + ":" + by_cluster["n"].astype(str)
    by_cluster["label"] = labels[by_cluster["cluster"].to_numpy()]
    head = by_cluster.groupby("region").head(top)
    text = head.groupby("region")["text"].agg(",".join)
    lab = by_cluster.groupby("region")["label"].agg(lambda v: ",".join(dict.fromkeys(v)))
    out = table.join(per, how="left").join(text.rename("clusters")).join(lab.rename("labels"))
    return out


def cluster_pairs(hits, names, labels, n_regions):
    """The cluster pairs in the same regions: how many regions each pair is in, most first."""
    unique = hits[["region", "cluster"]].drop_duplicates()
    pairs = unique.merge(unique, on="region")
    pairs = pairs[pairs["cluster_x"] < pairs["cluster_y"]]
    counts = pairs.groupby(["cluster_x", "cluster_y"]).size().rename("n_regions").reset_index()
    counts = counts.sort_values("n_regions", ascending=False)
    counts["frac_regions"] = counts["n_regions"] / max(n_regions, 1)
    for side in ("x", "y"):
        counts[f"cluster_{side}"] = counts[f"cluster_{side}"].to_numpy()
        counts[f"label_{side}"] = labels[counts[f"cluster_{side}"].to_numpy()]
        counts[f"cluster_{side}"] = names[counts[f"cluster_{side}"].to_numpy()]
    return counts[["cluster_x", "label_x", "cluster_y", "label_y", "n_regions", "frac_regions"]]


#### PRELIMINARY HTML ----------------------------------------------------------
def write_html(run_dir, c6_mc_path, overlap, out_path, column_desc_tsv):
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..")))  # the repository: MotifCompendium
    import MotifCompendium
    import MotifCompendium.utils.plotting as utils_plotting
    pipeline_encode = load_module("pipeline_encode", os.path.join(PIPELINE_ENCODE, "pipeline_encode.py"))
    pipeline_encode.set_default_configs()
    configs = pipeline_encode.configs.PROFILES["ENCODE"]
    VisualizeArgs, HitsCols, MetadataCols = configs["VisualizeArgs"](), configs["HitsCols"](), configs["MetadataCols"]()
    mc = MotifCompendium.load(c6_mc_path, safe=False)
    table = overlap.reindex(mc[MetadataCols.name_col].astype(str).to_numpy())
    for col in [HitsCols.hits_overlap_col, HitsCols.hits_overlap_median_col] + ho.overlap_bin_cols():
        mc[col] = table[col].to_numpy()
    counted = table[ho.overlap_bin_cols()].sum(axis=1).replace(0, np.nan).to_numpy()
    mc[HitsCols.hits_overlap_frac_col] = table[HitsCols.hits_overlap_col].to_numpy() / counted
    images = []
    for counts in table[ho.overlap_bin_cols()].to_numpy(dtype=float):
        fig = ho.plot_overlap_barplot(counts)
        images.append(None if fig is None else utils_plotting.encode_figure_as_utf8(fig))
    mc.set_images(HitsCols.hits_overlap_barplot_col, images)
    present = mc.columns() + mc.images()
    columns = [c for c in pipeline_encode.encodecluster_html_columns() if c in present] + [c for c in [
        MetadataCols.posneg_col, HitsCols.hits_total_col, HitsCols.hits_exonic_frac_col, HitsCols.hits_promoter_frac_col,
        HitsCols.hits_intronic_frac_col, HitsCols.hits_distal_frac_col, HitsCols.region_type_barplot_col,
        HitsCols.distToTSS_boxplot_col, HitsCols.hits_overlap_frac_col, HitsCols.hits_overlap_median_col,
        HitsCols.hits_overlap_barplot_col] if c in present]
    desc = pd.read_csv(column_desc_tsv, sep="\t").set_index("column_name")["column_desc"].to_dict() if column_desc_tsv else {}
    mc.summary_table_html(html_out=out_path, columns=columns, logo_trimming=VisualizeArgs.html_logo_trim, editable=True,
                          column_desc_dict={c: desc.get(c, c) for c in columns})


#### MAIN ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", default=None, help="default: <run-dir>/analysis/hits_overlap")
    ap.add_argument("--processes", type=int, default=6, help="chromosomes at once (memory: ~20 GB for chr1)")
    ap.add_argument("--shard-processes", type=int, default=16, help="files read at once, for the shards")
    ap.add_argument("--thresholds", type=int, nargs="+", default=[2, 5])
    ap.add_argument("--hg38-fasta", default=None, help="default: the run's hits stage's (encode/metadata/args_hits.json)")
    ap.add_argument("--bedgraph-to-bigwig", default=shutil.which("bedGraphToBigWig")
                    or "/oak/stanford/groups/akundaje/cmyun/software/miniconda3/envs/chrombpnet/bin/bedGraphToBigWig")
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--max-experiments", type=int, default=None, help="only the first N experiments (a smoke test)")
    args = ap.parse_args()

    run = os.path.abspath(args.run_dir)
    out = args.out_dir or os.path.join(run, "analysis", "hits_overlap")
    os.makedirs(out, exist_ok=True)
    meta_dir = os.path.join(run, "encode", "metadata")
    hits_args = json.load(open(os.path.join(meta_dir, "args_hits.json")))["parser_args"]
    fasta = args.hg38_fasta or hits_args.get("hg38") or hits_args.get("hg38_fasta")
    chroms, lengths = ho.genome_chromosomes(fasta)
    c6_meta_path = first_existing(os.path.join(meta_dir, "motifcompendium_encodecluster_filtered_metadata.tsv"),
                                  os.path.join(meta_dir, "motifcompendium_encode_filtered_metadata.tsv"),
                                  os.path.join(meta_dir, "motifcompendium_encode_metadata.tsv"))
    c6 = pd.read_csv(c6_meta_path, sep="\t", dtype=str, keep_default_na=False, low_memory=False)
    names = c6["name"].to_numpy(dtype=object)
    labels = c6["label"].to_numpy(dtype=object)
    log(f"{run}: {len(c6)} C6 clusters ({os.path.basename(c6_meta_path)}), {len(chroms)} contigs ({fasta})")

    # The experiments, in the hits stage's order (its shards' numbers)
    metadata_hits = pd.read_csv(first_existing(os.path.join(meta_dir, "motifcompendium_encodecluster_metadata_hits.tsv"),
                                               os.path.join(meta_dir, "motifcompendium_encode_metadata_hits.tsv")),
                                sep="\t", index_col=0)
    annotated_dir = os.path.join(run, "encode", "export", "hits_annotated")
    annotated = [p for p in (os.path.join(annotated_dir, f"{i}.hits.annotated.tsv.gz") for i in metadata_hits.index) if os.path.exists(p)]
    if args.max_experiments:
        annotated = annotated[: args.max_experiments]
    experiments = [os.path.basename(p).split(".")[0] for p in annotated]

    # Shards: the hits stage's (codes: its clusters; only the C6 ones are kept here), else built
    stage_shards = os.path.join(run, "encode", "export", "hits_overlap_shards")
    if os.path.exists(os.path.join(stage_shards, "clusters.tsv")) and not args.max_experiments:
        stage_clusters = pd.read_csv(os.path.join(stage_shards, "clusters.tsv"), sep="\t")["cluster"].astype(str).tolist()
        index_of = {name: i for i, name in enumerate(names)}
        remap = np.array([index_of.get(name, -1) for name in stage_clusters])
        stage_experiments = pd.read_csv(os.path.join(stage_shards, "experiments.tsv"), sep="\t", keep_default_na=False)
        shard_paths = [p for p in stage_experiments["shard"] if p]
        experiments = [os.path.basename(p).split(".")[0] for p in stage_experiments["hits_annotated"]]  # the shards' numbers
        if (remap != np.arange(len(remap)))[: len(names)].any():
            raise ValueError("the hits stage's cluster codes do not start with the C6 clusters in order: rebuild the shards")
        allowed = remap >= 0
        log(f"shards: the hits stage's ({len(shard_paths)}): {stage_shards}")
    else:
        t0 = time.time()
        log(f"shards: from {len(annotated)} annotated hits files...")
        shard_paths, n_hits, n_unplaced = build_shards(annotated, list(names), chroms, os.path.join(out, "shards"), args.shard_processes)
        allowed = None
        log(f"shards: {n_hits:,} hits of C6 clusters ({n_unplaced:,} on contigs not in the FASTA left out), {time.time() - t0:.0f} s")

    # Per chromosome, largest first
    tmp_dir = os.path.join(out, "tmp")
    for track in TRACKS:
        os.makedirs(os.path.join(tmp_dir, track), exist_ok=True)
    histogram = np.zeros((len(names), ho.HIST_MAX + 1), dtype=np.int64)
    stats, region_tables, region_hit_tables = [], {t: [] for t in args.thresholds}, {t: [] for t in args.thresholds}
    order = np.argsort(lengths)[::-1]
    with ProcessPoolExecutor(max_workers=args.processes, mp_context=multiprocessing.get_context("fork")) as ex:
        futures = [ex.submit(do_chromosome, int(code), chroms[code], lengths[code], shard_paths, allowed, len(names),
                             args.thresholds, tmp_dir) for code in order]
        for future in as_completed(futures):
            code, hist, st, regions, runs, seconds = future.result()
            histogram += hist[: len(names)]
            stats.append(st)
            for t, value in regions.items():
                if value is None:
                    continue
                table, hits = value
                offset = sum(len(x) for x in region_tables[t])
                region_tables[t].append(table.set_index(np.arange(offset, offset + len(table))))
                region_hit_tables[t].append(hits.assign(region=hits["region"] + offset))
            if st["hits"]:
                log(f"  {chroms[code]}: {st['hits']:,} hits, {seconds:.0f} s")

    # Tracks: bedGraph -> bigWig (chromosomes in the sort order bedGraphToBigWig needs)
    sizes = os.path.join(out, "chrom.sizes")
    pd.DataFrame({"chrom": chroms, "length": lengths}).to_csv(sizes, sep="\t", header=False, index=False)
    os.makedirs(os.path.join(out, "tracks"), exist_ok=True)
    for track in TRACKS:
        parts = sorted(glob.glob(os.path.join(tmp_dir, track, "*.bedGraph")), key=lambda p: os.path.basename(p)[:-len(".bedGraph")])
        merged = os.path.join(tmp_dir, f"{track}.bedGraph")
        with open(merged, "wb") as fout:
            for part in parts:
                with open(part, "rb") as fin:
                    shutil.copyfileobj(fin, fout, 1 << 24)
                os.remove(part)
        subprocess.run([args.bedgraph_to_bigwig, merged, sizes, os.path.join(out, "tracks", f"{track}.bw")], check=True)
        os.remove(merged)
        log(f"track: tracks/{track}.bw")
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Per cluster
    table = ho.overlap_table(histogram, names)
    counted = table[ho.overlap_bin_cols()].sum(axis=1)
    cluster_table = pd.DataFrame({"name": names, "label": labels, "composite": c6["composite"].to_numpy(),
                                  "label_confidence": c6["label_confidence"].to_numpy(),
                                  "n_hits": counted.to_numpy()}).set_index("name").join(table)
    cluster_table["n_hits_overlap_frac"] = cluster_table["n_hits_overlap"] / cluster_table["n_hits"].replace(0, np.nan)

    # Regions
    os.makedirs(os.path.join(out, "regions"), exist_ok=True)
    summary = [f"run: {run}", f"C6 clusters: {len(names)}; experiments: {len(experiments)}",
               f"hits of C6 clusters: {int(counted.sum()):,}; with at least one overlap (same cluster): "
               f"{int(table['n_hits_overlap'].sum()):,} ({table['n_hits_overlap'].sum() / max(counted.sum(), 1):.1%})"]
    st = pd.DataFrame(stats)
    summary.append(f"bp with hits: {int(st['bp_hits'].sum()):,}; with hits of >= 2 clusters: {int(st['bp_distinct_ge2'].sum()):,}; "
                   f">= 3: {int(st['bp_distinct_ge3'].sum()):,}")
    for t in args.thresholds:
        regions = pd.concat(region_tables[t]) if region_tables[t] else pd.DataFrame(columns=["chrom", "start", "end"])
        hits = pd.concat(region_hit_tables[t], ignore_index=True) if region_hit_tables[t] else pd.DataFrame(columns=["region", "cluster", "experiment"])
        described = describe_regions(regions, hits, names, labels)
        # Numbered by position (the genome FASTA's chromosome order, then start), whatever order the chromosomes finished
        if len(described):
            chrom_rank = {chrom: i for i, chrom in enumerate(chroms)}
            described = described.assign(_rank=described["chrom"].map(chrom_rank)).sort_values(["_rank", "start"]).drop(columns="_rank")
            described.index = np.arange(len(described))
        described.to_csv(os.path.join(out, "regions", f"nonoverlapping_gt{t}.tsv"), sep="\t", index_label="region")
        bed = pd.DataFrame({"chrom": described["chrom"], "start": described["start"], "end": described["end"],
                            "name": [f"gt{t}_{i}" for i in described.index], "score": described["max_nonoverlapping"],
                            "strand": ".", "clusters": described["clusters"]})
        bed.to_csv(os.path.join(out, "regions", f"nonoverlapping_gt{t}.bed"), sep="\t", header=False, index=False)
        pairs = cluster_pairs(hits, names, labels, len(described)) if len(hits) else pd.DataFrame()
        pairs.head(1000).to_csv(os.path.join(out, f"cluster_pairs_gt{t}.tsv"), sep="\t", index=False)
        in_regions = hits[["region", "cluster"]].drop_duplicates()["cluster"].value_counts() if len(hits) else pd.Series(dtype=int)
        cluster_table[f"n_regions_gt{t}"] = pd.Series(in_regions.to_numpy(), index=names[in_regions.index.to_numpy()]).reindex(cluster_table.index).fillna(0).astype(int)
        width = (described["end"] - described["start"]) if len(described) else pd.Series(dtype=int)
        summary.append(f"A - B > {t}: {len(described):,} regions, {int(width.sum()):,} bp (median {width.median() if len(width) else 0:.0f} bp); "
                       f"clusters per region median {described['n_clusters'].median() if len(described) else 0:.0f}, "
                       f"experiments per region median {described['n_experiments'].median() if len(described) else 0:.0f}; "
                       f"clusters in any: {int((cluster_table[f'n_regions_gt{t}'] > 0).sum())}")
        if len(pairs):
            summary.append("  most frequent cluster pairs: " + "; ".join(
                f"{r.cluster_x} + {r.cluster_y} ({r.n_regions:,})" for r in pairs.head(5).itertuples()))
    cluster_table.to_csv(os.path.join(out, "cluster_overlap.tsv"), sep="\t", index_label="name")
    st.to_csv(os.path.join(out, "chromosomes.tsv"), sep="\t", index=False)
    pd.Series(experiments, name="ENCID").to_csv(os.path.join(out, "experiments.tsv"), sep="\t", index_label="experiment")
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(summary) + "\n")
    log("\n".join(summary))

    if not args.no_html:
        c6_mc = first_existing(os.path.join(run, "encode", "mc", "motifcompendium_encodecluster_filtered.mc"),
                               os.path.join(run, "encode", "mc", "motifcompendium_encode_filtered.mc"),
                               os.path.join(run, "encode", "mc", "motifcompendium_encode.mc"))
        write_html(run, c6_mc, cluster_table, os.path.join(out, "motifcompendium_encodecluster_overlap.html"), hits_args.get("column_desc_tsv"))
        log("html: motifcompendium_encodecluster_overlap.html")
    if allowed is None and not args.keep_shards:
        shutil.rmtree(os.path.join(out, "shards"), ignore_errors=True)
    log("done")


if __name__ == "__main__":
    main()
