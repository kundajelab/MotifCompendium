"""
Genomic overlap of the FiNeMo hits of each cluster (the hits stage's per-cluster columns; analysis/encode/hits_overlap.py's
tracks): every hit mapped to a cluster of the level, against the other hits of the same cluster, over all experiments.

A hit's overlaps: the other hits of its cluster that share at least 1 bp with it (BED half-open intervals, either
strand, any experiment). The hits are first written as compact per-file shards (write_shard(): chromosome, start, end,
cluster, experiment; sorted by chromosome, with offsets), so that each chromosome can then be done on its own
(load_chromosome(), overlap_counts()) without holding every hit in memory.
"""
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import numpy as np
import pandas as pd

# One hit: chromosome code (the genome FASTA index's order), BED start / end, cluster code, experiment number
SHARD_DTYPE = np.dtype([("chrom", "<i2"), ("start", "<i4"), ("end", "<i4"), ("cluster", "<i2"), ("experiment", "<i2")])
POSITION_BITS = 28  # Positions < 2**28 = 268,435,456 (hg38's longest chromosome: chr1, 248,956,422)
HIST_MAX = 1024  # Overlaps counted exactly up to this (more: in its last bin), for the per-cluster medians
# Distribution of the overlaps per hit (the HTML figure and the n_hits_overlaps_* columns): [lower, upper) bounds
OVERLAP_BINS = ((0, 1, "0"), (1, 2, "1"), (2, 5, "2-4"), (5, 10, "5-9"), (10, 50, "10-49"), (50, None, "50+"))


def genome_chromosomes(fasta_path):
    """Chromosome names and lengths, in the FASTA index's order (<fasta>.fai)."""
    fai = pd.read_csv(fasta_path + ".fai", sep="\t", header=None, usecols=[0, 1], names=["chrom", "length"])
    if fai["length"].max() >= 2 ** POSITION_BITS:
        raise ValueError(f"{fasta_path}: a chromosome is longer than 2**{POSITION_BITS} bp")
    return fai["chrom"].astype(str).tolist(), fai["length"].astype(int).tolist()


def write_shard(hits_df, cluster_codes, chrom_codes, experiment, shard_path):
    """
    The hits of hits_df (columns chrom, start, end, hits_bed_cluster) mapped to a cluster of cluster_codes (name ->
    code), as a shard: shard_path (.npy, SHARD_DTYPE, sorted by chromosome then start) and its chromosome offsets
    (shard_path + ".offsets.npy": rows of chromosome i at [offsets[i], offsets[i + 1])). Returns the hits written and
    those on chromosomes not in chrom_codes (left out).
    """
    cluster = hits_df["hits_bed_cluster"].map(cluster_codes)
    chrom = hits_df["chrom"].map(chrom_codes)
    mapped = cluster.notna().to_numpy()
    unplaced = int((mapped & chrom.isna().to_numpy()).sum())
    keep = mapped & chrom.notna().to_numpy()
    shard = np.empty(int(keep.sum()), dtype=SHARD_DTYPE)
    shard["chrom"] = chrom.to_numpy()[keep]
    shard["start"] = hits_df["start"].to_numpy()[keep]
    shard["end"] = hits_df["end"].to_numpy()[keep]
    shard["cluster"] = cluster.to_numpy()[keep]
    shard["experiment"] = experiment
    shard = shard[np.lexsort((shard["start"], shard["chrom"]))]
    offsets = np.searchsorted(shard["chrom"], np.arange(len(chrom_codes) + 1), side="left").astype(np.int64)
    tmp = shard_path + ".tmp.npy"
    np.save(tmp, shard)
    np.save(shard_path + ".offsets.npy", offsets)
    os.replace(tmp, shard_path)
    return len(shard), unplaced


def chromosome_spans(shard_paths, n_chroms):
    """Per chromosome (0 .. n_chroms - 1): (shard path, first row, end row) of each shard with hits on it, in the
    shards' order, from their offsets (each file read once)."""
    spans = [[] for _ in range(n_chroms)]
    for path in shard_paths:
        offsets = np.load(path + ".offsets.npy")
        for chrom in np.flatnonzero(offsets[1:n_chroms + 1] > offsets[:n_chroms]):
            spans[chrom].append((path, int(offsets[chrom]), int(offsets[chrom + 1])))
    return spans


def load_chromosome(shard_paths, chrom, spans=None):
    """
    One chromosome's hits from every shard: start, end, cluster, experiment (arrays, the shards' order). Each shard's
    rows are copied into one array and its file closed before the next is opened: a run has thousands of shards, more
    than a process may have files open (a memory map holds its file open; 2026-11-15, v29: "Too many open files").
    spans: the chromosome's chromosome_spans() (else read from the shards' offsets).
    """
    if spans is None:
        spans = chromosome_spans(shard_paths, chrom + 1)[chrom]
    rows = np.empty(sum(stop - begin for _, begin, stop in spans), dtype=SHARD_DTYPE)
    filled = 0
    for path, begin, stop in spans:
        shard = np.load(path, mmap_mode="r")
        rows[filled:filled + stop - begin] = shard[begin:stop]
        filled += stop - begin
        del shard  # closes the file
    return (np.ascontiguousarray(rows["start"]), np.ascontiguousarray(rows["end"]),
            rows["cluster"].astype(np.int32), rows["experiment"].astype(np.int32))


def overlap_counts(start, end, cluster):
    """
    Per hit: how many other hits of its cluster overlap it (by >= 1 bp; one chromosome). For hit i, the hits j of its
    cluster with start_j < end_i, less those with end_j <= start_i (they start before it too), less itself; both
    counted at once for every cluster by sorting on (cluster, position) keys. A zero-length hit (end <= start) shares
    no base with any other: 0 overlaps, and it overlaps none of the others. The hits are counted in (cluster, start)
    order, so that the searched values are nearly sorted (binary searches that stay in cache, ~5x faster on tens of
    millions of hits), and returned in the input order.
    """
    if len(start) == 0:
        return np.zeros(0, dtype=np.int64)
    key = np.asarray(cluster, dtype=np.int64) << POSITION_BITS
    key_start, key_end = key | np.asarray(start, dtype=np.int64), key | np.asarray(end, dtype=np.int64)
    del key
    order = np.argsort(key_start, kind="stable")
    key_start, key_end = key_start[order], key_end[order]
    valid = key_end > key_start
    counts_ordered = np.searchsorted(key_start[valid], key_end, side="left")  # key_start[valid]: sorted
    counts_ordered -= np.searchsorted(np.sort(key_end[valid]), key_start, side="right")
    counts = np.empty(len(order), dtype=np.int64)
    counts[order] = np.where(valid, counts_ordered - 1, 0)
    return counts


def overlap_histogram(counts, cluster, n_clusters):
    """(n_clusters, HIST_MAX + 1): hits per cluster with 0, 1, ..., HIST_MAX (or more) overlaps."""
    k = np.minimum(counts, HIST_MAX)
    return np.bincount(np.asarray(cluster, dtype=np.int64) * (HIST_MAX + 1) + k,
                       minlength=n_clusters * (HIST_MAX + 1)).reshape(n_clusters, HIST_MAX + 1)


def _chromosome_histogram(shard_paths, chrom, n_clusters, spans=None):
    start, end, cluster, _ = load_chromosome(shard_paths, chrom, spans)
    return overlap_histogram(overlap_counts(start, end, cluster), cluster, n_clusters)


def summarize_overlaps(shard_paths, n_chroms, n_clusters, max_workers=4):
    """Every chromosome's overlap_histogram() of the shards' hits, summed: (n_clusters, HIST_MAX + 1). The shards'
    offsets are read once (chromosome_spans()); chromosomes without hits are skipped, the ones with the most go first."""
    total = np.zeros((n_clusters, HIST_MAX + 1), dtype=np.int64)
    spans = chromosome_spans(shard_paths, n_chroms)
    chroms = sorted((chrom for chrom in range(n_chroms) if spans[chrom]),
                    key=lambda chrom: -sum(stop - begin for _, begin, stop in spans[chrom]))
    with ProcessPoolExecutor(max_workers=max(1, max_workers), mp_context=multiprocessing.get_context("fork")) as ex:
        futures = [ex.submit(_chromosome_histogram, shard_paths, chrom, n_clusters, spans[chrom]) for chrom in chroms]
        for future in as_completed(futures):
            total += future.result()
    return total


def overlap_table(histogram, cluster_names):
    """
    Per cluster (index: name): n_hits_overlap (hits with at least one overlap), median_hit_overlaps (the median number
    of overlaps per hit; NaN without hits), n_hits_overlaps_{bin} (hits per OVERLAP_BINS bin of their overlaps). The
    fraction (n_hits_overlap / n_hits_total) is the caller's, with the other fractions.
    """
    n = histogram.sum(axis=1)
    cumulative = np.cumsum(histogram, axis=1)
    # The median: the smallest count whose cumulative share reaches half (the lower median for an even number of hits)
    median = np.where(n > 0, np.argmax(cumulative >= (n[:, None] + 1) // 2, axis=1), np.nan).astype(float)
    table = pd.DataFrame({"n_hits_overlap": n - histogram[:, 0], "median_hit_overlaps": median}, index=list(cluster_names))
    for lower, upper, label in OVERLAP_BINS:
        table[f"n_hits_overlaps_{label}"] = histogram[:, lower:(upper if upper is not None else HIST_MAX + 1)].sum(axis=1)
    return table


def overlap_bin_cols():
    """The n_hits_overlaps_{bin} columns, in OVERLAP_BINS order."""
    return [f"n_hits_overlaps_{label}" for _, _, label in OVERLAP_BINS]


# The figure's colors, per OVERLAP_BINS bin: grey for no overlap, then blues, darker with more overlaps
OVERLAP_COLORS = ("#d9d9d9", "#c6dbef", "#6baed6", "#3182bd", "#08519c", "#08306b")


def plot_overlap_barplot(counts):
    """One horizontal stacked bar: the share of a cluster's hits per OVERLAP_BINS bin (counts, in that order), as the
    region-type bar plot. None without hits."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    counts = np.nan_to_num(np.asarray(counts, dtype=float))
    if counts.sum() <= 0:
        return None
    fig, ax = plt.subplots(figsize=(4, 0.6))
    left = 0.0
    for frac, color in zip(counts / counts.sum(), OVERLAP_COLORS):
        ax.barh(0, frac, left=left, color=color, edgecolor="white")
        left += frac
    ax.set_xlim(0, 1)
    ax.axis("off")
    return fig
