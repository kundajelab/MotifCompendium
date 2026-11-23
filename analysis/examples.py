#!/usr/bin/env python3
"""Example panels of an ENCODE MotifCompendium run: its top final motifs, top composites, top BPNet ZNF motifs.

Every row: the motif's readable name and logo, then its instances (hits) in the run (the final compendium's, C6:
--run-dir/encode), as in the hits stage's annotation (encode/export/hits_annotated): the number (bar; the axis to the
top motif's of "encode", in all panels), the region types (stacked bar: promoter, exonic, intronic, distal, in
MotifCompendium's logo colours; legend under the column), the distance to the nearest TSS (box: quartiles, whiskers at
the 5th and 95th percentiles; log axis), the source assays, models and contribution types (dots: counts, profile head;
labelled under the bottom row). Logos: MotifCompendium's (LogoPlottingInput, its logomaker letters), trimmed at 2 / L
(L the motif's stored length; MotifCompendium's default trim: 1 / L).

  encode                the top --top-motifs (20) final motifs by instances; also the best label reference (TF,
                        source) and its logo, oriented as the motif
  encode-composites     the top --top-composites (5) composite final motifs by instances ("::" in the name) with
                        their core and flank subunits; under each, those two (TF, source, role), their logos aligned
                        to the composite's, as the ENCODE pipeline places them for its ISM (composite_reference_*:
                        the best pair, by the modified Bellman-Ford, of a reference motif of the core label and one
                        of the flank label); a grey box over the three rows where the two subunits' logos overlap
  bpnet-znfs            the top --top-znfs (5) BPNet ZNF motifs (C1: <run>/bpnet/{counts,profile}/mc/
                        motifcompendium_motif_filtered.mc, of the TFs with a B1H motif) by B1H alignment score, one
                        per final motif; the instances columns: its final motif's (encodecluster_name); under each,
                        the matched B1H fingers (--b1h), aligned to the motif, each scaled to its window's norm and
                        sign (the motif's units), dashed lines at their edges. The alignments: recomputed as
                        pipeline_bpnet aligns them, with the imported MotifCompendium's
                        run_modified_bellman_ford_alignment() defaults ("rev": the whole finger chain reverse
                        complemented), cached in b1h_alignments_<penalties>.tsv.gz (--realign: again); with
                        --stored-alignments, the v27 run's (smith-waterman_*: its penalties, and "rev" reverse
                        complementing each finger in place)
  bpnet-znfs-instances  as bpnet-znfs, the top final motifs by instances among those labelled a ZNF's (best label
                        reference's DBD containing --znf-dbd, C2H2-ZF) with a B1H aligned BPNet motif, each with its
                        best aligned BPNet motif (by score)

Outputs (--output-dir): encode, encode-composites, bpnet-znfs, bpnet-znfs-instances .{svg,png,tsv};
dist_to_tss_hist.npz, the scan's histograms (motifs not in it scanned and added; all again with --rescan);
b1h_alignments_<penalties>.tsv.gz, the BPNet motifs' recomputed B1H alignments (per head:position).

  python examples.py --run-dir <run> --ref-direct <reference>/ENCODE/2026/HUMAN-QC-reference-INVITRO_PFM.mc \\
      --b1h <znfs>/smith-waterman/raw/motifcompendium_b1h.mc --output-dir <run>/analysis/examples
"""
import argparse
import glob
import inspect
import logging
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

import MotifCompendium.utils.composite as utils_composite  # noqa: E402
import MotifCompendium.utils.motif as utils_motif  # noqa: E402
import MotifCompendium.utils.plotting as utils_plotting  # noqa: E402

DEFAULT_FONT = "/oak/stanford/groups/akundaje/cmyun/visualization/font/arial.ttf"
# MotifCompendium's logo colors (logomaker's "classic"); the region types in the order T, C, G, A (adjacent segments
# apart under colour blindness)
LOGO_COLORS = {"A": "#008000", "C": "#0000FF", "G": "#FFA600", "T": "#FF0000"}
REGION_TYPES = [("Promoter", LOGO_COLORS["T"]), ("Exonic", LOGO_COLORS["C"]), ("Intronic", LOGO_COLORS["G"]),
                ("Distal", LOGO_COLORS["A"])]
ASSAYS = [("ChIP", "ChIP"), ("DNASE", "DNase"), ("ATAC", "ATAC"), ("PROCAP", "PRO-cap")]
MODELS = [("TF", "BPNet"), ("Chrom", "ChromBPNet"), ("ProCap", "ProCapNet")]
CONTRIBS = [("counts", "Counts"), ("profile", "Profile")]
DOT_KEYS = {"assay": ("assays", ASSAYS), "model": ("models", MODELS), "contrib": ("contribs", CONTRIBS)}
REF_SOURCES = {"JASP": "JASPAR", "HOCO": "HOCOMOCO", "CISBP": "CIS-BP", "CDBK": "Codebook", "CAPSLX": "CAP-SELEX"}
HEAD_LABEL = {"counts": "counts head", "profile": "profile head"}
TSS_BINS = np.r_[0.0, np.logspace(0, 8, 801)]  # distance to the TSS (bp): 0, then log bins 1..1e8
INK, MUTED, BAR, OVERLAP = "#1f1f1f", "#6b6b6b", "#5a5a5a", "#e3e3e3"
TRIM = 2  # logos trimmed at TRIM / L, L the motif's stored length (MotifCompendium's default trim ("trim", True): 1 / L)

TEXT_SIZE, SMALL_SIZE, HEADER_SIZE = 7.5, 6.0, 7.5
COLUMNS = [  # (key, header, width in inches)
    ("name", "Motif", 1.6), ("logo", "Logo", 2.5), ("ref_name", "Best label reference", 1.25),
    ("ref_logo", "Reference logo", 1.7), ("hits", "Instances", 1.35), ("region", "Region type", 1.15),
    ("tss", "Distance to TSS (bp)", 1.35), ("assay", "Source assay", 0.85), ("model", "Source model", 0.75),
    ("contrib", "Contribution type", 0.75),
]


#### DATA ---------------------------------------------------------------------------------------------------------
def read_metadata(path: str) -> pd.DataFrame:
    logging.info(f"Reading {path}")
    return pd.read_hdf(path, key="metadata").reset_index(drop=True)


def read_motifs(path: str, positions) -> np.ndarray:
    """Rows of a MotifCompendium file's motifs (positions as its metadata's, in any order, repeats allowed: e.g. a
    composite's core and flank the same reference motif), without loading the rest."""
    unique, inverse = np.unique(np.asarray(positions, dtype=int), return_inverse=True)
    with h5py.File(path, "r") as f:
        rows = f["motifs"][unique]  # h5py: increasing, no repeats
    return rows[inverse]


def ref_label(name: str, tfs: dict) -> str:
    """A reference motif's TF (the reference's TF column), then its source: "KLF15 (CIS-BP)"."""
    source, _, rest = str(name).partition(".")
    tf = tfs.get(name)
    return f"{tf if isinstance(tf, str) and tf else rest} ({REF_SOURCES.get(source, source)})"


def span(motif: np.ndarray, threshold: float) -> tuple:
    """[start, end) of the positions whose total |value| is above threshold x the motif's total: the window
    MotifCompendium's trim_motif keeps."""
    totals = np.abs(motif).sum(axis=1)
    keep = np.flatnonzero(totals > threshold * totals.sum())
    return (int(keep[0]), int(keep[-1]) + 1) if len(keep) else (0, len(motif))


def window_cosines(target: np.ndarray, sub: np.ndarray) -> dict:
    """Cosine of sub placed at every start s (overhanging allowed) against |target|: s -> cosine."""
    target = np.abs(target)
    L, m = len(target), len(sub)
    out = {}
    for s in range(-m + 1, L):
        window = np.zeros((m, 4))
        lo, hi = max(0, s), min(L, s + m)
        window[lo - s:hi - s] = target[lo:hi]
        norm = np.linalg.norm(window) * np.linalg.norm(sub)
        out[s] = float((window * sub).sum() / norm) if norm else 0.0
    return out


def best_orientation(target: np.ndarray, ref: np.ndarray) -> bool:
    """Whether the reference matches the motif better reverse complemented (best cosine over all offsets)."""
    forward = max(window_cosines(target, ref).values())
    reverse = max(window_cosines(target, ref[::-1, ::-1]).values())
    return reverse > forward


def split_list(value) -> set:
    return set(x for x in str(value).split(",") if x and x != "nan")


#### DISTANCE TO TSS ----------------------------------------------------------------------------------------------
_NAMES = set()


def _init_scan(names):
    _NAMES.update(names)


def hits_cluster_col(path: str) -> str:
    """An annotated hits file's cluster column: encodecluster_name (since the level rename, 2026-11-19), else
    hits_bed_cluster (earlier runs)."""
    header = pd.read_csv(path, sep="\t", nrows=0).columns
    return "encodecluster_name" if "encodecluster_name" in header else "hits_bed_cluster"


def _scan_file(path: str) -> dict:
    """One annotated hits file: per motif of interest, the histogram of its hits' distance to the TSS."""
    cluster_col = hits_cluster_col(path)
    table = pd.read_csv(path, sep="\t", usecols=[cluster_col, "distToTSS"], dtype={cluster_col: str})
    table = table[table[cluster_col].isin(_NAMES)]
    return {name: np.histogram(np.abs(d.to_numpy(dtype=float)), TSS_BINS)[0]
            for name, d in table.groupby(cluster_col)["distToTSS"]}


def dist_to_tss(hits_dir: str, names: list, cache_path: str, processes: int, rescan: bool) -> dict:
    """Per motif, the histogram (TSS_BINS) of its hits' distance to the nearest TSS, over every annotated hits file;
    cached in cache_path (reused when it has every motif)."""
    cached = {}
    if os.path.exists(cache_path) and not rescan:
        cached = dict(np.load(cache_path, allow_pickle=False))
        if set(names) <= set(cached):
            logging.info(f"Distance to TSS: {cache_path}")
            return {n: cached[n] for n in names}
    missing = [n for n in names if n not in cached]  # the cached motifs are not scanned again
    files = sorted(glob.glob(os.path.join(hits_dir, "*.hits.annotated.tsv.gz")))
    logging.info(f"Distance to TSS: scanning {len(files)} files ({processes} processes) for {len(missing)} motifs")
    hists = {n: np.zeros(len(TSS_BINS) - 1, dtype=np.int64) for n in missing}
    with ProcessPoolExecutor(processes, initializer=_init_scan, initargs=(missing,)) as pool:
        for i, result in enumerate(pool.map(_scan_file, files, chunksize=4), start=1):
            for name, counts in result.items():
                hists[name] += counts
            if i % 500 == 0 or i == len(files):
                logging.info(f"  [{i}/{len(files)}]")
    cached.update(hists)
    np.savez(cache_path, **cached)
    logging.info(f"Saved {cache_path}")
    return {n: cached[n] for n in names}


def box_stats(hist: np.ndarray) -> dict | None:
    """Box statistics from a TSS_BINS histogram: quartiles, whiskers at the 5th and 95th percentiles (bins
    interpolated geometrically; distance 0 drawn at 1 bp)."""
    total = hist.sum()
    if total == 0:
        return None
    cum = np.cumsum(hist) / total
    lo_edges, hi_edges = np.maximum(TSS_BINS[:-1], 1.0), TSS_BINS[1:]

    def quantile(q):
        i = int(np.searchsorted(cum, q))
        prev = cum[i - 1] if i else 0.0
        frac = (q - prev) / (cum[i] - prev) if cum[i] > prev else 0.5
        return float(lo_edges[i] * (hi_edges[i] / lo_edges[i]) ** frac)

    return {"whislo": quantile(0.05), "q1": quantile(0.25), "med": quantile(0.5), "q3": quantile(0.75),
            "whishi": quantile(0.95), "fliers": [], "n": int(total)}


#### PLOT ---------------------------------------------------------------------------------------------------------
def set_plot_style(font_path: str) -> None:
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["svg.fonttype"] = "none"
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
        # The text only: the logos' letters (logomaker's "sans": font.sans-serif) stay MotifCompendium's
        plt.rcParams["font.family"] = fm.FontProperties(fname=font_path).get_name()
    else:
        logging.warning(f"Font not found, matplotlib's default used: {font_path}")
    plt.rcParams["font.size"] = TEXT_SIZE
    plt.rcParams["axes.linewidth"] = 0.6


def draw_logo(ax, motif: np.ndarray, pos: int, xmin: int, xmax: int, revcomp: bool = False,
              ylim: tuple | None = None) -> None:
    """MotifCompendium's logo (as plot_motif_stack's): the motif placed at position pos on an axis of positions xmin
    to xmax (inclusive)."""
    logo = utils_plotting.LogoPlottingInput(motif=motif, revcomp=revcomp, pos=int(pos), trim=None, encode=False, ax=ax)
    logo.set_bounds(int(xmin), int(xmax))
    utils_plotting._plot_motif_logo(logo)
    ax.set_xlim(xmin - 0.5, xmax + 0.5)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_axis_off()


def logo_trim(motif: np.ndarray) -> float:
    """The logos' trimming threshold, TRIM / L (L the stored length); 0 (zero flanks only) for a motif so flat that
    it would trim every position away."""
    trim = TRIM / motif.shape[0]
    return trim if utils_motif.trim_motif(motif, trim) is not None else 0


def draw_trimmed_logo(ax, motif: np.ndarray, width: int, revcomp: bool = False) -> None:
    """MotifCompendium's logo (as plot_motif's) of the motif trimmed at TRIM / L (L its stored length; logo_trim()),
    centred on an axis width positions wide (letters as wide in every row of a column)."""
    trim = logo_trim(motif)
    logo = utils_plotting.LogoPlottingInput(motif=motif, revcomp=revcomp, trim=("trim", trim), encode=False, ax=ax)
    utils_plotting._plot_motif_logo(logo)
    n = trimmed_length(motif)
    pad = (width - n) / 2
    ax.set_xlim(-0.5 - pad, n - 0.5 + pad)
    ax.set_axis_off()


def trimmed_length(motif: np.ndarray) -> int:
    trimmed = utils_motif.trim_motif(motif, logo_trim(motif))
    return len(trimmed) if trimmed is not None else motif.shape[0]  # all zeros: the whole (empty) motif


def text_cell(ax, text: str, sub: str | None = None) -> None:
    ax.set_axis_off()
    ax.text(0.0, 0.5 if sub is None else 0.62, text, ha="left", va="center", fontsize=TEXT_SIZE, color=INK,
            transform=ax.transAxes)
    if sub:
        ax.text(0.0, 0.22, sub, ha="left", va="center", fontsize=SMALL_SIZE, color=MUTED, transform=ax.transAxes)


def instances_cell(ax, n_hits: int, xmax: float, last: bool) -> None:
    ax.barh([0], [n_hits], height=0.55, color=BAR, linewidth=0)
    label = f"{n_hits / 1e6:,.1f}M" if n_hits >= 1e6 else f"{n_hits:,}"
    if n_hits > 0.7 * xmax:  # no room right of the bar: inside its end
        ax.text(n_hits - xmax * 0.02, 0, label, ha="right", va="center", fontsize=SMALL_SIZE, color="white")
    else:
        ax.text(n_hits + xmax * 0.02, 0, label, ha="left", va="center", fontsize=SMALL_SIZE, color=INK,
                clip_on=False)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, 0.6)
    finish_axis(ax, last, FuncFormatter(lambda x, _: f"{x / 1e6:,.0f}M"))


def region_cell(ax, fractions: list, last: bool) -> None:
    left = 0.0
    for fraction, (_, color) in zip(fractions, REGION_TYPES):
        ax.barh([0], [fraction], left=left, height=0.55, color=color, edgecolor="white", linewidth=0.8)
        left += fraction
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, 0.6)
    ax.set_xticks([0, 0.5, 1])
    finish_axis(ax, last, FuncFormatter(lambda x, _: f"{x:.0%}"))


def tss_cell(ax, stats: dict | None, last: bool) -> None:
    if stats is not None:
        ax.bxp([stats], orientation="horizontal", positions=[0], widths=0.5, showfliers=False, patch_artist=True,
               boxprops={"facecolor": "#d9d9d9", "edgecolor": INK, "linewidth": 0.6},
               medianprops={"color": INK, "linewidth": 1.0}, whiskerprops={"color": INK, "linewidth": 0.6},
               capprops={"color": INK, "linewidth": 0.6})
    ax.set_xscale("log")
    ax.set_xlim(1, 1e7)
    ax.set_ylim(-0.6, 0.6)
    ax.set_xticks([1e1, 1e3, 1e5])
    finish_axis(ax, last)


def finish_axis(ax, last: bool, formatter=None) -> None:
    """Only the bottom row keeps its x axis."""
    ax.set_yticks([])
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    if last:
        ax.tick_params(axis="x", labelsize=SMALL_SIZE, length=2, width=0.6, pad=1)
        if formatter is not None:
            ax.xaxis.set_major_formatter(formatter)
    else:
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks([])
        ax.minorticks_off()


def dots_cell(ax, present: set, keys: list, last: bool) -> None:
    """Filled: present. The bottom row's x axis labels the items."""
    x = np.arange(len(keys))
    filled = [k in present for k, _ in keys]
    ax.scatter(x, np.zeros(len(x)), s=22, facecolors=[INK if f else "none" for f in filled], edgecolors=INK,
               linewidths=0.6, zorder=3, clip_on=False)
    ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if last:
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in keys], rotation=90, fontsize=SMALL_SIZE, color=INK)
        ax.tick_params(axis="x", length=0, pad=3)
    else:
        ax.set_xticks([])


def headers(fig, grid, row: int, columns: list) -> None:
    for c, (key, header, _) in enumerate(columns):
        ax = fig.add_subplot(grid[row, c])
        ax.set_axis_off()
        left = key in ("name", "ref_name")
        ax.text(0.0 if left else 0.5, 1.0, header, ha="left" if left else "center", va="top", fontsize=HEADER_SIZE,
                color=INK, fontweight="bold", transform=ax.transAxes)


def stats_cells(fig, grid, row: int, columns: list, motif: dict, xmax: float, last: bool) -> None:
    """The instances, region, TSS, assay, model and contribution columns of one motif, in its (first) row; the
    region type legend under the bottom row's."""
    for c, (key, _, _) in enumerate(columns):
        if key not in ("hits", "region", "tss") and key not in DOT_KEYS:
            continue
        ax = fig.add_subplot(grid[row, c])
        if key == "hits":
            instances_cell(ax, motif["n_hits"], xmax, last)
        elif key == "region":
            region_cell(ax, motif["regions"], last)
            if last:
                region_legend(ax)
        elif key == "tss":
            tss_cell(ax, motif["tss"], last)
        else:
            field, keys = DOT_KEYS[key]
            dots_cell(ax, motif[field], keys, last)


def axis_cells(fig, grid, row: int, columns: list, xmax: float) -> None:
    """The stats columns' x axes alone, in their own row (under every row and subrow above it): instances, region
    types (its legend under it), distance to the TSS, the dot columns' item labels."""
    for c, (key, _, _) in enumerate(columns):
        if key not in ("hits", "region", "tss") and key not in DOT_KEYS:
            continue
        ax = fig.add_subplot(grid[row, c])
        ax.patch.set_visible(False)
        if key == "hits":
            ax.set_xlim(0, xmax)
            finish_axis(ax, True, FuncFormatter(lambda x, _: f"{x / 1e6:,.0f}M"))
        elif key == "region":
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1])
            finish_axis(ax, True, FuncFormatter(lambda x, _: f"{x:.0%}"))
            region_legend(ax)
        elif key == "tss":
            ax.set_xscale("log")
            ax.set_xlim(1, 1e7)
            ax.set_xticks([1e1, 1e3, 1e5])
            finish_axis(ax, True)
        else:
            dots_cell(ax, set(), DOT_KEYS[key][1], True)
            for artist in ax.collections:  # the labels only
                artist.remove()


def panel_figure(columns: list, heights: list):
    """A figure of exact row heights and column widths (inches); no layout engine to rearrange them."""
    widths = [w for *_, w in columns]
    fig = plt.figure(figsize=(sum(widths), sum(heights)))
    grid = fig.add_gridspec(len(heights), len(columns), width_ratios=widths, height_ratios=heights, left=0, right=1,
                            bottom=0, top=1, wspace=0.08, hspace=0)
    return fig, grid


def region_legend(ax) -> None:
    """Under the region type column's bottom axis (below its tick labels)."""
    handles = [mpl.patches.Patch(facecolor=color, edgecolor="none", label=label) for label, color in REGION_TYPES]
    height = ax.get_position().height * ax.figure.get_size_inches()[1]  # inches
    ax.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=SMALL_SIZE, handlelength=1.0,
              handleheight=0.8, columnspacing=0.8, handletextpad=0.4, borderaxespad=0,
              bbox_to_anchor=(0.5, -0.2 / height))


def save(fig, path_stem: str) -> None:
    for fmt in ("svg", "png"):
        fig.savefig(f"{path_stem}.{fmt}", format=fmt, dpi=300, bbox_inches="tight", transparent=True)
        logging.info(f"Saved {path_stem}.{fmt}")
    plt.close(fig)


#### PANELS -------------------------------------------------------------------------------------------------------
HEADER_H, ROW_H, SUB_H, FINGER_H, GAP_H, AXIS_H = 0.25, 0.42, 0.36, 0.26, 0.14, 0.02  # inches


def motif_record(row: pd.Series, motif: np.ndarray, hists: dict) -> dict:
    """A final motif's row values: its stored motif (L positions) and the motif without its zero flanks (the
    alignments' coordinates)."""
    return {
        "name": row["name"], "readable": row["label_readable"], "stored": motif, "L": motif.shape[0],
        "motif": utils_motif.trim_motif(motif, 0), "n_hits": int(row["n_hits_total"]),
        "regions": [float(row[f"n_hits_{label}_frac"]) for label, _ in REGION_TYPES],
        "tss": box_stats(hists[row["name"]]), "assays": split_list(row["assay"]), "models": split_list(row["atlas"]),
        "contribs": split_list(row["head"]),
    }


def common_columns(motif: dict) -> dict:
    """The TSV columns every panel has."""
    stats = motif["tss"] or {}
    return {"name": motif["name"], "readable_name": motif["readable"], "n_instances": motif["n_hits"],
            **{f"{label.lower()}_fraction": f for (label, _), f in zip(REGION_TYPES, motif["regions"])},
            **{f"dist_to_tss_{k}": stats.get(k) for k in ("whislo", "q1", "med", "q3", "whishi")},
            **{field: ",".join(label for k, label in keys if k in motif[field]) for field, keys in DOT_KEYS.values()}}


def write_table(rows: list, path_stem: str) -> None:
    pd.DataFrame(rows).to_csv(f"{path_stem}.tsv", sep="\t", index=False)
    logging.info(f"Saved {path_stem}.tsv")


def panel_encode(motifs: list, refs: list, xmax: float, path_stem: str) -> None:
    """One row per motif: name, logo, best label reference (TF, source) and its logo, then the instances columns.
    Logos: MotifCompendium's, trimmed at TRIM / L, centred on a common width per column (letters equally wide)."""
    columns = COLUMNS
    n = len(motifs)
    fig, grid = panel_figure(columns, [HEADER_H] + [ROW_H] * n)
    headers(fig, grid, 0, columns)
    width = max(trimmed_length(m["stored"]) for m in motifs)
    ref_width = max([trimmed_length(r["stored"]) for r in refs if r] or [1])
    rows = []
    for i, (m, ref) in enumerate(zip(motifs, refs), start=1):
        text_cell(fig.add_subplot(grid[i, 0]), m["readable"], m["name"])
        draw_trimmed_logo(fig.add_subplot(grid[i, 1]), m["stored"], width)
        if ref:
            text_cell(fig.add_subplot(grid[i, 2]), ref["label"])
            draw_trimmed_logo(fig.add_subplot(grid[i, 3]), ref["stored"], ref_width, revcomp=ref["revcomp"])
        stats_cells(fig, grid, i, columns, m, xmax, i == n)
        rows.append({**common_columns(m), "best_label_reference": ref["name"] if ref else None,
                     "reference_revcomp": ref["revcomp"] if ref else None})
    save(fig, path_stem)
    write_table(rows, path_stem)


def subunit_overlaps(subunits: list) -> list:
    """[start, end) intervals on the composite of the positions two or more subunits' logos cover (two subunits:
    their overlap, if any; three: any two of them), left to right."""
    covered = {}
    for u in subunits:
        for x in range(u["display_start"], u["display_start"] + len(u["display"])):
            covered[x] = covered.get(x, 0) + 1
    shared = sorted(x for x, n in covered.items() if n >= 2)
    intervals = []
    for x in shared:
        if intervals and intervals[-1][1] == x:
            intervals[-1][1] = x + 1
        else:
            intervals.append([x, x + 1])
    return [tuple(i) for i in intervals]


def overlaps_text(intervals: list) -> str | None:
    """The overlaps, inclusive: "a-b" (several: ";"-separated); None if none."""
    return ";".join(f"{a}-{b - 1}" for a, b in intervals) or None


def panel_composites(composites: list, xmax: float, path_stem: str) -> None:
    """Per composite: its row (name, logo, instances columns), then its two or three subunits' (TF, source, role:
    core, flank, subflank; logo aligned to the composite's); grey boxes over its rows where two or more subunits
    overlap; the x axes
    under the last subrow. Logos: MotifCompendium's, on the composite's positions: each subunit trimmed at TRIM / L
    (L its stored length), the window the composite's TRIM / L span widened to its subunits (as plot_motif_stack's
    trim of a stack)."""
    columns = [c for c in COLUMNS if c[0] not in ("ref_name", "ref_logo")]
    heights = [HEADER_H]
    for k, comp in enumerate(composites):
        heights += [ROW_H] + [SUB_H] * len(comp["subunits"]) + ([GAP_H] if k < len(composites) - 1 else [])
    heights += [AXIS_H]  # the x axes, under the last subrow
    fig, grid = panel_figure(columns, heights)
    headers(fig, grid, 0, columns)
    rows, r = [], 1
    for k, comp in enumerate(composites):
        m, subunits = comp["record"], comp["subunits"]
        s, e = span(m["motif"], TRIM / m["L"])
        xmin = min([s] + [u["display_start"] for u in subunits])
        xmax_logo = max([e] + [u["display_start"] + len(u["display"]) for u in subunits]) - 1
        overlaps = subunit_overlaps(subunits)
        if overlaps:  # behind the logos, over the composite's and its subunits' rows
            ax_box = fig.add_subplot(grid[r:r + 1 + len(subunits), 1])
            ax_box.set_zorder(-1)
            ax_box.set_xlim(xmin - 0.5, xmax_logo + 0.5)
            ax_box.set_ylim(0, 1)
            for lo, hi in overlaps:
                ax_box.add_patch(mpl.patches.Rectangle((lo - 0.5, 0), hi - lo, 1, facecolor=OVERLAP,
                                                       edgecolor="none"))
            ax_box.set_axis_off()
        text_cell(fig.add_subplot(grid[r, 0]), m["readable"], m["name"])
        draw_logo(fig.add_subplot(grid[r, 1]), m["motif"], 0, xmin, xmax_logo)
        for j, u in enumerate(subunits, start=1):
            text_cell(fig.add_subplot(grid[r + j, 0]), u["label"], u["role"])
            draw_logo(fig.add_subplot(grid[r + j, 1]), u["display"], u["display_start"], xmin, xmax_logo)
        stats_cells(fig, grid, r, columns, m, xmax, False)
        rows.append({**common_columns(m), "motif_length": len(m["motif"]),
                     "overlap": overlaps_text(overlaps),
                     **{f"subunit{j}_{key}": u[key] for j, u in enumerate(subunits, 1)
                        for key in ("role", "name", "orientation", "start", "end", "score")}})
        r += 1 + len(subunits) + 1
    axis_cells(fig, grid, len(heights) - 1, columns, xmax)
    save(fig, path_stem)
    write_table(rows, path_stem)


def panel_znfs(znfs: list, xmax: float, path_stem: str) -> None:
    """Per ZNF motif: its row (name, logo, its final motif's instances columns), then its matched B1H fingers, one
    per row under the logo, each at the height of the motif window it matched; dashed lines at the fingers' edges
    (logo red: start, logo blue: end) over the motif and every finger; the x axes under the last finger. The motif's
    logo: MotifCompendium's, trimmed at TRIM / L, widened to every finger."""
    columns = [c for c in COLUMNS if c[0] not in ("ref_name", "ref_logo")]
    heights = [HEADER_H]
    for k, z in enumerate(znfs):
        heights += [ROW_H * 1.2] + [FINGER_H] * len(z["fingers"]) + ([GAP_H] if k < len(znfs) - 1 else [])
    heights += [AXIS_H]  # the x axes, under the last finger
    fig, grid = panel_figure(columns, heights)
    headers(fig, grid, 0, columns)
    rows, r = [], 1
    for k, z in enumerate(znfs):
        m, motif, fingers = z["record"], z["motif"], z["fingers"]
        starts = [f["start"] for f in fingers]
        s, e = span(motif, TRIM / z["L"])
        xmin, xmax_logo = min([s] + starts), max([e] + [x + 3 for x in starts]) - 1
        text_cell(fig.add_subplot(grid[r, 0]), m["readable"], z["detail"])
        ax_logo = fig.add_subplot(grid[r, 1])
        draw_logo(ax_logo, motif, 0, xmin, xmax_logo)
        n_f = len(fingers)
        text_cell(fig.add_subplot(grid[r + 1:r + 1 + n_f, 0]), "B1H", z["isoform"])
        # Fingers on the motif's scale: its letters' heights at their window
        heights_f = [f["motif"].sum(axis=1) for f in fingers]
        ylim = (min(0.0, min(h.min() for h in heights_f)) * 1.05, max(0.0, max(h.max() for h in heights_f)) * 1.05)
        axes = [ax_logo]
        for j, f in enumerate(fingers):
            ax = fig.add_subplot(grid[r + 1 + j, 1])
            draw_logo(ax, f["motif"], f["start"], xmin, xmax_logo, ylim=ylim)
            ax.text(xmin - 0.5, sum(ylim) / 2, f"F{f['finger'] + 1} ", ha="right", va="center", fontsize=SMALL_SIZE,
                    color=MUTED)
            axes.append(ax)
        for ax in axes:  # every matched finger's edges, over the motif and each finger
            for x in starts:
                ax.axvline(x - 0.5, color=LOGO_COLORS["T"], linestyle="--", linewidth=0.4, alpha=0.7)
                ax.axvline(x + 2.5, color=LOGO_COLORS["C"], linestyle="--", linewidth=0.4, alpha=0.7)
        stats_cells(fig, grid, r, columns, m, xmax, False)
        rows.append({**common_columns(m), "bpnet_motif": z["c1_name"], "head": z["head"],
                     "b1h_score": z["score"], "b1h_isoform": z["isoform"], "orientation": z["orientation"],
                     "alignment": z["alignment"],
                     "fingers": ",".join(f"F{f['finger'] + 1}@{f['start']}" for f in fingers)})
        r += 1 + n_f + 1
    axis_cells(fig, grid, len(heights) - 1, columns, xmax)
    save(fig, path_stem)
    write_table(rows, path_stem)


#### SELECTION ----------------------------------------------------------------------------------------------------
COMPOSITE_REF = "composite_reference"  # The pipeline's subunits (pipeline_encode: identify_composites): 0, 1, 2
COMPOSITE_ROLES = ("core", "flank", "subflank")


def has_composite_reference(encode: pd.DataFrame) -> pd.Series:
    """The composites with their two subunits: a reference motif of the core label and one of the flank label."""
    return encode[f"{COMPOSITE_REF}_name0"].notna() & encode[f"{COMPOSITE_REF}_name1"].notna()


def select_composites(encode: pd.DataFrame, n: int) -> pd.DataFrame:
    """The top n composites ("::" in the name) by hits with their core and flank reference subunits (and the
    subflank's, a tri-composite's)."""
    composite = encode["simple_name"].astype(str).str.contains("::", regex=False)
    paired = has_composite_reference(encode)
    ranked = encode[composite].sort_values("n_hits_total", ascending=False)
    chosen = ranked[paired.loc[ranked.index]].head(n)
    skipped = ranked[~paired.loc[ranked.index]]
    skipped = skipped[skipped["n_hits_total"] > chosen["n_hits_total"].min()]
    if len(skipped):
        logging.info(f"Composites above the {n}th left out (no core and flank reference): {skipped['name'].tolist()}")
    return chosen


def composite_subunits(row: pd.Series, stored: np.ndarray, ref: pd.DataFrame, ref_path: str, tfs: dict) -> list:
    """The composite's subunits as the ENCODE pipeline places them for its ISM (identify_composites(): the best set,
    by the modified Bellman-Ford, of a reference motif of each of its core, flank and, a tri-composite's, subflank
    labels): per role (0: core, 1: flank, 2: subflank; those with a composite_reference_name), its
    composite_reference_name, _alignment_rc, _start, _end (the stored motif's columns) and _score. Each subunit: the reference motif IC-scaled, its span as Bellman trims it (subunit_trim_spans()), reverse
    complemented when matched so, at its start on the motif without its zero flanks; drawn ("display") trimmed at
    TRIM / M (M the reference's length) within that span, at the position that keeps the placement."""
    first_col = int(np.flatnonzero(np.abs(stored).sum(axis=1) > 0)[0])
    names = []
    for j in range(len(COMPOSITE_ROLES)):  # core, flank, and a tri-composite's subflank
        name = row.get(f"{COMPOSITE_REF}_name{j}")
        if not isinstance(name, str) or not name:
            break
        names.append(name)
    positions = [int(np.flatnonzero(ref["name"].to_numpy() == name)[0]) for name in names]
    stack = utils_motif.ic_scale(read_motifs(ref_path, positions))  # as the pipeline loads its references
    spans = utils_composite.subunit_trim_spans(stack, True, ic_scale=True)  # Bellman's trimming
    M = stack.shape[1]
    subunits = []
    for j, (name, full, (s0, s1)) in enumerate(zip(names, stack, spans)):
        rc = bool(row[f"{COMPOSITE_REF}_alignment_rc{j}"])
        start = int(row[f"{COMPOSITE_REF}_start{j}"]) - first_col  # on the motif without its zero flanks
        if rc:
            full, (s0, s1) = full[::-1, ::-1], (M - s1, M - s0)
        a2, b2 = span(full, TRIM / M)
        a2, b2 = max(a2, s0), min(b2, s1)
        subunits.append({"name": name, "label": ref_label(name, tfs), "role": COMPOSITE_ROLES[j],
                         "orientation": "rev" if rc else "for", "start": start, "end": start + (s1 - s0),
                         "score": float(row[f"{COMPOSITE_REF}_score{j}"]), "motif": full[s0:s1],
                         "display": full[a2:b2], "display_start": start + a2 - s0})
    return subunits


def composite_items(rows: pd.DataFrame, encode_path: str, ref: pd.DataFrame, ref_path: str, hists: dict,
                    tfs: dict) -> list:
    """panel_composites()'s composites: per row (of the final compendium's metadata, its index the motif's row),
    its record and its subunits (core, flank; a tri-composite's subflank)."""
    items = []
    for (_, row), motif in zip(rows.iterrows(), read_motifs(encode_path, rows.index.to_numpy())):
        record = motif_record(row, motif, hists)
        items.append({"record": record, "subunits": composite_subunits(row, motif, ref, ref_path, tfs)})
        overlaps = overlaps_text(subunit_overlaps(items[-1]["subunits"]))
        logging.info(f"{row['name']}: " + ", ".join(f"{u['role']} {u['name']} {u['orientation']} at {u['start']}"
                                                   for u in items[-1]["subunits"])
                     + f"; overlap: {overlaps or 'none'}")
    return items


def bpnet_c0_motifs(run_dir: str, encode_names: set, b1h_tfs: set) -> pd.DataFrame:
    """The BPNet C1 motifs (both heads) of the TFs with a B1H motif whose final motif is in the final compendium."""
    frames = []
    for head in ("counts", "profile"):
        path = os.path.join(run_dir, "bpnet", head, "mc", "motifcompendium_motif_filtered.mc")
        c1 = read_metadata(path)
        frames.append(c1.assign(_path=path, _position=np.arange(len(c1)), _head=head))
    c1 = pd.concat(frames, ignore_index=True)
    return c1[c1["target"].isin(b1h_tfs) & c1["encodecluster_name"].isin(encode_names)].copy()


ALIGNMENT_PENALTIES = ("overlap_penalty_f1", "overlap_penalty_f2", "skip_penalty_f1", "skip_penalty_f2",
                       "skip_penalty_l1", "skip_penalty_l2")


def alignment_defaults() -> dict:
    """run_modified_bellman_ford_alignment()'s default penalties (the MotifCompendium imported)."""
    signature = inspect.signature(utils_composite.run_modified_bellman_ford_alignment)
    return {k: signature.parameters[k].default for k in ALIGNMENT_PENALTIES}


def _realign_chunk(tasks: list) -> list:
    """Per task (key, motif without zero flanks, [(isoform, IC-scaled fingers (F x 3, 4))]): its best alignment over
    the isoforms (a later one replaces it only with a higher score, as pipeline_bpnet), the defaults' penalties."""
    out = []
    for key, cwm, isoforms in tasks:
        best = (0.0, None, None, "")
        for name, protein in isoforms:
            score, _, _, orient, _, _, _, actions, _, _ = utils_composite.run_modified_bellman_ford_alignment(
                target_motif=cwm, reference_motif=protein)
            if score > best[0]:
                best = (float(score), name, orient, ";".join(actions))
        out.append((key, *best))
    return out


def realign_b1h(c1: pd.DataFrame, b1h: pd.DataFrame, b1h_path: str, processes: int, cache_dir: str,
                realign: bool) -> pd.DataFrame:
    """The C1 motifs' B1H alignments recomputed with run_modified_bellman_ford_alignment()'s defaults, as
    pipeline_bpnet aligns them (each motif to every isoform of its TF, the B1H IC-scaled, both without zero flanks;
    the best score): smith-waterman_score, _name, _orientation, _action replaced. Cached per penalty set in
    cache_dir (b1h_alignments_<penalties>.tsv.gz)."""
    penalties = alignment_defaults()
    tag = "_".join(f"{k.replace('_penalty_', '')}{v:g}" for k, v in penalties.items())
    cache_path = os.path.join(cache_dir, f"b1h_alignments_{tag}.tsv.gz")
    keys = (c1["_head"] + ":" + c1["_position"].astype(str)).to_numpy()
    cached = None
    if os.path.exists(cache_path) and not realign:
        cached = pd.read_csv(cache_path, sep="\t", index_col="key", keep_default_na=False)
        if not set(keys) <= set(cached.index):
            cached = None
    if cached is None:
        proteins = utils_motif.ic_scale(read_motifs(b1h_path, np.arange(len(b1h))))
        by_tf = {}
        for j, row in b1h.iterrows():
            by_tf.setdefault(row["TF"], []).append((row["name"], utils_motif.trim_motif(proteins[j], 0)))
        tasks = []
        for path, group in c1.groupby("_path", sort=False):
            motifs = read_motifs(path, group["_position"].to_numpy())
            for (_, row), motif in zip(group.iterrows(), motifs):
                tasks.append((f"{row['_head']}:{row['_position']}", utils_motif.trim_motif(motif, 0),
                              by_tf[row["target"]]))
        chunks = [tasks[k:k + 50] for k in range(0, len(tasks), 50)]
        logging.info(f"B1H alignments: {len(tasks)} motifs, {sum(len(t[2]) for t in tasks)} alignments "
                     f"({processes} processes; {penalties})")
        rows = []
        # spawn, not fork: a forked worker cannot use CUDA once the parent has initialized it, which importing
        # v1point1's MotifCompendium.utils.composite does (cp.cuda.runtime.getDeviceCount())
        with ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, chunk_out in enumerate(pool.map(_realign_chunk, chunks), start=1):
                rows += chunk_out
                if i % 50 == 0 or i == len(chunks):
                    logging.info(f"  [{i}/{len(chunks)}]")
        cached = pd.DataFrame(rows, columns=["key", "score", "name", "orientation", "action"]).set_index("key")
        cached.to_csv(cache_path, sep="\t")
        logging.info(f"Saved {cache_path}")
    else:
        logging.info(f"B1H alignments: {cache_path}")
    aligned = cached.loc[keys]
    c1 = c1.copy()
    c1["smith-waterman_score"] = aligned["score"].astype(float).to_numpy()
    c1["smith-waterman_name"] = aligned["name"].to_numpy()
    c1["smith-waterman_orientation"] = aligned["orientation"].to_numpy()
    c1["smith-waterman_action"] = aligned["action"].to_numpy()
    return c1


def select_znfs_by_score(c1: pd.DataFrame, n: int) -> pd.DataFrame:
    """The top n by B1H alignment score, the best one per final motif."""
    return c1.sort_values("smith-waterman_score", ascending=False).drop_duplicates("encodecluster_name").head(n)


def select_znfs_by_instances(c1: pd.DataFrame, encode: pd.DataFrame, ref: pd.DataFrame, dbd: str,
                             n: int) -> pd.DataFrame:
    """The final motifs labelled a ZNF's (their best label reference's DBD, HumanTF_DBD, contains dbd) with a B1H
    aligned BPNet motif, the top n by instances; each with its best aligned BPNet motif (by score)."""
    best = c1.sort_values("smith-waterman_score", ascending=False).drop_duplicates("encodecluster_name")
    final = encode.set_index("name")
    best = best.assign(_n_hits=best["encodecluster_name"].map(final["n_hits_total"]).to_numpy(),
                       _dbd=best["encodecluster_name"].map(final["best_label_reference_name0"])
                       .map(ref.set_index("name")["HumanTF_DBD"]).to_numpy())
    best = best.sort_values("_n_hits", ascending=False)
    is_znf = best["_dbd"].astype(str).str.contains(dbd, regex=False)
    left_out = best[~is_znf & (best["_n_hits"] > best.loc[is_znf, "_n_hits"].head(n).min())]
    if len(left_out):
        logging.info(f"By instances, left out (best label reference not {dbd}): "
                     + ", ".join(f"{a} ({b})" for a, b in zip(left_out["encodecluster_name"], left_out["_dbd"])))
    return best[is_znf].head(n)


def znf_fingers(row: pd.Series, b1h: pd.DataFrame, b1h_path: str, motif: np.ndarray, chain_rev: bool) -> list:
    """The matched B1H fingers of a ZNF motif: IC-scaled 3-bp finger PPMs, each at its matched position on the
    trimmed motif (smith-waterman_action: F<f>@match@L<l>, l on the motif padded by 2 bp), reverse complemented
    when "rev", on the motif's scale (as the alignment's: L2-normalized, times the energy of the motif window it sits
    on, with that window's sign). "rev": with chain_rev (MotifCompendium since acede55), the whole finger chain
    reverse complemented, its finger f being finger F-1-f; otherwise (the v27 run's stored alignments) each finger
    reverse complemented in place. "finger": the B1H finger's own index."""
    position = int(np.flatnonzero(b1h["name"].to_numpy() == row["smith-waterman_name"])[0])
    protein = read_motifs(b1h_path, [position])[0]
    fingers = utils_motif.trim_motif(utils_motif.ic_scale(protein[np.newaxis])[0], 0).reshape(-1, 3, 4)
    rev = row["smith-waterman_orientation"] == "rev"
    out = []
    for action in str(row["smith-waterman_action"]).split(";"):
        match = re.fullmatch(r"F(\d+)@match@L(\d+)", action)
        if match:
            f, l = int(match.group(1)), int(match.group(2))
            start = l - 2
            f = len(fingers) - 1 - f if rev and chain_rev else f
            finger = fingers[f][::-1, ::-1] if rev else fingers[f]
            window = motif[max(0, start):max(0, start + 3)]
            norm = np.linalg.norm(finger)
            scale = np.linalg.norm(window) / norm if norm else 0.0
            sign = -1.0 if window.sum() < 0 else 1.0
            out.append({"finger": f, "start": start, "motif": finger * scale * sign})
    return out


def znf_items(znfs: pd.DataFrame, encode: pd.DataFrame, encode_path: str, b1h: pd.DataFrame, b1h_path: str,
              hists: dict, alignment: str, chain_rev: bool) -> list:
    """panel_znfs()'s ZNF motifs: per BPNet motif (a row of bpnet_c0_motifs(), aligned), its final motif's record,
    the motif without its zero flanks and its matched B1H fingers."""
    final_positions = {name: int(i) for i, name in enumerate(encode["name"])}
    items = []
    for _, row in znfs.iterrows():
        stored = read_motifs(row["_path"], [row["_position"]])[0]
        motif = utils_motif.trim_motif(stored, 0)
        erow = encode.iloc[final_positions[row["encodecluster_name"]]]
        record = motif_record(erow, read_motifs(encode_path, [final_positions[erow["name"]]])[0], hists)
        items.append({"record": record, "motif": motif, "L": stored.shape[0],
                      "fingers": znf_fingers(row, b1h, b1h_path, motif, chain_rev),
                      "isoform": row["smith-waterman_name"], "score": float(row["smith-waterman_score"]),
                      "orientation": row["smith-waterman_orientation"], "c1_name": row["name"],
                      "head": row["_head"], "alignment": alignment,
                      "detail": f"{row['target']} ChIP-seq, {row['biosample']}\n{HEAD_LABEL[row['_head']]}; "
                                f"final: {erow['name']}"})
    return items


#### MAIN ---------------------------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="The ENCODE MotifCompendium run")
    parser.add_argument("--ref-direct", required=True,
                        help="The reference motifs of the best labels and the composites' subunits (PFMs)")
    parser.add_argument("--b1h", required=True, help="The B1H ZNF motifs (one row per isoform, 3-bp fingers)")
    parser.add_argument("--output-dir", help="Default: <run-dir>/analysis/examples")
    parser.add_argument("--top-motifs", type=int, default=20)
    parser.add_argument("--top-composites", type=int, default=5)
    parser.add_argument("--top-znfs", type=int, default=5)
    parser.add_argument("--znf-dbd", default="C2H2-ZF",
                        help="bpnet-znfs-instances: a ZNF motif's best label reference's DBD contains this "
                             "(default: C2H2-ZF)")
    parser.add_argument("--stored-alignments", action="store_true",
                        help="The ZNF panels: the v27 run's stored B1H alignments (its penalties and \"rev\"), not "
                             "recomputed with the MotifCompendium imported")
    parser.add_argument("--realign", action="store_true", help="Recompute the B1H alignments (not the cached ones)")
    parser.add_argument("--processes", type=int, default=24,
                        help="The hits scan's processes (the B1H alignments: at most 16, GPU contexts)")
    parser.add_argument("--rescan", action="store_true", help="Scan the hits again (not the cached histograms)")
    parser.add_argument("--font-path", default=DEFAULT_FONT)
    return parser.parse_args()


def encode_mc_path(run_dir):
    """The run's C6 compendium: motifcompendium_encodecluster_filtered.mc (since the level rename, 2026-11-19), else
    motifcompendium_encode_filtered.mc (runs with the C6 filter, 2026-11-09 on: v29, v30), else motifcompendium_encode.mc
    (earlier runs)."""
    for name in ("motifcompendium_encodecluster_filtered.mc", "motifcompendium_encode_filtered.mc", "motifcompendium_encode.mc"):
        path = os.path.join(run_dir, "encode", "mc", name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"no C6 compendium in {run_dir}/encode/mc")


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output_dir = args.output_dir or os.path.join(args.run_dir, "analysis", "examples")
    os.makedirs(output_dir, exist_ok=True)
    encode_path = encode_mc_path(args.run_dir)
    encode = read_metadata(encode_path)
    ref = read_metadata(args.ref_direct)
    b1h = read_metadata(args.b1h)

    tfs = dict(zip(ref["name"], ref["TF"]))
    logging.info(f"MotifCompendium: {os.path.dirname(utils_composite.__file__)}")

    # The motifs of the panels; the BPNet motifs' B1H alignments (recomputed, or the v27 run's)
    top = encode.sort_values("n_hits_total", ascending=False).head(args.top_motifs)
    composites = select_composites(encode, args.top_composites)
    znf_c0 = bpnet_c0_motifs(args.run_dir, set(encode["name"]), set(b1h["TF"]))
    if args.stored_alignments:
        alignment = "v27 stored (overlap 0.02/0.1, skip_f 0.1/0.1, skip_l 0.02/0.1; rev: fingers rc in place)"
    else:
        znf_c0 = realign_b1h(znf_c0, b1h, args.b1h, min(args.processes, 16), output_dir, args.realign)
        alignment = "recomputed (" + ", ".join(f"{k} {v:g}" for k, v in alignment_defaults().items()) + ")"
    logging.info(f"B1H alignments: {alignment}")
    znf_c0 = znf_c0[znf_c0["smith-waterman_score"].fillna(0) > 0]
    znf_panels = {"bpnet-znfs": select_znfs_by_score(znf_c0, args.top_znfs),
                  "bpnet-znfs-instances": select_znfs_by_instances(znf_c0, encode, ref, args.znf_dbd, args.top_znfs)}
    names = list(dict.fromkeys(list(top["name"]) + list(composites["name"])
                               + [n for z in znf_panels.values() for n in z["encodecluster_name"]]))
    hists = dist_to_tss(os.path.join(args.run_dir, "encode", "export", "hits_annotated"), names,
                        os.path.join(output_dir, "dist_to_tss_hist.npz"), args.processes, args.rescan)
    xmax = float(top["n_hits_total"].max())
    set_plot_style(args.font_path)

    # (1) The top motifs, with their best label references
    motifs = read_motifs(encode_path, top.index.to_numpy())
    records = [motif_record(row, motif, hists) for (_, row), motif in zip(top.iterrows(), motifs)]
    ref_positions = {name: int(i) for i, name in enumerate(ref["name"])}
    refs = []
    for (_, row), record in zip(top.iterrows(), records):
        name = row["best_label_reference_name0"]
        if not isinstance(name, str) or name not in ref_positions:
            refs.append(None)
            continue
        stored = utils_motif.ic_scale(read_motifs(args.ref_direct, [ref_positions[name]]))[0]
        refs.append({"name": name, "label": ref_label(name, tfs), "stored": stored,
                     "revcomp": best_orientation(record["motif"], utils_motif.trim_motif(stored, 0))})
    panel_encode(records, refs, xmax, os.path.join(output_dir, "encode"))

    # (2) The top composites, with their core and flank reference subunits
    panel_composites(composite_items(composites, encode_path, ref, args.ref_direct, hists, tfs), xmax,
                     os.path.join(output_dir, "encode-composites"))

    # (3) The top BPNet ZNF motifs (by B1H alignment score; by instances), with their B1H fingers
    for stem, znfs in znf_panels.items():
        items = znf_items(znfs, encode, encode_path, b1h, args.b1h, hists, alignment, not args.stored_alignments)
        logging.info(f"{stem}: " + ", ".join(f"{z['record']['name']} ({z['detail'].splitlines()[0]}, B1H "
                                             f"{z['isoform']} {z['score']:.3f})" for z in items))
        panel_znfs(items, xmax, os.path.join(output_dir, stem))


if __name__ == "__main__":
    main()
