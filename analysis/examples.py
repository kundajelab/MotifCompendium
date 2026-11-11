#!/usr/bin/env python3
"""Example panels of an ENCODE MotifCompendium run: its top final motifs, top composites, top BPNet ZNF motifs.

Every row: the motif's readable name and logo, then its hits in the run (the final compendium's, C5: --run-dir/encode),
as in the hits stage's annotation (encode/export/hits_annotated): the number (bar; the axis to the top motif's of
"encode", in all three panels), the region types (stacked bar: promoter, exonic, intronic, distal), the distance to the
nearest TSS (box: quartiles, whiskers at the 5th and 95th percentiles; log axis), the source assays and models (dots).

  encode             the top --top-motifs (20) final motifs by hits; also the best label reference (name, source)
                     and its logo, oriented as the motif
  encode-composites  the top --top-composites (5) composite final motifs by hits ("::" in the name) whose
                     Bellman-Ford decomposition has two subunits; under each, its two subunits (reference, source),
                     their logos aligned to the composite's (the stored start refined to the best cosine within
                     +/- --refine-window bp: some stored starts are off by one)
  bpnet-znfs         the top --top-znfs (5) BPNet ZNF motifs (C0: <run>/bpnet/{counts,profile}/mc/
                     motifcompendium_motif_filtered.mc) by B1H alignment score (smith-waterman_score: the
                     modified Bellman-Ford of the v27 run), one per final motif; the hits columns: its final motif's
                     (encodecluster_name); under each, the matched B1H fingers (--b1h), aligned to the motif
                     (smith-waterman_action; "rev": each finger matched to the reverse complement of its window),
                     each scaled to its window's norm and sign (the motif's units), dashed lines at their edges

Outputs (--output-dir): encode.{svg,png,tsv}, encode-composites.{svg,png,tsv}, bpnet-znfs.{svg,png,tsv};
dist_to_tss_hist.npz, the scan's histograms (reused for the same motifs unless --rescan).

  python examples.py --run-dir <run> --ref-direct <reference>/ENCODE/2026/HUMAN-QC-reference-INVITRO_PFM.mc \\
      --b1h <znfs>/smith-waterman/raw/motifcompendium_b1h.mc --output-dir <run>/analysis/examples
"""
import argparse
import glob
import logging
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

import MotifCompendium.utils.motif as utils_motif  # noqa: E402
import MotifCompendium.utils.plotting as utils_plotting  # noqa: E402

DEFAULT_FONT = "/oak/stanford/groups/akundaje/cmyun/visualization/font/arial.ttf"
REGION_TYPES = [("Promoter", "#2a78d6"), ("Exonic", "#eb6834"), ("Intronic", "#1baf7a"), ("Distal", "#eda100")]
ASSAYS = [("ChIP", "ChIP"), ("DNASE", "DNase"), ("ATAC", "ATAC"), ("PROCAP", "PRO-cap")]
MODELS = [("TF", "BPNet"), ("Chrom", "ChromBPNet"), ("ProCap", "ProCapNet")]
REF_SOURCES = {"JASP": "JASPAR", "HOCO": "HOCOMOCO", "CISBP": "CIS-BP", "CDBK": "Codebook", "CAPSLX": "CAP-SELEX"}
HEAD_LABEL = {"counts": "counts head", "profile": "profile head"}
TSS_BINS = np.r_[0.0, np.logspace(0, 8, 801)]  # distance to the TSS (bp): 0, then log bins 1..1e8
INK, MUTED, BAR = "#1f1f1f", "#6b6b6b", "#5a5a5a"
LOGO_TRIM = 1 / 100  # the logos' window: the positions above 1% of the motif's total

TEXT_SIZE, SMALL_SIZE, HEADER_SIZE = 7.5, 6.0, 7.5
COLUMNS = [  # (key, header, width in inches)
    ("name", "Motif", 1.6), ("logo", "Logo", 2.5), ("ref_name", "Best label reference", 1.45),
    ("ref_logo", "Reference logo", 1.7), ("hits", "Hits", 1.35), ("region", "Region type", 1.15),
    ("tss", "Distance to TSS (bp)", 1.35), ("assay", "Source assay", 0.85), ("model", "Source model", 0.75),
]


#### DATA ---------------------------------------------------------------------------------------------------------
def read_metadata(path: str) -> pd.DataFrame:
    logging.info(f"Reading {path}")
    return pd.read_hdf(path, key="metadata").reset_index(drop=True)


def read_motifs(path: str, positions) -> np.ndarray:
    """Rows of a MotifCompendium file's motifs (positions as its metadata's), without loading the rest."""
    positions = np.asarray(positions)
    order = np.argsort(positions)
    with h5py.File(path, "r") as f:
        rows = f["motifs"][positions[order]]
    out = np.empty_like(rows)
    out[order] = rows
    return out


def ref_label(name: str) -> str:
    """A reference motif's name without its source prefix, then its source: two lines."""
    source, _, rest = str(name).partition(".")
    return f"{rest}\n({REF_SOURCES.get(source, source)})"


def span(motif: np.ndarray, threshold: float) -> tuple:
    """[start, end) of the positions whose total |value| is above threshold x the motif's total."""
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


def _scan_file(path: str) -> dict:
    """One annotated hits file: per motif of interest, the histogram of its hits' distance to the TSS."""
    table = pd.read_csv(path, sep="\t", usecols=["hits_bed_cluster", "distToTSS"], dtype={"hits_bed_cluster": str})
    table = table[table["hits_bed_cluster"].isin(_NAMES)]
    return {name: np.histogram(np.abs(d.to_numpy(dtype=float)), TSS_BINS)[0]
            for name, d in table.groupby("hits_bed_cluster")["distToTSS"]}


def dist_to_tss(hits_dir: str, names: list, cache_path: str, processes: int, rescan: bool) -> dict:
    """Per motif, the histogram (TSS_BINS) of its hits' distance to the nearest TSS, over every annotated hits file;
    cached in cache_path (reused when it has every motif)."""
    if os.path.exists(cache_path) and not rescan:
        cached = dict(np.load(cache_path, allow_pickle=False))
        if set(names) <= set(cached):
            logging.info(f"Distance to TSS: {cache_path}")
            return {n: cached[n] for n in names}
    files = sorted(glob.glob(os.path.join(hits_dir, "*.hits.annotated.tsv.gz")))
    logging.info(f"Distance to TSS: scanning {len(files)} files ({processes} processes) for {len(names)} motifs")
    hists = {n: np.zeros(len(TSS_BINS) - 1, dtype=np.int64) for n in names}
    with ProcessPoolExecutor(processes, initializer=_init_scan, initargs=(names,)) as pool:
        for i, result in enumerate(pool.map(_scan_file, files, chunksize=4), start=1):
            for name, counts in result.items():
                hists[name] += counts
            if i % 500 == 0 or i == len(files):
                logging.info(f"  [{i}/{len(files)}]")
    np.savez(cache_path, **hists)
    logging.info(f"Saved {cache_path}")
    return hists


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
        name = fm.FontProperties(fname=font_path).get_name()
        plt.rcParams["font.family"] = name
        plt.rcParams["font.sans-serif"] = [name]  # logomaker's letters as well
    else:
        logging.warning(f"Font not found, matplotlib's default used: {font_path}")
    plt.rcParams["font.size"] = TEXT_SIZE
    plt.rcParams["axes.linewidth"] = 0.6


def draw_logo(ax, motif: np.ndarray, pos: int, xmin: int, xmax: int, revcomp: bool = False,
              ylim: tuple | None = None) -> None:
    """A logo placed at position pos on an axis of positions xmin to xmax (inclusive)."""
    logo = utils_plotting.LogoPlottingInput(motif=motif, revcomp=revcomp, pos=int(pos), trim=False, encode=False, ax=ax)
    logo.set_bounds(int(xmin), int(xmax))
    utils_plotting._plot_motif_logo(logo)
    ax.set_xlim(xmin - 0.5, xmax + 0.5)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_axis_off()


def text_cell(ax, text: str, sub: str | None = None) -> None:
    ax.set_axis_off()
    ax.text(0.0, 0.5 if sub is None else 0.62, text, ha="left", va="center", fontsize=TEXT_SIZE, color=INK,
            transform=ax.transAxes)
    if sub:
        ax.text(0.0, 0.22, sub, ha="left", va="center", fontsize=SMALL_SIZE, color=MUTED, transform=ax.transAxes)


def hits_cell(ax, n_hits: int, xmax: float, last: bool) -> None:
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


def dots_cell(ax, present: set, keys: list) -> None:
    x = np.arange(len(keys))
    filled = [k in present for k, _ in keys]
    ax.scatter(x, np.zeros(len(x)), s=22, facecolors=[INK if f else "none" for f in filled], edgecolors=INK,
               linewidths=0.6, zorder=3)
    ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.set_ylim(-0.6, 0.6)
    ax.set_axis_off()


def headers(fig, grid, row: int, columns: list) -> None:
    """Column headers; the dot columns' item names under theirs."""
    for c, (key, header, _) in enumerate(columns):
        ax = fig.add_subplot(grid[row, c])
        ax.set_axis_off()
        left = key in ("name", "ref_name")
        ax.text(0.0 if left else 0.5, 1.0, header, ha="left" if left else "center", va="top", fontsize=HEADER_SIZE,
                color=INK, fontweight="bold", transform=ax.transAxes)
        if key in ("assay", "model"):
            keys = ASSAYS if key == "assay" else MODELS
            ax.set_xlim(-0.6, len(keys) - 0.4)
            ax.set_ylim(0, 1)
            for i, (_, label) in enumerate(keys):
                ax.text(i, 0.04, label, ha="center", va="bottom", rotation=90, fontsize=SMALL_SIZE, color=MUTED)


def stats_cells(fig, grid, row: int, columns: list, motif: dict, xmax: float, last: bool) -> None:
    """The hits, region, TSS, assay and model columns of one motif, in its (first) row."""
    for c, (key, _, _) in enumerate(columns):
        if key not in ("hits", "region", "tss", "assay", "model"):
            continue
        ax = fig.add_subplot(grid[row, c])
        if key == "hits":
            hits_cell(ax, motif["n_hits"], xmax, last)
        elif key == "region":
            region_cell(ax, motif["regions"], last)
        elif key == "tss":
            tss_cell(ax, motif["tss"], last)
        elif key == "assay":
            dots_cell(ax, motif["assays"], ASSAYS)
        else:
            dots_cell(ax, motif["models"], MODELS)


def panel_figure(columns: list, heights: list):
    """A figure of exact row heights and column widths (inches); no layout engine to rearrange them."""
    widths = [w for *_, w in columns]
    fig = plt.figure(figsize=(sum(widths), sum(heights)))
    grid = fig.add_gridspec(len(heights), len(columns), width_ratios=widths, height_ratios=heights, left=0, right=1,
                            bottom=0, top=1, wspace=0.08, hspace=0)
    return fig, grid


def region_legend(fig) -> None:
    """Below the figure (the bottom row's axes labels above it)."""
    handles = [mpl.patches.Patch(facecolor=color, edgecolor="none", label=label) for label, color in REGION_TYPES]
    fig.legend(handles=handles, title="Region type", loc="upper center", ncol=4, frameon=False,
               fontsize=SMALL_SIZE, title_fontsize=SMALL_SIZE, handlelength=1.2, columnspacing=1.2,
               bbox_to_anchor=(0.5, -0.32 / fig.get_size_inches()[1]))


def save(fig, path_stem: str) -> None:
    for fmt in ("svg", "png"):
        fig.savefig(f"{path_stem}.{fmt}", format=fmt, dpi=300, bbox_inches="tight", transparent=True)
        logging.info(f"Saved {path_stem}.{fmt}")
    plt.close(fig)


#### PANELS -------------------------------------------------------------------------------------------------------
HEADER_H, ROW_H, SUB_H, FINGER_H, GAP_H = 0.8, 0.42, 0.36, 0.26, 0.14  # inches


def motif_record(row: pd.Series, motif: np.ndarray, hists: dict) -> dict:
    """A final motif's row values."""
    return {
        "name": row["name"], "readable": row["label_readable"], "motif": utils_motif.trim_motif(motif, 0),
        "n_hits": int(row["n_hits_total"]),
        "regions": [float(row[f"n_hits_{label}_frac"]) for label, _ in REGION_TYPES],
        "tss": box_stats(hists[row["name"]]), "assays": split_list(row["assay"]), "models": split_list(row["atlas"]),
    }


def common_columns(motif: dict) -> dict:
    """The TSV columns every panel has."""
    stats = motif["tss"] or {}
    return {"name": motif["name"], "readable_name": motif["readable"], "n_hits": motif["n_hits"],
            **{f"{label.lower()}_fraction": f for (label, _), f in zip(REGION_TYPES, motif["regions"])},
            **{f"dist_to_tss_{k}": stats.get(k) for k in ("whislo", "q1", "med", "q3", "whishi")},
            "assays": ",".join(label for k, label in ASSAYS if k in motif["assays"]),
            "models": ",".join(label for k, label in MODELS if k in motif["models"])}


def write_table(rows: list, path_stem: str) -> None:
    pd.DataFrame(rows).to_csv(f"{path_stem}.tsv", sep="\t", index=False)
    logging.info(f"Saved {path_stem}.tsv")


def panel_encode(motifs: list, refs: list, xmax: float, path_stem: str) -> None:
    """One row per motif: name, logo, best label reference and its logo, then the hits columns."""
    columns = COLUMNS
    n = len(motifs)
    fig, grid = panel_figure(columns, [HEADER_H] + [ROW_H] * n)
    headers(fig, grid, 0, columns)
    # Logos: a common window width (letters equally wide), each motif's informative span centred in it
    spans = [span(m["motif"], LOGO_TRIM) for m in motifs]
    width = max(e - s for s, e in spans)
    ref_spans = [span(r["motif"], LOGO_TRIM) if r else (0, 1) for r in refs]
    ref_width = max(e - s for s, e in ref_spans)
    rows = []
    for i, (m, ref, (s, e), (rs, re_)) in enumerate(zip(motifs, refs, spans, ref_spans), start=1):
        text_cell(fig.add_subplot(grid[i, 0]), m["readable"], m["name"])
        left = s - (width - (e - s)) // 2
        draw_logo(fig.add_subplot(grid[i, 1]), m["motif"], 0, left, left + width - 1)
        if ref:
            text_cell(fig.add_subplot(grid[i, 2]), ref_label(ref["name"]))
            rleft = rs - (ref_width - (re_ - rs)) // 2
            draw_logo(fig.add_subplot(grid[i, 3]), ref["motif"], 0, rleft, rleft + ref_width - 1,
                      revcomp=ref["revcomp"])
        stats_cells(fig, grid, i, columns, m, xmax, i == n)
        rows.append({**common_columns(m), "best_label_reference": ref["name"] if ref else None,
                     "reference_revcomp": ref["revcomp"] if ref else None})
    region_legend(fig)
    save(fig, path_stem)
    write_table(rows, path_stem)


def panel_composites(composites: list, xmax: float, path_stem: str) -> None:
    """Per composite: its row (name, logo, hits columns), then its two subunits' (reference, source; logo aligned to
    the composite's)."""
    columns = [c for c in COLUMNS if c[0] not in ("ref_name", "ref_logo")]
    heights = [HEADER_H]
    for k, comp in enumerate(composites):
        heights += [ROW_H] + [SUB_H] * len(comp["subunits"]) + ([GAP_H] if k < len(composites) - 1 else [])
    fig, grid = panel_figure(columns, heights)
    headers(fig, grid, 0, columns)
    rows, r = [], 1
    for k, comp in enumerate(composites):
        m = comp["record"]
        s, e = span(m["motif"], LOGO_TRIM)
        xmin = min([s] + [u["start"] for u in comp["subunits"]])
        xmax_logo = max([e] + [u["start"] + len(u["motif"]) for u in comp["subunits"]]) - 1
        text_cell(fig.add_subplot(grid[r, 0]), m["readable"], m["name"])
        draw_logo(fig.add_subplot(grid[r, 1]), m["motif"], 0, xmin, xmax_logo)
        for j, u in enumerate(comp["subunits"], start=1):
            text_cell(fig.add_subplot(grid[r + j, 0]), ref_label(u["name"]))
            draw_logo(fig.add_subplot(grid[r + j, 1]), u["motif"], u["start"], xmin, xmax_logo)
        last = k == len(composites) - 1
        stats_cells(fig, grid, r, columns, m, xmax, last)
        rows.append({**common_columns(m), "motif_length": len(m["motif"]),
                     **{f"subunit{j}_{key}": u[key] for j, u in enumerate(comp["subunits"], 1)
                        for key in ("name", "orientation", "start", "stored_start")}})
        r += 1 + len(comp["subunits"]) + 1
    region_legend(fig)
    save(fig, path_stem)
    write_table(rows, path_stem)


def panel_znfs(znfs: list, xmax: float, path_stem: str) -> None:
    """Per ZNF motif: its row (name, logo, its final motif's hits columns), then its matched B1H fingers, one per
    row under the logo, each at the height of the motif window it matched; dashed lines at the fingers' edges (red:
    start, blue: end) over the motif and every finger."""
    columns = [c for c in COLUMNS if c[0] not in ("ref_name", "ref_logo")]
    heights = [HEADER_H]
    for k, z in enumerate(znfs):
        heights += [ROW_H * 1.2] + [FINGER_H] * len(z["fingers"]) + ([GAP_H] if k < len(znfs) - 1 else [])
    fig, grid = panel_figure(columns, heights)
    headers(fig, grid, 0, columns)
    rows, r = [], 1
    for k, z in enumerate(znfs):
        m, motif, fingers = z["record"], z["motif"], z["fingers"]
        starts = [f["start"] for f in fingers]
        s, e = span(motif, LOGO_TRIM)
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
                ax.axvline(x - 0.5, color="#e34948", linestyle="--", linewidth=0.4, alpha=0.7)
                ax.axvline(x + 2.5, color="#2a78d6", linestyle="--", linewidth=0.4, alpha=0.7)
        stats_cells(fig, grid, r, columns, m, xmax, k == len(znfs) - 1)
        rows.append({**common_columns(m), "bpnet_motif": z["c0_name"], "head": z["head"],
                     "b1h_score": z["score"], "b1h_isoform": z["isoform"], "orientation": z["orientation"],
                     "fingers": ",".join(f"F{f['finger'] + 1}@{f['start']}" for f in fingers)})
        r += 1 + n_f + 1
    region_legend(fig)
    save(fig, path_stem)
    write_table(rows, path_stem)


#### SELECTION ----------------------------------------------------------------------------------------------------
def select_composites(encode: pd.DataFrame, n: int) -> pd.DataFrame:
    """The top n composites ("::" in the name) by hits whose Bellman-Ford decomposition has two subunits."""
    composite = encode["simple_name"].astype(str).str.contains("::", regex=False)
    two = encode["bellman_composite_name"].astype(str).str.count("::") == 1
    ranked = encode[composite].sort_values("n_hits_total", ascending=False)
    skipped = ranked[~two.loc[ranked.index]].head(n)
    chosen = ranked[two.loc[ranked.index]].head(n)
    skipped = skipped[skipped["n_hits_total"] > chosen["n_hits_total"].min()]
    if len(skipped):
        logging.info(f"Composites above the 5th left out (one Bellman-Ford subunit): {skipped['name'].tolist()}")
    return chosen


def composite_subunits(row: pd.Series, motif: np.ndarray, ref: pd.DataFrame, ref_path: str, window: int) -> list:
    """The two Bellman-Ford subunits of a composite: IC-scaled, trimmed as the decomposition trims them (1/M of
    the padded length), reverse complemented when "rev", placed at the stored start refined to the best cosine
    within +/- window."""
    names = row["bellman_composite_name"].split("::")
    orients = row["bellman_composite_orientation"].split("::")
    starts = [int(s) for s in str(row["bellman_composite_alignment"]).split("::")]
    positions = [int(np.flatnonzero(ref["name"].to_numpy() == name)[0]) for name in names]
    stack = read_motifs(ref_path, positions)
    M = stack.shape[1]
    subunits = []
    for name, orient, start, sub in zip(names, orients, starts, stack):
        sub = utils_motif.ic_scale(sub[np.newaxis])[0]
        sub = utils_motif.trim_motif(sub, (1 / M) * (1 - 1e-9))
        if orient == "rev":
            sub = sub[::-1, ::-1]
        cosines = window_cosines(motif, sub)
        refined = max(range(start - window, start + window + 1), key=lambda s: cosines.get(s, -1))
        subunits.append({"name": name, "orientation": orient, "stored_start": start, "start": refined, "motif": sub})
    return subunits


def select_znfs(run_dir: str, encode_names: set, n: int) -> pd.DataFrame:
    """The top n BPNet C0 motifs by B1H alignment score, the best one per final motif."""
    frames = []
    for head in ("counts", "profile"):
        path = os.path.join(run_dir, "bpnet", head, "mc", "motifcompendium_motif_filtered.mc")
        c0 = read_metadata(path)
        frames.append(c0.assign(_path=path, _position=np.arange(len(c0)), _head=head))
    c0 = pd.concat(frames, ignore_index=True)
    c0 = c0[(c0["smith-waterman_score"].fillna(0) > 0) & c0["encodecluster_name"].isin(encode_names)]
    return c0.sort_values("smith-waterman_score", ascending=False).drop_duplicates("encodecluster_name").head(n)


def znf_fingers(row: pd.Series, b1h: pd.DataFrame, b1h_path: str, motif: np.ndarray) -> list:
    """The matched B1H fingers of a ZNF motif: IC-scaled 3-bp finger PPMs, each at its matched position on the
    trimmed motif (smith-waterman_action: F<f>@match@L<l>, l on the motif padded by 2 bp), reverse complemented
    when "rev" (each finger matched to the reverse complement of its window), on the motif's scale (as the
    alignment's: L2-normalized, times the energy of the motif window it sits on, with that window's sign)."""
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
            finger = fingers[f][::-1, ::-1] if rev else fingers[f]
            window = motif[max(0, start):max(0, start + 3)]
            norm = np.linalg.norm(finger)
            scale = np.linalg.norm(window) / norm if norm else 0.0
            sign = -1.0 if window.sum() < 0 else 1.0
            out.append({"finger": f, "start": start, "motif": finger * scale * sign})
    return out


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
    parser.add_argument("--refine-window", type=int, default=2,
                        help="The composites' subunits: the stored start refined within +/- this (bp)")
    parser.add_argument("--processes", type=int, default=24, help="The hits scan's processes")
    parser.add_argument("--rescan", action="store_true", help="Scan the hits again (not the cached histograms)")
    parser.add_argument("--font-path", default=DEFAULT_FONT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output_dir = args.output_dir or os.path.join(args.run_dir, "analysis", "examples")
    os.makedirs(output_dir, exist_ok=True)
    encode_path = os.path.join(args.run_dir, "encode", "mc", "motifcompendium_encode.mc")
    encode = read_metadata(encode_path)
    ref = read_metadata(args.ref_direct)
    b1h = read_metadata(args.b1h)

    # The motifs of the three panels
    top = encode.sort_values("n_hits_total", ascending=False).head(args.top_motifs)
    composites = select_composites(encode, args.top_composites)
    znfs = select_znfs(args.run_dir, set(encode["name"]), args.top_znfs)
    znf_encode = encode.set_index("name").loc[znfs["encodecluster_name"]].reset_index()
    names = list(dict.fromkeys(list(top["name"]) + list(composites["name"]) + list(znf_encode["name"])))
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
        motif = utils_motif.trim_motif(utils_motif.ic_scale(read_motifs(args.ref_direct, [ref_positions[name]]))[0], 0)
        refs.append({"name": name, "motif": motif, "revcomp": best_orientation(record["motif"], motif)})
    panel_encode(records, refs, xmax, os.path.join(output_dir, "encode"))

    # (2) The top composites, with their Bellman-Ford subunits
    comp_motifs = read_motifs(encode_path, composites.index.to_numpy())
    comps = []
    for (_, row), motif in zip(composites.iterrows(), comp_motifs):
        record = motif_record(row, motif, hists)
        comps.append({"record": record, "subunits": composite_subunits(row, record["motif"], ref, args.ref_direct,
                                                                       args.refine_window)})
        logging.info(f"{row['name']}: " + ", ".join(f"{u['name']} {u['orientation']} at {u['start']} (stored "
                                                   f"{u['stored_start']})" for u in comps[-1]["subunits"]))
    panel_composites(comps, xmax, os.path.join(output_dir, "encode-composites"))

    # (3) The top BPNet ZNF motifs, with their B1H fingers
    items = []
    for (_, row), (_, erow) in zip(znfs.iterrows(), znf_encode.iterrows()):
        motif = utils_motif.trim_motif(read_motifs(row["_path"], [row["_position"]])[0], 0)
        record = motif_record(erow, read_motifs(encode_path, [int(np.flatnonzero(encode["name"].to_numpy() ==
                                                                                 erow["name"])[0])])[0], hists)
        record["name"] = erow["name"]
        items.append({"record": record, "motif": motif, "fingers": znf_fingers(row, b1h, args.b1h, motif),
                      "isoform": row["smith-waterman_name"], "score": float(row["smith-waterman_score"]),
                      "orientation": row["smith-waterman_orientation"], "c0_name": row["name"], "head": row["_head"],
                      "detail": f"{row['target']} ChIP-seq, {row['biosample']}\n{HEAD_LABEL[row['_head']]}; "
                                f"final: {erow['name']}"})
    panel_znfs(items, xmax, os.path.join(output_dir, "bpnet-znfs"))


if __name__ == "__main__":
    main()
