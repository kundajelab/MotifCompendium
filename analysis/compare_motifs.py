#!/usr/bin/env python3
"""The ENCODE MotifCompendium and its atlases against each other and the motif databases, one figure per set.

From encode/src/analysis/all_eval_comparison_mc.ipynb, with the ProCap atlas (ProCapNet) added. For two motif sets A
and B, each motif of A is labeled by its best match in B (MotifCompendium.utils.analysis.
assign_label_from_other_compendium, one submotif, unsigned), and A's motifs are counted by that similarity: > 0.95,
0.90 - 0.95, 0.85 - 0.90, 0.80 - 0.85, 0.75 - 0.80, < 0.75. The ENCODE sets: the final compendium (--encode-mc) and
the BPNet, ChromBPNet and ProCapNet atlases (their modelclusters, C3); motifs flagged in --filter-flag-col are left
out. The databases: JASPAR 2026 Core, HOCOMOCO V14 Core, CIS-BP V3, Codebook Top20, CAP-SELEX (Taipale 2025),
IC-scaled, padded to one length, and in one compendium (--ref-all; built from them and saved there if it does not
exist, or with --rebuild-ref-all).

Outputs (--output-dir):
  mc_figure_<set>.{svg,png}  per ENCODE set (ENCODEMotifCompendium, ENCODEBPNet, ENCODEChromBPNet, ENCODEProCapNet),
                             against every set: left, each set's motifs by their best match in it (red); right, its
                             motifs by their best match in each set (green)
  mc_figure_<set>.tsv        their counts: panel (left: sets_in_<set>, right: <set>_in_sets), set (the motifs
                             counted), against (the set of their best matches), bin, count, fraction
  mc_summary_matched.tsv     per ENCODE set, the fraction of each database's motifs (and of all databases in one)
                             with a match > 0.75 in it, and their mean over the databases
"""
import argparse
import logging
import os

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

import MotifCompendium  # noqa: E402
import MotifCompendium.utils.analysis as utils_analysis  # noqa: E402
import MotifCompendium.utils.motif as utils_motif  # noqa: E402

DEFAULT_FONT = "/oak/stanford/groups/akundaje/cmyun/visualization/font/arial.ttf"
SAFE = False

# Similarity bins: rows of every table, best (> the last threshold) first
SIM_THRESHOLDS = [0.75, 0.8, 0.85, 0.9, 0.95]
BIN_LABELS = [">0.95", "0.90 - 0.95", "0.85 - 0.90", "0.80 - 0.85", "0.75 - 0.80", "<0.75"]

# Names (the label columns' prefixes and the plots' labels)
ENCODE_SETS = [  # (name, argument); the first: the final compendium
    ("ENCODE\nMotifCompendium", "encode_mc"),
    ("ENCODE\nBPNet", "tf_mc"),
    ("ENCODE\nChromBPNet", "chrom_mc"),
    ("ENCODE\nProCapNet", "procap_mc"),
]
REFERENCES = [  # (name, argument)
    ("JASPAR\n2026 Core", "ref_jaspar"),
    ("HOCOMOCO\nV14 Core", "ref_hocomoco"),
    ("CIS-BP\nV3", "ref_cisbp"),
    ("Codebook\nTop20", "ref_codebook"),
    ("CAP-SELEX\nTaipale-2025", "ref_capselex"),
]
ALL_NAME = "ALL"


def flat(name: str) -> str:
    return name.replace("\n", " ")


#### DATA ---------------------------------------------------------------------------------------------------------
def load_compendium(path: str, filter_flag_col: str) -> "MotifCompendium.MotifCompendium":
    logging.info(f"Loading {path}")
    mc = MotifCompendium.load(path, safe=SAFE)
    if filter_flag_col in mc.metadata.columns:
        n = len(mc)
        mc = mc[~mc[filter_flag_col].astype(bool)]
        logging.info(f"  {len(mc)} motifs ({n - len(mc)} flagged in {filter_flag_col} left out)")
    else:
        logging.info(f"  {len(mc)} motifs (no {filter_flag_col})")
    return mc


def load_reference(path: str) -> "MotifCompendium.MotifCompendium":
    logging.info(f"Loading {path}")
    mc = MotifCompendium.load(path, safe=SAFE)
    mc.motifs = utils_motif.ic_scale(mc.motifs)
    logging.info(f"  {len(mc)} motifs (IC-scaled)")
    return mc


def reference_all(refs: list, path: str, rebuild: bool) -> "MotifCompendium.MotifCompendium":
    """All databases in one: the refs (IC-scaled) padded to one length, their common metadata columns, combined.

    Pads the refs and trims their metadata in place. Loaded from path if it exists (unless rebuild), else built and
    saved there.
    """
    mcs = [mc for _, mc in refs]
    motif_length = max(mc.motifs.shape[1] for mc in mcs)
    common = set.intersection(*(set(mc.metadata.columns) for mc in mcs))
    columns = [c for c in mcs[0].metadata.columns if c in common]
    for mc in mcs:
        mc.motifs = utils_motif.pad_motif(mc.motifs, motif_length)
        mc.metadata = mc.metadata[columns]
    if os.path.exists(path) and not rebuild:
        logging.info(f"Loading {path}")
        mc_all = MotifCompendium.load(path, safe=SAFE)
    else:
        logging.info(f"Combining the databases ({motif_length} positions; columns: {columns}) -> {path}")
        mc_all = MotifCompendium.combine(mcs, safe=SAFE)
        mc_all.save(path)
    logging.info(f"  {len(mc_all)} motifs")
    return mc_all


class Annotator:
    """Labels each motif set by its best match in another, each (set, other set) once."""

    def __init__(self, max_submotifs: int, min_score: float):
        self.max_submotifs = max_submotifs
        self.min_score = min_score
        self.done = set()

    def __call__(self, to_mc, to_name: str, from_mc, from_name: str) -> None:
        if (id(to_mc), from_name) in self.done:
            return
        logging.info(f"Annotating {flat(to_name)} using {flat(from_name)}")
        utils_analysis.assign_label_from_other_compendium(
            assign_to_mc=to_mc,
            assign_from_mc=from_mc,
            save_col_prefix=from_name,
            max_submotifs=self.max_submotifs,
            min_score=self.min_score,
            label_unsigned=True,
            save_images=False,
        )
        self.done.add((id(to_mc), from_name))

    def both(self, mc_a, name_a: str, mc_b, name_b: str) -> None:
        self(mc_a, name_a, mc_b, name_b)
        self(mc_b, name_b, mc_a, name_a)


def bin_counts(scores: pd.Series) -> np.ndarray:
    """Motifs per similarity bin, best first (> 0.95, 0.90 - 0.95, ..., < 0.75); a score of exactly 0.95 in none."""
    scores = np.asarray(scores, dtype=float)
    below = np.array([(scores < t).sum() for t in SIM_THRESHOLDS])
    per_bin = np.diff(below, prepend=0)  # < 0.75, 0.75 - 0.80, ..., 0.90 - 0.95
    return np.concatenate([[(scores > SIM_THRESHOLDS[-1]).sum()], per_bin[::-1]])


#### PLOT ---------------------------------------------------------------------------------------------------------
def set_plot_style(font_path: str) -> None:
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["svg.fonttype"] = "none"
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
        plt.rcParams["font.family"] = fm.FontProperties(fname=font_path).get_name()
    else:
        logging.warning(f"Font not found, matplotlib's default used: {font_path}")
    plt.rcParams["font.size"] = 14


def abs_percent_formatter(x, _):
    return f"{abs(int(x * 100))}%"


def plot_panel(ax, counts: pd.DataFrame, n_motifs: pd.Series, cmap) -> None:
    """Stacked bars (one per column of counts: bins x sets) of the fraction of the motifs counted (n_motifs, per
    column) per bin; counts inside, totals on top."""
    norm = counts / n_motifs
    num_bars, num_rows = counts.shape[1], counts.shape[0]
    x = np.arange(num_bars)
    bottom = np.zeros(num_bars)
    for row_i in range(num_rows):
        values = norm.iloc[row_i].to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottom, color=[cmap(row_i / (num_rows - 1))] * num_bars, edgecolor="black",
               label=BIN_LABELS[row_i])
        for i, (v, b) in enumerate(zip(values, bottom)):
            if v > 0.02:
                ax.text(i, b + v / 2, str(int(counts.iloc[row_i, i])), ha="center", va="center", fontsize=14)
        bottom += values
    for i in range(num_bars):
        ax.text(i, bottom[i] + max(bottom) * 0.01, str(int(counts.iloc[:, i].sum())), ha="center", va="bottom",
                fontsize=14, clip_on=False)
    ax.set_xticks(x)
    ax.set_xticklabels(counts.columns, rotation=90)
    ax.set_ylim([0, 1])
    ax.set_ylabel("% motifs matched")
    ax.yaxis.set_major_formatter(FuncFormatter(abs_percent_formatter))
    ax.text(0, 1.08, "Total motifs in set:", transform=ax.transAxes, ha="left", va="bottom", fontsize=14,
            clip_on=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    legend = ax.legend(title="Motif similarity:", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    for handle in legend.legend_handles:
        handle.set_edgecolor("black")
        handle.set_linewidth(1)


def counts_long(counts: pd.DataFrame, n_motifs: pd.Series, panel: str, counted: str) -> pd.DataFrame:
    """counts (bins x sets) as rows; counted: "columns" (the sets' motifs are counted) or the name of the set
    counted against each column."""
    rows = []
    for name in counts.columns:
        set_name, against = (name, counted) if counted == "columns" else (counted, name)
        for bin_label, count in counts[name].items():
            rows.append({"panel": panel, "set": flat(set_name), "against": flat(against), "bin": bin_label,
                         "count": int(count), "fraction": count / n_motifs[name]})
        rows.append({"panel": panel, "set": flat(set_name), "against": flat(against), "bin": "total",
                     "count": int(n_motifs[name]), "fraction": 1.0})
    return pd.DataFrame(rows)


#### MAIN ---------------------------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encode-mc", required=True, help="The final ENCODE compendium (C5)")
    parser.add_argument("--tf-mc", required=True, help="The BPNet atlas's motifs (C3, modelcluster_filtered)")
    parser.add_argument("--chrom-mc", required=True, help="The ChromBPNet atlas's motifs (C3)")
    parser.add_argument("--procap-mc", required=True, help="The ProCapNet atlas's motifs (C3)")
    parser.add_argument("--ref-jaspar", required=True)
    parser.add_argument("--ref-hocomoco", required=True)
    parser.add_argument("--ref-cisbp", required=True)
    parser.add_argument("--ref-codebook", required=True)
    parser.add_argument("--ref-capselex", required=True)
    parser.add_argument("--ref-all", required=True, help="All databases in one compendium (built if missing)")
    parser.add_argument("--rebuild-ref-all", action="store_true", help="Build --ref-all again (overwrites it)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--filter-flag-col", default="flag_remove")
    parser.add_argument("--max-submotifs", type=int, default=1)
    parser.add_argument("--min-score", type=float, default=0)
    parser.add_argument("--max-chunk", type=int, default=1600)
    parser.add_argument("--max-cpus", type=int, default=32)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--font-path", default=DEFAULT_FONT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    MotifCompendium.set_compute_options(max_chunk=args.max_chunk, max_cpus=args.max_cpus, use_gpu=args.use_gpu,
                                        ic_scale=True, fast_plotting=False)
    os.makedirs(args.output_dir, exist_ok=True)

    # Sets
    encodes = [(name, load_compendium(getattr(args, arg), args.filter_flag_col)) for name, arg in ENCODE_SETS]
    refs = [(name, load_reference(getattr(args, arg))) for name, arg in REFERENCES]
    mc_all = reference_all(refs, args.ref_all, args.rebuild_ref_all)
    alls = encodes + refs
    encode_name, mc_encode = encodes[0]

    # Best matches: the final compendium and all databases in one; each ENCODE set and every set
    annotate = Annotator(args.max_submotifs, args.min_score)
    annotate.both(mc_encode, encode_name, mc_all, ALL_NAME)
    for name_i, mc_i in encodes:
        for name_j, mc_j in alls:
            annotate.both(mc_i, name_i, mc_j, name_j)

    # Databases' motifs with a match > 0.75 in each ENCODE set
    rows = []
    for name_i, _ in encodes:
        fractions = []
        for name_j, mc_j in refs:
            n_matched = int((mc_j[f"{name_i}_score0"] > SIM_THRESHOLDS[0]).sum())
            fractions.append(n_matched / len(mc_j))
            rows.append({"set": flat(name_i), "database": flat(name_j), "n_motifs": len(mc_j),
                         "n_matched": n_matched, "fraction": fractions[-1]})
        rows.append({"set": flat(name_i), "database": "mean", "n_motifs": np.nan, "n_matched": np.nan,
                     "fraction": np.mean(fractions)})
    n_matched = int((mc_all[f"{encode_name}_score0"] > SIM_THRESHOLDS[0]).sum())
    rows.append({"set": flat(encode_name), "database": ALL_NAME, "n_motifs": len(mc_all), "n_matched": n_matched,
                 "fraction": n_matched / len(mc_all)})
    summary_path = os.path.join(args.output_dir, "mc_summary_matched.tsv")
    pd.DataFrame(rows).astype({"n_motifs": "Int64", "n_matched": "Int64"}).to_csv(summary_path, sep="\t", index=False)
    logging.info(f"Saved {summary_path}")
    for row in rows:
        if row["database"] == "mean":
            logging.info(f"{row['set']}: mean fraction of the databases' motifs matched > {SIM_THRESHOLDS[0]}: "
                         f"{row['fraction']:.4f}")

    # One figure per ENCODE set
    set_plot_style(args.font_path)
    green_cmap = LinearSegmentedColormap.from_list("green_shades", ["#0F8040", "#FFFFFF"])
    red_cmap = LinearSegmentedColormap.from_list("red_shades", ["#EB2627", "#FFFFFF"])
    for name_i, mc_i in encodes:
        # bins x sets: the set's motifs in each set, each set's motifs in the set
        counts_i = pd.DataFrame({name_j: bin_counts(mc_i[f"{name_j}_score0"]) for name_j, _ in alls},
                                index=BIN_LABELS)
        counts_j = pd.DataFrame({name_j: bin_counts(mc_j[f"{name_i}_score0"]) for name_j, mc_j in alls},
                                index=BIN_LABELS)
        n_i = pd.Series(len(mc_i), index=counts_i.columns)
        n_j = pd.Series({name_j: len(mc_j) for name_j, mc_j in alls})
        fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=False)
        plot_panel(axes[0], counts_j, n_j, red_cmap)
        plot_panel(axes[1], counts_i, n_i, green_cmap)
        plt.tight_layout()
        stem = os.path.join(args.output_dir, f"mc_figure_{name_i.replace(chr(10), '')}")
        for fmt in ("svg", "png"):
            fig.savefig(f"{stem}.{fmt}", format=fmt, bbox_inches="tight", dpi=300, transparent=True)
            logging.info(f"Saved {stem}.{fmt}")
        plt.close(fig)
        tag = flat(name_i)
        pd.concat([counts_long(counts_j, n_j, f"sets_in_{tag}", "columns"),
                   counts_long(counts_i, n_i, f"{tag}_in_sets", name_i)]).to_csv(f"{stem}.tsv", sep="\t", index=False)
        logging.info(f"Saved {stem}.tsv")


if __name__ == "__main__":
    main()
