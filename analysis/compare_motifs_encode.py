#!/usr/bin/env python3
"""The final ENCODE MotifCompendium against its atlases and the motif databases: how many motifs each has a match for.

From encode/src/analysis/all_eval_comparison_encode.ipynb, with the ProCap atlas added. For two motif sets A and B,
each motif of A is labeled by its best match in B (MotifCompendium.analysis.annotation.annotate_from_compendium,
per round, one submotif, unsigned), and A's motifs are counted by that similarity: > 0.95, 0.9 - 0.95, 0.85 - 0.9, 0.8 - 0.85,
0.75 - 0.8, < 0.75. Sets: the final ENCODE compendium (--encode-mc), the TF (BPNet), chromatin (ChromBPNet) and
ProCap (ProCapNet) atlases (their modelclusters, C3), JASPAR 2026 Core, HOCOMOCO V14 Core, CIS-BP V3, Codebook Top20,
CAP-SELEX (Taipale 2025), and JASPAR + HOCOMOCO + CIS-BP in one (--ref-encode). Motifs flagged in --filter-flag-col
are left out; the databases' motifs are IC-scaled.

Outputs (--output-dir), each figure with a TSV of its counts (set: the motifs counted,
against: the set of their best matches; bin, count, fraction; per bar also total, > 0.9, > 0.75):
  encode_eval_comparison_all.{svg,png} ENCODE against the atlases and each database (fractions; green: ENCODE's
                                       motifs, red: the other set's)
  encode_eval_comparison_combined.{svg,png}
                                       ENCODE against JASPAR + HOCOMOCO + CIS-BP (fractions)
  encode_eval_comparison_{ENCODE,TF,Chrom,ProCap}.{svg,png}
                                       the compendium / one atlas against JASPAR + HOCOMOCO + CIS-BP (counts)
  encode_eval_comparison_{TF-Chrom,TF-ProCap,Chrom-ProCap}.{svg,png}
                                       the atlases against each other (counts)
  encode_unexplained.tsv               ENCODE motifs without a match >= 0.75 in JASPAR, HOCOMOCO and CIS-BP
"""
import argparse
import itertools
import logging
import os

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

import MotifCompendium  # noqa: E402
import MotifCompendium.analysis.annotation as annotation  # noqa: E402
import MotifCompendium.utils.motif as utils_motif  # noqa: E402

DEFAULT_FONT = "/oak/stanford/groups/akundaje/cmyun/visualization/font/arial.ttf"
SAFE = False

# Similarity bins: rows of every table, best (> the last threshold) first
SIM_THRESHOLDS = [0.75, 0.8, 0.85, 0.9, 0.95]
BIN_LABELS = ["> 0.95", "0.9 - 0.95", "0.85 - 0.9", "0.8 - 0.85", "0.75 - 0.8", "< 0.75"]
GREYS = ["#F4EDED", "#D3D3D3", "#a9a8a8", "#787777", "#515151", "#2b2b2b"]  # legends: < 0.75 ... > 0.95

# Names (the label columns' prefixes and the plots' labels) and file tags
ENCODE_NAME = "ENCODE\nMotifCompendium"
ATLASES = [  # (tag, name, argument)
    ("TF", "ENCODE\nTF-MC", "tf_mc"),
    ("Chrom", "ENCODE\nChromatin-MC", "chrom_mc"),
    ("ProCap", "ENCODE\nProCap-MC", "procap_mc"),
]
REFERENCES = [  # (name, argument)
    ("JASPAR\n2026 Core", "ref_jaspar"),
    ("HOCOMOCO\nV14 Core", "ref_hocomoco"),
    ("CIS-BP\nV3", "ref_cisbp"),
    ("Codebook\nTop20", "ref_codebook"),
    ("CAP-SELEX\nTaipale-2025", "ref_capselex"),
]
ENCODE_REF_NAME = "JASPAR, HOCOMOCO, CIS-BP"
UNEXPLAINED_REFS = ["JASPAR\n2026 Core", "HOCOMOCO\nV14 Core", "CIS-BP\nV3"]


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
        annotation.annotate_from_compendium(
            to_mc,
            from_mc,
            save_col_prefix=from_name,
            method="per_round",
            max_composite_size=self.max_submotifs,
            min_match_similarity=self.min_score,
            label_unsigned=True,
            save_images=False,
            logo_plotting_kws={"ic_scale": False, "trim": True},
        )
        self.done.add((id(to_mc), from_name))

    def both(self, mc_a, name_a: str, mc_b, name_b: str) -> None:
        self(mc_a, name_a, mc_b, name_b)
        self(mc_b, name_b, mc_a, name_a)


def bin_counts(scores: pd.Series) -> np.ndarray:
    """Motifs per similarity bin, best first (> 0.95, 0.9 - 0.95, ..., < 0.75); a score of exactly 0.95 in none."""
    scores = np.asarray(scores, dtype=float)
    below = np.array([(scores < t).sum() for t in SIM_THRESHOLDS])
    per_bin = np.diff(below, prepend=0)  # < 0.75, 0.75 - 0.8, ..., 0.9 - 0.95
    return np.concatenate([[(scores > SIM_THRESHOLDS[-1]).sum()], per_bin[::-1]])


def bar(label: str, mc, name: str, other_name: str) -> dict:
    """A bar (label: its plot label): the motifs of mc (the set name) per bin of their best match in other_name."""
    return {"label": label, "set": flat(name), "against": flat(other_name),
            "counts": bin_counts(mc[f"{other_name}_score0"]), "n": len(mc)}


def pair_bars(mc_a, name_a: str, mc_b, name_b: str, label_a: str, label_b: str) -> list:
    """A's motifs against B, B's against A."""
    return [bar(label_a, mc_a, name_a, name_b), bar(label_b, mc_b, name_b, name_a)]


def save_table(bars: list, path: str) -> None:
    """Per bar (set: the motifs counted, against: the set of their best matches): its bins, total, > 0.9, > 0.75."""
    rows = []
    for b in bars:
        key = {"set": b["set"], "against": b["against"]}
        for bin_label, count in zip(BIN_LABELS, b["counts"]):
            rows.append({**key, "bin": bin_label, "count": int(count), "fraction": count / b["n"]})
        rows.append({**key, "bin": "total", "count": b["n"], "fraction": 1.0})
        for name, k in [("> 0.9", 2), ("> 0.75", 5)]:  # the notebook's summaries (rows 0+1 and 0-4)
            rows.append({**key, "bin": name, "count": int(b["counts"][:k].sum()),
                         "fraction": b["counts"][:k].sum() / b["n"]})
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    logging.info(f"Saved {path}")


#### PLOTS --------------------------------------------------------------------------------------------------------
def set_plot_style(font_path: str) -> None:
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["svg.fonttype"] = "none"
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
        name = fm.FontProperties(fname=font_path).get_name()
        plt.rcParams["font.family"] = name
        plt.rcParams["font.sans-serif"] = [name]  # generic sans (e.g. logomaker's letters) as well
    else:
        logging.warning(f"Font not found, matplotlib's default used: {font_path}")
    plt.rcParams["font.size"] = 14


def shades(color: str, name: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(name, [color, "#FFFFFF"])


def abs_percent_formatter(x, _):
    return f"{abs(int(x * 100))}%"


def save_figure(fig, path_stem: str, formats: tuple) -> None:
    os.makedirs(os.path.dirname(path_stem), exist_ok=True)
    for fmt in formats:
        fig.savefig(f"{path_stem}.{fmt}", format=fmt, bbox_inches="tight", dpi=300, transparent=True)
        logging.info(f"Saved {path_stem}.{fmt}")
    plt.close(fig)


def plot_fractions(bars: list, cmaps: list, legend_handles: list, figsize: tuple, path_stem: str) -> None:
    """Stacked bars of the fraction of motifs per bin, counts inside, totals on top; pairs of bars, labeled (under
    the pair) by the second's name."""
    fig, ax = plt.subplots(figsize=figsize)
    num_bars, num_rows = len(bars), len(BIN_LABELS)
    x = np.arange(num_bars)
    bottom = np.zeros(num_bars)
    for row_i in range(num_rows):
        values = np.array([b["counts"][row_i] / b["n"] for b in bars])
        shade = row_i / (num_rows - 1)
        ax.bar(x, values, bottom=bottom, color=[cmap(shade) for cmap in cmaps], edgecolor="black")
        for i, (v, b) in enumerate(zip(values, bottom)):
            if v > 0.02:
                ax.text(i, b + v / 2, str(int(bars[i]["counts"][row_i])), ha="center", va="center", fontsize=14)
        bottom += values
    for i in range(num_bars):
        ax.text(i, bottom[i] + max(bottom) * 0.01, str(int(bars[i]["counts"].sum())), ha="center", va="bottom",
                fontsize=14)
    ax.set_xticks(x[1::2] - 0.5)
    ax.set_xticklabels([b["label"] for b in bars[1::2]], ha="center")
    ax.set_ylim([0, 1])
    ax.set_ylabel("% motifs matched")
    ax.yaxis.set_major_formatter(FuncFormatter(abs_percent_formatter))
    for i in range(2, num_bars, 2):
        ax.axvline(i - 0.5, color="gray", linewidth=1)
    plt.tight_layout()  # the axes laid out first, then the legend outside them (kept in the saved figure)
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.01, 1))
    save_figure(fig, path_stem, ("svg", "png"))


def plot_counts(bars: list, legend_labels: list, figsize: tuple, path_stem: str) -> None:
    """Stacked bars of the number of motifs per bin, percentages inside (where they fit), totals on top; orange the
    first bar of each pair, blue the second."""
    legend_colors = ["#E97132", "#215F9A"] + GREYS
    cmaps = [shades("#E97132", "red_shades"), shades("#215F9A", "blue_shades")]
    fig, ax = plt.subplots(figsize=figsize)
    num_bars, num_rows = len(bars), len(BIN_LABELS)
    x = np.arange(num_bars)
    bottom = np.zeros(num_bars)
    segments = []  # (bar, bottom, height, label)
    for row_i in range(num_rows):
        values = np.array([b["counts"][row_i] for b in bars], dtype=float)
        shade = row_i / (num_rows - 1)
        ax.bar(x, values, bottom=bottom, color=[cmaps[i % 2](shade) for i in range(num_bars)], edgecolor="black")
        segments += [(i, b, v, f"{int(v / bars[i]['counts'].sum() * 100)}%")
                     for i, (v, b) in enumerate(zip(values, bottom)) if v > 0]
        bottom += values
    for i in range(num_bars):
        ax.text(i, bottom[i] + max(bottom) * 0.01, str(int(bars[i]["counts"].sum())), ha="center", va="bottom",
                fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([b["label"] for b in bars], ha="center")
    ax.set_ylabel("Number of motifs matched")
    for i in range(2, num_bars, 2):
        ax.axvline(i - 0.5, color="gray", linewidth=1)
    plt.tight_layout()  # the axes laid out first, then the legend outside them (kept in the saved figure)
    legend_handles = [mpatches.Patch(color=c, label=label) for c, label in zip(legend_colors, legend_labels)]
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.01, 1.01), frameon=False)
    # Percentages inside the segments taller than the text (1.2 x its height, in data units of the final axes)
    renderer = fig.canvas.get_renderer()
    probe = ax.text(0, 0, "100%", fontsize=10)
    text_px = probe.get_window_extent(renderer=renderer).height
    probe.remove()
    to_data = ax.transData.inverted()
    text_height = to_data.transform([[0, text_px]])[0][1] - to_data.transform([[0, 0]])[0][1]
    for i, b, v, label in segments:
        if v >= 1.2 * text_height:
            ax.text(i, b + v / 2, label, ha="center", va="center", fontsize=10)
    save_figure(fig, path_stem, ("svg", "png"))


COUNT_LEGEND_BINS = [
    "No match (Similarity < 0.75)",
    "0.75 < Similarity < 0.8",
    "0.8 < Similarity < 0.85",
    "0.85 < Similarity < 0.9",
    "0.9 < Similarity < 0.95",
    "Similarity > 0.95",
]


#### MAIN ---------------------------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encode-mc", required=True, help="The final ENCODE compendium (C5)")
    parser.add_argument("--tf-mc", required=True, help="The TF atlas's motifs (C3, modelcluster_filtered)")
    parser.add_argument("--chrom-mc", required=True, help="The chromatin atlas's motifs (C3)")
    parser.add_argument("--procap-mc", required=True, help="The ProCap atlas's motifs (C3)")
    parser.add_argument("--ref-jaspar", required=True)
    parser.add_argument("--ref-hocomoco", required=True)
    parser.add_argument("--ref-cisbp", required=True)
    parser.add_argument("--ref-codebook", required=True)
    parser.add_argument("--ref-capselex", required=True)
    parser.add_argument("--ref-encode", required=True, help="JASPAR + HOCOMOCO + CIS-BP in one compendium")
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
                                        ic_scaled_similarity=True, fast_plotting=False)
    os.makedirs(args.output_dir, exist_ok=True)
    out = lambda stem: os.path.join(args.output_dir, stem)  # noqa: E731

    # Sets
    mc_encode = load_compendium(args.encode_mc, args.filter_flag_col)
    atlases = [(tag, name, load_compendium(getattr(args, arg), args.filter_flag_col)) for tag, name, arg in ATLASES]
    refs = [(name, load_reference(getattr(args, arg))) for name, arg in REFERENCES]
    mc_encode_ref = load_reference(args.ref_encode)
    comparisons = [(name, mc) for _, name, mc in atlases] + refs

    # Best matches
    annotate = Annotator(args.max_submotifs, args.min_score)
    for name, mc in comparisons + [(ENCODE_REF_NAME, mc_encode_ref)]:
        annotate.both(mc_encode, ENCODE_NAME, mc, name)
    for _, name, mc in atlases:
        annotate.both(mc, name, mc_encode_ref, ENCODE_REF_NAME)
    for (_, name_a, mc_a), (_, name_b, mc_b) in itertools.combinations(atlases, 2):
        annotate.both(mc_a, name_a, mc_b, name_b)

    set_plot_style(args.font_path)

    # ENCODE against the atlases and each database
    bars = [b for name, mc in comparisons for b in pair_bars(mc_encode, ENCODE_NAME, mc, name, f"{name}_encode", name)]
    green, red = shades("#0F8040", "green_shades"), shades("#EB2627", "red_shades")
    legend = [mpatches.Patch(color=c, label=label) for c, label in
              zip(["#0F8040", "#EB2627"] + GREYS, ["ENCODE", "Comparison"] + BIN_LABELS[::-1])]
    plot_fractions(bars, [green, red] * len(comparisons), legend, (15, 7.5), out("encode_eval_comparison_all"))
    save_table(bars, out("encode_eval_comparison_all.tsv"))

    # ENCODE against JASPAR + HOCOMOCO + CIS-BP
    bars = pair_bars(mc_encode, ENCODE_NAME, mc_encode_ref, ENCODE_REF_NAME, f"{ENCODE_REF_NAME}_encode",
                     ENCODE_REF_NAME)
    num_rows = len(BIN_LABELS)
    legend = [mpatches.Patch(color=red((num_rows - i) / num_rows - 0.02), label=label)
              for i, label in enumerate(BIN_LABELS[::-1])]
    plot_fractions(bars, [red, red], legend, (10, 10), out("encode_eval_comparison_combined"))
    save_table(bars, out("encode_eval_comparison_combined.tsv"))

    # The compendium, each atlas against JASPAR + HOCOMOCO + CIS-BP
    for tag, name, mc in [("ENCODE", ENCODE_NAME, mc_encode)] + atlases:
        bars = pair_bars(mc, name, mc_encode_ref, ENCODE_REF_NAME, name, ENCODE_REF_NAME)
        plot_counts(bars, [flat(name), "Reference"] + COUNT_LEGEND_BINS, (10, 7), out(f"encode_eval_comparison_{tag}"))
        save_table(bars, out(f"encode_eval_comparison_{tag}.tsv"))

    # The atlases against each other
    for (tag_a, name_a, mc_a), (tag_b, name_b, mc_b) in itertools.combinations(atlases, 2):
        bars = pair_bars(mc_a, name_a, mc_b, name_b, name_a, name_b)
        plot_counts(bars, [flat(name_a), flat(name_b)] + COUNT_LEGEND_BINS, (5, 5),
                    out(f"encode_eval_comparison_{tag_a}-{tag_b}"))
        save_table(bars, out(f"encode_eval_comparison_{tag_a}-{tag_b}.tsv"))

    # ENCODE motifs without a match in JASPAR, HOCOMOCO, CIS-BP
    score_cols = [f"{name}_score0" for name in UNEXPLAINED_REFS]
    unexplained = mc_encode.metadata[(mc_encode.metadata[score_cols] < SIM_THRESHOLDS[0]).all(axis=1)]
    cols = ["name"] + [c for name in UNEXPLAINED_REFS for c in (f"{name}_name0", f"{name}_score0")]
    unexplained[cols].rename(columns=flat).to_csv(out("encode_unexplained.tsv"), sep="\t", index=False)
    logging.info(f"{len(unexplained)} of {len(mc_encode)} ENCODE motifs without a match >= {SIM_THRESHOLDS[0]} in "
                 f"{', '.join(map(flat, UNEXPLAINED_REFS))}: {out('encode_unexplained.tsv')}")


if __name__ == "__main__":
    main()
