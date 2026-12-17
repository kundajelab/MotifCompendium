#!/usr/bin/env python3
"""
The ENCODE models of an ENCODE MotifCompendium run by family, as one horizontal bar of fractions: BPNet (TF ChIP-seq),
ChromBPNet (DNase-seq and ATAC-seq: one color, two stripe patterns) and ProCapNet (PRO-cap).

Reads the run's model manifest (--all-paths: <run>/raw/all_paths.tsv; one row per experiment and head) and counts the
experiments (one model per experiment, its counts head row) per family and assay.

Outputs (--output-dir):
  model_counts.{svg,png}  the bar (segments labeled with their counts and percentages; legend below)
  model_counts.tsv        family, assay, label, n_models, fraction

  python model_counts.py --all-paths <run>/raw/all_paths.tsv --output-dir <run>/analysis/model_counts
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# (model, assay, label, color, hatch), in the bar's order. Okabe-Ito hues (color-blind safe); ChromBPNet's two assays
# share one color and differ in their stripes.
SEGMENTS = [
    ("bpnet", "ChIP-seq", "BPNet (ChIP-seq)", "#0072B2", None),
    ("chrombpnet", "DNASE", "ChromBPNet (DNase-seq)", "#E69F00", "////"),
    ("chrombpnet", "ATAC", "ChromBPNet (ATAC-seq)", "#E69F00", "\\\\\\\\"),
    ("procapnet", "PROCAP", "ProCapNet (PRO-cap)", "#009E73", None),
]
INK, MUTED = "#1f1f1f", "#6b6b6b"
DEFAULT_FONT = "/oak/stanford/groups/akundaje/cmyun/visualization/font/arial.ttf"


def count_models(all_paths: str) -> pd.DataFrame:
    """Experiments per (model, assay): one row per experiment of the manifest (its counts head)."""
    d = pd.read_csv(all_paths, sep="\t", usecols=["experiment", "model", "head", "assay"], low_memory=False)
    d = d[d["head"] == "counts"].drop_duplicates("experiment")
    counts = d.groupby(["model", "assay"]).size()
    known = {(m, a) for m, a, *_ in SEGMENTS}
    unknown = sorted(set(counts.index) - known)
    if unknown:
        raise ValueError(f"model/assay pairs without a segment: {unknown}")
    rows = [{"model": m, "assay": a, "label": label, "n_models": int(counts.get((m, a), 0))}
            for m, a, label, _, _ in SEGMENTS]
    table = pd.DataFrame(rows)
    table["fraction"] = table["n_models"] / table["n_models"].sum()
    return table


def plot(table: pd.DataFrame, out_stem: str) -> None:
    total = int(table["n_models"].sum())
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    plt.rcParams["hatch.linewidth"] = 0.8
    left = 0.0
    for (_, row), (_, _, _, color, hatch) in zip(table.iterrows(), SEGMENTS):
        width = row["fraction"]
        ax.barh(0, width, left=left, height=0.6, color=color, hatch=hatch, edgecolor="white", linewidth=1.5)
        text = f"{row['n_models']:,}\n({100 * width:.1f}%)"
        if width >= 0.08:  # inside the segment
            ax.text(left + width / 2, 0, text, ha="center", va="center", fontsize=8,
                    color=INK if hatch else "white",  # solid segments: white ink (contrast); striped: a white box
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}
                    if hatch else None)
        else:  # above it
            ax.annotate(text, (left + width / 2, 0.3), xytext=(0, 4), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8, color=INK)
        left += width
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.45, 0.75)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8, color=MUTED)
    ax.set_xlabel(f"Fraction of models (n = {total:,})", fontsize=9, color=INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="x", colors=MUTED, length=3)
    handles = [Patch(facecolor=color, hatch=hatch, edgecolor="white", label=label)
               for _, _, label, color, hatch in SEGMENTS]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.55), ncol=len(handles), frameon=False,
              fontsize=8, handlelength=1.6, handleheight=1.1, columnspacing=1.2)
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(f"{out_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all-paths", required=True, help="The run's model manifest: <run>/raw/all_paths.tsv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--font-path", default=DEFAULT_FONT, help="The figure's font (Arial)")
    args = parser.parse_args()
    if os.path.exists(args.font_path):
        fm.fontManager.addfont(args.font_path)
        name = fm.FontProperties(fname=args.font_path).get_name()
        plt.rcParams["font.family"] = name
        plt.rcParams["font.sans-serif"] = [name]
    plt.rcParams["svg.fonttype"] = "none"
    os.makedirs(args.output_dir, exist_ok=True)
    table = count_models(args.all_paths)
    table.to_csv(os.path.join(args.output_dir, "model_counts.tsv"), sep="\t", index=False)
    plot(table, os.path.join(args.output_dir, "model_counts"))
    print(table.to_string(index=False))
    print(f"Saved {args.output_dir}/model_counts.{{svg,png,tsv}}")


if __name__ == "__main__":
    main()
