#!/usr/bin/env python3
"""Motif x TF-family matrix of the TF atlas (BPNet) of an ENCODE run.

From tfatlas/encode/src/eval/eval_motif-tf_matrix.ipynb, on the run's level names: the columns are the atlas's
motifs (its modelclusters, C4: <all-heads-dir>/mc/motifcompendium_modelcluster_filtered.mc), the rows the TF
families of its per-head clusters (C2: <counts-dir>, <profile-dir> /mc/motifcompendium_cluster_filtered.mc). A cell
is grey when a cluster of that family belongs to the motif (its modelcluster_name), red when one of them is direct
(direct_type A, B-NZ or B-Z). Columns: the single motifs (left), then, past a gap, the composite ones (right: "::" in
their name), each half by hierarchical clustering (weighted Euclidean, average linkage) into --n-col-clusters groups,
ordered by their mean fill, then by a clustering within each group. Row labels: at the column labels' font size, every
k-th family, k the smallest at which they do not overlap. Only the compendiums' metadata is read.

Outputs (--output-dir, by default <all-heads-dir>/eval):
  motif-tf_matrix.svg, motif-tf_matrix.png
  motif-tf_matrix.tsv: the matrix as plotted (0: no cluster, 1: clusters, 2: a direct cluster), columns by name

  python matrix_tf.py --all-heads-dir <run>/bpnet/all-heads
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
from matplotlib.colors import ListedColormap  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage  # noqa: E402

C2_FILE = os.path.join("mc", "motifcompendium_cluster_filtered.mc")
C4_FILE = os.path.join("mc", "motifcompendium_modelcluster_filtered.mc")
DEFAULT_FONT = "/oak/stanford/groups/akundaje/cmyun/visualization/font/arial.ttf"

NAME_COL = "name"
SIMPLE_NAME_COL = "simple_name"
FAMILY_COL = "family"
MODELCLUSTER_NAME_COL = "modelcluster_name"  # C2 -> its C4 (the notebook's atlascluster_name)
DIRECT_TYPE_COL = "direct_type"
DIRECT_TYPES = ["A", "B-NZ", "B-Z"]  # of "A", "B-NZ", "B-Z", "C", "X"


def read_metadata(path: str) -> pd.DataFrame:
    """The metadata of a MotifCompendium file (without loading its motifs)."""
    logging.info(f"Reading {path}")
    return pd.read_hdf(path, key="metadata")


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


def weighted_euclidean_pdist(X: np.ndarray) -> np.ndarray:
    """pdist(X) of 0/1 rows with the notebook's weighted Euclidean distance: sqrt(sum_k k * (u_k - v_k)^2), k = 1, 2,
    ... (later rows of the matrix count more). Exact (integer sums), as pdist with it as a Python metric."""
    X = np.asarray(X, dtype=np.int64)
    if not np.isin(X, (0, 1)).all():
        raise ValueError("weighted_euclidean_pdist: 0/1 values only")
    w = np.arange(X.shape[1], dtype=np.int64) + 1
    s = X @ w  # sum_k k * u_k (u_k^2 = u_k)
    D2 = s[:, None] + s[None, :] - 2 * ((X * w) @ X.T)
    i, j = np.triu_indices(X.shape[0], k=1)  # pdist's order
    return np.sqrt(D2[i, j].astype(np.float64))


def order_columns(binary: pd.DataFrame, n_clusters: int) -> list:
    """Columns grouped by a weighted Euclidean clustering, groups by mean fill (descending), then clustered within."""
    Z_col = linkage(weighted_euclidean_pdist(binary.T.values), method="average")
    col_clusters = fcluster(Z_col, t=n_clusters, criterion="maxclust")
    cluster_order = binary.mean(axis=0).groupby(col_clusters).mean().sort_values(ascending=False).index
    column_order = []
    for clust in cluster_order:
        cols = binary.columns[col_clusters == clust]
        if len(cols) > 1:
            cols = cols[leaves_list(linkage(binary[cols].T, method="average", metric="euclidean"))]
        column_order.extend(cols)
    return column_order


def ordered_halves(binary: pd.DataFrame, composite: dict, n_clusters: int) -> list:
    """[(label, columns)]: the single motifs, then the composite ones, each half ordered by order_columns."""
    halves = []
    for label, is_composite in (("Single motifs", False), ("Composite motifs", True)):
        cols = [c for c in binary.columns if bool(composite.get(c, False)) == is_composite]
        if len(cols) > 2:
            cols = order_columns(binary[cols], min(n_clusters, len(cols) - 1))
        halves.append((label, list(cols)))
    return halves


def composite_by_name(metadata: pd.DataFrame) -> dict:
    """name -> composite: "::" in its simple_name (its subunits' labels joined by "::")."""
    return dict(zip(metadata[NAME_COL], metadata[SIMPLE_NAME_COL].astype(str).str.contains("::", regex=False)))


def half_title(label: str, n: int, fraction: float) -> str:
    """A half's name and size; on two lines if the half is narrow."""
    text = f"{label} ({n:,})"
    return text.replace(" ", "\n", 1) if fraction < 0.2 else text


def fit_ytick_labels(ax, labels: list, size: float) -> int:
    """Labels at the font size given, one per k rows of a heatmap, k the smallest at which no two overlap (a label
    1.25 x its size high, the axes laid out). Returns k."""
    ax.figure.canvas.draw()
    row_pt = ax.get_window_extent().height / ax.figure.dpi * 72 / len(labels)
    step = max(1, int(np.ceil(1.25 * size / row_pt)))
    ax.set_yticks(np.arange(len(labels)) + 0.5)
    ax.set_yticklabels([label if i % step == 0 else "" for i, label in enumerate(labels)], rotation=0, fontsize=size)
    return step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all-heads-dir", "--combined-dir", required=True,
                        help="The TF atlas's combine directory (<run>/bpnet/all-heads): its motifs (C4)")
    parser.add_argument("--counts-dir", help="Counts head directory (C2); default: <all-heads-dir>/../counts")
    parser.add_argument("--profile-dir", help="Profile head directory (C2); default: <all-heads-dir>/../profile")
    parser.add_argument("--output-dir", help="Default: <all-heads-dir>/eval")
    parser.add_argument("--n-col-clusters", type=int, default=15, help="Column groups (default: 15)")
    parser.add_argument("--xtick-every", type=int, default=15,
                        help="A motif label every n columns of each half (default: 15)")
    parser.add_argument("--font-path", default=DEFAULT_FONT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    atlas_dir = os.path.dirname(os.path.abspath(args.all_heads_dir))
    counts_dir = args.counts_dir or os.path.join(atlas_dir, "counts")
    profile_dir = args.profile_dir or os.path.join(atlas_dir, "profile")
    output_dir = args.output_dir or os.path.join(args.all_heads_dir, "eval")

    # C2 (both heads) and C4
    c2 = pd.concat([read_metadata(os.path.join(d, C2_FILE)) for d in (counts_dir, profile_dir)], ignore_index=True)
    c4 = read_metadata(os.path.join(args.all_heads_dir, C4_FILE))
    not_c3 = ~c2[MODELCLUSTER_NAME_COL].isin(c4[NAME_COL])
    if not_c3.any():
        logging.warning(f"{not_c3.sum()} of {len(c2)} clusters are not in a motif of {C4_FILE} "
                        f"(e.g. {c2.loc[not_c3, MODELCLUSTER_NAME_COL].iloc[0]}): left out")
        c2 = c2[~not_c3]
    logging.info(f"{len(c2)} clusters, {c2[FAMILY_COL].nunique()} families, "
                 f"{c2[MODELCLUSTER_NAME_COL].nunique()} of the {len(c4)} motifs")

    # Family x motif: any cluster, any direct cluster
    binary = (pd.crosstab(c2[FAMILY_COL], c2[MODELCLUSTER_NAME_COL]) > 0).astype(int)
    c1_direct = c2[c2[DIRECT_TYPE_COL].isin(DIRECT_TYPES)]
    binary_direct = (pd.crosstab(c1_direct[FAMILY_COL], c1_direct[MODELCLUSTER_NAME_COL]) > 0).astype(int)
    binary_direct = binary_direct.reindex(index=binary.index, columns=binary.columns, fill_value=0)

    # Columns: single motifs, then composite ones, each half ordered
    halves = ordered_halves(binary, composite_by_name(c4), args.n_col_clusters)
    column_order = [c for _, cols in halves for c in cols]
    binary = binary.loc[:, column_order]
    binary_direct = binary_direct.loc[:, column_order]
    logging.info(", ".join(f"{label}: {len(cols)}" for label, cols in halves))

    # Matrix
    os.makedirs(output_dir, exist_ok=True)
    tsv_path = os.path.join(output_dir, "motif-tf_matrix.tsv")
    (binary + binary_direct).to_csv(tsv_path, sep="\t")
    logging.info(f"Saved {tsv_path}")

    # Motif labels: simple_name without posneg, confidence (its trailing _{pos|neg}_{confidence}: a label may hold "_")
    simplest = dict(zip(c4[NAME_COL], c4[SIMPLE_NAME_COL].astype(str).str.replace(r"_(pos|neg)(_(high|med|low|flag))?$", "", regex=True)))

    # Plot: one heatmap per half (widths as their columns, a gap between), grey layer, red overlay where direct
    set_plot_style(args.font_path)
    halves = [(label, cols) for label, cols in halves if cols]
    total = sum(len(cols) for _, cols in halves)
    fig, axes = plt.subplots(1, len(halves), figsize=(15, 15), sharey=True, squeeze=False, layout="constrained",
                             gridspec_kw={"width_ratios": [len(cols) for _, cols in halves]})
    fig.get_layout_engine().set(wspace=0.015)
    axes = axes[0]
    for ax, (label, cols) in zip(axes, halves):
        sns.heatmap(binary[cols], ax=ax, cmap="Greys", vmin=0, vmax=1, cbar=False, yticklabels=False)
        sns.heatmap(binary_direct[cols], ax=ax, mask=binary_direct[cols] == 0, cmap=ListedColormap(["red"]),
                    cbar=False, xticklabels=False, yticklabels=False)
        ax.set_xticks(np.arange(len(cols)) + 0.5)
        ax.set_xticklabels([simplest.get(c, c) if i % args.xtick_every == 0 else "" for i, c in enumerate(cols)],
                           rotation=90)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(half_title(label, len(cols), len(cols) / total), fontsize=11)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
    axes[0].set_ylabel("Transcription factors (TFs)")
    fig.supxlabel("ENCODE MotifCompendium")
    step = fit_ytick_labels(axes[0], list(binary.index), axes[0].get_xticklabels()[0].get_fontsize())
    logging.info(f"Row labels: every {step}")
    for fmt in ("svg", "png"):
        path = os.path.join(output_dir, f"motif-tf_matrix.{fmt}")
        fig.savefig(path, bbox_inches="tight", dpi=300, format=fmt)
        logging.info(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
