#!/usr/bin/env python3
"""Motif x tissue matrices of an ENCODE run: its ChromBPNet atlas, its ProCapNet atlas, and its final compendium.

From chromatlas/src/eval/eval_motif-celltype_matrix.ipynb, on the run's level names. A cell is filled when a per-head
cluster (C2: <atlas>/{counts,profile}/mc/motifcompendium_cluster_filtered.mc) of that tissue belongs to the motif:
  chrombpnet  columns: the ChromBPNet atlas's motifs (C4: <chrombpnet-all-heads-dir>/mc/
              motifcompendium_modelcluster_filtered.mc), via each cluster's modelcluster_name
  procapnet   the same for the ProCapNet atlas
  encode      columns: the final ENCODE motifs (--encode-mc) with a ChromBPNet or ProCapNet constituent, via each
              cluster's C4 and its encodecluster_name; each cell coloured by the models it comes from: red ChromBPNet,
              blue ProCapNet, black both (BPNet's motifs left out: its clusters are not per tissue)
Rows: the tissues of --organ-tsv, by system, then organ, then tissue, each system's rows ordered by a
clustering; all other tissues (cell lines and the tissues the table does not have) collapsed into one row,
"cell-line", at the end; labels at the column labels' font size, one per k rows (k the smallest at which they do not
overlap), the systems' brackets left of them. Columns: the single motifs (left), then, past a gap, the composite ones
(right: "::" in their name), each half by hierarchical clustering (weighted Euclidean, average linkage) into
--n-col-clusters groups, ordered by their mean fill, then by a clustering within each group (encode: on whether any
model has the motif in the tissue). Only the compendiums' metadata is read.

Outputs, per matrix (by default <chrombpnet-all-heads-dir>/eval, <procapnet-all-heads-dir>/eval and
<--encode-mc's directory>/../eval):
  motif-tissue_matrix.svg, motif-tissue_matrix.png
  motif-tissue_matrix.tsv: the matrix as plotted, columns by name (0/1; encode: 1 ChromBPNet + 2 ProCapNet)

  python matrix_tissue.py --chrombpnet-all-heads-dir <run>/chrombpnet/all-heads \\
      --procapnet-all-heads-dir <run>/procapnet/all-heads --encode-mc <run>/encode/mc/motifcompendium_encodecluster_filtered.mc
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
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage  # noqa: E402

C2_FILE = os.path.join("mc", "motifcompendium_cluster_filtered.mc")
C4_FILE = os.path.join("mc", "motifcompendium_modelcluster_filtered.mc")
DEFAULT_ORGAN_TSV = "/oak/stanford/groups/akundaje/cmyun/motifcompendium/chromatlas/raw/annotations/organ_final.tsv"
DEFAULT_FONT = "/oak/stanford/groups/akundaje/cmyun/visualization/font/arial.ttf"

NAME_COL = "name"
SIMPLE_NAME_COL = "simple_name"
TISSUE_COL = "tissue"
LEGACY_TISSUE_COL = "celltype"  # the tissue column's name in runs and organ tables before 2026-12-17
MODELCLUSTER_NAME_COL = "modelcluster_name"  # C2 -> its C4 (the notebook's atlascluster_name)
ENCODECLUSTER_NAME_COL = "encodecluster_name"  # C4 -> its final ENCODE motif (NaN: none)
CELL_LINE = "cell-line"

MATRICES = ["chrombpnet", "procapnet", "encode"]
# The final ENCODE matrix: model sources as bits; colours by code (0: none, 1: ChromBPNet, 2: ProCapNet, 3: both)
SOURCES = [("chrombpnet", "ChromBPNet", 1), ("procapnet", "ProCapNet", 2)]
SOURCE_COLORS = ["white", "red", "blue", "black"]


def read_metadata(path: str) -> pd.DataFrame:
    """The metadata of a MotifCompendium file (without loading its motifs)."""
    logging.info(f"Reading {path}")
    return with_tissue_col(pd.read_hdf(path, key="metadata"))


def with_tissue_col(df: pd.DataFrame) -> pd.DataFrame:
    """The table with its legacy "celltype" column (older runs, organ tables) named "tissue"."""
    if TISSUE_COL not in df.columns and LEGACY_TISSUE_COL in df.columns:
        return df.rename(columns={LEGACY_TISSUE_COL: TISSUE_COL})
    return df


def read_atlas(all_heads_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """An atlas's C2 (both heads: <all-heads-dir>/../{counts,profile}) and C4; C2 restricted to the C4's motifs."""
    atlas_dir = os.path.dirname(os.path.abspath(all_heads_dir))
    c2 = pd.concat([read_metadata(os.path.join(atlas_dir, head, C2_FILE)) for head in ("counts", "profile")],
                   ignore_index=True)
    c4 = read_metadata(os.path.join(all_heads_dir, C4_FILE))
    not_c3 = ~c2[MODELCLUSTER_NAME_COL].isin(c4[NAME_COL])
    if not_c3.any():
        logging.warning(f"{atlas_dir}: {not_c3.sum()} of {len(c2)} clusters are not in a motif of {C4_FILE} "
                        f"(e.g. {c2.loc[not_c3, MODELCLUSTER_NAME_COL].iloc[0]}): left out")
        c2 = c2[~not_c3]
    return c2, c4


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


#### ROWS ---------------------------------------------------------------------------------------------------------
def read_organs(organ_tsv: str) -> pd.DataFrame:
    """Tissue -> organ, system, sorted by system, organ, tissue."""
    organ_df = with_tissue_col(pd.read_csv(organ_tsv, sep="\t"))[[TISSUE_COL, "organ", "system"]]
    return organ_df.sort_values(["system", "organ", TISSUE_COL]).reset_index(drop=True)


def collapse_rows(binary: pd.DataFrame, organ_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The tissues of the organ table, then one row, "cell-line", for all others (any of them filled).

    Returns the rows (tissue, organ, system; in the table's order) and the matrix with those rows.
    """
    rows = organ_df[organ_df[TISSUE_COL].isin(binary.index)]
    others = [c for c in binary.index if c not in set(rows[TISSUE_COL])]
    rows = pd.concat([rows, pd.DataFrame({TISSUE_COL: [CELL_LINE], "organ": [CELL_LINE], "system": [CELL_LINE]})],
                     ignore_index=True)
    logging.info(f"Rows: {len(rows) - 1} tissues of the organ table, {len(others)} others as {CELL_LINE}")
    collapsed = binary.loc[rows[TISSUE_COL].iloc[:-1]].copy()
    collapsed.loc[CELL_LINE] = binary.loc[others].max(axis=0) if others else 0
    return rows, collapsed


def order_rows(binary: pd.DataFrame, rows: pd.DataFrame) -> list:
    """Rows clustered (Euclidean, average linkage) within each system, systems in the table's order."""
    row_order = []
    for system in rows["system"].unique():
        subset = binary.loc[rows.loc[rows["system"] == system, TISSUE_COL]]
        if subset.shape[0] > 1:
            subset = subset.iloc[leaves_list(linkage(subset, method="average", metric="euclidean"))]
        row_order.extend(subset.index)
    return row_order


#### COLUMNS ------------------------------------------------------------------------------------------------------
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


#### PLOT ---------------------------------------------------------------------------------------------------------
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


def add_category_brackets(ax, categories: list, x_pos: float, line_width: float, font_size: float) -> None:
    """A bracket and label left of the heatmap for each run of equal categories (one per row, top to bottom).

    x_pos: in axes coordinates (0: the heatmap's left edge; negative: further left).
    """
    start = 0
    while start < len(categories):
        end = start
        while end + 1 < len(categories) and categories[end + 1] == categories[start]:
            end += 1
        y0, y1 = start, end + 1  # heatmap rows span [i, i + 1]
        transform = ax.get_yaxis_transform()
        ax.hlines([y0, y1], xmin=x_pos, xmax=x_pos - 0.005, color="black", lw=line_width, transform=transform,
                  clip_on=False)
        ax.vlines(x_pos - 0.005, y0, y1, color="black", lw=line_width, transform=transform, clip_on=False)
        ax.text(x_pos - 0.01, (y0 + y1) / 2, categories[start], va="center", ha="right", fontsize=font_size,
                transform=transform, clip_on=False)
        start = end + 1


def plot_matrix(codes: pd.DataFrame, colors: list, rows: pd.DataFrame, column_labels: dict, xlabel: str,
                output_dir: str, halves: list, bracket_x: float | None = None, legend: list | None = None) -> None:
    """Heatmaps of integer codes (code i -> colors[i]), one per half of the columns (single, composite motifs; widths
    as their columns, a gap between), the systems bracketed left of the row labels (bracket_x: axes coordinates of the
    left half; None: just left of the longest label); saves the matrix and the figure."""
    os.makedirs(output_dir, exist_ok=True)
    tsv_path = os.path.join(output_dir, "motif-tissue_matrix.tsv")
    codes.to_csv(tsv_path, sep="\t")
    logging.info(f"Saved {tsv_path}")

    halves = [(label, cols) for label, cols in halves if cols]
    total = sum(len(cols) for _, cols in halves)
    fig, axes = plt.subplots(1, len(halves), figsize=(15, 15), sharey=True, squeeze=False, layout="constrained",
                             gridspec_kw={"width_ratios": [len(cols) for _, cols in halves]})
    fig.get_layout_engine().set(wspace=0.015)
    axes = axes[0]
    for ax, (label, cols) in zip(axes, halves):
        sns.heatmap(codes[cols].rename(columns=column_labels), ax=ax, cmap=ListedColormap(colors), vmin=-0.5,
                    vmax=len(colors) - 0.5, cbar=False, yticklabels=False)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(half_title(label, len(cols), len(cols) / total), fontsize=11)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
    fig.supxlabel(xlabel)
    if legend:
        axes[-1].legend(handles=legend, title="Model", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    size = axes[0].get_xticklabels()[0].get_fontsize()
    step = fit_ytick_labels(axes[0], list(codes.index), size)
    logging.info(f"Row labels: every {step}")
    # The systems' brackets: left of the row labels, the layout frozen first (a later pass would resize the axes and so
    # move the brackets, placed in axes coordinates, against the labels, placed in points)
    fig.canvas.draw()
    fig.set_layout_engine("none")
    if bracket_x is None:
        renderer = fig.canvas.get_renderer()
        left = min(t.get_window_extent(renderer).x0 for t in axes[0].get_yticklabels() if t.get_text())
        bracket_x = axes[0].transAxes.inverted().transform((left, 0))[0] - 0.004
    systems = rows.set_index(TISSUE_COL).loc[codes.index, "system"].str.replace("-system", "").tolist()
    add_category_brackets(axes[0], systems, x_pos=bracket_x, font_size=size, line_width=1)
    for fmt in ("svg", "png"):
        path = os.path.join(output_dir, f"motif-tissue_matrix.{fmt}")
        fig.savefig(path, bbox_inches="tight", dpi=300, format=fmt)
        logging.info(f"Saved {path}")
    plt.close(fig)


def simplest_names(metadata: pd.DataFrame) -> dict:
    """name -> simple_name without posneg, confidence (its trailing _{pos|neg}_{confidence}: a label may hold "_")."""
    return dict(zip(metadata[NAME_COL], metadata[SIMPLE_NAME_COL].astype(str).str.replace(r"_(pos|neg)(_(high|med|low|flag))?$", "", regex=True)))


#### MATRICES -----------------------------------------------------------------------------------------------------
def atlas_matrix(all_heads_dir: str, label: str, organ_df: pd.DataFrame, args, output_dir: str) -> None:
    """Tissue x atlas motif (C4)."""
    logging.info(f"== {label}: {all_heads_dir}")
    c2, c4 = read_atlas(all_heads_dir)
    binary = (pd.crosstab(c2[TISSUE_COL], c2[MODELCLUSTER_NAME_COL]) > 0).astype(int)
    logging.info(f"{binary.shape[0]} tissues, {binary.shape[1]} of the {len(c4)} motifs")
    rows, binary = collapse_rows(binary, organ_df)
    binary = binary.loc[order_rows(binary, rows)]
    halves = ordered_halves(binary, composite_by_name(c4), args.n_col_clusters)
    binary = binary.loc[:, [c for _, cols in halves for c in cols]]
    logging.info(", ".join(f"{h}: {len(cols)}" for h, cols in halves))
    plot_matrix(binary, ["white", "black"], rows, simplest_names(c4), f"ENCODE MotifCompendium: {label} motifs",
                output_dir, halves, args.bracket_x)


def encode_matrix(args, organ_df: pd.DataFrame, output_dir: str) -> None:
    """Tissue x final ENCODE motif, each cell the models (bits) it comes from."""
    logging.info(f"== ENCODE: {args.encode_mc}")
    encode = read_metadata(args.encode_mc)
    all_heads_dirs = {"chrombpnet": args.chrombpnet_all_heads_dir, "procapnet": args.procapnet_all_heads_dir}
    binaries = {}
    for source, label, _ in SOURCES:
        c2, c4 = read_atlas(all_heads_dirs[source])
        c3_to_encode = c4.set_index(NAME_COL)[ENCODECLUSTER_NAME_COL]  # one name each (it may contain ",")
        c2 = c2.assign(encode_name=c2[MODELCLUSTER_NAME_COL].map(c3_to_encode))
        c2 = c2[c2["encode_name"].isin(encode[NAME_COL])]
        binaries[source] = (pd.crosstab(c2[TISSUE_COL], c2["encode_name"]) > 0).astype(int)
        logging.info(f"{label}: {binaries[source].shape[0]} tissues, {binaries[source].shape[1]} final motifs")

    # One frame: all tissues; the final motifs either model has, in the compendium's order
    tissues = sorted(set().union(*(b.index for b in binaries.values())))
    motifs = [m for m in encode[NAME_COL] if any(m in b.columns for b in binaries.values())]
    logging.info(f"{len(motifs)} of the {len(encode)} final motifs have a ChromBPNet or ProCapNet constituent")
    binaries = {s: b.reindex(index=tissues, columns=motifs, fill_value=0) for s, b in binaries.items()}

    # Rows; orders from any model's presence
    collapsed = {}
    for source, b in binaries.items():
        rows, collapsed[source] = collapse_rows(b, organ_df)
    any_model = (sum(collapsed.values()) > 0).astype(int)
    any_model = any_model.loc[order_rows(any_model, rows)]
    halves = ordered_halves(any_model, composite_by_name(encode), args.n_col_clusters)
    any_model = any_model.loc[:, [c for _, cols in halves for c in cols]]
    logging.info(", ".join(f"{h}: {len(cols)}" for h, cols in halves))
    codes = sum(bit * collapsed[s].loc[any_model.index, any_model.columns] for s, _, bit in SOURCES)

    legend = [mpatches.Patch(facecolor=SOURCE_COLORS[code], edgecolor="black", linewidth=0.5,
                             label=" + ".join(label for (_, label, bit) in SOURCES if code & bit))
              for code in range(1, len(SOURCE_COLORS))]
    plot_matrix(codes, SOURCE_COLORS, rows, simplest_names(encode), "ENCODE MotifCompendium", output_dir, halves,
                args.bracket_x, legend=legend)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrices", nargs="+", choices=MATRICES, default=MATRICES,
                        help="Matrices to make (default: all)")
    parser.add_argument("--chrombpnet-all-heads-dir", "--chrombpnet-combined-dir", help="<run>/chrombpnet/all-heads (chrombpnet, encode)")
    parser.add_argument("--procapnet-all-heads-dir", "--procapnet-combined-dir", help="<run>/procapnet/all-heads (procapnet, encode)")
    parser.add_argument("--encode-mc", help="The final ENCODE compendium (encode)")
    parser.add_argument("--organ-tsv", default=DEFAULT_ORGAN_TSV, help="Tissue -> organ, system")
    parser.add_argument("--chrombpnet-output-dir", help="Default: <chrombpnet-all-heads-dir>/eval")
    parser.add_argument("--procapnet-output-dir", help="Default: <procapnet-all-heads-dir>/eval")
    parser.add_argument("--encode-output-dir", help="Default: <directory of --encode-mc>/../eval")
    parser.add_argument("--n-col-clusters", type=int, default=15, help="Column groups (default: 15)")
    parser.add_argument("--bracket-x", type=float, default=None,
                        help="The system brackets' x, in axes coordinates (default: just left of the row labels)")
    parser.add_argument("--font-path", default=DEFAULT_FONT)
    args = parser.parse_args()
    needed = {"chrombpnet": ["chrombpnet_all_heads_dir"], "procapnet": ["procapnet_all_heads_dir"],
              "encode": ["chrombpnet_all_heads_dir", "procapnet_all_heads_dir", "encode_mc"]}
    for matrix in args.matrices:
        missing = [f"--{a.replace('_', '-')}" for a in needed[matrix] if not getattr(args, a)]
        if missing:
            parser.error(f"{matrix} needs {', '.join(missing)}")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    set_plot_style(args.font_path)
    organ_df = read_organs(args.organ_tsv)
    if "chrombpnet" in args.matrices:
        atlas_matrix(args.chrombpnet_all_heads_dir, "ChromBPNet", organ_df, args,
                     args.chrombpnet_output_dir or os.path.join(args.chrombpnet_all_heads_dir, "eval"))
    if "procapnet" in args.matrices:
        atlas_matrix(args.procapnet_all_heads_dir, "ProCapNet", organ_df, args,
                     args.procapnet_output_dir or os.path.join(args.procapnet_all_heads_dir, "eval"))
    if "encode" in args.matrices:
        encode_matrix(args, organ_df, args.encode_output_dir or
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.encode_mc))), "eval"))


if __name__ == "__main__":
    main()
