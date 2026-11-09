#!/usr/bin/env python3
"""Motif x cell-type matrices of an ENCODE run: its ChromBPNet atlas, its ProCapNet atlas, and its final compendium.

From chromatlas/src/eval/eval_motif-celltype_matrix.ipynb, on the run's level names. A cell is filled when a per-head
cluster (C1: <atlas>/{counts,profile}/mc/motifcompendium_cluster_filtered.mc) of that cell type belongs to the motif:
  chrombpnet  columns: the ChromBPNet atlas's motifs (C3: <chrombpnet-combined-dir>/mc/
              motifcompendium_modelcluster_filtered.mc), via each cluster's modelcluster_name
  procapnet   the same for the ProCapNet atlas
  encode      columns: the final ENCODE motifs (--encode-mc), via each cluster's C3 and its encodecluster_name; each
              cell coloured by the models it comes from, as CMY inks: cyan BPNet, magenta ChromBPNet, yellow
              ProCapNet, their overlaps mixed (blue BPNet + ChromBPNet, green BPNet + ProCapNet, red ChromBPNet +
              ProCapNet, black all three). BPNet models have biosamples, not cell types: a BPNet biosample takes
              the cell type that the ChromBPNet / ProCapNet metadata (--biosample-metadata) give it, spaces read
              as "-" (e.g. "B cell" -> "B-cell" -> b-cell); one with none keeps its name
Rows: the cell types of --organ-tsv, by system, then organ, then cell type, each system's rows ordered by a
clustering; all other cell types (cell lines and the cell types the table does not have) collapsed into one row,
"cell-line", at the end. Columns: hierarchical clustering (weighted Euclidean, average linkage) into --n-col-clusters
groups, ordered by their mean fill, then by a clustering within each group (encode: on whether any model has the
motif in the cell type). Only the compendiums' metadata is read.

Outputs, per matrix (by default <chrombpnet-combined-dir>/eval, <procapnet-combined-dir>/eval and
<--encode-mc's directory>/../eval):
  motif-celltype_matrix.svg, motif-celltype_matrix.png
  motif-celltype_matrix.tsv: the matrix as plotted, columns by name (0/1; encode: 1 BPNet + 2 ChromBPNet +
    4 ProCapNet)
  encode only: motif-celltype_matrix_bpnet_biosamples.tsv, the BPNet biosamples' cell types and rows

  python matrix_celltype.py --bpnet-combined-dir <run>/bpnet/combined \\
      --chrombpnet-combined-dir <run>/chrombpnet/combined --procapnet-combined-dir <run>/procapnet/combined \\
      --encode-mc <run>/encode/mc/motifcompendium_encode.mc --biosample-metadata <run>/raw/modisco_metadata_*.tsv
"""
import argparse
import logging
import os
import re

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

C1_FILE = os.path.join("mc", "motifcompendium_cluster_filtered.mc")
C3_FILE = os.path.join("mc", "motifcompendium_modelcluster_filtered.mc")
DEFAULT_ORGAN_TSV = "/oak/stanford/groups/akundaje/cmyun/motifcompendium/chromatlas/raw/annotations/organ_final.tsv"
DEFAULT_FONT = "/oak/stanford/groups/akundaje/cmyun/visualization/font/arial.ttf"

NAME_COL = "name"
SIMPLE_NAME_COL = "simple_name"
CELLTYPE_COL = "celltype"
BIOSAMPLE_COL = "biosample"
MODELCLUSTER_NAME_COL = "modelcluster_name"  # C1 -> its C3 (the notebook's atlascluster_name)
ENCODECLUSTER_NAME_COL = "encodecluster_name"  # C3 -> its final ENCODE motif (NaN: none)
CELL_LINE = "cell-line"

MATRICES = ["chrombpnet", "procapnet", "encode"]
# The final ENCODE matrix: model sources as bits, coloured as CMY inks (R = 1 - C, G = 1 - M, B = 1 - Y)
SOURCES = [("bpnet", "BPNet", 1), ("chrombpnet", "ChromBPNet", 2), ("procapnet", "ProCapNet", 4)]


def read_metadata(path: str) -> pd.DataFrame:
    """The metadata of a MotifCompendium file (without loading its motifs)."""
    logging.info(f"Reading {path}")
    return pd.read_hdf(path, key="metadata")


def read_atlas(combined_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """An atlas's C1 (both heads: <combined-dir>/../{counts,profile}) and C3; C1 restricted to the C3's motifs."""
    atlas_dir = os.path.dirname(os.path.abspath(combined_dir))
    c1 = pd.concat([read_metadata(os.path.join(atlas_dir, head, C1_FILE)) for head in ("counts", "profile")],
                   ignore_index=True)
    c3 = read_metadata(os.path.join(combined_dir, C3_FILE))
    not_c3 = ~c1[MODELCLUSTER_NAME_COL].isin(c3[NAME_COL])
    if not_c3.any():
        logging.warning(f"{atlas_dir}: {not_c3.sum()} of {len(c1)} clusters are not in a motif of {C3_FILE} "
                        f"(e.g. {c1.loc[not_c3, MODELCLUSTER_NAME_COL].iloc[0]}): left out")
        c1 = c1[~not_c3]
    return c1, c3


def set_plot_style(font_path: str) -> None:
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["svg.fonttype"] = "none"
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
        plt.rcParams["font.family"] = fm.FontProperties(fname=font_path).get_name()
    else:
        logging.warning(f"Font not found, matplotlib's default used: {font_path}")


#### ROWS ---------------------------------------------------------------------------------------------------------
def read_organs(organ_tsv: str) -> pd.DataFrame:
    """Cell type -> organ, system, sorted by system, organ, cell type."""
    organ_df = pd.read_csv(organ_tsv, sep="\t")[[CELLTYPE_COL, "organ", "system"]]
    return organ_df.sort_values(["system", "organ", CELLTYPE_COL]).reset_index(drop=True)


def collapse_rows(binary: pd.DataFrame, organ_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The cell types of the organ table, then one row, "cell-line", for all others (any of them filled).

    Returns the rows (cell type, organ, system; in the table's order) and the matrix with those rows.
    """
    rows = organ_df[organ_df[CELLTYPE_COL].isin(binary.index)]
    others = [c for c in binary.index if c not in set(rows[CELLTYPE_COL])]
    rows = pd.concat([rows, pd.DataFrame({CELLTYPE_COL: [CELL_LINE], "organ": [CELL_LINE], "system": [CELL_LINE]})],
                     ignore_index=True)
    logging.info(f"Rows: {len(rows) - 1} cell types of the organ table, {len(others)} others as {CELL_LINE}")
    collapsed = binary.loc[rows[CELLTYPE_COL].iloc[:-1]].copy()
    collapsed.loc[CELL_LINE] = binary.loc[others].max(axis=0) if others else 0
    return rows, collapsed


def order_rows(binary: pd.DataFrame, rows: pd.DataFrame) -> list:
    """Rows clustered (Euclidean, average linkage) within each system, systems in the table's order."""
    row_order = []
    for system in rows["system"].unique():
        subset = binary.loc[rows.loc[rows["system"] == system, CELLTYPE_COL]]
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


#### PLOT ---------------------------------------------------------------------------------------------------------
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
                output_dir: str, bracket_x: float, legend: list | None = None) -> None:
    """Heatmap of integer codes (code i -> colors[i]), its systems bracketed; saves the matrix and the figure."""
    os.makedirs(output_dir, exist_ok=True)
    tsv_path = os.path.join(output_dir, "motif-celltype_matrix.tsv")
    codes.to_csv(tsv_path, sep="\t")
    logging.info(f"Saved {tsv_path}")

    plt.figure(figsize=(15, 15))
    ax = sns.heatmap(codes.rename(columns=column_labels), cmap=ListedColormap(colors), vmin=-0.5,
                     vmax=len(colors) - 0.5, cbar=False)
    plt.subplots_adjust(left=0.25)  # space for the brackets
    systems = rows.set_index(CELLTYPE_COL).loc[codes.index, "system"].str.replace("-system", "").tolist()
    add_category_brackets(ax, systems, x_pos=bracket_x, font_size=10, line_width=1)
    plt.yticks(np.arange(codes.shape[0]) + 0.5, codes.index, rotation=0)
    plt.xlabel(xlabel)
    plt.ylabel("")
    if legend:
        ax.legend(handles=legend, title="Model", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    plt.tight_layout()
    for fmt in ("svg", "png"):
        path = os.path.join(output_dir, f"motif-celltype_matrix.{fmt}")
        plt.savefig(path, bbox_inches="tight", dpi=300, format=fmt)
        logging.info(f"Saved {path}")
    plt.close()


def simplest_names(metadata: pd.DataFrame) -> dict:
    """name -> simple_name without posneg, confidence."""
    return dict(zip(metadata[NAME_COL], metadata[SIMPLE_NAME_COL].astype(str).str.split("_").str[0]))


#### MATRICES -----------------------------------------------------------------------------------------------------
def atlas_matrix(combined_dir: str, label: str, organ_df: pd.DataFrame, args, output_dir: str) -> None:
    """Cell type x atlas motif (C3)."""
    logging.info(f"== {label}: {combined_dir}")
    c1, c3 = read_atlas(combined_dir)
    binary = (pd.crosstab(c1[CELLTYPE_COL], c1[MODELCLUSTER_NAME_COL]) > 0).astype(int)
    logging.info(f"{binary.shape[0]} cell types, {binary.shape[1]} of the {len(c3)} motifs")
    rows, binary = collapse_rows(binary, organ_df)
    binary = binary.loc[order_rows(binary, rows)]
    binary = binary.loc[:, order_columns(binary, args.n_col_clusters)]
    plot_matrix(binary, ["white", "black"], rows, simplest_names(c3), f"ENCODE MotifCompendium: {label} motifs",
                output_dir, args.bracket_x)


def normalize_biosample(biosample: str) -> str:
    """As the pipelines and the ChromBPNet / ProCapNet metadata write biosamples: "," and spaces as "-"."""
    return re.sub(r"\s*,[\s-]*", "-", str(biosample)).replace(" ", "-")


def bpnet_celltypes(c1: pd.DataFrame, metadata_paths: list, organ_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """BPNet C1 rows, one per (cluster, biosample), with the biosample's cell type; and the biosamples' table."""
    meta = pd.concat([pd.read_csv(p, sep="\t", usecols=[BIOSAMPLE_COL, CELLTYPE_COL]) for p in metadata_paths])
    meta = meta.dropna().assign(**{BIOSAMPLE_COL: lambda d: d[BIOSAMPLE_COL].map(normalize_biosample)})
    counts = meta.groupby([BIOSAMPLE_COL, CELLTYPE_COL]).size().reset_index(name="n")
    ambiguous = counts[BIOSAMPLE_COL].duplicated(keep=False)
    if ambiguous.any():
        logging.info(f"Biosamples with more than one cell type (the most frequent taken): "
                     f"{sorted(set(counts.loc[ambiguous, BIOSAMPLE_COL]))}")
    biosample2celltype = (counts.sort_values("n", ascending=False).drop_duplicates(BIOSAMPLE_COL)
                          .set_index(BIOSAMPLE_COL)[CELLTYPE_COL].to_dict())

    exploded = c1.assign(**{BIOSAMPLE_COL: c1[BIOSAMPLE_COL].astype(str).str.split(",")}).explode(BIOSAMPLE_COL)
    exploded = exploded[~exploded[BIOSAMPLE_COL].isin(["", "nan", "None"])]
    normalized = exploded[BIOSAMPLE_COL].map(normalize_biosample)
    exploded[CELLTYPE_COL] = normalized.map(biosample2celltype).fillna(normalized)

    biosamples = (exploded[[BIOSAMPLE_COL, CELLTYPE_COL]].drop_duplicates().sort_values(BIOSAMPLE_COL)
                  .assign(matched=lambda d: d[BIOSAMPLE_COL].map(normalize_biosample).isin(biosample2celltype)))
    biosamples["row"] = biosamples[CELLTYPE_COL].where(biosamples[CELLTYPE_COL].isin(organ_df[CELLTYPE_COL]),
                                                       CELL_LINE)
    logging.info(f"BPNet: {len(biosamples)} biosamples, {biosamples['matched'].sum()} with a ChromBPNet / ProCapNet "
                 f"cell type, {(biosamples['row'] != CELL_LINE).sum()} in a row of their own")
    return exploded, biosamples


def encode_matrix(args, organ_df: pd.DataFrame, output_dir: str) -> None:
    """Cell type x final ENCODE motif, each cell the models (bits) it comes from."""
    logging.info(f"== ENCODE: {args.encode_mc}")
    encode = read_metadata(args.encode_mc)
    combined_dirs = {"bpnet": args.bpnet_combined_dir, "chrombpnet": args.chrombpnet_combined_dir,
                     "procapnet": args.procapnet_combined_dir}
    binaries = {}
    for source, label, _ in SOURCES:
        c1, c3 = read_atlas(combined_dirs[source])
        if source == "bpnet":
            c1, biosamples = bpnet_celltypes(c1, args.biosample_metadata, organ_df)
        c3_to_encode = c3.set_index(NAME_COL)[ENCODECLUSTER_NAME_COL]  # one name each (it may contain ",")
        c1 = c1.assign(encode_name=c1[MODELCLUSTER_NAME_COL].map(c3_to_encode))
        c1 = c1[c1["encode_name"].isin(encode[NAME_COL])]
        binaries[source] = (pd.crosstab(c1[CELLTYPE_COL], c1["encode_name"]) > 0).astype(int)
        logging.info(f"{label}: {binaries[source].shape[0]} cell types, {binaries[source].shape[1]} final motifs")

    # One frame: all cell types; the final motifs any model has, in the compendium's order
    celltypes = sorted(set().union(*(b.index for b in binaries.values())))
    motifs = [m for m in encode[NAME_COL] if any(m in b.columns for b in binaries.values())]
    if len(motifs) < len(encode):
        logging.warning(f"{len(encode) - len(motifs)} final motifs come from no cluster: left out")
    binaries = {s: b.reindex(index=celltypes, columns=motifs, fill_value=0) for s, b in binaries.items()}

    # Rows; orders from any model's presence
    collapsed = {}
    for source, b in binaries.items():
        rows, collapsed[source] = collapse_rows(b, organ_df)
    any_model = (sum(collapsed.values()) > 0).astype(int)
    any_model = any_model.loc[order_rows(any_model, rows)]
    any_model = any_model.loc[:, order_columns(any_model, args.n_col_clusters)]
    codes = sum(bit * collapsed[s].loc[any_model.index, any_model.columns] for s, _, bit in SOURCES)

    # Colours: code -> (1 - C, 1 - M, 1 - Y)
    colors, legend = [], []
    for code in range(8):
        cmy = [(code >> i) & 1 for i in range(3)]
        colors.append(tuple(1.0 - v for v in cmy))
        if code:
            legend.append(mpatches.Patch(facecolor=colors[-1], edgecolor="black", linewidth=0.5,
                                         label=" + ".join(label for (_, label, bit) in SOURCES if code & bit)))
    plot_matrix(codes, colors, rows, simplest_names(encode), "ENCODE MotifCompendium", output_dir, args.bracket_x,
                legend=legend)
    path = os.path.join(output_dir, "motif-celltype_matrix_bpnet_biosamples.tsv")
    biosamples.to_csv(path, sep="\t", index=False)
    logging.info(f"Saved {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrices", nargs="+", choices=MATRICES, default=MATRICES,
                        help="Matrices to make (default: all)")
    parser.add_argument("--bpnet-combined-dir", help="<run>/bpnet/combined (encode)")
    parser.add_argument("--chrombpnet-combined-dir", help="<run>/chrombpnet/combined (chrombpnet, encode)")
    parser.add_argument("--procapnet-combined-dir", help="<run>/procapnet/combined (procapnet, encode)")
    parser.add_argument("--encode-mc", help="The final ENCODE compendium (encode)")
    parser.add_argument("--biosample-metadata", nargs="+", default=[],
                        help="ChromBPNet / ProCapNet metadata TSVs (biosample, celltype): the BPNet biosamples' "
                             "cell types (encode)")
    parser.add_argument("--organ-tsv", default=DEFAULT_ORGAN_TSV, help="Cell type -> organ, system")
    parser.add_argument("--chrombpnet-output-dir", help="Default: <chrombpnet-combined-dir>/eval")
    parser.add_argument("--procapnet-output-dir", help="Default: <procapnet-combined-dir>/eval")
    parser.add_argument("--encode-output-dir", help="Default: <directory of --encode-mc>/../eval")
    parser.add_argument("--n-col-clusters", type=int, default=15, help="Column groups (default: 15)")
    parser.add_argument("--bracket-x", type=float, default=-0.075,
                        help="The system brackets' x, in axes coordinates (default: -0.075)")
    parser.add_argument("--font-path", default=DEFAULT_FONT)
    args = parser.parse_args()
    needed = {"chrombpnet": ["chrombpnet_combined_dir"], "procapnet": ["procapnet_combined_dir"],
              "encode": ["bpnet_combined_dir", "chrombpnet_combined_dir", "procapnet_combined_dir", "encode_mc",
                         "biosample_metadata"]}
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
        atlas_matrix(args.chrombpnet_combined_dir, "ChromBPNet", organ_df, args,
                     args.chrombpnet_output_dir or os.path.join(args.chrombpnet_combined_dir, "eval"))
    if "procapnet" in args.matrices:
        atlas_matrix(args.procapnet_combined_dir, "ProCapNet", organ_df, args,
                     args.procapnet_output_dir or os.path.join(args.procapnet_combined_dir, "eval"))
    if "encode" in args.matrices:
        encode_matrix(args, organ_df, args.encode_output_dir or
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.encode_mc))), "eval"))


if __name__ == "__main__":
    main()
