from collections import defaultdict
import warnings

import h5py
import numpy as np
import pandas as pd

from MotifCompendium import MotifCompendium as MotifCompendiumClass
import MotifCompendium.utils.motif as utils_motif


def export_modisco(
    mc: MotifCompendiumClass,
    name_col: str,
    save_loc: str,
) -> None:
    """Exports a MotifCompendium object in the Modisco file format.

    Exports a MotifCompendium into an h5py file that matches the structure of Modisco
    outputs. Each motif in the MotifCompendium becomes a pattern in the Modisco output.

    Args:
        mc: The MotifCompendium to export.
        name_col: The column in the MotifCompendium to name the motifs by.
        save_loc: The location to save the Modisco h5py to.

    Note:
        Motif names cannot have slashes (/) in them.
        The resultant h5py file can be fed directly into FiNeMo.
    """
    # Check name cols are unique
    if len(mc) != len(mc[name_col].unique()):
        raise ValueError("Motif names must be unique!")
    motifs = mc.motifs
    pos_neg_series = pd.Series(utils_motif.motif_posneg_sum(motifs))
    with h5py.File(save_loc, "w") as f:
        f.attrs["window_size"] = motifs.shape[1]
        for pos_neg in ["pos", "neg"]:
            if pos_neg in pos_neg_series.values:
                # Metapattern: Pos, Neg
                metapattern_group = f.create_group(f"{pos_neg}_patterns")
                # Rows selected with a mask, not by slicing the MotifCompendium
                posneg_mask = (pos_neg_series == pos_neg).to_numpy()
                motifs_posneg = motifs[posneg_mask]
                pattern_names = mc[name_col][posneg_mask].tolist()
                # Pattern
                for i in range(len(pattern_names)):
                    name = f"{pattern_names[i]}"
                    if "/" in name:
                        raise ValueError("Motif names cannot have slashes (/) in them!")
                    motif = motifs_posneg[i]
                    pattern_group = metapattern_group.create_group(name)
                    pattern_group.create_dataset("contrib_scores", data=motif)


def cluster_average_and_export_modisco(
    mc: MotifCompendiumClass,
    cluster_name: str,
    save_loc: str,
    *,
    export_subpatterns: bool = False,
    weight_col: str | None = None,
    reference: str = "first",
) -> None:
    """Exports cluster average motifs in the Modisco file format.

    Exports a MotifCompendium into an h5py file that matches the structure of Modisco
    outputs. A clustering is specified, and the cluster averages each become a pattern
    in the Modisco output. Optionally, each motif in the MotifCompendium can become a
    subpattern of the cluster it is a part of.

    Args:
        mc: The MotifCompendium to export.
        cluster_name: The motif clustering to group motifs by.
        save_loc: The location to save the Modisco h5py to.
        export_subpatterns: Whether or not to export the individual motifs as
          subpatterns under the cluster average patterns.
        weight_col: The name of the metadata column to be used to weight motifs when
          computing motif averages. The data in the weight_col should be numeric.
        reference: The member of each cluster whose frame the average is built in:
          "first" (the default) or "medoid" (next_version). See
          MotifCompendium.cluster_averages().

    Note:
        Cluster names cannot have slashes (/) in them! If export_subpatterns is True,
          then motif names (taken from the "name" column) cannot have slashes (/) in
          them!
        The cluster averages are those of mc.cluster_averages(cluster_name,
          weight_col=weight_col, reference=reference), computed without building their
          MotifCompendium.
        The resultant h5py file can be fed directly into FiNeMo.
    """
    if cluster_name not in mc.columns():
        raise KeyError(f"{cluster_name} not in metadata.")
    if export_subpatterns and "name" not in mc.columns():
        raise KeyError(
            "If export_subpatterns is True, then the MotifCompendium must have a 'name' column."
        )
    # Cluster averages, as mc.cluster_averages() computes them, without building their
    #   MotifCompendium (which computes all-pairs similarities of the averages)
    clusters, cluster_rows, avg_motifs = _cluster_average_motifs(
        mc, cluster_name, weight_col, reference
    )
    # Order clusters as mc_avg.sort("source_cluster") orders the cluster averages
    order = (
        pd.DataFrame({"source_cluster": clusters}).sort_values(by="source_cluster").index
    )
    clusters = [clusters[k] for k in order]
    cluster_rows = [cluster_rows[k] for k in order]
    avg_motifs = avg_motifs[order]
    pos_neg_series = pd.Series(utils_motif.motif_posneg_sum(avg_motifs))
    motifs = mc.motifs
    with h5py.File(save_loc, "w") as f:
        f.attrs["window_size"] = avg_motifs.shape[1]
        for pos_neg in ["pos", "neg"]:
            if pos_neg in pos_neg_series.values:
                # Metapattern: Pos, Neg
                metapattern_group = f.create_group(f"{pos_neg}_patterns")
                posneg_idxs = np.flatnonzero((pos_neg_series == pos_neg).to_numpy())
                pattern_names = [f"{clusters[k]}" for k in posneg_idxs]
                if len(pattern_names) != len(set(pattern_names)):
                    raise ValueError("Cluster names must be unique!")
                # Pattern
                for pattern_name, k in zip(pattern_names, posneg_idxs):
                    if "/" in pattern_name:
                        raise ValueError(
                            "Cluster names cannot have slashes (/) in them!"
                        )
                    pattern_group = metapattern_group.create_group(pattern_name)
                    pattern_group.create_dataset("contrib_scores", data=avg_motifs[k])
                    # Subpatterns: the motifs of this cluster (by its value, not its name)
                    if export_subpatterns:
                        rows_k = cluster_rows[k]
                        subpattern_names_k = mc["name"].iloc[rows_k].tolist()
                        if len(subpattern_names_k) != len(set(subpattern_names_k)):
                            raise ValueError("Motif names must be unique!")
                        for row, subpattern_name in zip(rows_k, subpattern_names_k):
                            subpattern_name = f"{subpattern_name}"
                            if "/" in subpattern_name:
                                raise ValueError(
                                    "Motif names cannot have slashes (/) in them!"
                                )
                            subpattern_group = pattern_group.create_group(
                                subpattern_name
                            )
                            subpattern_group.create_dataset(
                                "contrib_scores", data=motifs[row]
                            )


def export_meme(
    mc: MotifCompendiumClass,
    name_col: str,
    save_loc: str,
    *,
    trim_importance: float | int | None = 0,
    probabilities: bool = False,
) -> None:
    """Exports a MotifCompendium in the MEME file format.

    Exports a MotifCompendium into a MEME file format with each motif in the
      MotifCompendium becoming a motif in the MEME output.

    Args:
        mc: The MotifCompendium to export.
        name_col: The column in the MotifCompendium to name the motifs by.
        save_loc: The location to save the MEME file to.
        trim_importance: The importance threshold for trimming the flanks of each motif
          with utils_motif.trim_motif(). The default of 0 removes only all-zero flanks.
          If None, motifs are not trimmed. Motifs with nothing left after trimming (e.g.
          all-zero motifs) are skipped with a warning.
        probabilities: If False (default), write the motif values as they are (signed
          CWMs, not a valid letter-probability matrix), which load_pfm() reads back
          unchanged. If True, write letter probabilities, as MEME-suite tools (Tomtom,
          FIMO) expect: the absolute motif, normalized at each position (an all-zero
          position is uniform). This drops the sign and the relative importance of
          positions.

    Note:
        If there is a "num_seqlets" column in the MotifCompendium, it is written as the
          number of sites (nsites).
    """
    motif_names = mc[name_col].tolist()
    num_seqlets = None
    if "num_seqlets" in mc.columns():
        num_seqlets = mc["num_seqlets"].tolist()
    motifs = mc.motifs
    # Write MEME file
    with open(save_loc, "w") as f:
        f.write("MEME version 4\n")
        f.write(f"ALPHABET= ACGT\n")
        f.write(f"strands: + -\n")
        f.write(f"Background letter frequencies:\n")
        f.write("A 0.25 C 0.25 G 0.25 T 0.25\n")
        for i in range(len(mc)):
            name = motif_names[i]
            motif = motifs[i]
            # Trim motif
            if trim_importance is not None:
                motif = utils_motif.trim_motif(motif, trim_importance)
            if motif is None or not np.any(motif):  # Nothing left (e.g. all-zero motif)
                warnings.warn(
                    f"Skipping motif {name} in MEME export: nothing left after trimming."
                )
                continue
            if probabilities:  # |motif| normalized at each position; all-zero positions uniform
                motif = np.abs(motif)
                position_totals = np.sum(motif, axis=1, keepdims=True)
                motif = np.divide(
                    motif,
                    position_totals,
                    out=np.full_like(motif, 0.25),
                    where=position_totals > 0,
                )
            # Write motif
            f.write(f"\nMOTIF {name}\n")
            motif_size_line = f"letter-probability matrix: alength= {motif.shape[1]} w= {motif.shape[0]}"
            if num_seqlets is not None and pd.notna(num_seqlets[i]):
                motif_size_line += f" nsites= {num_seqlets[i]}\n"
            else:
                motif_size_line += "\n"
            f.write(motif_size_line)
            for j in range(motif.shape[0]):
                f.write(" ".join([f"{x:.6f}" for x in motif[j, :]]) + "\n")


#####################
# PRIVATE FUNCTIONS #
#####################
def _cluster_average_motifs(
    mc: MotifCompendiumClass,
    clustering: str,
    weight_col: str | None,
    reference: str = "first",
) -> tuple[list, list[list[int]], np.ndarray]:
    """The clusters, their rows, and their average motifs, as cluster_averages() has them.

    Each cluster average is utils_motif.average_motifs() of the cluster's motifs aligned
    to the cluster's first motif or medoid (reference, as in
    MotifCompendium.cluster_averages()), optionally weighted by weight_col. Clusters are in
    sorted order.
    """
    if reference not in ("first", "medoid"):
        raise ValueError(
            f"{reference} is not a supported reference. Use 'first' or 'medoid'."
        )
    # Check weights
    if weight_col is not None:
        if weight_col not in mc.metadata.columns:
            raise KeyError(f"{weight_col} not in metadata.")
        if not pd.api.types.is_numeric_dtype(mc.metadata[weight_col]):
            raise TypeError(f"{weight_col} must be numeric.")
        weights = mc.metadata[weight_col].to_numpy()
    else:
        weights = None
    # Cluster --> row positions
    cluster_idxs = defaultdict(list)
    for i, c in enumerate(mc.metadata[clustering]):
        cluster_idxs[c].append(i)
    clusters = sorted(cluster_idxs.keys())
    if reference == "medoid":
        # Each motif's alignment to its cluster's medoid (utils.motif)
        alignment_rc_ref, alignment_h_ref = utils_motif.select_alignments(
            mc.alignment_rc,
            mc.alignment_h,
            [np.asarray(cluster_idxs[c], dtype=int) for c in clusters],
            similarity_matrix=mc.similarity,
            weights=weights,
            reference="medoid",
        )
    # Average each cluster in the frame of its first motif (or medoid)
    avg_motifs = []
    for c in clusters:
        c_idxs = cluster_idxs[c]
        if reference == "first":
            alignment_rc_c = mc.alignment_rc[c_idxs[0], c_idxs]
            alignment_h_c = mc.alignment_h[c_idxs[0], c_idxs]
        else:
            alignment_rc_c = alignment_rc_ref[c_idxs]
            alignment_h_c = alignment_h_ref[c_idxs]
        avg_motifs.append(
            utils_motif.average_motifs(
                mc.motifs[c_idxs, :, :],
                alignment_rc_c,
                alignment_h_c,
                weights=None if weights is None else weights[c_idxs],
            )
        )
    return clusters, [cluster_idxs[c] for c in clusters], np.stack(avg_motifs, axis=0)
