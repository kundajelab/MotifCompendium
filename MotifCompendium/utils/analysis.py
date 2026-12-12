import warnings
from collections import defaultdict

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import upsetplot

from MotifCompendium.MotifCompendium import MotifCompendium
import MotifCompendium.utils.loader as utils_loader
import MotifCompendium.utils.motif as utils_motif


#######################
# SIMILARITY ANALYSES #
#######################
def plot_similarity_distribution(
    mc: MotifCompendium,
    save_loc: str,
    vals: list[float] = [0.99, 0.98, 0.97, 0.96, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7],
    tolerance: float = 0.001,
    n_per: int = 3,
) -> None:
    """Plots examples of various similarities in a MotifCompendium.

    For a set of similarities, create an html file displaying multiple examples of pairs
      of motifs that have a similarity within [val, val+tolerance) for each similarity
      value.

    Args:
        mc: The MotifCompendium to analyze.
        save_loc: The location where to save the output html file.
        vals: The list of similarity scores to display examples of.
        tolerance: The tolerance of error with respect to target similarity values to
          display.
        n_per: The number of examples of each similarity score to display.
    """
    label = [False for _ in range(len(mc))]
    rows_per_block = max(1, 2**18 // max(len(mc), 1))  # Scan ~262k similarities at a time
    for val in vals:
        # Visit pairs with val <= similarity < val+tolerance in row-major order, block by
        #   block, until n_per examples are found
        p = 1
        done = False
        for start in range(0, len(mc), rows_per_block):
            block = mc.similarity[start : start + rows_per_block]
            rows, cols = np.nonzero((block >= val) & (block < val + tolerance))
            for i, j in zip((rows + start).tolist(), cols.tolist()):
                if i == j:
                    continue
                if not (label[i] or label[j]):
                    label[i] = f"Similarity {val} example {p}"
                    label[j] = f"Similarity {val} example {p}"
                    p += 1
                if p > n_per:
                    done = True
                    break
            if done:
                break
    # Create MotifCompendium of only displayed motifs
    label_series = pd.Series(label)
    mc_distribution = mc[label_series != False]
    distribution_clusters = label_series[label_series != False].tolist()
    mc_distribution.motif_collection_html(
        save_loc, distribution_clusters, average_motif=False
    )


def plot_clustering_similarity_mismatch(
    mc: MotifCompendium,
    clustering: str,
    similarity_threshold: float,
    save_loc: str,
    max_examples: int = 100,
) -> None:
    """Plots examples of when similarity did not match a motif clustering.

    Given a MotifCompendium, a clustering/grouping of motifs, and a similarity
      threshold, plot examples of when motif similarities did not match with the
      clustering. Plot examples where two motifs are clustered together in the
      clustering but have a lower similarity than the threshold. Also, plot examples
      where two motifs are not clustered together in the ground truth but have a higher
      similarity than the threshold.

    Args:
        mc: The MotifCompendium to analyze.
        clustering: The column in the MotifCompendium metadata to use compare against.
        similarity_threshold: The similarity value to threshold at.
        save_loc: The location where to save the output html file.
        max_examples: The maximum number of mismatch examples to plot.
    """
    quality = mc.clustering_quality(clustering)
    label = [False for _ in range(len(mc))]
    # Low internal similarity
    n_examples = 0
    for c in quality.columns:
        if quality.loc[c, c] >= similarity_threshold:
            continue
        c_select = mc[clustering] == c
        similarity_slice_ii_df = mc.get_similarity_slice(c_select, c_select)
        similarity_slice_ii_df_stacked = similarity_slice_ii_df.stack()
        row_label, col_label = similarity_slice_ii_df_stacked.idxmin()
        label[row_label] = f"Low internal similarity {c} ({quality.loc[c, c]:.3})"
        label[col_label] = f"Low internal similarity {c} ({quality.loc[c, c]:.3})"
        n_examples += 1
        if n_examples >= (max_examples) // 2:
            break
    # High external similarity
    n_examples = 0
    for i, ci in enumerate(quality.columns):
        for j, cj in enumerate(quality.columns):
            if j <= i:
                continue
            if quality.loc[ci, cj] < similarity_threshold:
                continue
            similarity_slice_ij_df = mc.get_similarity_slice(
                mc[clustering] == ci, mc[clustering] == cj
            )
            similarity_slice_ij_df_stacked = similarity_slice_ij_df.stack()
            row_label, col_label = similarity_slice_ij_df_stacked.idxmax()
            if label[row_label] or label[col_label]:
                continue
            label[row_label] = (
                f"High external similarity {ci} & {cj} ({quality.loc[ci, cj]:.3})"
            )
            label[col_label] = (
                f"High external similarity {ci} & {cj} ({quality.loc[ci, cj]:.3})"
            )
            n_examples += 1
            if n_examples >= (max_examples) // 2:
                break
        if n_examples >= (max_examples) // 2:
            break
    # Create MotifCompendium of only displayed motifs
    label_series = pd.Series(label)
    mc_mismatch = mc[label_series != False]
    mismatch_clusters = label_series[label_series != False].tolist()
    mc_mismatch.motif_collection_html(save_loc, mismatch_clusters, average_motif=False)


def judge_clustering(
    mc: MotifCompendium,
    cluster_col: str,
    show: bool = False,
    save_loc: str | None = None,
) -> None:
    """Plots histograms of inter-cluster and intra-cluster similarities.

    Judges a motif clustering by computing the quality of the clustering and then
      plotting the distribution of minimum intercluster similarities as well as plotting
      the distribution of the maximum intracluster similarity.

    Args:
        mc: The MotifCompendium to analyze.
        clustering: The motif clustering to judge.
        show: Whether or not to show the plot with plt.show().
        save_loc: The file prefix to save the clustering quality and the clustering
          quality plot to.
    """
    # Get clustering quality
    clustering_quality = mc.clustering_quality(cluster_col).to_numpy()
    # Plotting
    fig, axs = plt.subplots(2, 1, sharex=True)
    bins = np.linspace(0, 1, 20)
    # Plot intra-cluster similarities
    diag = np.diag(clustering_quality)
    diag = np.sort(diag)
    sns.histplot(diag, ax=axs[0], stat="proportion", kde=True, bins=bins)
    axs[0].set_title("lowest intra-cluster similarities")
    axs[0].set_xlim(0, 1)  # Shared
    # Plot inter-cluster similarities
    triu = clustering_quality[np.triu_indices_from(clustering_quality, k=1)]
    triu = np.sort(triu)
    sns.histplot(triu, ax=axs[1], stat="proportion", kde=True, bins=bins)
    axs[1].set_title("highest inter-cluster similarities")
    axs[1].set_xlabel("similarity")
    # Title
    plt.suptitle(f"{cluster_col} ({clustering_quality.shape[0]} clusters)")
    # Save/show/close
    if save_loc is not None:
        plt.savefig(save_loc)
    if show:
        plt.show()
    plt.close(fig)


#######################
# DOWNSTREAM ANALYSES #
#######################
def plot_unique_per_cluster(
    mc: MotifCompendium, group_by: str, save_loc: str
) -> None:
    """Identifies and plots the most unique in each cluster.

    For each cluster, identifies the most unique motif (motif with the minimum maximal
      similarity with all motifs not in that cluster). Then displays them all.

    Args:
        mc: The MotifCompendium to analyze.
        group_by: The grouping to find unique clusters within.
        save_loc: The path to save the unique clusters html to.

    Notes:
        The most unique motif is defined as the motif within a cluster whose
          maximal similarity with all motifs not in that cluster is the lowest.
    """
    clustering = [False for _ in range(len(mc))]
    for c in set(mc[group_by]):
        similarity_contrast_c_df = mc.get_similarity_slice(
            mc[group_by] == c, mc[group_by] != c
        )
        if 0 in similarity_contrast_c_df.shape:
            continue  # No motifs in c (e.g. NaN) or no motifs outside c (one cluster)
        c_best_similarities = similarity_contrast_c_df.max(axis=1)
        most_unique = c_best_similarities.idxmin()
        most_unique_similarity = c_best_similarities.min()
        clustering[most_unique] = f"{c} ({most_unique_similarity:.3})"
    # Create MotifCompendium of only displayed motifs
    clustering_series = pd.Series(clustering)
    mc_unique = mc[clustering_series != False]
    unique_clusters = clustering_series[clustering_series != False].tolist()
    mc_unique.motif_collection_html(save_loc, unique_clusters, average_motif=False)


def cluster_grouping_upset_plot(
    mc: MotifCompendium,
    clustering: str,
    grouping: str,
    show: bool = False,
    save_loc: str | None = None,
    **kwargs,
) -> None:
    """Creates an upset plot of how many motif clusters span across different groups.

    Given a grouping that each motif belongs (ex: source celltype) to and a clustering
      of motifs, create an Upset Plot that displays which clusters belong to which
      groups.

    Args:
        mc: The MotifCompendium to analyze.
        clustering: The motif clustering to consider.
        grouping: The grouping to compute cluster source intersections with respect to.
        show: Whether or not to show the Upset Plot with plt.show().
        save_loc: The file to save the Upset Plot to. If None, the heatmap is not saved.
        **kwargs: Additional named arguments that usetplot.UpSet() takes.

    Notes:
        Requires package upsetplot to run.
        Consider running with argument min_subset_size.
    """
    if mc.metadata[clustering].isna().any():
        raise ValueError(f"Clustering column '{clustering}' contains NaN values.")
    cluster_rows = mc.metadata.groupby(clustering, sort=False, observed=True).indices
    grouping_series = mc[grouping]
    membership_lists = [
        list(set(grouping_series.iloc[cluster_rows.get(c, [])]))
        for c in set(mc[clustering])
    ]
    clusters_by_grouping = upsetplot.from_memberships(membership_lists)
    fig = plt.figure()
    upsetplot.UpSet(clusters_by_grouping, subset_size="count", **kwargs).plot(fig=fig)
    # Save/show/close
    if save_loc is not None:
        plt.savefig(save_loc, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig=fig)


def export_compendium_modisco(
    mc: MotifCompendium,
    name_col: str,
    save_loc: str,
) -> None:
    """Exports MotifCompendium in the Modisco file format.

    Exports a MotifCompendium into an h5py file that matches the structure of Modisco
      outputs. Each motif in the MotifCompendium becomes a pattern in the Modisco
      output.

    Args:
        mc: The MotifCompendium to export.
        name_col: The column in the MotifCompendium to name the motifs by.
        save_loc: The location to save the Modisco h5py to.

    Notes:
        Motif names cannot have slashes (/) in them!
        The resultant h5py file can be fed directly into FiNeMo.
    """
    # Check name cols are unique
    if len(mc) != len(mc[name_col].unique()):
        raise ValueError("Motif names must be unique!")
    motifs = mc.get_standard_motif_stack()
    pos_neg_series = pd.Series(utils_motif.motif_posneg_sum(motifs))
    with h5py.File(save_loc, "w") as f:
        f.attrs["window_size"] = mc.motifs.shape[1]
        for pos_neg in ["pos", "neg"]:
            if pos_neg in pos_neg_series.values:
                # Metapattern: Pos, Neg
                metapattern_group = f.create_group(f"{pos_neg}_patterns")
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


def export_compendium_clustered_modisco(
    mc: MotifCompendium,
    cluster_name: str,
    save_loc: str,
    weight_col: str | None = None,
    export_subpatterns: bool = False,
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
        weight_col: The name of the metadata column to be used to weight motifs when
          computing motif averages. The data in the weight_col should be numeric.
        export_subpatterns: Whether or not to export the individual motifs as
          subpatterns under the cluster average patterns.

    Notes:
        Cluster names cannot have slashes (/) in them!
        If export_subpatterns is True, then motif names cannot have slashes (/) in them!
          Also, motif names will be taken from the "name" column in the MotifCompendium.
        The resultant h5py file can be fed directly into FiNeMo.
    """
    if cluster_name not in mc.columns():
        raise KeyError(
            f"Cluster name '{cluster_name}' not found in MotifCompendium columns."
        )
    if export_subpatterns and "name" not in mc.columns():
        raise KeyError(
            "If export_subpatterns is True, then the MotifCompendium must have a 'name' column."
        )
    # Cluster averages as mc.cluster_averages() computes them, without the all-pairs
    #   similarity of the averages that building their MotifCompendium would compute
    if weight_col is not None:
        if weight_col not in mc.columns():
            raise KeyError(f"{weight_col} not in metadata.")
        if not pd.api.types.is_numeric_dtype(mc[weight_col]):
            raise TypeError(f"{weight_col} must be numeric.")
        weights = mc[weight_col].to_numpy()
    else:
        weights = None
    cluster_idxs = defaultdict(list)
    for i, c in enumerate(mc[cluster_name]):
        cluster_idxs[c].append(i)
    clusters = sorted(cluster_idxs.keys())
    cluster_member_idxs = [np.asarray(cluster_idxs[c]) for c in clusters]
    alignment_rc_ref, alignment_h_ref = utils_motif.select_alignments(
        mc.alignment_rc,
        mc.alignment_h,
        cluster_member_idxs,
        similarity_matrix=mc.similarity,
        weights=weights,
    )
    cluster_motif_avgs = utils_motif.average_motifs(
        mc.motifs,
        alignment_rc_ref,
        alignment_h_ref,
        weights=weights,
        cluster_idxs=cluster_member_idxs,
    )
    # Order clusters as MotifCompendium.sort("source_cluster") does
    order = pd.DataFrame({"source_cluster": clusters}).sort_values(by="source_cluster").index
    clusters = [clusters[k] for k in order]
    cluster_motif_avgs = cluster_motif_avgs[order]
    pos_neg_series = pd.Series(utils_motif.motif_posneg_sum(cluster_motif_avgs))
    # Row positions per cluster (NaN dropped, as mc[cluster_name] == NaN selects nothing)
    cluster_rows = mc.metadata.groupby(cluster_name, sort=False, observed=True).indices
    motifs = mc.get_standard_motif_stack()
    with h5py.File(save_loc, "w") as f:
        f.attrs["window_size"] = cluster_motif_avgs.shape[1]
        for pos_neg in ["pos", "neg"]:
            if pos_neg in pos_neg_series.values:
                # Metapattern: Pos, Neg
                metapattern_group = f.create_group(f"{pos_neg}_patterns")
                posneg_mask = (pos_neg_series == pos_neg).to_numpy()
                avg_motifs = cluster_motif_avgs[posneg_mask]
                pattern_clusters = [c for c, keep in zip(clusters, posneg_mask) if keep]
                pattern_names = [f"{x}" for x in pattern_clusters]
                if len(pattern_names) != len(set(pattern_names)):
                    raise ValueError("Cluster names must be unique!")
                # Pattern
                for i in range(len(pattern_clusters)):
                    pattern_name = pattern_names[i]
                    if "/" in pattern_name:
                        raise ValueError(
                            "Cluster names cannot have slashes (/) in them!"
                        )
                    avg_motif = avg_motifs[i]
                    pattern_group = metapattern_group.create_group(pattern_name)
                    pattern_group.create_dataset("contrib_scores", data=avg_motif)
                    # Subpatterns
                    if export_subpatterns:
                        rows_i = cluster_rows.get(pattern_clusters[i], [])
                        motifs_i = motifs[rows_i]
                        subpattern_names_i = mc["name"].iloc[rows_i].tolist()
                        if len(subpattern_names_i) != len(set(subpattern_names_i)):
                            raise ValueError("Motif names must be unique!")
                        for j in range(len(subpattern_names_i)):
                            subpattern_name = f"{subpattern_names_i[j]}"
                            if "/" in subpattern_name:
                                raise ValueError(
                                    "Motif names cannot have slashes (/) in them!"
                                )
                            subpattern_group = pattern_group.create_group(
                                subpattern_name
                            )
                            motif = motifs_i[j]
                            subpattern_group.create_dataset(
                                "contrib_scores", data=motif
                            )


def export_compendium_meme(
    mc: MotifCompendium,
    save_loc: str,
    name_col: str = "name",
    trim_importance: float | int | None = 0,
    probabilities: bool = True,
) -> None:
    """Exports MotifCompendium in the MEME file format.

    Exports a MotifCompendium into a MEME file format with each motif in the
      MotifCompendium becoming a motif in the MEME output.

    Args:
        mc: The MotifCompendium to export.
        name_col: The column in the MotifCompendium to name the motifs by.
        save_loc: The location to save the MEME file to.
        probabilities: If True (default), write letter probabilities, as MEME-suite tools
          (Tomtom, FIMO) expect: the absolute motif, normalized at each position (an
          all-zero position is uniform). This drops the sign and the relative importance
          of positions. If False, write the motif values as they are (signed CWMs, not a
          valid letter-probability matrix), which load_pfm() reads back unchanged.

    Notes:
        Assumes that there is a "num_seqlets" column in the MotifCompendium.
    """
    # Validate motifs
    motifs = mc.get_standard_motif_stack()
    motif_names = mc[name_col].tolist()
    num_seqlets = None
    if "num_seqlets" in mc.columns():
        num_seqlets = mc["num_seqlets"].tolist()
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
            # Trim motif (trim_importance None: not trimmed)
            if trim_importance is not None:
                motif = utils_motif.trim_motif(motif, trim_importance)
            if motif is None:  # Entire motif trimmed (e.g. all-zero motif)
                warnings.warn(f"Skipping motif {name} in MEME export: nothing left after trimming.")
                continue
            if probabilities:  # |motif| normalized at each position; all-zero positions uniform
                motif = np.abs(
                    motif if np.issubdtype(motif.dtype, np.floating) else motif.astype(np.float64)
                )
                position_totals = np.sum(motif, axis=1, keepdims=True)
                motif = np.divide(
                    motif, position_totals, out=np.full_like(motif, 0.25), where=position_totals > 0
                )
            # Write motif
            f.write(f"\nMOTIF {name}\n")
            motif_size_line = f"letter-probability matrix: alength= {motif.shape[1]} w= {motif.shape[0]}"
            if num_seqlets is not None and pd.notna(num_seqlets[i]):  # No nsites for a missing count
                nsites = num_seqlets[i]
                if float(nsites).is_integer():  # A count, written as an integer (not e.g. 5.0)
                    nsites = int(nsites)
                motif_size_line += f" nsites= {nsites}\n"
            else:
                motif_size_line += "\n"
            f.write(motif_size_line)
            for j in range(motif.shape[0]):
                f.write(" ".join([f"{x:.6f}" for x in motif[j, :]]) + "\n")


####################
# ENTROPY ANALYSES #
####################
def calculate_filters(
    mc: MotifCompendium,
    metric_list: list[str] = [
        "motif_entropy",
        "weighted_base_entropy",
        "weighted_position_entropy",
        "posbase_entropy_score",
        "copair_entropy_score",
        "copair_composition",
        "dinuc_entropy_score",
        "dinuc_composition",
        "dinuc_score",
        "posneg_inverted",
        "possum_negsum_ratio",
        "posmax_negmax_ratio",
        "maxmean_ratio",
        "truncated",
    ],
    trim_importance: float | int | None = None,
    trim_length: int | None = None,
) -> None:
    """Calculates filter metrics and stores them in the MotifCompendium metadata.

    Calculates the filter metrics for each motif in the provided MotifCompendium and
      stores the values in the metadata table of the MotifCompendium. The filters are
      intended to be used for filtering out low quality motifs. The filters can only be
      chosen from a predefined list of metrics.

    Args:
        mc: The MotifCompendium to compute motif filters for.
        metric_list: A list of filter metrics to calculated. Metrics must be one of:
          - "motif_entropy": Computes the Shannon entropy of the motif treated as a
              Lx4 vector.
              When Low: Sharp nucleotide peak (e.g., G).
              When High: Noise/chaos.
          - "weighted_base_entropy": Computes the position-weighted base entropy of the
              motif.
              When High: Noisy motif core (e.g., motif is not a single base).
          - "weighted_position_entropy": Computes the base-weighted position entropy of
              the motif.
              When High: Wide repeats (e.g., AAAAA, GGGGG).
          - "posbase_entropy_score": Computes the position entropy * (1 - base entropy)
              entropy score for the motif.
              When High: Wide repeats (e.g., AAAAA, GGGGG).
          - "copair_entropy_score": Computes the frequency of co-occurring bases, and
              uses that copair representation to compute an entropy score for the motif.
              When High: Noisy motif with base pair ambiguity (e.g. C/G share the same
              position).
          - "copair_composition": Computes a measure of how much of the motif can be
              represented by pairs of co-occurring bases.
              When High: Noisy motif with base pair ambiguity (e.g. C/G share the same
              position).
          - "dinuc_entropy_score": Computes the frequency of repeating dinucleotide
              pairs, and uses that dinucleotide representation to compute an entropy
              score for the motif.
              When High: Dinucleotide repeats (e.g. GCGCGC, ATATAT).
          - "dinuc_composition": Computes a measure of how much of the motif can be
              represented by an alternating dinucleotide pair.
              When High: Dinucleotide repeats (e.g. GCGCGC, ATATAT).
          - "dinuc_score": Computes a score of how much dinucleotide repeating occurs
              within the motif. This filter can identify a prominent dinucleotide pair
              that does not appear in a strictly alternating manner.
              When High: Dinucleotide repeats (e.g. GCGCGC, ATATAT).
          - "posneg_inverted": Checks if a positive motif exists in an otherwise
              negative pattern or if a negative motifs in an otherwise positive pattern.
              When True: Positive motif in a negative pattern or visa versa.
          - "possum_negsum_ratio": Computes the ratio of the sum of positive values to the sum of negative values in a motif.
              (Or vice versa if the sum of negative values is greater than the sum of positive values).
              When close to 1: A motif with a similar maximum positive and negative value, 
              which may indicate a low information content motif.
          - "posmax_negmax_ratio": Computes the ratio of the max positive value to the max negative value in a motif.
              (Or vice versa if max negative value is greater than max positive value).
              When close to 1: A motif with a similar maximum positive and negative value, 
              which may indicate a low information content motif.
          - "maxmean_ratio": Computes the ratio of the max value in the motif to the mean value in the motif.
              When High: A motif with a very strong peak compared to the average value in the motif.
          - "truncated": Checks if the motif is truncated and likely has more mass
              extending beyond the edge of the motif length.
              When True: A truncated motif that has been cut off by the window size.
        trim_importance: A float or int indicating the fraction of importance to trim off the motif.
              If None, no trimming is done. If a float in (0, 1), the motif is trimmed at flanks below
              the fraction of the maximum importance.
        trim_length: An int indicating the length of the motif to be trimmed to. 
              If None, no trimming is done. If an int, the motif is trimmed to the specified length,
              with maximum importance by trimming the flanks.

    Notes:
        After these filters are calculated, they can be thresholded to identify and
          filter out low quality or low information content motifs. For guidance on the
          value of thresholds to use, see MotifCompendium Tutorial 6 - Motif Filtering.
    """
    ## Preprocess motifs
    mc_motifs = mc.get_standard_motif_stack() # Get 4-channel
    # Trim
    if trim_length is not None and trim_importance is not None:
        raise ValueError("Cannot specify both trim_importance and trim_length.")
    elif trim_length is not None and trim_importance is None:
        if trim_length > mc_motifs.shape[1]:
            raise ValueError("Trim length cannot be greater than the length of the motif.")
        mc_motifs = np.stack([
                utils_motif.resize_motif(
                    motif=mc_motifs[i],
                    resize_to=trim_length,
                ) for i in range(mc_motifs.shape[0])
            ], axis=0
        )  # (N, trim_length, 4)
    # Non-negative, L1-normalize into probabilities
    mc_motifs_abs_norm = utils_motif.l1_norm_motif(
        np.abs(mc_motifs)
    )  # (N, L, 4)
    # Motifs the metrics are defined for: entropies need a non-zero motif, and trimming
    #   must leave something. The others get NaN.
    trimmable = np.ones(mc_motifs.shape[0], dtype=bool)
    if trim_importance is not None:
        trimmable = np.array([
            utils_motif.trim_motif(m, trim_importance) is not None
            for m in mc_motifs_abs_norm
        ], dtype=bool)
    valid = trimmable & (np.abs(mc_motifs).sum(axis=(1, 2)) > 0)

    def _on_valid(metric_func, valid_mask):
        if valid_mask.all():
            return metric_func(mc_motifs_abs_norm, trim_importance=trim_importance)
        values = np.full(valid_mask.shape[0], np.nan, dtype=object)
        if valid_mask.any():
            values[valid_mask] = list(
                metric_func(mc_motifs_abs_norm[valid_mask], trim_importance=trim_importance)
            )
        return pd.Series(values).infer_objects().to_numpy()

    # Calculate filters
    for filter_metric in metric_list:
        match filter_metric:
            case "motif_entropy":
                mc["motif_entropy"] = _on_valid(
                    utils_motif.calculate_full_motif_entropy, valid
                )
            case "weighted_base_entropy":
                mc["weighted_base_entropy"] = _on_valid(
                    utils_motif.calculate_weighted_base_entropy, valid
                )
            case "weighted_position_entropy":
                mc["weighted_position_entropy"] = _on_valid(
                    utils_motif.calculate_weighted_position_entropy, valid
                )
            case "posbase_entropy_score":
                mc["posbase_entropy_score"] = _on_valid(
                    utils_motif.calculate_position_vs_base_entropy, valid
                )
            case "copair_entropy_score":
                mc["copair_entropy_score"] = _on_valid(
                    utils_motif.calculate_copair_entropy, valid
                )
            case "copair_composition":
                mc["copair_composition"] = _on_valid(
                    utils_motif.calculate_copair_composition, valid
                )
            case "dinuc_entropy_score":
                mc["dinuc_entropy_score"] = _on_valid(
                    utils_motif.calculate_dinucleotide_entropy, valid
                )
            case "dinuc_composition":
                mc["dinuc_composition"] = _on_valid(
                    utils_motif.calculate_dinucleotide_alternating_composition, valid
                )
            case "dinuc_score":
                mc["dinuc_score"] = _on_valid(
                    utils_motif.calculate_dinucleotide_score, valid
                )
            case "posneg_inverted":
                if "posneg" not in mc.columns():  # e.g. from build() or cluster_averages()
                    warnings.warn(
                        "Skipping posneg_inverted: the MotifCompendium has no 'posneg' column."
                    )
                    continue
                mc["posneg_inverted"] = (
                    utils_motif.motif_posneg_max(mc_motifs) != mc["posneg"]
                )
            case "possum_negsum_ratio":
                mc["possum_negsum_ratio"] = (
                    utils_motif.calculate_possum_vs_negsum(mc_motifs)
                )
            case "posmax_negmax_ratio":
                mc["posmax_negmax_ratio"] = (
                    utils_motif.calculate_posmax_vs_negmax(mc_motifs)
                )
            case "maxmean_ratio":
                mc["maxmean_ratio"] = (
                    utils_motif.calculate_max_vs_mean(mc_motifs)
                )
            case "truncated":
                mc["truncated"] = _on_valid(
                    utils_motif.calculate_truncated, trimmable
                )
            case _:
                raise ValueError(f"Filter metric {filter_metric} is not implemented.")


###########################
# EXISTING MOTIF DATABASE #
###########################
def assign_label_from_pfms(
    mc: MotifCompendium,
    pfm_file: str,
    save_col_prefix: str = "match",
    min_score: float = 0.8,
    save_all_matches: bool = False,
    max_submotifs: int = 1,
    label_unsigned: bool = True,
    save_images: bool = True,
    logo_trimming: bool | float | int | None = None,
    logo_length: int | None = None,
) -> None:
    """Automatic labeling of motifs from a file containing PFMs.

    Given a reference file containing labeled PFMs, for each motif in the provided
      MotifCompendium, find the closest match that appears in the PFM file. The match
      score and the label of the best match are saved in the provided MotifCompendium's
      metadata. Optionally, the logos of the matched motifs can be saved as images.
      Composite matching can be enabled by setting max_submotifs > 1, or -1 to match
      until no more matches are found.

    Args:
        mc: The MotifCompendium whose motifs you want to assign labels to.
        pfm_file: The PFM file path.
        save_col_prefix: The prefix to use for the saved columns. All saved columns and
          saved images generated from the labeling process will begin with
          save_col_prefix. These columns will have the structure
          f"{save_col_prefix}_{score/name/logo}{i}".
        min_score: The minimum similarity score to consider a match.
        save_all_matches: Whether to save all matches above the minimum score, or just the best match. 
              If True, all matches above the minimum score will be saved as a list.
              If False, only the best match will be saved.
        max_submotifs: The maximum number of submotifs to consider in a match. If
          max_submotifs = 1, only a single match is given to each motif. If
          max_submotifs > 1, the best match for each motif can be from a combination of
          multiple reference motifs. If max_submotifs = -1, matching is greedy: the
          best match is subtracted and the residual matched again until no more
          matches are found (see MotifCompendium.assign_label_from_motifs).
        label_unsigned: Whether or not to label indifferent of positive and negative
          signs. If True, negative motifs can be labeled by a positive reference motif.
          (i.e., indifferent to sign), by comparing the absolute value of both motifs. 
          If False, negative motifs can only labeled by a negative reference motif 
          (i.e., sign matters).
        save_images: Whether or not to save the logos of the matched motifs. If True,
          the logos will appear as a saved image. If False, logos will not be saved as
          saved images.
        logo_trimming: This argument is only relevant if save_images is True. A bool or
          float/int indicating how the motif should be trimmed when plotting. If False,
          the motif will not be trimmed at all. If True, the motif will be trimmed at
          the flanks with a standard threshold of 1/L. If a number is provided, that
          number must be in [0, 1], and will define the trimming threshold. At a value
          of 0, only zero positions are trimmed and at a value of 1, all positions would
          be trimmed. If None, 0 (or False when logo_length is given).
        logo_length: This argument is only relevant if save_images is True. An int or
          None indicating how the motif should be trimmed when plotting.
        (Note: logo_trimming and logo_length cannot both be given.)
    """
    # Load PFM database, with same length as motifs (assign_label_from_motifs saves
    # reverse-complement alignments in each reference's own frame)
    pfm_motifs, pfm_names = utils_loader.load_pfm(
        pfm_file, motif_length=mc.motifs.shape[1]
    )
    # Assign labels
    mc.assign_label_from_motifs(
        reference_motifs=pfm_motifs,
        labels=pfm_names,
        min_score=min_score,
        save_col_prefix=save_col_prefix,
        save_all_matches=save_all_matches,
        max_submotifs=max_submotifs,
        label_unsigned=label_unsigned,
        save_images=save_images,
        logo_trimming=logo_trimming,
        logo_length=logo_length,
    )


def assign_label_from_other_compendium(
    assign_to_mc: MotifCompendium,
    assign_from_mc: MotifCompendium,
    from_label_col: str = "name",
    save_col_prefix: str = "match",
    min_score: float = 0.8,
    save_all_matches: bool = False,
    max_submotifs: int = 1,
    label_unsigned: bool = True,
    save_images: bool = True,
    logo_trimming: bool | float | int | None = None,
    logo_length: int | None = None,
    keep_other_rounds: bool = True,
) -> None:
    """Automatic labeling of motifs from another MotifCompendium.

    Given a reference MotifCompendium containing labeled motifs, for each motif in the
      unlabeled MotifCompendium, find the closest match that appears in the labeled
      MotifCompendium. The match score and the label of the best match are saved in the
      unlabeled MotifCompendium's metadata. Optionally, the logos of the matched motifs
      can be saved as images. Composite matching can be enabled by setting max_submotifs
      > 1, or -1 to match until no more matches are found.

    Args:
        assign_to_mc: The target MotifCompendium to assign labels to.
        assign_from_mc: The reference MotifCompendium to use labels from.
        from_label_col: The column in assign_from_mc to use as labels.
        save_col_prefix: The prefix to use for the saved columns. All saved columns and
          saved images generated from the labeling process will begin with
          save_col_prefix. These columns will have the structure
          f"{save_col_prefix}_{score/name/logo}{i}".
        min_score: The minimum similarity score to consider a match.
        save_all_matches: Whether to save all matches above the minimum score, or just the best match. 
              If True, all matches above the minimum score will be saved as a list.
              If False, only the best match will be saved.
        max_submotifs: The maximum number of submotifs to consider in a match. If
          max_submotifs = 1, only a single match is given to each motif. If
          max_submotifs > 1, the best match for each motif can be from a combination of
          multiple reference motifs. If max_submotifs = -1, matching is greedy: the
          best match is subtracted and the residual matched again until no more
          matches are found (see MotifCompendium.assign_label_from_motifs).
        label_unsigned: Whether or not to label indifferent of positive and negative
          signs. If True, negative motifs can be labeled by a positive reference motif.
          (i.e., indifferent to sign), by comparing the absolute value of both motifs. 
          If False, negative motifs can only labeled by a negative reference motif 
          (i.e., sign matters).
        save_images: Whether or not to save the logos of the matched motifs. If True,
          the logos will appear as a saved image. If False, logos will not be saved as
          saved images. The logos will come from
          assign_from_mc.get_saved_images("logo (fwd)"), if available. If not, they will
          be generated on the fly.
        logo_trimming: This argument is only relevant if save_images is True. A bool or
          float/int indicating how the motif should be trimmed when plotting. If False,
          the motif will not be trimmed at all. If True, the motif will be trimmed at
          the flanks with a standard threshold of 1/L. If a number is provided, that
          number must be in [0, 1], and will define the trimming threshold. At a value
          of 0, only zero positions are trimmed and at a value of 1, all positions would
          be trimmed. If None, True (or False when logo_length is given).
        logo_length: This argument is only relevant if save_images is True. An int or
          None indicating how the motif should be trimmed when plotting.
        (Note: logo_trimming and logo_length cannot both be given.)
        keep_other_rounds: Keep the columns and logos of match rounds beyond the ones this call
          saves (MotifCompendium.assign_label_from_motifs(); default True: kept).
    """
    if not (
        isinstance(assign_to_mc, MotifCompendium)
        and isinstance(assign_from_mc, MotifCompendium)
    ):
        raise TypeError(
            "Both assign_to_mc and assign_from_mc must be MotifCompendium instances."
        )
    # Check if other_col_match exists in other MotifCompendium
    if from_label_col in assign_from_mc.metadata.columns:
        labels = assign_from_mc.metadata[from_label_col].tolist()
    else:
        raise KeyError(f"{from_label_col} not in other metadata.")
    reference_motifs = assign_from_mc.motifs
    if logo_trimming is None:  # Default: trimmed at 1/L, unless a length is given
        logo_trimming = True if logo_length is None else False
    # Check if forward logos in other MotifCompendium
    if save_images and all(
        logo in assign_from_mc.images() for logo in ["logo (fwd)", "logo (rev)"]
    ):
        other_logos = {
            "logo (fwd)": assign_from_mc.get_images("logo (fwd)"),
            "logo (rev)": assign_from_mc.get_images("logo (rev)"),
        }
    else:
        other_logos = None
    # Assign labels
    assign_to_mc.assign_label_from_motifs(
        reference_motifs=reference_motifs,
        labels=labels,
        min_score=min_score,
        save_col_prefix=save_col_prefix,
        save_all_matches=save_all_matches,
        max_submotifs=max_submotifs,
        label_unsigned=label_unsigned,
        save_images=save_images,
        logo_trimming=logo_trimming,
        logo_length=logo_length,
        utf8_images=other_logos,
        keep_other_rounds=keep_other_rounds,
    )
