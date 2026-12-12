"""Clustering recipes: clusterings built from several MotifCompendium.cluster() calls.

MotifCompendium.utils.clustering clusters a similarity matrix with one algorithm, and
MotifCompendium.cluster() clusters a compendium's own similarity matrix with one
algorithm. The recipes here string cluster() calls together:

- chain(): a list of algorithms in turn, each initialized with the previous one's
  clustering (next_version's ``cluster(algorithm=[...])``, whose default was
  ``["cpm_leiden", "k_centroids"]``).
- cluster_on(): clustering of the averages of existing clusters, into superclusters
  (next_version's ``cluster(cluster_on=)``, ``cluster(cluster_within_on=)`` and
  ``cluster_on_weight=``).
- recursive(): clustering of the cluster averages, then a reassignment of the motifs,
  repeated until the clustering stops changing (the pipelines' recursive and force
  clustering).
"""

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import pandas as pd

from MotifCompendium import MotifCompendium as MotifCompendiumClass
import MotifCompendium.utils.clustering as utils_clustering


__all__ = ["chain", "cluster_on", "recursive"]


###########
# HELPERS #
###########
def _check_algorithms(algorithms: Sequence[str]) -> list[str]:
    """The algorithms of a chain as a list, checked."""
    if isinstance(algorithms, str):
        algorithms = [algorithms]
    if not (
        isinstance(algorithms, (list, tuple))
        and all(isinstance(algorithm, str) for algorithm in algorithms)
    ):
        raise TypeError("algorithms must be a list of strings.")
    if len(algorithms) == 0:
        raise ValueError("algorithms must contain at least one clustering algorithm.")
    return list(algorithms)


def _per_step_kwargs(
    algorithm_kwargs: Sequence[dict | None] | None, n_steps: int
) -> list[dict | None]:
    """One algorithm_kwargs dictionary (or None) per step of a chain, checked."""
    if algorithm_kwargs is None:
        return [None] * n_steps
    if not isinstance(algorithm_kwargs, (list, tuple)):
        raise TypeError(
            "algorithm_kwargs must be None or a list with one dict (or None) per"
            " algorithm."
        )
    if len(algorithm_kwargs) != n_steps:
        raise ValueError("algorithm_kwargs list must match algorithm length.")
    if not all((step is None) or isinstance(step, dict) for step in algorithm_kwargs):
        raise TypeError("Each entry in algorithm_kwargs must be a dict.")
    return list(algorithm_kwargs)


def _cluster(
    mc: MotifCompendiumClass,
    algorithm: str | Sequence[str],
    similarity_threshold: float,
    save_name: str,
    **kwargs,
) -> None:
    """MotifCompendium.cluster() for one algorithm, chain() for a list of them."""
    if isinstance(algorithm, str):
        mc.cluster(algorithm, similarity_threshold, save_name, **kwargs)
    else:
        chain(mc, algorithm, similarity_threshold, save_name, **kwargs)


def _algorithm_weight_cols(
    algorithm_kwargs: dict | Sequence[dict | None] | None,
) -> list[str]:
    """The "weight_col" entries of algorithm_kwargs (a dict, or one per step)."""
    if algorithm_kwargs is None:
        return []
    if isinstance(algorithm_kwargs, dict):
        algorithm_kwargs = [algorithm_kwargs]
    return [
        step["weight_col"]
        for step in algorithm_kwargs
        if isinstance(step, dict) and (step.get("weight_col") is not None)
    ]


###########
# RECIPES #
###########
def chain(
    mc: MotifCompendiumClass,
    algorithms: Sequence[str] = ("cpm_leiden", "k_centroids"),
    similarity_threshold: float = 0.9,
    save_name: str = "cluster",
    *,
    cluster_within: str | None = None,
    init_clustering_col: str | None = None,
    weight_col: str | None = None,
    algorithm_kwargs: Sequence[dict | None] | None = None,
    largest_clusters_first: bool = True,
    **kwargs,
) -> None:
    """Cluster with a list of algorithms in turn, each starting from the previous one.

    Each algorithm is one MotifCompendium.cluster() call, initialized with the
    clustering of the algorithm before it (the first one with init_clustering_col, if
    given). The default, CPM Leiden refined by K-centroids, was the default of
    next_version's cluster().

    Args:
        mc: The MotifCompendium to cluster.
        algorithms: The clustering algorithms, in order. Please see
          MotifCompendium.utils.clustering.cluster() for available algorithms.
        similarity_threshold: The similarity threshold of every step, unless a step's
          algorithm_kwargs entry gives its own "similarity_threshold".
        save_name: The name of the column in the metadata to save the clustering into.
          Each step saves its clustering there, and the next step starts from it.
        cluster_within: The name of the column in metadata to cluster within, at every
          step, as in MotifCompendium.cluster().
        init_clustering_col: The name of the column in metadata containing the initial
          cluster annotations of the first algorithm. If None, it starts from scratch.
        weight_col: The name of the column in metadata containing motif weights, passed
          to every step's algorithm if it supports weights. If None, all motifs are
          equally weighted.
        algorithm_kwargs: A list with one dictionary (or None) of named arguments per
          algorithm, each as MotifCompendium.cluster()'s algorithm_kwargs (including its
          "weight_col" and "similarity_threshold" entries).
        largest_clusters_first: Whether or not the final clusters (0, 1, 2, ...) are
          numbered by size, the largest first. The steps before the last keep their
          algorithm's numbering.
        **kwargs: Additional named arguments passed to every algorithm.

    Raises:
        TypeError: If algorithms is not a list of strings, or algorithm_kwargs is not a
          list of dictionaries.
        ValueError: If algorithms is empty, or algorithm_kwargs does not have one entry
          per algorithm.

    Note:
        The memberships are those of next_version's cluster(algorithm=[...]) with the
        same arguments (its algorithm_kwargs keyed by algorithm name becomes a list).

    Example:
        >>> import MotifCompendium.analysis.clustering as analysis_clustering
        >>> analysis_clustering.chain(mc)  # CPM Leiden, then K-centroids
        >>> analysis_clustering.chain(
        ...     mc,
        ...     ["cpm_leiden", "k_centroids"],
        ...     0.85,
        ...     "cluster_0.85",
        ...     weight_col="num_seqlets",
        ...     algorithm_kwargs=[{"seeds": [100]}, {"assignment_threshold": 0.05}],
        ... )
    """
    algorithms = _check_algorithms(algorithms)
    per_step_kwargs = _per_step_kwargs(algorithm_kwargs, len(algorithms))
    init_col = init_clustering_col
    for i, (algorithm, step_kwargs) in enumerate(zip(algorithms, per_step_kwargs)):
        last_step = i == len(algorithms) - 1
        mc.cluster(
            algorithm,
            similarity_threshold,
            save_name,
            cluster_within=cluster_within,
            init_clustering_col=init_col,
            weight_col=weight_col,
            algorithm_kwargs=step_kwargs,
            largest_clusters_first=largest_clusters_first and last_step,
            **kwargs,
        )
        init_col = save_name  # The next step starts from this one's clustering


def cluster_on(
    mc: MotifCompendiumClass,
    on: str,
    algorithm: str | Sequence[str] = ("cpm_leiden", "k_centroids"),
    similarity_threshold: float = 0.9,
    save_name: str = "cluster",
    *,
    cluster_within: str | None = None,
    weight_col: str | None = None,
    algorithm_kwargs: dict | Sequence[dict | None] | None = None,
    largest_clusters_first: bool = True,
    **kwargs,
) -> None:
    """Cluster the averages of the clusters in a metadata column, into superclusters.

    The clusters in column on are averaged (MotifCompendium.cluster_averages()), the
    averages are clustered, and each motif takes the cluster of its average. This
    identifies superclusters of on: it is guaranteed that if mc.metadata.loc[i, on] ==
    mc.metadata.loc[j, on], then mc.metadata.loc[i, save_name] ==
    mc.metadata.loc[j, save_name]. With cluster_within, it is done within each
    cluster_within cluster separately.

    Args:
        mc: The MotifCompendium to cluster.
        on: The name of the column in metadata containing the cluster annotations to
          cluster on top of. It may be save_name itself.
        algorithm: The clustering algorithm for the averages
          (MotifCompendium.cluster()), or a list of algorithms run in turn (chain()).
          By default chain()'s default, CPM Leiden refined by K-centroids, as
          next_version's cluster(cluster_on=).
        similarity_threshold: The similarity threshold above which cluster averages
          should be considered similar.
        save_name: The name of the column in the metadata to save the clustering into.
        cluster_within: The name of the column in metadata containing cluster
          annotations to cluster within. If not None, the averages of the clusters in on
          are computed and clustered within each cluster_within cluster (motifs whose
          cluster_within value is NaN are not clustered: cluster -1). It is guaranteed
          that if mc.metadata.loc[i, cluster_within] != mc.metadata.loc[j,
          cluster_within], then mc.metadata.loc[i, save_name] !=
          mc.metadata.loc[j, save_name].
        weight_col: The name of the column in metadata containing motif weights. They
          weight the averages, and each average carries the sum of its motifs' weights
          to the algorithms that support weights. If None, all motifs are equally
          weighted.
        algorithm_kwargs: Additional named arguments for the algorithm: a dictionary, as
          MotifCompendium.cluster()'s, or for a list of algorithms a list with one per
          algorithm, as chain()'s. A "weight_col" entry's weights are summed per average
          too.
        largest_clusters_first: Whether or not the first clusters (0, 1, 2, ...) should
          be the largest clusters (by number of motifs). If True, cluster 0 will be the
          largest cluster.
        **kwargs: Additional named arguments passed to the clustering algorithm(s).

    Raises:
        KeyError: If on, cluster_within or a weight column is not in the metadata.
        ValueError: If similarity_threshold is not between 0 and 1.

    Note:
        The memberships are those of next_version's cluster(cluster_on=on) (without
        cluster_within) or cluster(cluster_within_on=(cluster_within, on)), with
        cluster_on_weight as weight_col. The cluster averages are built in each
        cluster's medoid's frame (cluster_averages()'s reference="medoid").

    Example:
        >>> import MotifCompendium.analysis.clustering as analysis_clustering
        >>> mc.cluster("cpm_leiden", 0.95, "cluster_0.95")
        >>> analysis_clustering.cluster_on(
        ...     mc, "cluster_0.95", "cpm_leiden", 0.85, "cluster_0.95_then_0.85"
        ... )
        >>> analysis_clustering.cluster_on(  # Within each model, weighted
        ...     mc,
        ...     "cluster_0.95",
        ...     similarity_threshold=0.85,
        ...     save_name="model_superclusters",
        ...     cluster_within="model",
        ...     weight_col="num_seqlets",
        ... )
    """
    # Check arguments
    if on not in mc.metadata.columns:
        raise KeyError(f"cluster_on {on} not in metadata.")
    if mc.metadata[on].isna().any():
        raise ValueError(f"Clustering column '{on}' contains NaN values.")
    if (cluster_within is not None) and (cluster_within not in mc.metadata.columns):
        raise KeyError(f"cluster_within {cluster_within} not in metadata.")
    utils_clustering._check_similarity_threshold(similarity_threshold)
    weight_cols = list(
        dict.fromkeys(
            ([weight_col] if weight_col is not None else [])
            + _algorithm_weight_cols(algorithm_kwargs)
        )
    )
    for col in weight_cols:
        if col not in mc.metadata.columns:
            raise KeyError(f"weight_col {col} not in metadata.")
    # Averaged clusters carry the summed weights
    aggregations = [(col, "sum", col) for col in weight_cols]

    def clusters_of(c_mc: MotifCompendiumClass) -> list:
        """The cluster of each motif of c_mc: that of its average among c_mc's."""
        c_mc_average = c_mc.cluster_averages(
            clustering=on, aggregations=aggregations, weight_col=weight_col
        )
        average_col = "cluster"
        while average_col in c_mc_average.columns():
            average_col = f"_{average_col}"
        _cluster(
            c_mc_average,
            algorithm,
            similarity_threshold,
            average_col,
            weight_col=weight_col,
            algorithm_kwargs=algorithm_kwargs,
            largest_clusters_first=False,
            **kwargs,
        )
        cluster_map = dict(
            zip(
                c_mc_average.metadata["source_cluster"],
                c_mc_average.metadata[average_col],
            )
        )
        return [cluster_map[c] for c in c_mc.metadata[on]]

    if cluster_within is None:
        mc.metadata[save_name] = clusters_of(mc)
    else:
        clusters = pd.Series(-1, index=mc.metadata.index)  # -1 for int
        num_clusters_so_far = 0
        # Each cluster_within cluster in turn (sorted: set order varies by run)
        for c_idxs in mc._groups_of(cluster_within):
            c_clusters = clusters_of(mc[c_idxs])
            c_clusters = [c + num_clusters_so_far for c in c_clusters]
            num_clusters_so_far += len(set(c_clusters))
            clusters.iloc[c_idxs] = c_clusters
        mc.metadata[save_name] = clusters
    # Sort clusters by number of constituents
    if largest_clusters_first:
        mc._largest_clusters_first(save_name)


def recursive(
    mc: MotifCompendiumClass,
    algorithm: str | Sequence[str] = "dcc",
    similarity_threshold: float = 0.92,
    save_name: str = "cluster",
    *,
    cluster_within: str | None = None,
    weight_col: str | None = None,
    algorithm_kwargs: dict | Sequence[dict | None] | None = None,
    reassign_algorithm: str | None = "k_centroids",
    reassign_kwargs: dict | None = None,
    reassign_within: bool = True,
    initialize: bool = False,
    max_iterations: int = 50,
    convergence: Literal["membership", "n_clusters"] = "membership",
    log: Callable[[str], object] | None = None,
    **kwargs,
) -> bool:
    """Cluster the cluster averages, then reassign the motifs, until nothing changes.

    Each iteration clusters the averages of the clusters in save_name (cluster_on(),
    on save_name), then reassigns the motifs with reassign_algorithm
    (MotifCompendium.cluster() initialized with those clusters; by default
    K-centroids, which moves a motif to the cluster whose average it is the most
    similar to, by at least its assignment_threshold). It stops when an iteration
    leaves the clustering unchanged, or after max_iterations iterations. The
    clustering in save_name is the starting point, or with initialize=True, the motifs
    are first clustered themselves with algorithm (MotifCompendium.cluster()) and
    reassigned.

    Args:
        mc: The MotifCompendium to cluster.
        algorithm: The clustering algorithm (or a list of algorithms, chain()) for the
          cluster averages, and with initialize=True for the motifs. The default,
          densely connected components at 0.92, is the pipelines' force clustering.
        similarity_threshold: The similarity threshold of algorithm.
        save_name: The name of the column in the metadata that holds the clustering:
          its clusters are averaged, and each iteration's clustering is saved into it.
        cluster_within: The name of the column in metadata to cluster within. If not
          None, the clusters' averages are clustered within each cluster_within cluster
          (cluster_on()), and the reassignment too unless reassign_within is False.
        weight_col: The name of the column in metadata containing motif weights: they
          weight the cluster averages (cluster_on()) and are passed to the algorithms
          that support weights (the reassignment's K-centroids). If None, all motifs are
          equally weighted.
        algorithm_kwargs: Additional named arguments for algorithm, as cluster_on()'s.
        reassign_algorithm: The reassignment algorithm, run on the motifs after each
          clustering and initialized with it. If None, the motifs are not reassigned.
        reassign_kwargs: Additional named arguments for the reassignment algorithm, as
          MotifCompendium.cluster()'s algorithm_kwargs (e.g. assignment_threshold and
          n_iterations for K-centroids; a "similarity_threshold" entry sets its
          similarity threshold, MotifCompendium.cluster()'s default otherwise).
        reassign_within: Whether or not the reassignment is done within each
          cluster_within cluster (if cluster_within is given). If False, a motif can be
          reassigned to a cluster of another cluster_within cluster.
        initialize: Whether or not to cluster the motifs first (with algorithm, then
          the reassignment). If False, save_name must hold a clustering already.
        max_iterations: The maximum number of iterations. 0 runs none (only the
          initialization, if any).
        convergence: When an iteration counts as unchanged: "membership", if every
          motif's cluster number is the same as before it, or "n_clusters", if the
          number of clusters is.
        log: A function called with a progress message (the number of clusters) after
          the initialization and each iteration, e.g. logging.info or print. If None,
          nothing is logged.
        **kwargs: Additional named arguments passed to algorithm.

    Returns:
        Whether or not the clustering converged: True if an iteration left it
          unchanged, False if max_iterations iterations all changed it.

    Raises:
        KeyError: If initialize is False and save_name is not in the metadata, or a
          column is not in the metadata.
        ValueError: If max_iterations is negative or convergence is not supported.

    Note:
        Every clustering numbers its clusters by size (largest_clusters_first), so
        "membership" compares those numbers. This is the clustering of the TF, chromatin
        and ENCODE atlas pipelines: CPM Leiden on the motifs and a K-centroids
        reassignment (initialize=True, max_iterations=0), then this recipe's default
        force clustering until convergence; the JASPAR pipeline runs it without
        reassignment and with convergence="n_clusters".

    Example:
        >>> import logging
        >>> import MotifCompendium.analysis.clustering as analysis_clustering
        >>> reassign_kwargs = {"assignment_threshold": 0.1, "n_iterations": -1}
        >>> analysis_clustering.recursive(  # Initial clustering
        ...     mc,
        ...     "cpm_leiden",
        ...     0.88,
        ...     "cluster",
        ...     weight_col="num_seqlets",
        ...     reassign_kwargs=reassign_kwargs,
        ...     initialize=True,
        ...     max_iterations=0,
        ...     seeds=[100, 200],
        ... )
        >>> analysis_clustering.recursive(  # Force clustering, until convergence
        ...     mc,
        ...     "dcc",
        ...     0.92,
        ...     "cluster",
        ...     weight_col="num_seqlets",
        ...     reassign_kwargs=reassign_kwargs,
        ...     log=logging.info,
        ...     density=1.0,
        ...     seed=100,
        ... )
    """
    # Check arguments
    if not (isinstance(max_iterations, (int, np.integer)) and (max_iterations >= 0)):
        raise ValueError("max_iterations must be a non-negative integer.")
    if convergence not in ("membership", "n_clusters"):
        raise ValueError('convergence must be "membership" or "n_clusters".')
    if not (initialize or (save_name in mc.metadata.columns)):
        raise KeyError(
            f"{save_name} not in metadata: cluster the motifs first, or pass"
            " initialize=True."
        )

    def reassign() -> None:
        """Reassigns the motifs, starting from the clustering in save_name."""
        if reassign_algorithm is None:
            return
        if (
            cluster_within is not None
            and not reassign_within
            and mc.metadata[cluster_within].isna().any()
        ):
            valid_idxs = np.flatnonzero(mc.metadata[cluster_within].notna().to_numpy())
            clusters = pd.Series(-1, index=mc.metadata.index)
            if len(valid_idxs) > 0:
                sub = mc[valid_idxs]
                sub.cluster(
                    reassign_algorithm,
                    save_name=save_name,
                    cluster_within=None,
                    init_clustering_col=save_name,
                    weight_col=weight_col,
                    algorithm_kwargs=reassign_kwargs,
                    largest_clusters_first=True,
                )
                clusters.iloc[valid_idxs] = sub.metadata[save_name].to_numpy()
            mc.metadata[save_name] = clusters
            return
        mc.cluster(
            reassign_algorithm,
            save_name=save_name,
            cluster_within=cluster_within if reassign_within else None,
            init_clustering_col=save_name,
            weight_col=weight_col,
            algorithm_kwargs=reassign_kwargs,
            largest_clusters_first=True,
        )

    def state() -> np.ndarray | int:
        """What convergence compares: the cluster numbers, or how many there are."""
        if convergence == "membership":
            return mc.metadata[save_name].to_numpy()
        return mc.metadata[save_name].nunique()

    def unchanged(previous: np.ndarray | int, current: np.ndarray | int) -> bool:
        if convergence == "membership":
            return np.array_equal(previous, current)
        return previous == current

    def report(message: str) -> None:
        if log is not None:
            log(f"{save_name}: {message}: {mc.metadata[save_name].nunique()} clusters")

    # Initialize: Cluster the motifs, then reassign
    if initialize:
        _cluster(
            mc,
            algorithm,
            similarity_threshold,
            save_name,
            cluster_within=cluster_within,
            weight_col=weight_col,
            algorithm_kwargs=algorithm_kwargs,
            largest_clusters_first=True,
            **kwargs,
        )
        reassign()
        report("initial clustering")
    previous = state()
    # Iterate: Cluster on the cluster averages, then reassign, until unchanged
    for i in range(max_iterations):
        cluster_on(
            mc,
            save_name,
            algorithm,
            similarity_threshold,
            save_name,
            cluster_within=cluster_within,
            weight_col=weight_col,
            algorithm_kwargs=algorithm_kwargs,
            largest_clusters_first=True,
            **kwargs,
        )
        reassign()
        current = state()
        if unchanged(previous, current):
            report(f"converged after {i + 1} iterations")
            return True
        report(f"iteration {i + 1}")
        previous = current
    if max_iterations > 0:
        report(f"not converged after {max_iterations} iterations")
    return False
