from typing import Literal
import warnings

import igraph as ig
import leidenalg as la
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import sklearn.cluster

import MotifCompendium.utils.config as utils_config


ClusterType = Literal[
    "mod_leiden",
    "leiden_mod",
    "modularity_leiden",
    "leiden_modularity",
    "rb_leiden",
    "cpm",
    "cpm_leiden",
    "leiden_cpm",
    "constant_potts_leiden",
    "leiden_constant_potts",
    "leiden",
    "leidenalg",
    "cc",
    "connected_components",
    "dcc",
    "dense_cc",
    "densely_connected_components",
    "spectral",
    "k_centroids",
    "kmeans_centroids",
    "k_means_centroids",
    "k_medoids",
    "kmedoids",
    "k_mean_distance",
    "kmeans_distance",
    "k_means_distance",
    "k_median",
    "k_median_distance",
    "kmedians_distance",
]


_CLUSTERING_ALGORITHM_ALIASES = {
    "mod_leiden": "rb_leiden",
    "leiden_mod": "rb_leiden",
    "modularity_leiden": "rb_leiden",
    "leiden_modularity": "rb_leiden",
    "rb_leiden": "rb_leiden",
    "cpm": "cpm_leiden",
    "cpm_leiden": "cpm_leiden",
    "leiden_cpm": "cpm_leiden",
    "constant_potts_leiden": "cpm_leiden",
    "leiden_constant_potts": "cpm_leiden",
    "leiden": "leiden",
    "leidenalg": "leiden",
    "cc": "cc",
    "connected_components": "cc",
    "dcc": "dense_cc",
    "dense_cc": "dense_cc",
    "densely_connected_components": "dense_cc",
    "spectral": "spectral",
    "k_centroids": "k_centroids",
    "kmeans_centroids": "k_centroids",
    "k_means_centroids": "k_centroids",
    "k_medoids": "k_medoids",
    "kmedoids": "k_medoids",
    "k_mean_distance": "k_mean_distance",
    "kmeans_distance": "k_mean_distance",
    "k_means_distance": "k_mean_distance",
    "k_median": "k_median_distance",
    "k_median_distance": "k_median_distance",
    "kmedians_distance": "k_median_distance",
}


######################
# CLUSTERING HANDLER #
######################
def _canonicalize_algorithm_name(algorithm: str) -> str:
    """Map supported clustering aliases to canonical names."""
    return _CLUSTERING_ALGORITHM_ALIASES.get(algorithm.lower(), algorithm.lower())


def _normalize_algorithm_kwargs(
    algorithm: list[str],
    algorithm_kwargs: dict | list[dict] | None,
) -> list[dict]:
    """Normalize clustering kwargs to one kwargs dictionary per algorithm step."""
    if algorithm_kwargs is None:
        return [{} for _ in algorithm]
    if isinstance(algorithm_kwargs, list):
        if len(algorithm_kwargs) != len(algorithm):
            raise ValueError("algorithm_kwargs list must match algorithm length.")
        if not all(isinstance(alg_kwargs, dict) for alg_kwargs in algorithm_kwargs):
            raise TypeError("Each entry in algorithm_kwargs must be a dict.")
        return algorithm_kwargs
    if not isinstance(algorithm_kwargs, dict):
        raise TypeError("algorithm_kwargs must be None, a dict, or a list of dicts.")
    shared_kwargs = {}
    per_algorithm_kwargs = {}
    for key, value in algorithm_kwargs.items():
        canonical_key = _canonicalize_algorithm_name(key)
        if canonical_key in _CLUSTERING_ALGORITHM_ALIASES.values():
            if not isinstance(value, dict):
                raise TypeError(
                    "Algorithm-specific entries in algorithm_kwargs must be dicts."
                )
            per_algorithm_kwargs.setdefault(canonical_key, {}).update(value)
        else:
            shared_kwargs[key] = value
    return [
        {
            **shared_kwargs,
            **per_algorithm_kwargs.get(_canonicalize_algorithm_name(alg), {}),
        }
        for alg in algorithm
    ]


def cluster(
    similarity_matrix: np.ndarray,
    similarity_threshold: float,
    algorithm: ClusterType | list[ClusterType],
    *,
    motifs: np.ndarray | None = None,
    alignment_rc_matrix: np.ndarray | None = None,
    alignment_h_matrix: np.ndarray | None = None,
    init_membership: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    algorithm_kwargs: dict | list[dict] | None = None,
    **kwargs,
) -> list[int]:
    """Cluster a similarity matrix.

    Given a similarity matrix, a similarity threshold, and a choice of algorithm, return
    a clustering of the similarity matrix. The clustering is a list that assigns each
      index in the similarity matrix to a number number. When a list of algorithms is
      given, they run in order, each initialized with the membership from the previous one.

    Args:
        similarity_matrix: A square similarity matrix.
        similarity_threshold: The threshold above which two motifs are considered to be
          similar. Can be overridden per algorithm step with algorithm_kwargs.
        algorithm: Which clustering algorithm to use, or a list of algorithms to run in
          order. Supported options:
            - "mod_leiden": Leiden clustering with modularity as the quality function.
            - "leiden": Leiden clustering with Reichardt & Bornholdt's quality function
                and a configuration model as a null.
            - "cpm" or "cpm_leiden": Leiden clustering with the constant Potts model.
            - "cc": Connected-component clustering.
            - "dense_cc": Densely connected-component clustering.
            - "spectral": Spectral clustering.
            - "k_centroids": K-means-style clustering, by taking the mean of the cluster
                ("centroid"). Requires motifs, alignment_rc_matrix and
                alignment_h_matrix.
            - "k_medoids": K-means-style clustering, by taking the medoid of the cluster.
            - "k_mean_distance": K-means-style clustering, by the mean similarity to all
                cluster members.
            - "k_median_distance": K-means-style clustering, by the median similarity to
                all cluster members.
        motifs: The (N, L, 4) motifs corresponding to the similarity matrix. Required for
          "k_centroids".
        alignment_rc_matrix: The (N, N) reverse complement alignment matrix. Required for
          "k_centroids".
        alignment_h_matrix: The (N, N) horizontal alignment matrix. Required for
          "k_centroids".
        init_membership: An optional (N, ) initial membership of each motif, for the first
          algorithm. Not supported by "cc" and "spectral" (ignored with a warning).
        weights: An optional (N, ) weight of each motif, for "k_centroids" and
          "k_mean_distance". Can be overridden per algorithm step with algorithm_kwargs.
        algorithm_kwargs: Additional named arguments specific to each algorithm step. A
          list gives one dictionary per algorithm. A dictionary keyed by algorithm name
          gives the arguments of those algorithms; its other keys are shared by every step.
        **kwargs: Any additional arguments to be passed to the clustering algorithm of
          choice. With a list of algorithms, passed to all of them.

    Returns:
        A list of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.

    Note:
        Please look through the possible clustering algorithm options in this function.
        Per-step algorithm_kwargs override shared **kwargs and the top-level arguments,
          e.g.:
          algorithm=["cpm_leiden", "k_centroids"],
          algorithm_kwargs=[
              {"similarity_threshold": 0.9, "resolution_parameter": 0.5},
              {"weights": weights, "assignment_threshold": 0.01},
          ]
    """
    # Check arguments
    if not (
        isinstance(similarity_matrix, np.ndarray)
        and (similarity_matrix.ndim == 2)
        and (similarity_matrix.shape[0] == similarity_matrix.shape[1])
    ):
        raise ValueError(f"The similarity matrix must be a square matrix.")
    if similarity_matrix.shape[0] == 1:
        return [0]
    if not isinstance(algorithm, (list, str)):
        raise TypeError("Algorithm must be a string or a list of strings.")
    if isinstance(algorithm, str):
        algorithm = [algorithm]
    elif len(algorithm) == 0:
        raise ValueError("algorithm must contain at least one clustering algorithm.")
    per_algorithm_kwargs = _normalize_algorithm_kwargs(algorithm, algorithm_kwargs)

    membership = init_membership
    for alg, alg_kwargs in zip(algorithm, per_algorithm_kwargs):
        step_kwargs = {**kwargs, **alg_kwargs}
        step_similarity_threshold = step_kwargs.pop(
            "similarity_threshold", similarity_threshold
        )
        step_weights = step_kwargs.pop("weights", weights)
        if membership is not None:
            membership = np.asarray(membership)
        match _canonicalize_algorithm_name(alg):
            # Leiden
            case "rb_leiden":
                weighted_adjacency_matrix = np.where(  # NaN similarities fall below any threshold
                    similarity_matrix >= step_similarity_threshold, similarity_matrix, 0
                )
                # if utils_config.get_use_gpu():
                #     return modularity_leiden_clustering_gpu(weighted_adjacency_matrix, **kwargs)
                membership = rb_leiden_clustering_cpu(
                    weighted_adjacency_matrix, init_membership=membership, **step_kwargs
                )
            case "cpm_leiden":
                weighted_adjacency_matrix = np.where(  # NaN similarities fall below any threshold
                    similarity_matrix >= step_similarity_threshold, similarity_matrix, 0
                )
                membership = cpm_leiden_clustering(
                    weighted_adjacency_matrix, init_membership=membership, **step_kwargs
                )
            case "leiden":
                warnings.warn(
                    "Defaulting Leiden algorithm: Constant Potts model", UserWarning
                )
                weighted_adjacency_matrix = np.where(  # NaN similarities fall below any threshold
                    similarity_matrix >= step_similarity_threshold, similarity_matrix, 0
                )
                membership = cpm_leiden_clustering(
                    weighted_adjacency_matrix, init_membership=membership, **step_kwargs
                )
            # Connected-components
            case "cc":
                if membership is not None:
                    warnings.warn(
                        "init_membership is provided but not supported for connected"
                        " component clustering: Ignoring init_membership.",
                        UserWarning,
                    )
                adjacency_matrix = similarity_matrix >= step_similarity_threshold
                membership = cc_clustering(adjacency_matrix)
            case "dense_cc":
                adjacency_matrix = similarity_matrix >= step_similarity_threshold
                membership = densely_cc_clustering(
                    adjacency_matrix, init_membership=membership, **step_kwargs
                )
            # Spectral
            case "spectral":
                if membership is not None:
                    warnings.warn(
                        "init_membership is provided but not supported for spectral"
                        " clustering: Ignoring init_membership.",
                        UserWarning,
                    )
                membership = spectral_clustering_k(similarity_matrix, **step_kwargs)
            # K-means-style (MotifCompendium.analysis.clustering)
            case "k_centroids":
                if motifs is None or alignment_rc_matrix is None or alignment_h_matrix is None:
                    raise ValueError(
                        "k_centroids requires motifs, alignment_rc_matrix and"
                        " alignment_h_matrix."
                    )
                membership = _analysis_clustering().k_centroids_clustering(
                    motifs=motifs,
                    similarity_matrix=similarity_matrix,
                    alignment_rc_matrix=alignment_rc_matrix,
                    alignment_h_matrix=alignment_h_matrix,
                    init_membership=membership,
                    weights=step_weights,
                    **step_kwargs,
                )
            case "k_medoids":
                membership = _analysis_clustering().k_medoids_clustering(
                    similarity_matrix=similarity_matrix,
                    init_membership=membership,
                    **step_kwargs,
                )
            case "k_mean_distance":
                membership = _analysis_clustering().k_mean_distance_clustering(
                    similarity_matrix=similarity_matrix,
                    init_membership=membership,
                    weights=step_weights,
                    **step_kwargs,
                )
            case "k_median_distance":
                membership = _analysis_clustering().k_median_distance_clustering(
                    similarity_matrix=similarity_matrix,
                    init_membership=membership,
                    **step_kwargs,
                )
            # Other
            case _:
                raise ValueError(f"Unsupported clustering algorithm: {alg}")

    return np.asarray(membership).tolist()


def _analysis_clustering():
    """MotifCompendium.analysis.clustering, imported on first use (it builds on utils)."""
    import MotifCompendium.analysis.clustering as analysis_clustering

    return analysis_clustering


#####################
# LEIDEN CLUSTERING #
#####################
def rb_leiden_clustering_cpu(
    weighted_adjacency_matrix: np.ndarray,
    resolution_parameter: float = 1.0,
    n_iterations: int = -1,
    seeds: list[int] = [100, 200],
    init_membership: np.ndarray | None = None,
) -> list[int]:
    """Perform Leiden clustering with R&B quality and a configuration null.

    Args:
        weighted_adjacency_matrix : A square weighted adjacency matrix.
        resolution_parameter: The resolution parameter for the Leiden algorithm. A
          resolution_parameter of 1 is equivalent to using modularity as the quality
          function.
        n_iterations: The number of iterations that Leiden is allowed to run. If
          n_iterations is -1, then Leiden will run until there is no longer any
          improvement in quality.
        seeds: Seeds with which to run Leiden. Each seed will corresponding to an
          independent run of Leiden. The clustering from the run with the highest
          quailty will be returned. The length of seeds is equal to the number of
          runs of Leiden that are performed.
        init_membership: An optional (N, ) initial membership of the vertices. If given,
          Leiden runs once, from it, with the first seed.

    Returns:
        A list of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.

    Note:
        Uses Reichardt & Bornholdt's quality function with a configuration model as a
          a null. See leidenalg.RBConfigurationVertexPartition for more details.
    """
    init_membership, seeds = _leiden_init_membership(
        init_membership, weighted_adjacency_matrix.shape[0], seeds
    )
    # Create igraph object
    # g = ig.Graph.Weighted_Adjacency(weighted_adjacency_matrix, mode="undirected")
    g = _leiden_graph(weighted_adjacency_matrix)

    # Run RB Leiden clustering
    best_quality = None
    best_membership = None
    for seed in seeds:
        partition = la.find_partition(
            graph=g,
            partition_type=la.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=resolution_parameter,
            n_iterations=n_iterations,
            initial_membership=init_membership,
            seed=seed,
        )
        if best_quality is None or partition.quality() > best_quality:
            best_quality = partition.quality()
            best_membership = partition.membership
    return best_membership


def _leiden_init_membership(
    init_membership: np.ndarray | None, n_vertices: int, seeds: list[int]
) -> tuple[list[int] | None, list[int]]:
    """Validate an initial membership for leidenalg: contiguous 0-based labels as a list.

    With an initial membership, Leiden runs once (still seeded, for reproducibility).
    """
    if init_membership is None:
        return None, seeds
    if not (
        isinstance(init_membership, np.ndarray)
        and init_membership.ndim == 1
        and init_membership.shape[0] == n_vertices
    ):
        raise ValueError(
            "init_membership must be a numpy array of integers of length equal to the"
            " number of vertices."
        )
    _, init_membership = np.unique(init_membership, return_inverse=True)
    return init_membership.tolist(), seeds[:1]


def _leiden_graph(weighted_adjacency_matrix: np.ndarray) -> ig.Graph:
    """An undirected weighted igraph of a symmetric weighted adjacency matrix.

    Each pair once (upper triangle), with off-diagonal weights doubled: the same graph as
      one edge per direction (i, j) and (j, i), which the resolution parameter is calibrated
      to, with half the edges.
    """
    rows, cols = np.nonzero(np.triu(weighted_adjacency_matrix))
    edges = np.column_stack([rows, cols])
    weights = weighted_adjacency_matrix[rows, cols].astype(np.float64) * np.where(
        rows == cols, 1.0, 2.0
    )
    g = ig.Graph(weighted_adjacency_matrix.shape[0], edges=edges)
    g.es["weight"] = weights
    return g


def cpm_leiden_clustering(
    weighted_adjacency_matrix: np.ndarray,
    resolution_parameter: float = 1.0,
    n_iterations: int = -1,
    seeds: list[int] = [100, 200],
    init_membership: np.ndarray | None = None,
) -> list[int]:
    """Perform Leiden clustering with the constant Potts model.

    Args:
        weighted_adjacency_matrix : A square weighted adjacency matrix.
        resolution_parameter: The resolution parameter for the Leiden algorithm.
        n_iterations: The number of iterations that Leiden is allowed to run. If
          n_iterations is -1, then Leiden will run until there is no longer any
          improvement in quality.
        seeds: Seeds with which to run Leiden. Each seed will corresponding to an
          independent run of Leiden. The clustering from the run with the highest
          quailty will be returned. The length of seeds is equal to the number of
          runs of Leiden that are performed.
        init_membership: An optional (N, ) initial membership of the vertices. If given,
          Leiden runs once, from it, with the first seed.

    Returns:
        A list of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.

    Note:
        Uses the constant Potts model. See leidenalg.CPMVertexPartition for more
          details.
    """
    init_membership, seeds = _leiden_init_membership(
        init_membership, weighted_adjacency_matrix.shape[0], seeds
    )
    # Create igraph object
    g = _leiden_graph(weighted_adjacency_matrix)

    # Run CPM Leiden clustering
    best_quality = None
    best_membership = None
    for seed in seeds:
        partition = la.find_partition(
            graph=g,
            partition_type=la.CPMVertexPartition,
            weights="weight",
            resolution_parameter=resolution_parameter,
            n_iterations=n_iterations,
            initial_membership=init_membership,
            seed=seed,
        )
        if best_quality is None or partition.quality() > best_quality:
            best_quality = partition.quality()
            best_membership = partition.membership
    return best_membership


def modularity_leiden_clustering_gpu(
    weighted_adjacency_matrix: np.ndarray,
    resolution_parameter: float = 1.0,
    n_iterations: int = 100,
    seeds: list[int] = [100, 200],
) -> list[int]:
    """
    Perform Leiden clustering with R&B quality and a configuration null, on GPU.

    Args:
        weighted_adjacency_matrix : A square weighted adjacency matrix.
        resolution_parameter: The resolution parameter for the Leiden algorithm. A
          resolution_parameter of 1 is equivalent to using modularity as the quality
          function.
        n_iterations: The number of iterations that Leiden is allowed to run. If
          n_iterations is -1, then Leiden will run until there is no longer any
          improvement in quality.
        seeds: Seeds with which to run Leiden. Each seed will corresponding to an
          independent run of Leiden. The clustering from the run with the highest
          quailty will be returned. The length of seeds is equal to the number of
          runs of Leiden that are performed.

    Returns:
        A list of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.

    Note:
        Uses Leiden method described in: Traag, V. A., Waltman, L., & van Eck, N. J.
          (2019). From Louvain to Leiden: guaranteeing well-connected communities.
          Scientific reports, 9(1), 5233. doi: 10.1038/s41598-019-41695-z. See
          cugraph.leiden for more details.
    """
    raise NotImplementedError("GPU version not yet implemented.")
    """
    import cugraph
    import cudf
    
    # Convert adjacency matrix to sparse format
    sparse_matrix = scipy.sparse.coo_matrix(adjacency_matrix)
    
    # Create a cuGraph graph from edge list
    for int_prec, flt_prec in [(np.int64, np.float64), (np.int64, np.float32), (np.int32, np.float32)]:
        try:
            G = cugraph.Graph()
            G.from_cudf_edgelist(cudf.DataFrame({
                        'src': sparse_matrix.row.astype(int_prec),
                        'dst': sparse_matrix.col.astype(int_prec),
                        'weight': sparse_matrix.data.astype(flt_prec),
                    }), source='src', destination='dst', edge_attr='weight', renumber=False)
            break
        except Exception as e:
            print(f"Failed to convert adjacency matrix with {int_prec} and {flt_prec}: {e}")
            continue
    else:
        raise ValueError("Failed to convert adjacency matrix to cuDF.")
    
    # Run Leiden clustering
    best_quality = None
    best_membership = None
    for seed in seeds:
        partition, quality = cugraph.leiden(G, 
            resolution=resolution_parameter, 
            max_iter=n_iterations, 
            random_state=seed
        )
        if best_quality is None or quality > best_quality:
            best_quality = quality
            best_membership = partition['partition'].to_numpy().tolist()
    return best_membership
    """


#################
# CC CLUSTERING #
#################
def cc_clustering(adjacency_matrix: np.ndarray) -> list[int]:
    """Find connected components in an adjacency matrix.

    Components are numbered in order of their lowest-indexed node.
    """
    _, components = scipy.sparse.csgraph.connected_components(
        scipy.sparse.csr_matrix(adjacency_matrix), directed=False
    )
    _, first_idx, inverse = np.unique(
        components, return_index=True, return_inverse=True
    )
    return np.argsort(np.argsort(first_idx))[inverse].astype(int).tolist()


def densely_cc_clustering(
    adjacency_matrix: np.ndarray,
    density: float = 1.0,
    seed: int = 1,
    init_membership: np.ndarray | None = None,
) -> list[int]:
    """Find densely connected components in a greedy fashion in an adjacency matrix.

    Nodes are visited in a random order (seed; 0 keeps the existing order), or, if
      init_membership is given, grouped by initial cluster, in order of each cluster's
      first occurrence.
    """
    if not (isinstance(density, float) and (0 < density <= 1)):
        raise ValueError("Density must be a float between 0 and 1.")
    N = adjacency_matrix.shape[0]
    clustering = np.zeros((N,), dtype=int)
    current_cluster = 1
    # Set order of nodes
    if init_membership is not None:
        if not (
            isinstance(init_membership, np.ndarray)
            and init_membership.ndim == 1
            and init_membership.shape[0] == N
        ):
            raise ValueError(
                "init_membership must be a numpy array of integers of length equal to"
                " the number of nodes."
            )
        _, first_idx, inverse = np.unique(
            init_membership, return_index=True, return_inverse=True
        )
        cluster_rank = np.argsort(np.argsort(first_idx))  # Clusters by first occurrence
        node_order = np.argsort(cluster_rank[inverse], kind="stable")
    else:
        node_order = (
            np.arange(N) if seed == 0 else np.random.default_rng(seed).permutation(N)
        )  # Don't shuffle ordering on seed of 0
    count_dtype = np.result_type(adjacency_matrix.dtype, np.int64)
    for i, current_node in enumerate(node_order):
        # If already clustered, continue
        if clustering[current_node] != 0:
            continue
        # Otherwise, create new cluster
        clustering[current_node] = current_cluster
        cluster_size = 1
        num_edges = adjacency_matrix[:, current_node].astype(
            count_dtype
        )  # Edges of each node into the cluster
        # Check all remaining nodes in a single pass for clustering: edge counts only
        #   change when a node joins, so jump straight to the next node with sufficient
        #   edge density
        remaining = node_order[i + 1 :]
        start = 0
        while True:
            sufficient = np.flatnonzero(
                num_edges[remaining[start:]] / cluster_size >= density
            )
            if sufficient.size == 0:
                break
            consider_node = remaining[start + sufficient[0]]
            # Sufficient edge density, add to cluster
            clustering[consider_node] = current_cluster
            num_edges += adjacency_matrix[:, consider_node]
            cluster_size += 1
            start += sufficient[0] + 1
        # Move to next cluster
        current_cluster += 1
    # Return
    assert (clustering > 0).all()
    return (clustering - 1).tolist()


#######################
# SPECTRAL CLUSTERING #
#######################
def spectral_clustering_k(
    similarity_matrix: np.ndarray,
    k: int = 40,
    cluster_qr: bool = False,
    seed: int | None = 100,
) -> list[int]:
    """Spectral clustering on a similarity matrix for a fixed number of clusters.

    seed: The random seed for the eigensolver and label assignment. None is unseeded.
    """
    if cluster_qr:
        clustering = (
            sklearn.cluster.SpectralClustering(
                k, affinity="precomputed", assign_labels="cluster_qr", random_state=seed
            )
            .fit(similarity_matrix)
            .labels_
        )
    else:
        clustering = (
            sklearn.cluster.SpectralClustering(
                k, affinity="precomputed", random_state=seed
            )
            .fit(similarity_matrix)
            .labels_
        )
    return clustering.tolist()
