import warnings

import numpy as np
import pandas as pd
import igraph as ig
import leidenalg as la
import scipy.sparse
import scipy.sparse.csgraph
import sklearn.cluster

import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.motif as utils_motif
import MotifCompendium.utils.similarity as utils_similarity


######################
# CLUSTERING HANDLER #
######################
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
    "greedy_clique": "dense_cc",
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
    motifs: np.ndarray,
    similarity_matrix: np.ndarray,
    alignment_rc_matrix: np.ndarray,
    alignment_h_matrix: np.ndarray,
    algorithm: list[str] | str,
    similarity_threshold: float = 0.0,
    init_membership: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    algorithm_kwargs: dict | list[dict] | None = None,
    **kwargs,
) -> list[int]:
    """Cluster a similarity matrix.

    Given a similarity matrix, a similarity threshold, and a choice of algorithm, return
      a clustering of the similarity matrix. The clustering is a list that assigns each
      index in the similarity matrix to a number number.

    Args:
        motifs: An array of motifs corresponding to the similarity matrix. (N, L, 4)
        similarity_matrix: A square numpy array representing the similarity matrix.
        alignment_rc_matrix: A square numpy array representing the reverse complement alignment matrix.
        alignment_h_matrix: A square numpy array representing the horizontal alignment matrix.
        similarity_threshold: The default threshold above which two motifs are considered to be
          similar. Can be overridden per algorithm step with algorithm_kwargs.
        algorithm: Which clustering algorithm to use. When provided as a list, each algorithm will run,
          initialized with the memmbership from the previous algorithm.
          Supported options:
            - "leiden": Leiden clustering with Reichardt & Bornholdt's quality function
                and a configuration model as a null.
            - "cpm" or "cpm_leiden": Leiden clustering with the constant Potts model.
            - "cc": Connected-component clustering.
            - "dense_cc" or "greedy_clique": Densely connected-component clustering (greedy clique
                partitioning with density 1).
            - "spectral": Spectral clustering.
            - "k_centroids": K-means-style clustering, by taking the mean of the cluster ("centroid").
            - "k_medoids": K-means-style clustering, by taking the medoid of the cluster ("medoid").
            - "k_mean_distance": K-means-style clustering, by taking mean distance to all constituents.
            - "k_median_distance": K-means-style clustering, by taking median distance to all constituents.
        init_membership: A 1D numpy array representing the initial membership of each motif.
          If not specified, the initial membership will be determined by the clustering algorithm and seed.
          Not supported:
            - "cc": Connected-component clustering
            - "spectral": Spectral clustering
        weights: A 1D numpy array representing the weight of each motif.
            If not specified, all motifs will be weighted equally. 
            Supported only for K-means-style clustering algorithms: K-centroids, K-mean-distance
            Can be overridden per algorithm step with algorithm_kwargs.
        algorithm_kwargs: Additional named arguments specific to the clustering algorithm of choice.
          If a list is provided, each dictionary will be used for the corresponding algorithm.
          If a dictionary is keyed by algorithm name, values are used for those algorithms.
          Non-algorithm keys are treated as shared kwargs for every algorithm step.
        **kwargs: Any additional arguments to be passed to the clustering algorithm of
          choice. If used with a list of algorithms, passed to all algorithms.

    Returns:
        A list of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.

    Notes:
        Please look through the possible clustering algorithm options in this function.
        Per-step algorithm_kwargs override shared **kwargs and top-level defaults, e.g.:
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
        match alg.lower():
            # Leiden
            case "mod_leiden" | "leiden_mod" | "modularity_leiden" | "leiden_modularity" | "rb_leiden":
                weighted_adjacency_matrix = np.where(  # NaN similarities fall below any threshold
                    similarity_matrix >= step_similarity_threshold, similarity_matrix, 0
                )
                # if utils_config.get_use_gpu():
                #     return modularity_leiden_clustering_gpu(weighted_adjacency_matrix, **kwargs)
                membership = rb_leiden_clustering_cpu(
                    weighted_adjacency_matrix=weighted_adjacency_matrix,
                    init_membership=membership,
                    **step_kwargs
                )
            case "cpm" | "cpm_leiden" | "leiden_cpm" |"constant_potts_leiden" | "leiden_constant_potts":
                weighted_adjacency_matrix = np.where(  # NaN similarities fall below any threshold
                    similarity_matrix >= step_similarity_threshold, similarity_matrix, 0
                )
                membership = cpm_leiden_clustering(
                    weighted_adjacency_matrix=weighted_adjacency_matrix,
                    init_membership=membership,
                    **step_kwargs
                )
            case "leiden" | "leidenalg":
                warnings.warn(
                    "Defaulting Leiden algorithm: Constant Potts model", UserWarning
                )
                weighted_adjacency_matrix = np.where(  # NaN similarities fall below any threshold
                    similarity_matrix >= step_similarity_threshold, similarity_matrix, 0
                )
                membership = cpm_leiden_clustering(
                    weighted_adjacency_matrix=weighted_adjacency_matrix, 
                    init_membership=membership,
                    **step_kwargs
                )
            # Connected-components
            case "cc" | "connected_components":
                if membership is not None:
                    warnings.warn("init_membership is provided but not supported for connected component clustering: Ignoring init_membership.", UserWarning)
                binary_adjacency_matrix = similarity_matrix >= step_similarity_threshold
                membership =  cc_clustering(
                    adjacency_matrix=binary_adjacency_matrix,
                )
            case "dcc" | "dense_cc" | "densely_connected_components" | "greedy_clique":
                binary_adjacency_matrix = similarity_matrix >= step_similarity_threshold
                membership =  densely_cc_clustering(
                    adjacency_matrix=binary_adjacency_matrix,
                    init_membership=membership, 
                    **step_kwargs
                )
            # Spectral
            case "spectral":
                if membership is not None:
                    warnings.warn("init_membership is provided but not supported for spectral clustering: Ignoring init_membership.", UserWarning)
                thresholded_similarity_matrix = similarity_matrix * (
                    similarity_matrix >= step_similarity_threshold)
                membership = spectral_clustering_k(
                    similarity_matrix=thresholded_similarity_matrix, 
                    **step_kwargs
                )
            # K-means
            case "k_centroids" | "kmeans_centroids" | "k_means_centroids":
                membership = k_centroids_clustering(
                    motifs=motifs,
                    similarity_matrix=similarity_matrix,
                    alignment_rc_matrix=alignment_rc_matrix,
                    alignment_h_matrix=alignment_h_matrix,
                    init_membership=membership,
                    weights=step_weights,
                    **step_kwargs
                )
            case "k_medoids" | "kmedoids":
                membership = k_medoids_clustering(
                    similarity_matrix=similarity_matrix,
                    init_membership=membership,
                    **step_kwargs
                )
            case "k_mean_distance" | "kmeans_distance" | "k_means_distance":
                membership = k_mean_distance_clustering(
                    similarity_matrix=similarity_matrix, 
                    init_membership=membership,
                    weights=step_weights,
                    **step_kwargs
                )
            case "k_median" | "k_median_distance" | "kmedians_distance":
                membership =  k_median_distance_clustering(
                    similarity_matrix=similarity_matrix,
                    init_membership=membership,
                    **step_kwargs
                )
            # Other
            case _:
                raise ValueError(f"Unsupported clustering algorithm: {alg}.")

    return membership.tolist()


#####################
# LEIDEN CLUSTERING #
#####################
def rb_leiden_clustering_cpu(
    weighted_adjacency_matrix: np.ndarray,
    resolution_parameter: float = 1.0,
    n_iterations: int = -1,
    init_membership: np.ndarray = None,
    seeds: list[int] = [100, 200],
) -> np.ndarray:
    """Perform Leiden clustering with R&B quality and a configuration null.

    Args:
        weighted_adjacency_matrix : A square weighted adjacency matrix.
        resolution_parameter: The resolution parameter for the Leiden algorithm. A
          resolution_parameter of 1 is equivalent to using modularity as the quality
          function.
        n_iterations: The number of iterations that Leiden is allowed to run. If
          n_iterations is -1, then Leiden will run until there is no longer any
          improvement in quality.
        init_membership: The initial membership assignment for the vertices.
          If specified, it will override and ignore seeds.
        seeds: Seeds with which to run Leiden. Each seed will correspond to an
          independent run of Leiden. The clustering from the run with the highest
          quality will be returned. The length of seeds is equal to the number of
          runs of Leiden that are performed.

    Returns:
        A numpy array of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.

    Notes:
        Uses Reichardt & Bornholdt's quality function with a configuration model as a
          a null. See leidenalg.RBConfigurationVertexPartition for more details.
    """
    # Check arguments
    if (isinstance(init_membership, np.ndarray) and
        init_membership.ndim == 1 and
        init_membership.shape[0] == weighted_adjacency_matrix.shape[0]
    ):
        _, init_membership = np.unique(init_membership, return_inverse=True) # Remap to contiguous 0-based indices
        seeds = seeds[:1]  # One run, still seeded for reproducibility
        init_membership = init_membership.tolist()  # Convert to list for leidenalg
    elif init_membership is not None:
        raise ValueError(f"init_membership must be a numpy array of integers of length equal to the number of vertices.")

    # Create igraph object
    # g = ig.Graph.Weighted_Adjacency(weighted_adjacency_matrix, mode="undirected")
    # Each pair once (upper triangle), off-diagonal weights doubled: the same graph as one
    #   edge per direction (i, j) and (j, i), which the resolution parameter is calibrated to.
    n_vertices = weighted_adjacency_matrix.shape[0]
    rows, cols = np.nonzero(np.triu(weighted_adjacency_matrix))
    edges = np.column_stack([rows, cols])
    weights = weighted_adjacency_matrix[rows, cols].astype(np.float64) * np.where(rows == cols, 1.0, 2.0)

    g = ig.Graph(n_vertices, edges=edges)
    g.es["weight"] = weights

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
    return np.array(best_membership)


def cpm_leiden_clustering(
    weighted_adjacency_matrix: np.ndarray,
    resolution_parameter: float = 1.0,
    n_iterations: int = -1,
    init_membership: np.ndarray = None,
    seeds: list[int] = [100, 200],
) -> np.ndarray:
    """Perform Leiden clustering with the constant Potts model.

    Args:
        weighted_adjacency_matrix : A square weighted adjacency matrix.
        resolution_parameter: The resolution parameter for the Leiden algorithm.
        n_iterations: The number of iterations that Leiden is allowed to run. If
          n_iterations is -1, then Leiden will run until there is no longer any
          improvement in quality.
        init_membership: The initial membership assignment for the vertices.
          If specified, it will override and ignore seeds.
        seeds: Seeds with which to run Leiden. Each seed will correspond to an
          independent run of Leiden. The clustering from the run with the highest
          quality will be returned. The length of seeds is equal to the number of
          runs of Leiden that are performed.

    Returns:
        A numpy array of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.

    Notes:
        Uses the constant Potts model. See leidenalg.CPMVertexPartition for more
          details.
    """
    # Check arguments
    if (isinstance(init_membership, np.ndarray) and
        init_membership.ndim == 1 and
        init_membership.shape[0] == weighted_adjacency_matrix.shape[0]
    ):
        _, init_membership = np.unique(init_membership, return_inverse=True) # Remap to contiguous 0-based indices
        seeds = seeds[:1]  # One run, still seeded for reproducibility
        init_membership = init_membership.tolist()  # Convert to list for leidenalg
    elif init_membership is not None:
        raise ValueError(f"init_membership must be a numpy array of integers of length equal to the number of vertices.")

    # Create igraph object
    # Each pair once (upper triangle), off-diagonal weights doubled: the same graph as one
    #   edge per direction (i, j) and (j, i), which the resolution parameter is calibrated to.
    n_vertices = weighted_adjacency_matrix.shape[0]
    rows, cols = np.nonzero(np.triu(weighted_adjacency_matrix))
    edges = np.column_stack([rows, cols])
    weights = weighted_adjacency_matrix[rows, cols].astype(np.float64) * np.where(rows == cols, 1.0, 2.0)

    g = ig.Graph(n_vertices, edges=edges)
    g.es["weight"] = weights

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
    return np.array(best_membership)


def rb_leiden_clustering_gpu(
    weighted_adjacency_matrix: np.ndarray,
    resolution_parameter: float = 1.0,
    n_iterations: int = 100,
    seeds: list[int] = [100, 200],
) -> np.ndarray:
    """Perform Leiden clustering with R&B quality and a configuration null, on GPU.

    Args:
        weighted_adjacency_matrix : A square weighted adjacency matrix.
        resolution_parameter: The resolution parameter for the Leiden algorithm. A
          resolution_parameter of 1 is equivalent to using modularity as the quality
          function.
        n_iterations: The number of iterations that Leiden is allowed to run. If
          n_iterations is -1, then Leiden will run until there is no longer any
          improvement in quality.
        seeds: Seeds with which to run Leiden. Each seed will correspond to an
          independent run of Leiden. The clustering from the run with the highest
          quality will be returned. The length of seeds is equal to the number of
          runs of Leiden that are performed.

    Returns:
        A numpy array of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.

    Notes:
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
            best_membership = partition['partition'].to_numpy()
    return best_membership
    """


#################
# CC CLUSTERING #
#################
def cc_clustering(
    adjacency_matrix: np.ndarray
) -> np.ndarray:
    """Find connected components in an adjacency matrix.
    
    Args:
        adjacency_matrix: A square binary numpy array representing the adjacency matrix.

    Returns:
        A numpy array of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.
    """
    _, components = scipy.sparse.csgraph.connected_components(
        scipy.sparse.csr_matrix(adjacency_matrix), directed=False
    )
    # Number components in order of their lowest-indexed node
    _, first_idx, inverse = np.unique(components, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first_idx))[inverse].astype(int)


def densely_cc_clustering(
    adjacency_matrix: np.ndarray,
    density: float = 1.0,
    init_membership: np.ndarray = None,
    seed: int = 100
) -> np.ndarray:
    """Find densely connected components in a greedy fashion in an adjacency matrix.
    
    Args:
        adjacency_matrix: A square binary numpy array representing the adjacency matrix.
        density: The minimum density of edges within a cluster.
        init_membership: An optional numpy array of integers representing the initial membership of each node.
        seed: The random seed to use for initialization.

    Returns:
        A numpy array of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.
    """
    # Check arguments
    if not (isinstance(density, float) and (0 < density <= 1)):
        raise ValueError("Density must be a float between 0 and 1.")
    # Initialize order of nodes:
    #   If init_membership is provided, order based on membership. 
    #   If seed is 0, do not shuffle.
    N = adjacency_matrix.shape[0]
    if init_membership is not None:
        init_membership = np.asarray(init_membership)
        if init_membership.ndim != 1 or init_membership.shape[0] != N:
            raise ValueError("init_membership must be a vector with one entry per node.")
    if init_membership is not None:
        _, first_idx, inverse = np.unique(init_membership, return_index=True, return_inverse=True)
        cluster_rank = np.argsort(np.argsort(first_idx))  # Rank clusters by first occurrence
        node_order = np.argsort(cluster_rank[inverse], kind="stable")  # Order nodes by first occurrence of their membership
    elif seed == 0:
        warnings.warn("Seed set as zero. Existing node order used without shuffling", UserWarning)
        node_order = np.arange(N)
    else:
        node_order = np.random.default_rng(seed).permutation(N)
    # Cluster
    clustering = np.zeros((N,), dtype=int)
    current_cluster = 1
    count_dtype = np.result_type(adjacency_matrix.dtype, np.int64)
    for i, current_node in enumerate(node_order):
        # If already clustered, continue
        if clustering[current_node] != 0:
            continue
        # Otherwise, create new cluster
        clustering[current_node] = current_cluster
        cluster_size = 1
        num_edges = adjacency_matrix[:, current_node].astype(count_dtype)  # Edges of each node into the cluster
        # Check all remaining nodes in a single pass for clustering: edge counts only change
        #   when a node joins, so jump straight to the next node with sufficient edge density
        remaining = node_order[i + 1 :]
        start = 0
        while True:
            sufficient = np.flatnonzero(num_edges[remaining[start:]] / cluster_size >= density)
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
    return (clustering - 1)


#######################
# SPECTRAL CLUSTERING #
#######################
def spectral_clustering_k(
    similarity_matrix: np.ndarray,
    k: int = 40,
    cluster_qr: bool = False,
    seed: int | None = 100,
) -> np.ndarray:
    """Spectral clustering on a similarity matrix for a fixed number of clusters.
    
    Args:
        similarity_matrix: A square numpy array representing similarities between N points.
        k: The number of clusters to find.
        cluster_qr: Whether to use the QR method for cluster assignment.
        seed: The random seed for the eigensolver and label assignment. None is unseeded.

    Returns:
        A numpy array of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.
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
            sklearn.cluster.SpectralClustering(k, affinity="precomputed", random_state=seed)
            .fit(similarity_matrix)
            .labels_
        )
    return clustering


############################
# K-MEANS-STYLE CLUSTERING #
############################
## HELPER FUNCTIONS ##
def _initialize_anchors(
    similarity_matrix: np.ndarray,
    method: str,
    k: int,
    seed: int | None,
) -> np.ndarray:
    """Initialize anchor indices for each cluster from an NxN similarity matrix.
    
    Args:
        similarity_matrix: An NxN numpy array representing similarities between N points.
        method: The method for initializing anchors. Supported options:
            - "random": Pick k random indices as anchors.
            - "maximin": Pick the first anchor at random, then pick subsequent anchors
              iteratively by picking the point with maximum distance to the closest
              chosen anchor.
            - "kmeans++": Pick the first anchor at random, then pick subsequent anchors
              iteratively by picking points with probability proportional to the square of
              distance to the closest chosen anchor.
        k: The number of anchors/clusters to initialize.
        seed: The random seed to use for initialization.
    
    Returns:
        Anchor indices: A numpy array of shape (k,) where each element is an integer 
          representing the index of the anchor point for that cluster.
    """
    N = similarity_matrix.shape[0]
    rng = np.random.default_rng(seed)

    # Random: Pick k random indices as anchors
    if method == "random":
        return rng.choice(np.arange(N), size=k, replace=False).astype(int)  # (k,)

    # Pick at random, then use maximin or kmeans++ to pick subsequent anchors
    first = rng.integers(0, N)
    chosen = [first]
    closest = similarity_matrix[:, first].copy()  # Similarity to the closest chosen anchor
    while len(chosen) < k:
        dist = 1 - closest
        dist = np.clip(dist, 0, None)
        dist[np.array(chosen)] = 0
        # If no remaining points: Pick random remaining point
        if dist.sum() == 0:
            remaining = np.setdiff1d(np.arange(N), np.array(chosen), assume_unique=False)
            chosen.append(int(rng.choice(remaining)))
        # Maximin: Pick point with maximum distance to the closest chosen anchor
        elif method == "maximin":
            chosen.append(int(np.argmax(dist)))
        # Kmeans++: Pick point with probability proportional to the square of distance to closest chosen anchor
        else:  # kmeans++
            probs = dist**2 / (dist**2).sum()
            chosen.append(int(rng.choice(np.arange(N), p=probs)))
        np.maximum(closest, similarity_matrix[:, chosen[-1]], out=closest)
    
    # Return: k anchor points
    return np.array(chosen, dtype=int)  # (k,)

def _initialize_membership(
    similarity_matrix: np.ndarray,
    k: int,
    seed: int | None,
    method: str,
) -> np.ndarray:
    """Initialize memberships for each point from an NxN similarity matrix, by initializing k anchors 
    and assigning each point to the cluster of the nearest anchor.
    
    Args:
        similarity_matrix: An NxN numpy array representing similarities between N points.
        method: The method for initializing anchors. Supported options:
            - "random": Pick k random indices as anchors.
            - "maximin": Pick the first anchor at random, then pick subsequent anchors
              iteratively by picking the point with maximum distance to the closest
              chosen anchor.
            - "kmeans++": Pick the first anchor at random, then pick subsequent anchors
              iteratively by picking points with probability proportional to the square of
              distance to the closest chosen anchor.
        k: The number of anchors/clusters to initialize.
        seed: The random seed to use for initialization.
    
    Returns:
        Membership: A numpy array of shape (N,) where each element is an integer 
          representing the cluster that index corresponds to. All elements with the same
          value have been assigned to the same cluster.
        """
    if k is None:
        raise ValueError("k (the number of clusters) is required when no init_membership is given.")
    anchors = _initialize_anchors(
        similarity_matrix=similarity_matrix,
        method=method,
        k=k,
        seed=seed,
    )
    # Return: Membership per point, by assigning each point to the cluster of the nearest anchor
    return similarity_matrix[:, anchors].argmax(axis=1)  # (N,)

def _update_assignment_threshold(
    membership: np.ndarray,
    similarity_matrix_motif_cluster: np.ndarray,
    assignment_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign points to clusters, if new assignment improvement in similarity is greater than the threshold."""
    membership_hyp = similarity_matrix_motif_cluster.argmax(axis=1)  # (N,)
    similarity_motif_cluster_hyp = similarity_matrix_motif_cluster.max(axis=1)  # (N,)
    similarity_motif_cluster_curr = similarity_matrix_motif_cluster[
        np.arange(similarity_matrix_motif_cluster.shape[0]), membership
    ]  # (N,)
    similarity_motif_cluster_diff = similarity_motif_cluster_hyp - similarity_motif_cluster_curr
    # Update (strict > 0 at threshold 0 so exact zero-gain ties do not collapse clusters)
    should_switch = (
        similarity_motif_cluster_diff > 0
        if assignment_threshold == 0
        else similarity_motif_cluster_diff >= assignment_threshold
    )
    membership_update = np.where(
        should_switch,
        membership_hyp,
        membership,
    )  # (N,)
    similarity_motif_cluster_update = np.where(
        should_switch,
        similarity_motif_cluster_hyp,
        similarity_motif_cluster_curr,
    )  # (N,)
    return membership_update, similarity_motif_cluster_update


def _remap_membership(membership: np.ndarray) -> np.ndarray:
    """Remap cluster labels to contiguous 0-based indices."""
    _, membership_remapped = np.unique(membership, return_inverse=True)
    return membership_remapped


def _require_membership(membership: np.ndarray, algorithm: str) -> np.ndarray:
    """Raise if no run recorded a membership, as happens when every objective is NaN."""
    if len(membership) == 0:
        raise ValueError(
            f"{algorithm}: no iteration produced a finite objective (NaN similarities, "
            "or a cluster whose weights sum to zero)."
        )
    return membership


def _cluster_idxs(membership: np.ndarray) -> list[np.ndarray]:
    """Group motif indices by cluster label, ordered by label.

    Group j holds the members of label j, so that a stack of per-cluster representations
      lines up column-for-column with the labels in membership. _remap_membership() must
      have been applied first, so that labels are contiguous and 0-based.
    """
    order = np.argsort(membership, kind="stable")
    boundaries = np.flatnonzero(np.diff(membership[order])) + 1
    return np.split(order, boundaries)


class _ConvergenceTracker:
    """Tracks a clustering objective across iterations, to stop on a stall or a cycle.

    Tracks membership convergence until one of the following occurs:
      - Membership repeats 
      - Objective stops improving
      - Iteration cap is reached
      Retains the best-scoring iteration so a stopped run still returns its best state.

    Args:
        n_iterations: The number of iterations to run. -1 iterates until convergence.
        max_iterations: A hard cap on iterations, applied even when n_iterations is -1.
        tol: The minimum objective improvement that counts as progress.
        algorithm: The algorithm name, used in warning messages.
    """

    def __init__(
        self, n_iterations: int, max_iterations: int, tol: float, algorithm: str
    ) -> None:
        if not (
            isinstance(n_iterations, (int, np.integer))
            and ((n_iterations == -1) or (n_iterations >= 1))
        ):
            raise ValueError(
                "n_iterations must be -1 (iterate until convergence) or a positive integer."
            )
        if not (
            isinstance(max_iterations, (int, np.integer)) and (max_iterations >= 1)
        ):
            raise ValueError("max_iterations must be a positive integer.")
        self.cap = (
            max_iterations if n_iterations == -1 else min(n_iterations, max_iterations)
        )
        self.tol = tol
        self.algorithm = algorithm
        self.best_score = -np.inf
        self.best_membership = None
        self._previous_score = -np.inf
        self._seen = set()

    def record(self, membership: np.ndarray, score: float) -> None:
        """Retain membership if it is the best-scoring iteration seen so far."""
        if score > self.best_score:
            self.best_score = score
            self.best_membership = membership

    def should_stop(self, membership: np.ndarray, score: float) -> bool:
        """Whether to stop because membership is cycling or the objective has stalled."""
        key = membership.tobytes()
        if key in self._seen:
            warnings.warn(
                f"{self.algorithm}: membership is cycling; "
                "returning the best-scoring iteration."
            )
            return True
        if score <= self._previous_score + self.tol:
            warnings.warn(
                f"{self.algorithm}: objective stopped improving; "
                "returning the best-scoring iteration."
            )
            return True
        self._seen.add(key)
        self._previous_score = score
        return False

    def exhausted(self) -> None:
        """Warn that the run hit its iteration cap without converging."""
        warnings.warn(
            f"{self.algorithm}: did not converge within {self.cap} iterations; "
            "returning the best-scoring iteration."
        )


## K-CENTROIDS CLUSTERING ##
def k_centroids_clustering(
    motifs: np.ndarray,
    similarity_matrix: np.ndarray,
    alignment_rc_matrix: np.ndarray,
    alignment_h_matrix: np.ndarray,
    init_membership: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    k: int = None,
    init_method: str = "kmeans++",
    assignment_threshold: float = 0.1,
    n_iterations: int = -1,
    max_iterations: int = 100,
    tol: float = 1e-9,
    reference: str = "medoid",
    seeds: list[int] = [100, 200],
) -> np.ndarray:
    """K-means clustering, by taking the mean of the cluster ("centroid") as the cluster representation, 
    and assigning cluster membership to motifs by assigning the cluster with the closest centroid.
    
    Args:
        motifs: An array of motifs corresponding to the similarity matrix. (N, L, 4)
        similarity_matrix: A square numpy array representing similarities between N motifs.
        alignment_rc_matrix: A square numpy array representing reverse complement alignments between N motifs.
        alignment_h_matrix: A square numpy array representing horizontal alignments between N motifs.
        init_membership: A 1D numpy array representing the initial membership of each motif.
        weights: A 1D numpy array representing the weight of each motif.
          If not specified, all motifs will be weighted equally. 
          The length of weights must be equal to the number of motifs.
        k: The number of clusters to find. Must be specified if init_membership is not specified. 
          Otherwise, k will be set to the number of unique clusters in init_membership.
        init_method: The method for initializing cluster centroids. Supported options:
          - "random": Pick k random indices as initial centroids.
          - "kmeans++": Pick the first centroid at random, then pick subsequent centroids
            iteratively by picking points with probability proportional to the square of distance 
            to the closest chosen centroid.
          - "maximin": Pick the first centroid at random, then pick subsequent centroids iteratively 
            by picking the point with maximum distance to the closest
            chosen centroid.
        assignment_threshold: The minimum increase in similarity required for a motif to switch to
          a new cluster. If the closest centroid is not at least this much more similar, 
          then the motif will not switch clusters. Default 0.1, as in the ENCODE pipeline.
        n_iterations: The max number of iterations to run k-means, per run/seed. 
          If -1, run until convergence, bounded by max_iterations.
        max_iterations: A hard cap on the iterations run per seed, applied even when
          n_iterations is -1. Averaging motifs is lossy, so the objective is not guaranteed
          to improve monotonically and membership may cycle rather than reach a fixed
          point; this cap guarantees termination.
        tol: The minimum increase in the weighted objective that counts as progress. Once an
          iteration fails to improve on the previous one by more than tol, the run stops and
          the best-scoring iteration is returned.
        reference: Which member of a cluster provides the alignment frame used to bootstrap
          the first set of centroids, before any centroid exists to align against. See
          select_alignments().
        seeds: Seeds with which to run clustering. Each seed will correspond to an
          independent run of clustering. The clustering from the run with the highest
          quality will be returned. The length of seeds is equal to the number of
          runs of clustering that are performed.

    Returns:
        A numpy array of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.

    Notes:
        After the first iteration each motif is aligned to the centroid it is assigned to,
          rather than to one of its fellow cluster members, so that a centroid depends only
          on which motifs are in its cluster and not on their ordering, and so that the
          averaging step optimizes the same objective the assignment step evaluates.
        Clusters left empty are dropped, so a run may return fewer than k clusters.
    """
    N = similarity_matrix.shape[0]

    # Initialization: Similarity, Motif, Membership
    if (isinstance(init_membership, np.ndarray)
        and (init_membership.ndim == 1)
        and (init_membership.shape[0] == N)
        ):
        _, init_membership = np.unique(init_membership, return_inverse=True) # Remap to contiguous 0-based indices
        k = len(np.unique(init_membership))  # Set k
        seeds = [None]  # No random seed, run once
        init_method = None  # No initialization method
    elif init_membership is not None:
        raise ValueError(f"init_membership must be a numpy array of integers of length equal to the number of motifs.")

    # Weights
    if weights is None:
        weights = np.ones((N,))
    elif not (isinstance(weights, np.ndarray) and (weights.ndim == 1) and (weights.shape[0] == N)):
        raise ValueError("weights must be a numpy array of floats of length equal to the number of motifs.")

    # Run K-centroids clustering:
    global_membership = []
    global_score = -np.inf
    for seed in seeds:
        # Initialize
        if init_method is not None:
            init_membership = _initialize_membership(
                similarity_matrix=similarity_matrix,
                k=k,
                seed=seed,
                method=init_method,
            )
        # Run clustering
        membership = _remap_membership(init_membership)
        tracker = _ConvergenceTracker(n_iterations, max_iterations, tol, "k_centroids")
        # Alignment of every motif into the frame of the centroid it is assigned to. No
        #   centroid exists yet on the first iteration, so that one is bootstrapped from a
        #   member of each cluster instead.
        alignment_rc, alignment_h = None, None
        row_idxs = np.arange(N)
        for _ in range(tracker.cap):
            cluster_idxs = _cluster_idxs(membership)
            if alignment_rc is None:
                alignment_rc, alignment_h = utils_motif.select_alignments(
                    alignment_rc_matrix,
                    alignment_h_matrix,
                    cluster_idxs,
                    similarity_matrix=similarity_matrix,
                    weights=weights,
                    reference=reference,
                )
            # Compute cluster representations: Centroids
            centroids = utils_motif.average_motifs(
                motifs,
                alignment_rc,
                alignment_h,
                weights=weights,
                cluster_idxs=cluster_idxs,
            )
            # Calculate distance matrices: Motif to centroid, and centroid to motif. Both
            #   blocks come from a single computation, as each is the other transposed.
            (
                (similarity_matrix_motif_cluster, _, _),
                (_, centroid_motif_rc, centroid_motif_h),
            ) = utils_similarity.compute_similarities(
                [motifs, centroids], [(0, 1), (1, 0)]
            )  # (N, k) and (k, N)
            # Score current membership against its own centroids (weighted to match averaging)
            score = float(
                np.sum(weights * similarity_matrix_motif_cluster[row_idxs, membership])
            )
            tracker.record(membership, score)
            if tracker.should_stop(membership, score):
                break
            # Update membership with threshold
            membership_new, _ = _update_assignment_threshold(
                membership=membership,
                similarity_matrix_motif_cluster=similarity_matrix_motif_cluster,
                assignment_threshold=assignment_threshold,
            )  # (N,) (N,)
            # Check for convergence: Across steps
            if np.array_equal(membership, membership_new):
                break
            # Re-frame every motif against the centroid it has just been assigned to, so
            #   the next averaging step optimizes the objective scored above. Indexed with
            #   membership_new, whose labels still address the centroids computed above.
            alignment_rc = centroid_motif_rc[membership_new, row_idxs]
            alignment_h = centroid_motif_h[membership_new, row_idxs]
            membership = _remap_membership(membership_new)
        else:
            cluster_idxs = _cluster_idxs(membership)
            centroids = utils_motif.average_motifs(
                motifs,
                alignment_rc,
                alignment_h,
                weights=weights,
                cluster_idxs=cluster_idxs,
            )
            similarity_matrix_motif_cluster, _, _ = (
                utils_similarity.compute_similarities([motifs, centroids], [(0, 1)])[0]
            )
            final_score = float(
                np.sum(weights * similarity_matrix_motif_cluster[row_idxs, membership])
            )
            tracker.record(membership, final_score)
            tracker.exhausted()
        # Check for convergence: Across seeds
        if tracker.best_score > global_score:
            global_membership = tracker.best_membership
            global_score = tracker.best_score
    global_membership = _remap_membership(_require_membership(global_membership, "k_centroids"))
    n_clusters = len(np.unique(global_membership))
    if (k is not None) and (n_clusters < k):
        warnings.warn(
            f"k_centroids: returning {n_clusters} clusters rather than the requested {k}, "
            "as clusters left empty are dropped."
        )
    return global_membership


## K-MEDOIDS CLUSTERING ##
def _find_k_medoids(
    memberships: np.ndarray,
    similarity_matrix: np.ndarray,
) -> np.ndarray:
    """Update each cluster medoid to maximize in-cluster similarity."""
    # One-hot encode memberships: shape (N, k)
    one_hot_membership = (
        memberships[:, None] == np.arange(len(np.unique(memberships)))[None, :]
    ).astype(float)  # (N, k)
    # cluster_sums[i, c] = sum of similarity to all points in cluster c
    cluster_sums = similarity_matrix @ one_hot_membership  # (N, k)
    # Mask out points not belonging to each cluster
    cluster_sums[~one_hot_membership.astype(bool)] = -np.inf
    # Medoid: argmax per cluster
    medoids = cluster_sums.argmax(axis=0)  # (k,)
    return medoids.astype(int)


def k_medoids_clustering(
    similarity_matrix: np.ndarray,
    init_membership: np.ndarray | None = None,
    k: int = None,
    init_method: str = "kmeans++",
    assignment_threshold: float = 0.1,
    n_iterations: int = -1,
    max_iterations: int = 100,
    tol: float = 1e-9,
    seeds: list[int] = [100, 200],
) -> np.ndarray:
    """K-medoids clustering, by taking the motif with the closest similarity to all other motifs 
    in the cluster as the cluster representation ("medoid"), and assigning cluster membership 
    to motifs by assigning the cluster with the closest medoid.
    
    Args:
        similarity_matrix: A np.ndarray similarity matrix of shape (N, N)
        init_membership: A np.ndarray of integers representing the initial, starting membership of each node.
        k: The number of clusters to find. Must be specified if init_membership is not specified. 
          Otherwise, k will be set to the number of unique clusters in init_membership.
        init_method: The method for initializing cluster centroids. Supported options:
          - "random": Pick k random indices as initial centroids.
          - "kmeans++": Pick the first centroid at random, then pick subsequent centroids
            iteratively by picking points with probability proportional to the square of distance 
            to the closest chosen centroid.
          - "maximin": Pick the first centroid at random, then pick subsequent centroids iteratively 
            by picking the point with maximum distance to the closest
            chosen centroid.
        assignment_threshold: The minimum increase in similarity required for a motif to switch to
          a new cluster. If the closest centroid is not at least this much more similar, 
          then the motif will not switch clusters. Default 0.1, as in the ENCODE pipeline.
        n_iterations: The max number of iterations to run k-means, per run/seed. 
          If -1, run until convergence, bounded by max_iterations.
        max_iterations: A hard cap on the iterations run per seed, applied even when
          n_iterations is -1, which guarantees termination if the objective stops
          improving or membership begins to cycle.
        tol: The minimum increase in the objective that counts as progress. Once an
          iteration fails to improve on the previous one by more than tol, the run
          stops and the best-scoring iteration is returned.
        seeds: Seeds with which to run clustering. Each seed will correspond to an
          independent run of clustering. The clustering from the run with the highest
          quality will be returned. The length of seeds is equal to the number of
          runs of clustering that are performed.

    Returns:
        A numpy array of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.
    """
    # Initialization: Membership
    N = similarity_matrix.shape[0]
    if (isinstance(init_membership, np.ndarray)
        and (init_membership.ndim == 1)
        and (init_membership.shape[0] == N)
        ):
        _, init_membership = np.unique(init_membership, return_inverse=True) # Remap to contiguous 0-based indices
        k = len(np.unique(init_membership))  # Set k
        seeds = [None]  # No random seed, run once
        init_method = None  # No initialization method
    elif init_membership is not None:
        raise ValueError(f"init_membership must be a numpy array of integers of length equal to the number of motifs.")

    # Run K-medoids clustering:
    global_membership = []
    global_score = -np.inf
    for seed in seeds:
        # Initialize: 
        if init_method is not None:
            init_membership = _initialize_membership(
                similarity_matrix=similarity_matrix,
                k=k,
                seed=seed,
                method=init_method,
            )

        # Run clustering
        membership = _remap_membership(init_membership)
        tracker = _ConvergenceTracker(n_iterations, max_iterations, tol, "k_medoids")
        for _ in range(tracker.cap):
            # Compute cluster representations: Medoids
            medoids = _find_k_medoids(
                memberships=membership,
                similarity_matrix=similarity_matrix,
            )
            # Calculate distance matrix: Motif to clusters
            similarity_matrix_motif_cluster = similarity_matrix[:, medoids]  # (N, k)
            # Update membership, distance, and score, with threshold
            membership_new, similarity_motif_cluster = _update_assignment_threshold(
                membership=membership,
                similarity_matrix_motif_cluster=similarity_matrix_motif_cluster,
                assignment_threshold=assignment_threshold,
            )  # (N,) (N,)
            score = float(similarity_motif_cluster.sum())
            tracker.record(membership_new, score)
            # Check for convergence: Across steps
            if np.array_equal(membership, membership_new):
                break
            membership_next = _remap_membership(membership_new)
            if tracker.should_stop(membership_next, score):
                break
            membership = membership_next
        else:
            tracker.exhausted()
        # Check for convergence: Across seeds
        if tracker.best_score > global_score:
            global_membership = tracker.best_membership
            global_score = tracker.best_score

    return _remap_membership(_require_membership(global_membership, "k_medoids"))


## K-MEAN DISTANCE CLUSTERING ##
def _calculate_k_mean_distance(
    memberships: np.ndarray,
    similarity_matrix: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Caclulate mean distance from each point in each cluster, weighted by the weights of each point."""
    N = similarity_matrix.shape[0]
    k = len(np.unique(memberships))
    # One-hot encode memberships:
    one_hot_membership = (
        memberships[:, None] == np.arange(k)[None, :]
    ).astype(float)  # (N, k)
    weighted_membership = one_hot_membership * weights[:, None]  # (N, k)
    # Calculate weighted mean distance
    weight_sums = weighted_membership.sum(axis=0)  # (k,)
    k_mean_distance = (similarity_matrix @ weighted_membership) / weight_sums  # (N, k)
    return k_mean_distance.astype(float)  # (N, k)


def k_mean_distance_clustering(
    similarity_matrix: np.ndarray,
    init_membership: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    k: int = None,
    init_method: str = "kmeans++",
    assignment_threshold: float = 0.1,
    n_iterations: int = -1,
    max_iterations: int = 100,
    tol: float = 1e-9,
    seeds: list[int] = [100, 200],
) -> np.ndarray:
    """K-means clustering, by taking the mean distance across all motifs in the cluster as the 
    representative distance to each cluster ("mean distance"), and assigning cluster membership
    to motifs by assigning the cluster with the closest mean distance.
    
    Args:
        similarity_matrix: A square, symmetric similarity matrix.
        init_membership: A np.ndarray of integers representing the initial, starting membership of each node.
        weights: A np.ndarray of floats representing the weight of each motif.
          If not specified, all motifs will be weighted equally. 
          The length of weights must be equal to the number of motifs.
        k: The number of clusters to find. Must be specified if init_membership is not specified. 
          Otherwise, k will be set to the number of unique clusters in init_membership.
        init_method: The method for initializing cluster centroids. Supported options:
          - "random": Pick k random indices as initial centroids.
          - "kmeans++": Pick the first centroid at random, then pick subsequent centroids
            iteratively by picking points with probability proportional to the square of distance 
            to the closest chosen centroid.
          - "maximin": Pick the first centroid at random, then pick subsequent centroids iteratively 
            by picking the point with maximum distance to the closest
            chosen centroid.
        assignment_threshold: The minimum increase in similarity required for a motif to switch to
          a new cluster. If the closest centroid is not at least this much more similar, 
          then the motif will not switch clusters. Default 0.1, as in the ENCODE pipeline.
        n_iterations: The max number of iterations to run k-means, per run/seed. 
          If -1, run until convergence, bounded by max_iterations.
        max_iterations: A hard cap on the iterations run per seed, applied even when
          n_iterations is -1, which guarantees termination if the objective stops
          improving or membership begins to cycle.
        tol: The minimum increase in the objective that counts as progress. Once an
          iteration fails to improve on the previous one by more than tol, the run
          stops and the best-scoring iteration is returned.
        seeds: Seeds with which to run clustering. Each seed will correspond to an
          independent run of clustering. The clustering from the run with the highest
          quality will be returned. The length of seeds is equal to the number of
          runs of clustering that are performed.

    Returns:
        A numpy array of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.
    """
    # Initialization: Membership
    N = similarity_matrix.shape[0]
    if (isinstance(init_membership, np.ndarray)
        and (init_membership.ndim == 1)
        and (init_membership.shape[0] == N)
        ):
        _, init_membership = np.unique(init_membership, return_inverse=True) # Remap to contiguous 0-based indices
        k = len(np.unique(init_membership))  # Set k
        seeds = [None]  # No random seed, run once
        init_method = None  # No initialization method
    elif init_membership is not None:
        raise ValueError(f"init_membership must be a numpy array of integers of length equal to the number of motifs.")

    # Weights
    if weights is None:
        weights = np.ones((N,))
    elif not (isinstance(weights, np.ndarray) and (weights.ndim == 1) and (weights.shape[0] == N)):
        raise ValueError("weights must be a numpy array of floats of length equal to the number of motifs.")

    # Run K-mean distance clustering:
    global_membership = []
    global_score = -np.inf
    for seed in seeds:
        # Initialize
        if init_method is not None:
            init_membership = _initialize_membership(
                similarity_matrix=similarity_matrix,
                k=k,
                seed=seed,
                method=init_method,
            )

        # Run clustering
        membership = _remap_membership(init_membership)
        tracker = _ConvergenceTracker(n_iterations, max_iterations, tol, "k_mean_distance")
        row_idxs = np.arange(N)
        for _ in range(tracker.cap):
            # Calculate distance matrix: Motif to clusters
            similarity_matrix_motif_cluster = _calculate_k_mean_distance(
                memberships=membership,
                similarity_matrix=similarity_matrix,
                weights=weights,
            )  # (N, k)
            score = float(
                np.sum(weights * similarity_matrix_motif_cluster[row_idxs, membership])
            )
            tracker.record(membership, score)
            if tracker.should_stop(membership, score):
                break
            # Update membership with threshold
            membership_new, _ = _update_assignment_threshold(
                membership=membership,
                similarity_matrix_motif_cluster=similarity_matrix_motif_cluster,
                assignment_threshold=assignment_threshold,
            )  # (N,) (N,)
            # Check for convergence: Across steps
            if np.array_equal(membership, membership_new):
                break
            membership = _remap_membership(membership_new)
        else:
            similarity_matrix_motif_cluster = _calculate_k_mean_distance(
                memberships=membership,
                similarity_matrix=similarity_matrix,
                weights=weights,
            )
            final_score = float(
                np.sum(weights * similarity_matrix_motif_cluster[row_idxs, membership])
            )
            tracker.record(membership, final_score)
            tracker.exhausted()
        # Check for convergence: Across seeds
        if tracker.best_score > global_score:
            global_membership = tracker.best_membership
            global_score = tracker.best_score

    return _remap_membership(_require_membership(global_membership, "k_mean_distance"))


## K-MEDIAN DISTANCE CLUSTERING ##
def _calculate_k_median_distance(
    memberships: np.ndarray,
    similarity_matrix: np.ndarray,
) -> np.ndarray:
    """Caclulate median distance from each point in each cluster."""
    N = similarity_matrix.shape[0]
    k = len(np.unique(memberships))
    k_median_distance = np.zeros((N, k))  # (N, k)
    for c in range(k):
        cluster_idxs = np.where(memberships == c)[0]
        if len(cluster_idxs) == 0:
            k_median_distance[:, c] = 0
        else:
            k_median_distance[:, c] = np.median(similarity_matrix[:, cluster_idxs], axis=1)
    return k_median_distance.astype(float)  # (N, k)


def k_median_distance_clustering(
    similarity_matrix: np.ndarray,
    init_membership: np.ndarray | None = None,
    k: int = None,
    init_method: str = "kmeans++",
    assignment_threshold: float = 0.1,
    n_iterations: int = -1,
    max_iterations: int = 100,
    tol: float = 1e-9,
    seeds: list[int] = [100, 200],
) -> np.ndarray:
    """K-medoid clustering, by taking the median distance across all motifs in the cluster as the 
    representative distance to each cluster ("median distance"), and assigning cluster membership
    to motifs by assigning the cluster with the closest median distance.
    
    Args:
        similarity_matrix: A square, symmetric similarity matrix.
        init_membership: A np.ndarray of integers representing the initial, starting membership of each node.
        k: The number of clusters to find. Must be specified if init_membership is not specified. 
          Otherwise, k will be set to the number of unique clusters in init_membership.
        init_method: The method for initializing cluster centroids. Supported options:
          - "random": Pick k random indices as initial centroids.
          - "kmeans++": Pick the first centroid at random, then pick subsequent centroids
            iteratively by picking points with probability proportional to the square of distance 
            to the closest chosen centroid.
          - "maximin": Pick the first centroid at random, then pick subsequent centroids iteratively 
            by picking the point with maximum distance to the closest
            chosen centroid.
        assignment_threshold: The minimum increase in similarity required for a motif to switch to
          a new cluster. If the closest centroid is not at least this much more similar, 
          then the motif will not switch clusters. Default 0.1, as in the ENCODE pipeline.
        n_iterations: The max number of iterations to run k-means, per run/seed. 
          If -1, run until convergence, bounded by max_iterations.
        max_iterations: A hard cap on the iterations run per seed, applied even when
          n_iterations is -1, which guarantees termination if the objective stops
          improving or membership begins to cycle.
        tol: The minimum increase in the objective that counts as progress. Once an
          iteration fails to improve on the previous one by more than tol, the run
          stops and the best-scoring iteration is returned.
        seeds: Seeds with which to run clustering. Each seed will correspond to an
          independent run of clustering. The clustering from the run with the highest
          quality will be returned. The length of seeds is equal to the number of
          runs of clustering that are performed.

    Returns:
        A numpy array of integers where each element represents the cluster that index
          corresponds to. All elements with the same value have been assigned to the
          same cluster.
    """
    # Initialize: Membership
    N = similarity_matrix.shape[0]
    if (isinstance(init_membership, np.ndarray)
        and (init_membership.ndim == 1)
        and (init_membership.shape[0] == N)
        ):
        _, init_membership = np.unique(init_membership, return_inverse=True) # Remap to contiguous 0-based indices
        k = len(np.unique(init_membership))  # Set k
        seeds = [None]  # No random seed, run once
        init_method = None  # No initialization method
    elif init_membership is not None:
        raise ValueError(f"init_membership must be a numpy array of integers of length equal to the number of motifs.")

    # Run K-median distance clustering:
    global_membership = []
    global_score = -np.inf
    for seed in seeds:
        # Initialize
        if init_method is not None:
            init_membership = _initialize_membership(
                similarity_matrix=similarity_matrix,
                k=k,
                seed=seed,
                method=init_method,
            )
        
        # Run clustering
        membership = _remap_membership(init_membership)
        tracker = _ConvergenceTracker(n_iterations, max_iterations, tol, "k_median_distance")
        row_idxs = np.arange(N)
        for _ in range(tracker.cap):
            # Calculate distance matrix: Motif to clusters
            similarity_matrix_motif_cluster = _calculate_k_median_distance(
                memberships=membership,
                similarity_matrix=similarity_matrix,
            )  # (N, k)
            score = float(similarity_matrix_motif_cluster[row_idxs, membership].sum())
            tracker.record(membership, score)
            if tracker.should_stop(membership, score):
                break
            # Update membership with threshold
            membership_new, _ = _update_assignment_threshold(
                membership=membership,
                similarity_matrix_motif_cluster=similarity_matrix_motif_cluster,
                assignment_threshold=assignment_threshold,
            )  # (N,) (N,)
            # Check for convergence: Across steps
            if np.array_equal(membership, membership_new):
                break
            membership = _remap_membership(membership_new)
        else:
            similarity_matrix_motif_cluster = _calculate_k_median_distance(
                memberships=membership,
                similarity_matrix=similarity_matrix,
            )
            final_score = float(
                similarity_matrix_motif_cluster[row_idxs, membership].sum()
            )
            tracker.record(membership, final_score)
            tracker.exhausted()
        # Check for convergence: Across seeds
        if tracker.best_score > global_score:
            global_membership = tracker.best_membership
            global_score = tracker.best_score

    return _remap_membership(_require_membership(global_membership, "k_median_distance"))
