import warnings

import numpy as np

import MotifCompendium.utils.motif as utils_motif
import MotifCompendium.utils.similarity as utils_similarity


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
    # Update
    membership_update = np.where(
        similarity_motif_cluster_diff >= assignment_threshold,
        membership_hyp,
        membership,
    )  # (N,)
    similarity_motif_cluster_update = np.where(
        similarity_motif_cluster_diff >= assignment_threshold,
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
        An (N, ) int array where each element represents the cluster that index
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
            # Update membership, distance, and score, with threshold
            membership_new, similarity_motif_cluster = _update_assignment_threshold(
                membership=membership,
                similarity_matrix_motif_cluster=similarity_matrix_motif_cluster,
                assignment_threshold=assignment_threshold,
            )  # (N,) (N,)
            # Score the objective the assignment step just evaluated. Weighted, to match
            #   the weighted averaging that produces the centroids.
            score = float(np.sum(weights * similarity_motif_cluster))
            tracker.record(membership_new, score)
            # Check for convergence: Across steps
            if np.array_equal(membership, membership_new):
                break
            membership_next = _remap_membership(membership_new)
            if tracker.should_stop(membership_next, score):
                break
            # Re-frame every motif against the centroid it has just been assigned to, so
            #   the next averaging step optimizes the objective scored above. Indexed with
            #   membership_new, whose labels still address the centroids computed above.
            alignment_rc = centroid_motif_rc[membership_new, np.arange(N)]
            alignment_h = centroid_motif_h[membership_new, np.arange(N)]
            membership = membership_next
        else:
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
    return np.asarray(global_membership)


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
        An (N, ) int array where each element represents the cluster that index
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

    return _remap_membership(
        _require_membership(global_membership, "k_medoids")
    )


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
        An (N, ) int array where each element represents the cluster that index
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
        for _ in range(tracker.cap):
            # Calculate distance matrix: Motif to clusters
            similarity_matrix_motif_cluster = _calculate_k_mean_distance(
                memberships=membership,
                similarity_matrix=similarity_matrix,
                weights=weights,
            )  # (N, k)
            # Update membership, distance, and score, with threshold
            membership_new, similarity_motif_cluster = _update_assignment_threshold(
                membership=membership,
                similarity_matrix_motif_cluster=similarity_matrix_motif_cluster,
                assignment_threshold=assignment_threshold,
            )  # (N,) (N,)
            score = float(np.sum(weights * similarity_motif_cluster))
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

    return _remap_membership(
        _require_membership(global_membership, "k_mean_distance")
    )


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
        An (N, ) int array where each element represents the cluster that index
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
        for _ in range(tracker.cap):
            # Calculate distance matrix: Motif to clusters
            similarity_matrix_motif_cluster = _calculate_k_median_distance(
                memberships=membership,
                similarity_matrix=similarity_matrix,
            )  # (N, k)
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

    return _remap_membership(
        _require_membership(global_membership, "k_median_distance")
    )
