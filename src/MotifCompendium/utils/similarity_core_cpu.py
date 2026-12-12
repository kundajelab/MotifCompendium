# DEVELOPED BY SALIL DESHPANDE

import numpy as np

import MotifCompendium.utils.config as utils_config


####################
# PUBLIC FUNCTIONS #
####################
def compute_similarity_and_align(
    motifsA: np.ndarray, motifsB: np.ndarray, float32: bool | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes similarity and alignment taking into account reverse complements.

    float32: compute in float32 rather than float64. None reads utils_config.get_float32();
      worker processes are passed the caller's setting explicitly.
    """
    if float32 is None:
        float32 = utils_config.get_float32()
    dtype = np.float32 if float32 else np.float64
    # Normalize motifs
    motifsA_normalized = _normalize_mtx(np.asarray(motifsA, dtype=dtype))
    motifsB_normalized = _normalize_mtx(np.asarray(motifsB, dtype=dtype))
    badA = ~np.all(np.isfinite(motifsA_normalized), axis=(1, 2))
    badB = ~np.all(np.isfinite(motifsB_normalized), axis=(1, 2))
    # Forward similarity
    sim_1, sim_1_alignment = _compute_similarity(
        motifsA_normalized, motifsB_normalized
    )  # skew-symmetric alignment
    # Reverse complement
    motifsB_normalized_revcomp = _reverse_complement(motifsB_normalized)
    del motifsB_normalized  # Free up memory
    # Backward similarity
    sim_2, sim_2_alignment = _compute_similarity(
        motifsA_normalized, motifsB_normalized_revcomp
    )  # symmetric alignment
    # Pick best similarity
    sim, alignment_rc, alignment_h = _get_alignment_over_rc(
        sim_1, sim_1_alignment, sim_2, sim_2_alignment
    )
    # Propagate NaN for non-finite motifs instead of leaving -inf
    if badA.any() or badB.any():
        bad = badA[:, None] | badB[None, :]
        sim = np.where(bad, np.nan, sim)
        alignment_rc = np.where(bad, False, alignment_rc)
        alignment_h = np.where(bad, 0, alignment_h)
    # Guarantee similarity properties
    alignment_h[sim == 0] = (
        0  # When 0 similarity, set alignment to 0 for alignment symmetry properties
    )
    # Return
    return (
        sim.astype(np.single),
        alignment_rc.astype(np.bool_),
        alignment_h.astype(np.short),
    )


#####################
# PRIVATE FUNCTIONS #
#####################
def _normalize_mtx(X):
    """L2 normalizes each motif. An all-zero motif stays zero, so its similarities are 0."""
    norm = np.linalg.norm(X, axis=(1, 2), keepdims=True)
    norm[norm == 0] = 1
    return X / norm


def _compute_similarity(motif_set_1, motif_set_2):
    """Computes similarity and alignment for two sets of motifs.

    For each shift h in [-(L-1), L-1], sim_h[n, m] = sum_p motif_set_1[n, p+h] . motif_set_2[m, p]
      over the positions where both overlap, as one matmul per shift. A running max keeps the
      best shift, so only (N, M) arrays are held.
    On ties, the first maximum in shift order is kept: the smallest h, or the largest h when
      N < M (as the former kernel, which computed that case transposed).
    """
    # Get shapes
    N, L, K = motif_set_1.shape
    M, L2, K2 = motif_set_2.shape
    assert L == L2
    assert K == K2
    # Contiguous copies: a reverse-complemented view has negative strides, which numpy keeps
    #   through the window reshape and then multiplies without BLAS, roughly 10x slower
    motif_set_1 = np.ascontiguousarray(motif_set_1)
    motif_set_2 = np.ascontiguousarray(motif_set_2)
    shifts = range(-(L - 1), L)
    if N < M:
        shifts = reversed(shifts)
    best_similarity = np.full((N, M), -np.inf, dtype=motif_set_1.dtype)
    best_alignments = np.zeros((N, M), dtype=np.int16)
    for h in shifts:
        width = (L - abs(h)) * K  # Explicit: reshape(-1) fails on an empty stack
        window_1 = motif_set_1[:, max(h, 0) : L + min(h, 0), :].reshape(N, width)
        window_2 = motif_set_2[:, max(-h, 0) : L - max(h, 0), :].reshape(M, width)
        sim_h = window_1 @ window_2.T  # (N, M)
        improved = sim_h > best_similarity
        np.copyto(best_similarity, sim_h, where=improved)
        np.copyto(best_alignments, h, where=improved)
        del window_1, window_2, sim_h, improved  # Free up memory
    return best_similarity, best_alignments  # (N, M), (N, M)


def _reverse_complement(motifs):
    """Computes the reverse complement of a (N, L, K) motif stack."""
    return motifs[:, ::-1, ::-1]


def _get_alignment_over_rc(sim_1, sim_1_alignment, sim_2, sim_2_alignment):
    """Picks the better of the forward and reverse complement alignments.

    Ties go to the forward strand, as on the GPU. Similarities are clipped at 1, which
      float32 rounding can exceed.
    """
    alignment_rc = sim_2 > sim_1
    sim = np.where(alignment_rc, sim_2, sim_1)
    np.minimum(sim, 1, out=sim)
    alignment_h = np.where(alignment_rc, sim_2_alignment, sim_1_alignment)
    return sim, alignment_rc, alignment_h
