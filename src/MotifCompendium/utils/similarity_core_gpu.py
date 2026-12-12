# DEVELOPED BY SALIL DESHPANDE

import cupy as cp
import numpy as np

import MotifCompendium.utils.config as utils_config


####################
# PUBLIC FUNCTIONS #
####################
def compute_similarity_and_align(
    motifsA: np.ndarray, motifsB: np.ndarray, float32: bool | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes similarity and alignment taking into account reverse complements.

    float32: compute in float32 rather than float64. None reads utils_config.get_float32().
    """
    if float32 is None:
        float32 = utils_config.get_float32()
    dtype = cp.float32 if float32 else cp.float64
    # Move to GPU
    motifsA_cp = cp.asarray(motifsA, dtype=dtype)
    motifsB_cp = cp.asarray(motifsB, dtype=dtype)
    # Normalize motifs (an all-zero motif stays zero, so its similarities are 0, not NaN)
    motifsA_norm = cp.linalg.norm(motifsA_cp, axis=(1, 2), keepdims=True)
    motifsA_norm[motifsA_norm == 0] = 1
    motifsB_norm = cp.linalg.norm(motifsB_cp, axis=(1, 2), keepdims=True)
    motifsB_norm[motifsB_norm == 0] = 1
    motifsA_normalized = motifsA_cp / motifsA_norm
    motifsB_normalized = motifsB_cp / motifsB_norm
    badA = ~cp.all(cp.isfinite(motifsA_normalized), axis=(1, 2))
    badB = ~cp.all(cp.isfinite(motifsB_normalized), axis=(1, 2))
    del motifsA_cp, motifsB_cp, motifsA_norm, motifsB_norm  # Free up memory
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
    del motifsA_normalized, motifsB_normalized_revcomp  # Free up memory
    # Pick best similarity (ties go to the forward strand, as on the CPU)
    sim_12 = cp.stack([sim_1, sim_2])
    sim = cp.max(sim_12, axis=0)
    cp.minimum(sim, 1, out=sim)  # Cosine similarity: rounding (float32) can exceed 1
    alignment_rc = cp.argmax(sim_12, axis=0)
    alignment_h = cp.where(alignment_rc == 0, sim_1_alignment, sim_2_alignment)
    # Propagate NaN for non-finite motifs instead of leaving -inf
    if bool(badA.any()) or bool(badB.any()):
        bad = badA[:, None] | badB[None, :]
        sim = cp.where(bad, cp.nan, sim)
        alignment_rc = cp.where(bad, 0, alignment_rc)
        alignment_h = cp.where(bad, 0, alignment_h)
    # Guarantee similarity properties
    alignment_h[sim == 0] = (
        0  # When 0 similarity, set alignment to 0 for alignment symmetry properties
    )
    # Return
    return (
        sim.get().astype(np.single),
        alignment_rc.get().astype(np.bool_),
        alignment_h.get().astype(np.short),
    )


####################
# GLOBAL VARIABLES #
####################
_SHIFT_GROUP_BYTES = 2**30  # GPU memory for all shifts in one matmul


#####################
# PRIVATE FUNCTIONS #
#####################
def _reverse_complement(motifs):
    """Computes the reverse complement of a (N, L, K) motif stack."""
    return motifs[:, ::-1, ::-1]


def _shift_group_size(N, M, L, K, itemsize):
    """Shifts per matmul: all 2L-1 when they fit in _SHIFT_GROUP_BYTES (one (N, M) result,
    its reduction and one (M, L, K) window per shift), else 1. Kernel launches dominate small
    GPU stacks; partial groups were slower than either (TITAN V, L=30: all shifts win up to
    N=M=1000, one shift from N=M=2000)."""
    if N == 0 or M == 0:
        return 1
    all_shifts = 2 * L - 1
    per_shift = itemsize * (N * M * 2 + M * L * K)
    return all_shifts if per_shift * all_shifts <= _SHIFT_GROUP_BYTES else 1


def _compute_similarity(motif_set_1, motif_set_2):
    """Computes similarity and alignment for two sets of motifs.

    For each shift h in [-(L-1), L-1], sim_h[n, m] = sum_p motif_set_1[n, p+h] . motif_set_2[m, p]
      over the positions where both overlap. Small stacks compute all shifts in one matmul of
      zero-padded windows; larger ones one shift at a time, with a running max, so that only
      (N, M) arrays are held.
    On ties, the first maximum in shift order is kept: the smallest h, or the largest h when
      N < M (as the former kernel, which computed that case transposed).
    """
    # Get shapes
    N, L, K = motif_set_1.shape
    M, L2, K2 = motif_set_2.shape
    assert L == L2
    assert K == K2
    motif_set_1 = cp.ascontiguousarray(motif_set_1)
    motif_set_2 = cp.ascontiguousarray(motif_set_2)
    shifts = range(-(L - 1), L)
    if N < M:
        shifts = reversed(shifts)
    shifts = list(shifts)
    best_similarity = cp.full((N, M), -cp.inf, dtype=motif_set_1.dtype)
    best_alignments = cp.zeros((N, M), dtype=cp.int16)
    group = _shift_group_size(N, M, L, K, motif_set_1.dtype.itemsize)
    if group > 1:
        # Several shifts per matmul, as kernel launches dominate small stacks. The window of
        #   motif_set_2 for shift h, over motif_set_1's L positions, is positions
        #   L-1-h ... 2L-2-h of motif_set_2 zero padded by L-1 on both sides.
        padded = cp.zeros((M, 3 * L - 2, K), dtype=motif_set_2.dtype)
        padded[:, L - 1 : 2 * L - 1] = motif_set_2
        flat_1 = motif_set_1.reshape(N, L * K)
        positions = cp.arange(L)
        for start in range(0, len(shifts), group):
            hs = shifts[start : start + group]
            window_starts = cp.asarray([L - 1 - h for h in hs])
            windows = padded[
                :, window_starts[:, None] + positions[None, :], :
            ]  # (M, G, L, K)
            sims = (flat_1 @ windows.reshape(M * len(hs), L * K).T).reshape(
                N, M, len(hs)
            )
            group_best = sims.max(axis=2)  # First maximum in shift order, as below
            group_h = cp.asarray(hs, dtype=cp.int16)[sims.argmax(axis=2)]
            improved = group_best > best_similarity
            cp.copyto(best_similarity, group_best, where=improved)
            cp.copyto(best_alignments, group_h, where=improved)
            del windows, sims, group_best, group_h, improved  # Free up memory
        return best_similarity, best_alignments  # (N, M), (N, M)
    for h in shifts:
        width = (L - abs(h)) * K  # Explicit: reshape(-1) fails on an empty stack
        window_1 = motif_set_1[:, max(h, 0) : L + min(h, 0), :].reshape(N, width)
        window_2 = motif_set_2[:, max(-h, 0) : L - max(h, 0), :].reshape(M, width)
        sim_h = window_1 @ window_2.T  # (N, M)
        improved = sim_h > best_similarity
        cp.copyto(best_similarity, sim_h, where=improved)
        cp.copyto(
            best_alignments, h, where=improved
        )  # No boolean indexing: it syncs the GPU
        del window_1, window_2, sim_h, improved  # Free up memory
    return best_similarity, best_alignments  # (N, M), (N, M)
