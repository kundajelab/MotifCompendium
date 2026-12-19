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
    # Get array module + prepare motifs
    xp = _get_array_module()
    if float32 is None:
        float32 = utils_config.get_float32()
    dtype = xp.float32 if float32 else xp.float64
    motifsA_xp = xp.asarray(motifsA, dtype=dtype)
    motifsB_xp = xp.asarray(motifsB, dtype=dtype)
    # L2 Normalize motifs (an all-zero motif stays zero, so its similarities are 0, not NaN)
    motifsA_norm = xp.linalg.norm(motifsA_xp, axis=(1, 2), keepdims=True)
    motifsA_norm[motifsA_norm == 0] = 1
    motifsB_norm = xp.linalg.norm(motifsB_xp, axis=(1, 2), keepdims=True)
    motifsB_norm[motifsB_norm == 0] = 1
    motifsA_normalized = motifsA_xp / motifsA_norm
    motifsB_normalized = motifsB_xp / motifsB_norm
    badA = ~xp.all(xp.isfinite(motifsA_normalized), axis=(1, 2))
    badB = ~xp.all(xp.isfinite(motifsB_normalized), axis=(1, 2))
    del motifsA_xp, motifsB_xp  # Free up memory
    # Forward similarity
    sim_1, sim_1_alignment = _compute_similarity(
        motifsA_normalized, motifsB_normalized, xp
    )  # skew-symmetric alignment
    # Reverse complement
    motifsB_normalized_revcomp = _reverse_complement(motifsB_normalized)
    del motifsB_normalized  # Free up memory
    # Backward similarity
    sim_2, sim_2_alignment = _compute_similarity(
        motifsA_normalized, motifsB_normalized_revcomp, xp
    )  # symmetric alignment
    # Pick best similarity
    sim_12 = xp.stack([sim_1, sim_2])
    sim = xp.max(sim_12, axis=0)
    xp.minimum(sim, 1, out=sim)  # Cosine similarity: rounding (float32) can exceed 1
    alignment_rc = xp.argmax(sim_12, axis=0)
    alignment_h = xp.where(alignment_rc == 0, sim_1_alignment, sim_2_alignment)
    # Propagate NaN for non-finite motifs instead of leaving -inf
    if bool(badA.any()) or bool(badB.any()):
        bad = badA[:, None] | badB[None, :]
        sim = xp.where(bad, xp.nan, sim)
        alignment_rc = xp.where(bad, 0, alignment_rc)
        alignment_h = xp.where(bad, 0, alignment_h)
    # Guarantee similarity properties
    alignment_h[sim == 0] = (
        0  # When 0 similarity, set alignment to 0 for alignment symmetry properties
    )
    # Return
    if utils_config.get_use_gpu():
        sim = sim.get()
        alignment_rc = alignment_rc.get()
        alignment_h = alignment_h.get()
    return (
        sim.astype(np.single),
        alignment_rc.astype(np.bool_),
        alignment_h.astype(np.short),
    )


####################
# GLOBAL VARIABLES #
####################
_CUPY_IMPORT = None


def _get_array_module():
    if utils_config.get_use_gpu():
        global _CUPY_IMPORT
        if _CUPY_IMPORT is None:
            import cupy as cp

            _CUPY_IMPORT = cp
        return _CUPY_IMPORT
    return np


#####################
# PRIVATE FUNCTIONS #
#####################
def _reverse_complement(motifs):
    """Computes the reverse complement of a (N, L, K) motif stack."""
    return motifs[:, ::-1, ::-1]


def _compute_similarity(motif_set_1, motif_set_2, xp):
    """Computes similarity and alignment for two sets of motifs.

    For each shift h in [-(L-1), L-1], sim_h[n, m] = sum_p motif_set_1[n, p+h] . motif_set_2[m, p]
      over the positions where both overlap, as one matmul per shift. A running max keeps the
      best shift, so only (N, M) arrays are held, rather than one (M, 2L-1, N) array per channel.
    On ties, the first maximum in shift order is kept: the smallest h, or the largest h when
      N < M (the former code computed that case transposed, where its argmax picked the
      largest h).
    """
    # Get shapes
    N, L, K = motif_set_1.shape
    M, L2, K2 = motif_set_2.shape
    assert L == L2
    assert K == K2
    # Contiguous copies: a reverse-complemented view has negative strides, which numpy keeps
    #   through the window reshape and then multiplies without BLAS, roughly 10x slower
    motif_set_1 = xp.ascontiguousarray(motif_set_1)
    motif_set_2 = xp.ascontiguousarray(motif_set_2)
    shifts = range(-(L - 1), L)
    if N < M:
        shifts = reversed(shifts)
    best_similarity = xp.full((N, M), -xp.inf, dtype=motif_set_1.dtype)
    best_alignments = xp.zeros((N, M), dtype=xp.int16)
    shifts = list(shifts)
    group = _shift_group_size(N, M, L, K, motif_set_1.dtype.itemsize, xp)
    if group > 1:
        # GPU, small stacks: several shifts per matmul, as kernel launches dominate there. The
        #   window of motif_set_2 for shift h, over motif_set_1's L positions, is positions
        #   L-1-h ... 2L-2-h of motif_set_2 zero padded by L-1 on both sides.
        padded = xp.zeros((M, 3 * L - 2, K), dtype=motif_set_2.dtype)
        padded[:, L - 1 : 2 * L - 1] = motif_set_2
        flat_1 = motif_set_1.reshape(N, L * K)
        positions = xp.arange(L)
        for start in range(0, len(shifts), group):
            hs = shifts[start : start + group]
            window_starts = xp.asarray([L - 1 - h for h in hs])
            windows = padded[:, window_starts[:, None] + positions[None, :], :]  # (M, G, L, K)
            sims = (flat_1 @ windows.reshape(M * len(hs), L * K).T).reshape(N, M, len(hs))
            group_best = sims.max(axis=2)  # First maximum in shift order, as below
            group_h = xp.asarray(hs, dtype=xp.int16)[sims.argmax(axis=2)]
            improved = group_best > best_similarity
            xp.copyto(best_similarity, group_best, where=improved)
            xp.copyto(best_alignments, group_h, where=improved)
            del windows, sims, group_best, group_h, improved  # Free up memory
        return best_similarity, best_alignments  # (N, M), (N, M)
    for h in shifts:
        width = (L - abs(h)) * K  # Explicit: reshape(-1) fails on an empty stack
        window_1 = motif_set_1[:, max(h, 0) : L + min(h, 0), :].reshape(N, width)
        window_2 = motif_set_2[:, max(-h, 0) : L - max(h, 0), :].reshape(M, width)
        sim_h = window_1 @ window_2.T  # (N, M)
        improved = sim_h > best_similarity
        xp.copyto(best_similarity, sim_h, where=improved)
        xp.copyto(best_alignments, h, where=improved)  # No boolean indexing: it syncs the GPU
        del window_1, window_2, sim_h, improved  # Free up memory
    return best_similarity, best_alignments  # (N, M), (N, M)


_SHIFT_GROUP_BYTES = 2**30  # GPU memory for all shifts in one matmul


def _shift_group_size(N, M, L, K, itemsize, xp):
    """Shifts per matmul: all 2L-1 on a GPU when they fit in _SHIFT_GROUP_BYTES (one (N, M)
    result, its reduction and one (M, L, K) window per shift), else 1. Kernel launches
    dominate small GPU stacks; partial groups were slower than either (TITAN V, L=30: all
    shifts win up to N=M=1000, one shift from N=M=2000). On CPU, always 1."""
    if xp is np or N == 0 or M == 0:
        return 1
    all_shifts = 2 * L - 1
    per_shift = itemsize * (N * M * 2 + M * L * K)
    return all_shifts if per_shift * all_shifts <= _SHIFT_GROUP_BYTES else 1
