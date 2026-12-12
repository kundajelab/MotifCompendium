# DEVELOPED BY SALIL DESHPANDE

import multiprocessing

import numpy as np
from tqdm import tqdm

import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.motif as utils_motif
from MotifCompendium.utils.similarity_core_cpu import compute_similarity_and_align


####################
# PUBLIC FUNCTIONS #
####################
def compute_similarities(
    motif_stack_list: list[np.ndarray],
    calculations: list[tuple[int, int]],
    *,
    unsigned: bool = False,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Performs similarity and alignment calculations between sets of motif stacks.

    Given a list of motif stacks and an instruction of which motif stacks to perform
    pairwise similarity calculations between, returns a list of results of each one of
    the specified calculations.

    Args:
        motif_stack_list: A list of np.ndarrays representing stacks of motifs.
        calculations: A list where each element specifies a motif similarity calculation
          to perform. Each element of the list is a tuple of two ints where each int is
          the index of a motif stack in the motif_stack_list. For example, if
          calculations[k] is (i, j), it specifies that the kth similarity that is
          performed is the pairwise similarity between all motifs in motif stack i and
          motif stack j.
        unsigned: If True, compute similarity on unsigned motifs, ignoring negative
          values. If False, compute similarity on motifs as provided.

    Returns:
        A list of motif calculation result tuples. There is one motif calculation result
          tuple for each calculation specification tuple in calculations. Each motif
          calculation result tuple consists of a similarity matrix, an alignemnt_rc
          matrix, and an alignment_h matrix.
    """
    # VALIDATE
    for motif_stack in motif_stack_list:
        utils_motif.validate_motif_stack(motif_stack)
    L0 = motif_stack_list[0].shape[1]
    for motif_stack in motif_stack_list[1:]:
        L = motif_stack.shape[1]
        if L != L0:
            raise ValueError("All motifs must have the same length.")
    # PREPROCESS
    motif_stack_list = [
        motif_stack
        if np.issubdtype(motif_stack.dtype, np.floating)
        else np.asarray(motif_stack, dtype=np.float64)
        for motif_stack in motif_stack_list
    ]
    if utils_config.get_ic_scaled_similarity():
        motif_stack_list = [
            utils_motif.ic_scale(motif_stack) for motif_stack in motif_stack_list
        ]  # IC scale
    if unsigned:
        motif_stack_list = [
            np.abs(motif_stack) for motif_stack in motif_stack_list
        ]  # Unsigned
    else:
        motif_stack_list = [
            _motif_4_to_8(motif_stack) for motif_stack in motif_stack_list
        ]  # 8 channel
    # COMPUTE
    if utils_config.get_max_chunk() != -1:
        (
            chunked_motif_stack_list,
            chunked_calculations,
            chunk_map,
        ) = _chunk_motif_stacks_and_calcs(
            motif_stack_list, calculations, utils_config.get_max_chunk()
        )
        chunked_results = _compute_similarity_and_align_parallel(
            chunked_motif_stack_list,
            chunked_calculations,
        )
        return _reassemble_results(
            calculations, chunked_calculations, chunked_results, chunk_map
        )
    else:
        return _compute_similarity_and_align_parallel(
            motif_stack_list,
            calculations,
        )


def compute_similarity_prealigned(
    motif_stack_A: np.ndarray,
    motif_stack_B: np.ndarray,
    *,
    unsigned: bool = False,
) -> np.ndarray:
    """Computes the similarity of two motif stacks assuming they are already aligned.

    Given two pre-aligned motif stacks with the same number of motifs, this function
    simply computes the pairwise similarity between the motifs in each stack. The
    similarity of motif_stack_A[i] and motif_stack_B[i] is computed for each i.

    Args:
        motif_stack_A: A (N, L, 4) motif stack.
        motif_stack_B: A (N, L, 4) motif stack.
        unsigned: If True, compute similarity on unsigned motifs, ignoring negative
          values. If False, compute similarity on motifs as provided.

    Returns:
        A (N, ) vector of the similarity scores between corresponding motifs in
          motif_stack_A and motif_stack_B.
    """
    # VALIDATE
    utils_motif.validate_motif_stack(motif_stack_A)
    utils_motif.validate_motif_stack(motif_stack_B)
    if motif_stack_A.shape != motif_stack_B.shape:
        raise ValueError("motif_stack_A and motif_stack_B must have the same shape.")
    # PREPROCESS
    if not np.issubdtype(motif_stack_A.dtype, np.floating):
        motif_stack_A = np.asarray(motif_stack_A, dtype=np.float64)
    if not np.issubdtype(motif_stack_B.dtype, np.floating):
        motif_stack_B = np.asarray(motif_stack_B, dtype=np.float64)
    if utils_config.get_ic_scaled_similarity():
        motif_stack_A = utils_motif.ic_scale(motif_stack_A)  # IC scale
        motif_stack_B = utils_motif.ic_scale(motif_stack_B)  # IC scale
    if unsigned:
        motif_stack_A = np.abs(motif_stack_A)  # Unsigned
        motif_stack_B = np.abs(motif_stack_B)  # Unsigned
    else:
        motif_stack_A = _motif_4_to_8(motif_stack_A)  # 8 channel
        motif_stack_B = _motif_4_to_8(motif_stack_B)  # 8 channel
    motif_stack_A = _l2_normalize(motif_stack_A)  # L2 normalize
    motif_stack_B = _l2_normalize(motif_stack_B)  # L2 normalize
    # COMPUTE
    similarity = np.sum(motif_stack_A * motif_stack_B, axis=(1, 2))
    np.clip(
        similarity, 0, 1, out=similarity
    )  # Clip similarity to [0, 1] due to numerical precision issues
    return similarity


def _l2_normalize(motif_stack: np.ndarray) -> np.ndarray:
    """L2 normalizes each motif. An all-zero motif stays zero, so its similarity is 0."""
    norm = np.linalg.norm(motif_stack, axis=(1, 2), keepdims=True)
    return np.divide(
        motif_stack,
        norm,
        out=np.zeros_like(motif_stack, dtype=float),
        where=(norm != 0),
    )


###############################################
# SIMILARITY CALCULATION MANAGEMENT FUNCTIONS #
###############################################
def _chunk_motif_stacks_and_calcs(
    motif_stack_list: list[np.ndarray],
    calculations: list[tuple[int, int]],
    max_chunk: int,
) -> tuple[list[np.ndarray], list[tuple[int, int]], dict[int, int]]:
    """Chunks motifs and calculations."""
    # CHUNK MOTIFS
    chunked_motif_stack_list = []
    chunk_map = dict()
    current_idx = 0
    for i, motif_stack in enumerate(motif_stack_list):
        if motif_stack.shape[0] <= max_chunk:
            chunked_motif_stack_list.append(motif_stack)
            chunk_map[i] = [current_idx]
            current_idx += 1
        else:
            motif_stack_chunks = _chunk_axis_0(motif_stack, max_chunk)
            chunk_map_entry = []
            for chunk in motif_stack_chunks:
                chunked_motif_stack_list.append(chunk)
                chunk_map_entry.append(current_idx)
                current_idx += 1
            chunk_map[i] = chunk_map_entry
    # CHUNK CALCULATIONS
    chunked_calculations = []
    for c0, c1 in calculations:
        for c0_chunk in chunk_map[c0]:
            for c1_chunk in chunk_map[c1]:
                chunked_calculations.append((c0_chunk, c1_chunk))
    return chunked_motif_stack_list, chunked_calculations, chunk_map


def _chunk_axis_0(X: np.ndarray, chunk_size: int) -> list[np.ndarray]:
    """Chunks along axis 0."""
    N = X.shape[0]
    X_chunks = []
    for i in range(N // chunk_size):
        X_chunks.append(X[i * chunk_size : (i + 1) * chunk_size])
    if N % chunk_size > 0:
        X_chunks.append(X[(i + 1) * chunk_size :])
    assert len(X_chunks) == int(np.ceil(N / chunk_size))
    return X_chunks


def _compute_similarity_and_align_parallel(
    motif_stack_list: list[np.ndarray],
    calculations: list[tuple[int, int]],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute similarities and alignments."""
    # Identify calculations that must be done and calculations that are just copies of other calcs
    to_do_calculations = []
    skipped_calcs = []
    for c0, c1 in calculations:
        if (c1, c0) in to_do_calculations:
            skipped_calcs.append((c0, c1))
        else:
            to_do_calculations.append((c0, c1))
    to_do_calculations_revdict = {v: k for k, v in enumerate(to_do_calculations)}
    skipped_calcs = set(skipped_calcs)
    # Perform to_do_calculations
    if utils_config.get_use_gpu():
        # SINGLE GPU CALCULATIONS
        from MotifCompendium.utils.similarity_core_gpu import (
            compute_similarity_and_align as compute_similarity_and_align_gpu,
        )

        if utils_config.get_progress_bar():
            to_do_results = []
            for c in tqdm(to_do_calculations, desc="computing similarities on GPU..."):
                to_do_results.append(
                    compute_similarity_and_align_gpu(
                        motif_stack_list[c[0]], motif_stack_list[c[1]]
                    )
                )
        else:
            to_do_results = [
                compute_similarity_and_align_gpu(
                    motif_stack_list[c[0]], motif_stack_list[c[1]]
                )
                for c in to_do_calculations
            ]
    else:
        if utils_config.get_max_cpus() == 1 or len(to_do_calculations) == 1:
            # SINGLE CPU CALCULATIONS
            to_do_results = [
                compute_similarity_and_align(
                    motif_stack_list[c[0]], motif_stack_list[c[1]]
                )
                for c in to_do_calculations
            ]
        else:
            # MULTI-CPU CALCULATIONS
            inputs = [
                (
                    motif_stack_list[c[0]],
                    motif_stack_list[c[1]],
                    utils_config.get_float32(),
                )
                for c in to_do_calculations
            ]  # float32 passed explicitly, as a worker may not inherit this process' config
            num_processes = min(
                utils_config.get_max_cpus(), multiprocessing.cpu_count()
            )  # don't use more CPUs than available
            with multiprocessing.Pool(processes=num_processes) as p:
                to_do_results = p.starmap(compute_similarity_and_align, inputs)
    # Build full results
    results = []
    for c0, c1 in calculations:
        if (c0, c1) in skipped_calcs:
            r_sim, r_rc, r_h = to_do_results[to_do_calculations_revdict[(c1, c0)]]
            r_sim_skip = r_sim.T
            r_rc_skip = r_rc.T
            r_h_skip = np.where(r_rc_skip == 0, -r_h.T, r_h.T)
            results.append((r_sim_skip, r_rc_skip, r_h_skip))
        else:
            results.append(to_do_results[to_do_calculations_revdict[(c0, c1)]])
    return results


def _reassemble_results(
    calculations: list[tuple[int, int]],
    chunked_calculations: list[tuple[int, int]],
    chunked_results: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    chunk_map: dict[int, int],
) -> list[np.ndarray, np.ndarray, np.ndarray]:
    """Reassemble chunked results."""
    chunked_calculations_revmap = {c: i for i, c in enumerate(chunked_calculations)}
    results = []
    for c0, c1 in calculations:
        sim_block = []
        rc_block = []
        ali_block = []
        for c0_chunk in chunk_map[c0]:
            sim_block_row = []
            rc_block_row = []
            ali_block_row = []
            for c1_chunk in chunk_map[c1]:
                sim, rc, ali = chunked_results[
                    chunked_calculations_revmap[(c0_chunk, c1_chunk)]
                ]
                sim_block_row.append(sim)
                rc_block_row.append(rc)
                ali_block_row.append(ali)
            sim_block.append(sim_block_row)
            rc_block.append(rc_block_row)
            ali_block.append(ali_block_row)
        sim = np.block(sim_block)
        rc = np.block(rc_block)
        ali = np.block(ali_block)
        results.append((sim, rc, ali))
    assert len(results) == len(calculations)
    return results


############################################
# 8 CHANNEL MOTIF REPRESENTATION FUNCTIONS #
############################################

# 4 CHANNEL = (A, C, G, T)
# 8 CHANNEL = (A+, A-, C+, C-, G-, G+, T-, T+)


_MOTIF_4_TO_8_POS = np.zeros((4, 8))
_MOTIF_4_TO_8_POS[0, 0] = 1
_MOTIF_4_TO_8_POS[1, 2] = 1
_MOTIF_4_TO_8_POS[2, 5] = 1
_MOTIF_4_TO_8_POS[3, 7] = 1


_MOTIF_4_TO_8_NEG = np.zeros((4, 8))
_MOTIF_4_TO_8_NEG[0, 1] = 1
_MOTIF_4_TO_8_NEG[1, 3] = 1
_MOTIF_4_TO_8_NEG[2, 4] = 1
_MOTIF_4_TO_8_NEG[3, 6] = 1


def _motif_4_to_8(x: np.ndarray) -> np.ndarray:
    """Converts a 4 channel motif/stack into an 8 channel motif/stack."""
    x_pos = np.maximum(x, 0)
    x_neg = np.maximum(-x, 0)
    x_pos_8 = x_pos @ _MOTIF_4_TO_8_POS
    x_neg_8 = x_neg @ _MOTIF_4_TO_8_NEG
    x_8 = x_pos_8 + x_neg_8
    return x_8


def _motif_8_to_4_signed(x: np.ndarray) -> np.ndarray:
    """Converts an 8 channel motif/stack into a signed 4 channel motif/stack."""
    x_pos_4 = x @ _MOTIF_4_TO_8_POS.T
    x_neg_4 = x @ _MOTIF_4_TO_8_NEG.T
    x_4 = x_pos_4 - x_neg_4
    return x_4


def _motif_8_to_4_unsigned(x: np.ndarray) -> np.ndarray:
    """Converts an 8 channel motif/stack into an unsigned 4 channel motif/stack."""
    x_pos_4 = x @ _MOTIF_4_TO_8_POS.T
    x_neg_4 = x @ _MOTIF_4_TO_8_NEG.T
    x_4 = x_pos_4 + x_neg_4
    return x_4
