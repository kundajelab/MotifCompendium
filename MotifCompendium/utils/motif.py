import functools

import numpy as np
import pandas as pd

import MotifCompendium.utils.config as utils_config

##################
# MOTIF CHECKING #
##################
def single_or_many_motifs(func):
    """Decorator to handle single or many motifs.

    Functions using this decorator will always have their first argument be a motif
      stack. However, for the user, the first argument can be either a single motif or
      a motif stack. The return value will either be a single motif or a motif stack,
      matching the input. Also, this decorator assumes that any function that uses this
      decorator will return a single output that can be indexed so that output[i]
      corresponds to the output of the ith motif that was input.
    """
    @functools.wraps(func)
    def wrapper(motifs, *args, **kwargs):
        validate_motif_basic(motifs)
        if not (len(motifs.shape) in [2, 3]):
            raise ValueError(
                "Must input a single motif or motif stack as a np.ndarray."
            )
        if len(motifs.shape) == 2:
            result = func(np.expand_dims(motifs, axis=0), *args, **kwargs)
            return result[0]
        return func(motifs, *args, **kwargs)

    return wrapper


def calculate_metrics(func):
    """Decorator to handle trimming and serial execution of motif metrics.

    Wraps functions decorated with @single_or_many_motifs. Adds trim and serial
    control: trims motif flanks before passing to func, and optionally serializes
    execution over a motif stack.
    """
    decorated = single_or_many_motifs(func)

    @functools.wraps(func)
    def wrapper(motifs: np.ndarray, 
            *args,
            trim_importance: float | int | None = None,
            **kwargs
        ):
        validate_motif_basic(motifs)
        if not np.issubdtype(motifs.dtype, np.floating):
            motifs = np.asarray(motifs, dtype=np.float64)
        if motifs.ndim not in (2, 3):
            raise ValueError("Must input a single motif or motif stack as a np.ndarray.")

        # No trim
        if trim_importance is None:
            return decorated(motifs, *args, **kwargs)

        # Single: 2D motif
        single = motifs.ndim == 2
        if single:
            motifs = np.expand_dims(motifs, axis=0)  # (1, L, 4)

        # Trim every motif as trim_motif() does (untrimmed if nothing is above the
        #   threshold), then normalize and compute all motifs of a trimmed length at once
        if not (isinstance(trim_importance, (int, float)) and 0 <= trim_importance <= 1):
            raise ValueError("importance must be a number in [0, 1].")
        N, L, _ = motifs.shape
        if N == 0:
            raise ValueError("need at least one array to stack")  # As before, for no motifs
        per_position_totals = np.sum(np.abs(motifs), axis=2)  # (N, L)
        included_positions = per_position_totals > trim_importance * np.sum(
            per_position_totals, axis=1, keepdims=True
        )  # (N, L)
        kept = included_positions.any(axis=1)
        starts = np.where(kept, np.argmax(included_positions, axis=1), 0)
        lengths = np.where(kept, L - np.argmax(included_positions[:, ::-1], axis=1), L) - starts
        results = None
        for length in np.unique(lengths):
            idxs = np.flatnonzero(lengths == length)
            trimmed = l1_norm_motif(
                motifs[idxs[:, None], starts[idxs, None] + np.arange(length)]
            )  # (n, length, 4)
            trimmed_results = decorated(trimmed, *args, **kwargs)
            if results is None:
                results = np.empty(N, dtype=np.asarray(trimmed_results).dtype)
            results[idxs] = trimmed_results
        return results[0] if single else results

    return wrapper


def validate_motif_basic(motifs: np.ndarray) -> None:
    """Validate that motifs are np.ndarrays with with a last channel size of 4 or 8."""
    if not (isinstance(motifs, np.ndarray) and (motifs.shape[-1] in (4, 8))):
        raise TypeError(f"Motifs must be a np.ndarray of 4 or 8 channels; Current shape: {getattr(motifs, 'shape', None)}")

def validate_motif_single(motifs: np.ndarray) -> None:
    """Validate that motif is a single 2D np.ndarray with a last channel size of 4."""
    validate_motif_basic(motifs)
    if not len(motifs.shape) == 2:
        raise ValueError(f"Motif must be a single 2D np.ndarray of shape (L, 4); Current shape: {motifs.shape}")

def validate_motif_stack(motifs: np.ndarray) -> None:
    """Validate that motifs are a motif stack."""
    validate_motif_basic(motifs)
    if not len(motifs.shape) == 3:
        raise ValueError(f"Motif stack must be of shape (N, L, 4); Current shape: {motifs.shape}")


def validate_motif_stack_standard(motifs: np.ndarray) -> None:
    """Validate that motifs are a standard (N, L, 4) shape."""
    validate_motif_stack(motifs)
    if not motifs.shape[2] == 4:
        raise ValueError(f"Motif stack must be of shape (N, L, 4); Current shape: {motifs.shape}")


def validate_motif_stack_similarity(motifs: np.ndarray) -> None:
    """Validate that motifs are fit for similarity calculations."""
    validate_motif_stack(motifs)
    if not (motifs >= 0).all():
        raise ValueError(f"Motifs must be non-negative; Current min value: {motifs.min()}")


def validate_motif_stack_l1(motifs: np.ndarray) -> None:
    """Validate that motifs are L1 normalized (per motif), summing to 1."""
    validate_motif_stack_similarity(motifs)
    if not np.allclose(motifs.sum(axis=(1, 2)), 1):
        raise ValueError(f"Motifs must sum to 1; Current sums: {motifs.sum(axis=(1, 2))}")


def validate_motif_stack_entropy(motifs: np.ndarray) -> None:
    """Validate that motifs are fit for entropy calculations."""
    validate_motif_stack_l1(motifs)
    if not motifs.shape[2] == 4:
        raise ValueError(f"Motif stack must be of shape (N, L, 4); Current shape: {motifs.shape}")


#######################
# MOTIF MANIPULATIONS #
#######################
@single_or_many_motifs
def reverse_complement(x: np.ndarray) -> np.ndarray:
    """Reverse complements motifs."""
    return x[:, ::-1, ::-1]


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


@single_or_many_motifs
def motif_4_to_8(x: np.ndarray) -> np.ndarray:
    """Converts a 4 channel motif(s) into an 8 channel motif(s)."""
    if not x.shape[2] == 4:
        raise ValueError("Input motif(s) must have 4 channels.")
    x_pos = np.maximum(x, 0)
    x_neg = np.maximum(-x, 0)
    x_pos_8 = x_pos @ _MOTIF_4_TO_8_POS
    x_neg_8 = x_neg @ _MOTIF_4_TO_8_NEG
    x_8 = x_pos_8 + x_neg_8
    return x_8


@single_or_many_motifs
def motif_8_to_4_signed(x: np.ndarray) -> np.ndarray:
    """Converts an 8 channel motif(s) into a signed 4 channel motif(s)."""
    if not x.shape[2] == 8:
        raise ValueError("Input motif(s) must have 8 channels.")
    x_pos_4 = x @ _MOTIF_4_TO_8_POS.T
    x_neg_4 = x @ _MOTIF_4_TO_8_NEG.T
    x_4 = x_pos_4 - x_neg_4
    return x_4


@single_or_many_motifs
def motif_8_to_4_unsigned(x: np.ndarray) -> np.ndarray:
    """Converts an 8 channel motif(s) into an unsigned 4 channel motif(s)."""
    if not x.shape[2] == 8:
        raise ValueError("Input motif(s) must have 8 channels.")
    x_pos_4 = x @ _MOTIF_4_TO_8_POS.T
    x_neg_4 = x @ _MOTIF_4_TO_8_NEG.T
    x_4 = x_pos_4 + x_neg_4
    return x_4


def align_motifs(
    motif_stack: np.ndarray, alignment_rc: np.ndarray, alignment_h: np.ndarray
) -> np.ndarray:
    """Create an aligned motif stack based on the alignment matrices.

    Uses the alignment information to place the motifs in the motif stack in the correct
      orientation and position.

    Args:
        motif_stack: A (N, L, K) motif stack to be aligned.
        alignment_rc: A (N, ) forward/reverse complement alignment vector.
        alignment_h: A (N, ) horizontal alignment vector.

    Returns:
        An aligned motif stack of shape (N, L', K), where
          L' = L + max(alignment_h, 0) - min(alignment_h, 0).
    """
    # Check inputs
    validate_motif_stack(motif_stack)
    N, L, K = motif_stack.shape
    if not (isinstance(alignment_rc, np.ndarray) and alignment_rc.shape == (N,)):
        raise ValueError("alignment_rc must be a vector whose length matches N.")
    if not (isinstance(alignment_h, np.ndarray) and alignment_h.shape == (N,)):
        raise ValueError("alignment_h must be a vector whose length matches N.")
    # Create correctly complemented motif stack
    alignment_rc_mtx = np.expand_dims(alignment_rc, axis=(1, 2))
    complemented_motifs = (
        motif_stack * (1 - alignment_rc_mtx)
        + reverse_complement(motif_stack) * alignment_rc_mtx
    )
    # Align motifs
    h_max = np.max(alignment_h)
    h_min = np.min(alignment_h)
    L_new = L + h_max - h_min
    aligned_motifs = np.zeros((N, L_new, K))
    for i in range(N):
        h_i = alignment_h[i] - h_min
        aligned_motifs[i, h_i : h_i + L, :] = complemented_motifs[i, :, :]
    return aligned_motifs


@single_or_many_motifs
def pad_motif(motif: np.ndarray, pad_to: int) -> np.ndarray:
    """Pad a motif or motif stack (by adding 0s) to a specified length.

    If the given motif is shorter than pad_to, pad with 0s until it is large enough.
      If the given motif is larger than pad_to, raise an error.

    Args:
        motif: A (L, K) motif or (N, L, K) motif stack.
        pad_to: The length to pad the motif to.

    Returns:
        A (pad_to, K) motif or (N, pad_to, K) motif stack.
    """
    validate_motif_stack(motif)
    if not (isinstance(pad_to, int) and pad_to > 0):
        raise ValueError("pad_to must be a positive integer.")
    N, L, K = motif.shape
    if L > pad_to:
        raise ValueError(f"Cannot pad motif of length {L} to {pad_to}.")
    padded_motif = np.zeros((N, pad_to, K))
    padded_motif[:, 0:L, :] = motif
    return padded_motif


def resize_motif(
    motif: np.ndarray,
    resize_to: int,
    ic: bool = False,
) -> np.ndarray:
    """Resize a motif (by squashing or padding) to a specified length.

    If the given motif is shorter than resize_to, pad with 0s until it is large enough.
      If the given motif is larger than resize_to, squash it down to a smaller motif.
      Selects the base pairs to keep that have the highest weights.

    Args:
        motif: A (L, K) motif.
        resize_to: The length to squash or pad the motif to.
        ic: Whether to pick the window by information content scaled importance, as
          needed for PFMs/PPMs, whose positions all have the same total.

    Returns:
        A (resize_to, K) motif.
    """
    validate_motif_basic(motif)
    if not len(motif.shape) == 2:
        raise ValueError("resize_motif() only resizes 2D motifs.")
    if not (isinstance(resize_to, int) and resize_to > 0):
        raise ValueError("resize_to must be a positive integer.")
    L, K = motif.shape
    if L < resize_to:
        return pad_motif(motif, pad_to=resize_to)
    elif L > resize_to:
        # Slice out the window of length resize_to with the highest total absolute contribution
        per_position_totals = np.sum(np.abs(ic_scale(motif) if ic else motif), axis=-1)
        window_totals = np.convolve(per_position_totals, np.ones(resize_to), mode='valid')
        top_i = int(np.argmax(window_totals))
        return motif[top_i:top_i + resize_to]
    else:
        return motif


def trim_motif(
        motif: np.ndarray,
        importance: float | int = 0,
    ) -> np.ndarray | None:
    """Trim a motif by removing flanking low-importance positions.

    Find the leftmost and rightmost positions in the motif that have a percentage
      importance greater than the importance threshold. Return a trimmed motif that only
      includes the positions between those two positions, inclusive. The returned motif
      is not normalized. If the importance threshold is too high and the entire motif
      is trimmed, None is returned. If the importance threshold is 0, only positions
      with 0 importance are trimmed.

    Args:
        motif: A (L, K) motif.
        importance: The minimum level of importance a position must have to be included
          in the trimmed motif.
    """
    validate_motif_basic(motif)
    if not (isinstance(importance, (int, float)) and 0 <= importance <= 1):
        raise ValueError("importance must be a number in [0, 1].")
    motif_abs = np.abs(motif)
    per_position_totals = np.sum(motif_abs, axis=1)
    included_positions = per_position_totals > importance * np.sum(per_position_totals)
    if np.sum(included_positions) == 0:
        return None
    min_index = np.argmax(included_positions)
    max_index = motif.shape[0] - np.argmax(included_positions[::-1])
    return motif[min_index:max_index]


@single_or_many_motifs
def view_motif_from_position_range(
    motif: np.ndarray,
    current_min_pos: int,
    current_max_pos: int,
    new_min_pos: int,
    new_max_pos: int,
) -> np.ndarray:
    """Gets the view of the motif at a specified position range.

    Given a motif or motif stack and current position bounds, get the motif as viewed
      from a new position bound. If the new bounds are outside the current bounds, the
      view will be padded with zeros. If the new bounds are inside the current bounds,
      the view will be cropped.

    Args:
        motif: A motif or motif stack of length L.
        current_min_pos: The position of the 0th index in the length axis.
        current_max_pos: The position of the (L-1)st index in the length axis.
        new_min_pos: The new minimum position from which to view the motif.
        new_max_pos: The new maximum position from which to view the motif.

    Returns:
        The motif as viewed from a new position range.
    """
    validate_motif_stack(motif)
    if not (current_max_pos - current_min_pos) == (motif.shape[1] - 1):
        raise ValueError("Current position range must match motif length.")
    if not (new_min_pos < new_max_pos):
        raise ValueError("New position range must have a positive length.")
    # Pad if needed
    if new_min_pos < current_min_pos:
        pad_left = current_min_pos - new_min_pos
        motif = np.pad(motif, ((0, 0), (pad_left, 0), (0, 0)))
        current_min_pos = new_min_pos
    if new_max_pos > current_max_pos:
        pad_right = new_max_pos - current_max_pos
        motif = np.pad(motif, ((0, 0), (0, pad_right), (0, 0)))
        current_max_pos = new_max_pos
    # Crop out new view
    new_min_idx = new_min_pos - current_min_pos
    new_max_idx = new_max_pos - current_min_pos
    return motif[:, new_min_idx : new_max_idx + 1, :]


def select_alignments(
    alignment_rc_matrix: np.ndarray,
    alignment_h_matrix: np.ndarray,
    cluster_idxs: list[np.ndarray],
    similarity_matrix: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    reference: str = "medoid",
) -> tuple[np.ndarray, np.ndarray]:
    """Select per-motif alignment vectors placing each motif in its cluster's frame.

    Pairwise alignment matrices describe how any motif aligns to any other motif. Averaging
      a cluster requires collapsing that down to one vector per motif, relative to a single
      reference motif per cluster. This picks that reference and reads off its row.

    Args:
        alignment_rc_matrix: An (N, N) forward/reverse complement alignment matrix.
        alignment_h_matrix: An (N, N) horizontal alignment matrix.
        cluster_idxs: One array of member indices per cluster.
        similarity_matrix: An (N, N) similarity matrix. Required for reference="medoid".
        weights: An optional (N, ) vector of motif weights.
        reference: Which member provides each cluster's reference frame. "medoid" uses the
          member with the highest weighted similarity across its cluster (including
          self-similarity 1). "first" uses the lowest-indexed member.

    Returns:
        A tuple of an (N, ) alignment_rc vector and an (N, ) alignment_h vector.

    Notes:
        "medoid" depends only on which motifs are in a cluster, never on their ordering, so
          a cluster average is stable under row permutations. "first" reproduces the
          historical behaviour, in which the average jumps whenever the lowest-indexed
          member leaves the cluster.
    """
    if reference not in ("medoid", "first"):
        raise ValueError(
            f"{reference} is not a supported reference. Use 'medoid' or 'first'."
        )
    if reference == "medoid" and similarity_matrix is None:
        raise ValueError("similarity_matrix is required when reference='medoid'.")
    N = alignment_rc_matrix.shape[0]
    alignment_rc = np.zeros(N, dtype=alignment_rc_matrix.dtype)
    alignment_h = np.zeros(N, dtype=alignment_h_matrix.dtype)
    for c_idxs in cluster_idxs:
        c_idxs = np.asarray(c_idxs)
        if reference == "first":
            ref_idx = c_idxs[0]
        else:
            weights_c = np.ones(c_idxs.shape[0]) if weights is None else weights[c_idxs]
            similarity_c = similarity_matrix[np.ix_(c_idxs, c_idxs)].astype(np.double)
            np.fill_diagonal(
                similarity_c, 1.0
            )  # Include self-similarity so high-weight motifs are not penalized by -w_i
            # argmax breaks ties toward the lowest index, keeping the choice deterministic
            ref_idx = c_idxs[np.argmax(similarity_c @ weights_c)]
        alignment_rc[c_idxs] = alignment_rc_matrix[ref_idx, c_idxs]
        alignment_h[c_idxs] = alignment_h_matrix[ref_idx, c_idxs]
    return alignment_rc, alignment_h


def average_motifs(
    motif_stack: np.ndarray,
    alignment_rc: np.ndarray,
    alignment_h: np.ndarray,
    match_original_length: bool = True,
    weights: np.ndarray | None = None,
    cluster_idxs: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Compute the average motif of a stack of motifs, or of each cluster within it.

    Calls align_motifs() to compute an aligned motif stack, then averages the aligned
      motifs. If weights are provided, a weighted average is computed.

    Args:
        motif_stack: A (N, L, K) motif stack to be averaged.
        alignment_rc: A (N, ) forward/reverse complement alignment vector.
        alignment_h: A (N, ) horizontal alignment vector.
        match_original_length: Whether to match the original length of the motifs. If
          True, the average motif will be made to be the same length as the original
          motifs. If False, the average motif will have the length of the aligned motif
          stack. Must be True when averaging clusters.
        weights: An optional (N, ) vector of motif weights.
        cluster_idxs: If given, one array of member indices per cluster. Each cluster is
          averaged separately and the averages are returned as a stack. If None, the whole
          motif stack is averaged into a single motif.

    Returns:
        The average motif, of shape (L, K), or a (k, L, K) stack of per-cluster averages
          when cluster_idxs is given.

    Notes:
        alignment_rc and alignment_h must already be expressed relative to the reference
          that each average is built around; see select_alignments().
    """
    validate_motif_stack(motif_stack)
    if cluster_idxs is None:
        return _average_motif_stack(
            motif_stack, alignment_rc, alignment_h, match_original_length, weights
        )
    if not match_original_length:
        raise ValueError(
            "match_original_length must be True when averaging clusters, as averages of "
            "differing lengths cannot be stacked."
        )
    if len(cluster_idxs) == 0:
        return np.zeros((0, motif_stack.shape[1], motif_stack.shape[2]))
    return np.stack(
        [
            _average_motif_stack(
                motif_stack[c_idxs, :, :],
                alignment_rc[c_idxs],
                alignment_h[c_idxs],
                match_original_length,
                None if weights is None else weights[c_idxs],
            )
            for c_idxs in cluster_idxs
        ],
        axis=0,
    )


def _average_motif_stack(
    motif_stack: np.ndarray,
    alignment_rc: np.ndarray,
    alignment_h: np.ndarray,
    match_original_length: bool,
    weights: np.ndarray | None,
) -> np.ndarray:
    """Align a motif stack and average it down to a single motif."""
    aligned_motifs = align_motifs(motif_stack, alignment_rc, alignment_h)
    if weights is None:
        weights = np.ones(aligned_motifs.shape[0])
    if not (
        isinstance(weights, np.ndarray)
        and weights.shape == (aligned_motifs.shape[0],)
        and (weights >= 0).all()
    ):
        raise ValueError(
            "Weights must be a non-negative vector whose length matches that of the motif stack."
        )
    # Convert to 4-channel, to ensure +/- channels align
    if aligned_motifs.shape[2] == 8:
        aligned_motifs = motif_8_to_4_signed(aligned_motifs)
    average_motif = np.average(aligned_motifs, axis=0, weights=weights)
    if motif_stack.shape[2] == 8:
        average_motif = motif_4_to_8(average_motif)
    if match_original_length:
        average_motif = resize_motif(average_motif, resize_to=motif_stack.shape[1])
    return average_motif


####################
# PUBLIC FUNCTIONS #
####################
def motif_to_df(motif: np.ndarray) -> pd.DataFrame:
    """Transforms a motif into a pd.DataFrame ready for plotting with logomaker."""
    validate_motif_basic(motif)
    if not (len(motif.shape) == 2 and motif.shape[1] == 4):
        raise ValueError("motif must be of shape (L, 4).")
    return pd.DataFrame(motif, columns=["A", "C", "G", "T"])


@single_or_many_motifs
def motif_to_string(
    x: np.ndarray, specificity: float = 0.7, importance: float = 1 / 30
) -> str | list[str]:
    """Transforms motifs into ATCG strings.

    Each motif is turned into an ATCG string. Not all positions are included in the
      string. The first and last positions that are position that are included are the
      first/last position that have a total importance greater than the importance
      attribute. For all included positions, if a single base has greater than a
      specificity% importance, that base is included in the string. If no base meets the
      requirement then a hyphen (-) is included in the string.

    Args:
        x: A (L, 4) motif or (N, L, 4) motif stack representing motifs to compute
          strings from.
        specificity: The percentage of importance a base must have at a position to be
          included in the string.
        importance: The minimum level of importance a position must have to be included
          in the string.

    Returns:
        A string or list of strings representing the motifs.
    """
    # Check inputs
    validate_motif_stack_standard(x)
    if not (x >= 0).all():
        raise ValueError("Motif strings can only be generated for non-negative motifs.")
    if not (isinstance(specificity, (int, float)) and 0.5 < specificity <= 1):
        raise ValueError("specificity must be a number in (0.5, 1].")
    if not (isinstance(importance, (int, float)) and 0 <= importance <= 1):
        raise ValueError("importance must be a number in [0, 1].")
    # Turns to 1s and 0s
    per_position_totals = np.sum(x, axis=2, keepdims=True)
    meets_specificity = (
        np.divide(
            x,
            per_position_totals,
            out=np.zeros_like(x),
            where=(per_position_totals != 0),
        )
        >= specificity
    )
    importance_threshold = importance * np.sum(per_position_totals, axis=1, keepdims=True)
    meets_importance = (per_position_totals >= importance_threshold) | np.isclose(
        per_position_totals, importance_threshold
    )  # Relative to the motif's total, as trim_motif(); isclose for positions at exactly 1/L
    motif_to_str = meets_specificity * meets_importance
    assert (
        np.sum(motif_to_str, axis=2) <= 1
    ).all()  # Ensure only one base per position
    # Make strings
    str_revstr = []
    base_map = np.array(["A", "C", "G", "T"])
    for m in motif_to_str:
        m_valid = np.sum(m, axis=1) > 0

        if not np.any(m_valid):
            str_revstr.append((None, None))  # or ("", "")
            continue

        min_index = np.argmax(m_valid)
        max_index = m_valid.shape[0] - np.argmax(m_valid[::-1])

        motif_str_list, motif_revstr_list = [], []
        for i in range(min_index, max_index):
            pos = m[i]
            if np.sum(pos) == 0:
                motif_str_list.append("-")
                motif_revstr_list.insert(0, "-")
            else:
                base_idx = np.argmax(pos)
                base = base_map[base_idx]
                motif_str_list.append(base)
                revbase = base_map[-base_idx - 1]
                motif_revstr_list.insert(0, revbase)

        motif_str = "".join(motif_str_list)
        motif_revstr = "".join(motif_revstr_list)
        str_revstr.append((motif_str, motif_revstr))
    return str_revstr


@single_or_many_motifs
def motif_posneg_sum(x: np.ndarray) -> str | list[str]:
    """Classifies each motif as being positive or negative based on sum."""
    validate_motif_stack_standard(x)
    return ["pos" if np.sum(m) > 0 else "neg" for m in np.sum(x, axis=(1, 2)) > 0]


@single_or_many_motifs
def motif_posneg_max(x: np.ndarray) -> str | list[str]:
    """Classifies each motif as being positive or negative based on max value."""
    validate_motif_stack_standard(x)
    return ["pos" if p else "neg" for p in np.max(x, axis=(1, 2)) >= -np.min(x, axis=(1, 2))]


def compute_motif_scalar_projection(
    project_motifs: np.ndarray, onto_motifs: np.ndarray, keepdims: bool = True
) -> np.ndarray:
    """Compute the scalar projection of one set of motifs onto another set of motifs.

    Compute the scalar projection of project_motifs onto onto_motifs. project_motifs and
      onto_motifs are expected to be motif stacks with the same number of motifs. The
      scalar projection of each pair is returned. Scalar projections are computed by
      treating each motif as a vector.

    Args:
        project_motifs: A motif stack of shape (N, L, K) to project onto onto_motifs.
        onto_motifs: A motif stack of shape (N, L, K) that project_motifs will be
          projected onto.
        keepdims: Whether or not to keep the dimensions of the scalar projection.

    Returns:
        A np.ndarray of scalar projections. If keepdims is True, the shape will be
          (N, L, K). If keepdims is False, the shape will be (N,).

    Notes:
        The scalar projection of u onto v is uTv/vTv. Motifs are treated as vectors for
          the purposes of this calculation, so the dot product between motif1 and motif2
          would be computed as np.sum(motif1*motif2).
    """
    # Check inputs
    validate_motif_stack(project_motifs)
    validate_motif_stack(onto_motifs)
    if project_motifs.shape != onto_motifs.shape:
        raise ValueError(
            f"project_motifs and onto_motifs must have the same shape."
            f"  project_motifs.shape: {project_motifs.shape}, "
            f"  onto_motifs.shape: {onto_motifs.shape}"
        )
    project_motifs = _as_float_motifs(project_motifs)
    onto_motifs = _as_float_motifs(onto_motifs)
    uTv = np.sum(project_motifs * onto_motifs, axis=(1, 2), keepdims=keepdims)
    vTv = np.sum(onto_motifs**2, axis=(1, 2), keepdims=keepdims)
    return np.divide(
        uTv, vTv, where=(vTv != 0), out=np.zeros_like(uTv)
    )  # Avoid divide by zero


def remove_motif_component(
    main_motifs: np.ndarray,
    remove_motifs: np.ndarray,
    alignment_rc: np.ndarray,
    alignment_h: np.ndarray,
) -> np.ndarray:
    """Remove the component of one set of motifs from another set of motifs.

    Given a set of motifs of interest, remove_motifs, and another set of motifs,
      main_motifs, whose component you want to remove from remove_motifs, remove the
      component of main_motifs from remove_motifs. Removal is done by subtracting the
      projection of main_motifs onto remove_motifs from remove_motifs. Alignment
      information of how to shift and reverse complement the main_motifs to align
      with remove_motifs is also required.

    Args:
        main_motifs: A (N, L, K) motif stack representing the motifs to remove from
          remove_motifs.
        remove_motifs: A (N, L, K) motif stack representing the motifs from which to
          remove the effects of main_motifs.
        alignment_rc: A (N, ) forward/reverse complement alignment vector for how the
          main_motifs align with remove_motifs. If alignment_rc[i] = 0/1, then
          main_motifs[i] must not/must be reverse complemented to align with
          remove_motifs[i].
        alignment_h: A (N, ) horizontal alignment vector for how the main_motifs
          align with remove_motifs. alignment_h[i] represents how many positions to the
          right main_motifs[i] must be shifted to align with remove_motifs[i].

    Returns:
        A (N, L, K) motif stack representing the subtracted motifs after
          main_motifs has been removed from remove_motifs.
    """
    # Check inputs
    validate_motif_stack(remove_motifs)
    validate_motif_stack(main_motifs)
    if not remove_motifs.shape == main_motifs.shape:
        raise ValueError(f"main_motifs and remove_motifs must have the same shape: {main_motifs.shape} vs {remove_motifs.shape}.")
    # Align remove_motifs to main_motifs
    remove_motifs_aligned = align_motifs(remove_motifs, alignment_rc, alignment_h)
    min_h = np.min(alignment_h)
    max_h = np.max(alignment_h)
    # View the aligned remove_motifs from the perspective of main_motifs
    remove_motifs_aligned = view_motif_from_position_range(
        remove_motifs_aligned,
        min_h,
        max_h + remove_motifs.shape[1] - 1,
        0,
        remove_motifs.shape[1] - 1,
    )
    # Scale and subtract aligned remove_motifs
    scalar_projection = compute_motif_scalar_projection(
        main_motifs,
        remove_motifs_aligned,
        keepdims=True,
    )  # Project vector onto the main motif to match scale
    main_motifs_updated = main_motifs - scalar_projection * remove_motifs_aligned
    motif_sign = np.where(np.sum(main_motifs, axis=(1, 2), keepdims=True) < 0, -1, 1)
    main_motifs_updated = np.clip(
        main_motifs_updated * motif_sign, a_min=0, a_max=None
    ) * motif_sign  # Clip values of the opposite sign to the motif (negative values for positive motifs)
    return main_motifs_updated


def _as_float_motifs(motifs: np.ndarray) -> np.ndarray:
    """Cast integer motif arrays to float64; leave floating arrays untouched."""
    if not np.issubdtype(motifs.dtype, np.floating):
        return np.asarray(motifs, dtype=np.float64)
    return motifs


@single_or_many_motifs
def l1_norm_motif(motifs: np.ndarray) -> np.ndarray:
    """L1 normalize by motif.

    Each motif is normalized such that the sum of the absolute values of all elements
      in the motif is equal to 1.

    Args:
        x: A (L, K) motif or (N, L, 4) motif stack.

    Returns:
        The L1 normalized motif or motif stack.
    """
    # L1 normalize by motif (float output, also for integer input)
    motifs = _as_float_motifs(motifs)
    norm = np.sum(np.abs(motifs), axis=(1, 2), keepdims=True)
    motifs = np.divide(
        motifs, norm, out=np.zeros_like(motifs, dtype=motifs.dtype), where=norm!=0
    )
    return motifs


@single_or_many_motifs
def l1_norm_position(motifs: np.ndarray) -> np.ndarray:
    """L1 normalize by position.

    Each motif is normalized such that the sum of the absolute values of all elements
      in the motif is equal to 1.

    Args:
        x: A (L, K) motif or (N, L, 4) motif stack.

    Returns:
        The L1 normalized motif or motif stack.
    """
    # L1 normalize by position
    motifs = _as_float_motifs(motifs)
    norm = np.sum(motifs, axis=(-1), keepdims=True)
    motifs = np.divide(
        motifs, norm, out=np.zeros_like(motifs, dtype=motifs.dtype), where=norm!=0
    )
    return motifs


def minusxlogx(x: np.ndarray, base: int) -> np.ndarray:
    """Compute -x*logb(x) with support in x >= 0.
    Args:
        x: A np.ndarray of values to compute -x*logb(x) for. Must be non-negative.
        base: The base of the logarithm.

    Returns:
        A np.ndarray of the same shape as x containing the values of -x*logb(x).
    """
    x = _as_float_motifs(x)
    return (
        x * np.log2(x, where=(x > 0), out=np.zeros_like(x, dtype=x.dtype))
    ) / -np.log2(
        base
    )  # Minus at end for efficiency


def normalized_last_axis_entropy(x: np.ndarray) -> np.ndarray:
    """Computes the entropy on the last axis assuming that x >= 0.
    Args:
        x: A (N, L, K) motif stack, or (N, L*K) flattened motif stack.

    Returns:
        The entropy of the last axis, normalized to be in [0, 1] by dividing by log2(K).
        (N, L, 1) or (N, 1) array of entropies.
    """
    x = _as_float_motifs(x)
    if x.shape[-1] <= 1:  # A single (or no) outcome has zero entropy; avoids a log of base 1
        return np.zeros(x.shape[:-1] + (1,), dtype=np.result_type(x.dtype, np.float64))
    x_sum = np.sum(x, axis=-1, keepdims=True)
    x_normalized = np.divide(
        x, x_sum, out=np.zeros_like(x, dtype=x.dtype), where=(x_sum != 0)
    )
    return np.sum(minusxlogx(x_normalized, base=x.shape[-1]), axis=-1, keepdims=True)


@single_or_many_motifs
def ic_scale(x: np.ndarray, invert: bool = False) -> float | np.ndarray:
    """Rescale a 4 channel motif by per position information content.

    Each position in the motif is scaled by the information content at that position.
      The information content is computed as 1 - base4entropy of the per base importance
      at that position. If invert, the motif will be scaled by the inverse of the
      information content.

    Args:
        x: A (L, 4) motif or (N, L, 4) motif stack.
        invert: Whether or not to invert the information content scaling.

    Returns:
        An information content scaled (L, 4) motif or (N, L, 4) motif stack.

    Notes:
        If a position only has one base at a position, it will not change. If only two
          bases are present but are represented equally, their weights will be halved.
          And if all bases are present and represented equally, the weights will for all
          bases at that position will be set to 0.
    """
    validate_motif_stack_standard(x)  # (N, L, 4)
    x = _as_float_motifs(x)
    x_abs = np.abs(x)
    entropy = normalized_last_axis_entropy(x_abs)  # (N, L, 1)
    ic = np.clip(1 - entropy, 0, 1)
    if invert:
        scaled = np.divide(x, ic, out=np.zeros_like(x, dtype=x.dtype), where=(ic > 0))
    else:
        scaled = x * ic
    return scaled


###################
# ENTROPY METRICS #
###################
@calculate_metrics
def calculate_full_motif_entropy(x: np.ndarray) -> float | np.ndarray:
    """Calculate the full motif entropy of a motif or motif stack.

    Computes the full motif entropy of a motif or motif stack. The full motif entropy
      is computed as an entropy across all L*K dimensions of (L, K) motifs.

    Args:
        x: A non-negative, normalized (L, 4) motif or (N, L, 4) motif stack.

    Returns:
        The full motif entropy as a float for a single motif or an array of floats for a
          motif stack. The values are bounded in [0, 1].

    Notes:
        When the entropy is too low, the motif is likely a single nucleotide motif and
          you may want to filter it out. You will need to tune the threshold for
          identifying these low entropy motifs for your particular setting, but you may
          want to start with a threshold of < 0.35.
        When the entropy is too high, the motif is likely noise and you may want to
          filter it out. You will need to tune the threshold for identifying these high
          entropy motifs for your particular setting, but you may want to start with a
          threshold of > 0.75.
    """
    validate_motif_stack_entropy(x)
    x_fullmotif = np.reshape(x, (x.shape[0], -1))
    return normalized_last_axis_entropy(x_fullmotif).squeeze(axis=-1)


@calculate_metrics
def calculate_weighted_base_entropy(x: np.ndarray) -> float | np.ndarray:
    """Calculate the position-weighted across-base entropy of a motif or motif stack.

    Computes the across-base entropy at each position, and takes of weighted average
      of those entropy. The entropies at each position are weighted by the total
      importance at that position.

    Args:
        x: A non-negative, normalized (L, 4) motif or (N, L, 4) motif stack.

    Returns:
        The weighted base entropy as a float for a single motif or an array of floats
          for a motif stack. The values are bounded in [0, 1].

    Notes:
        When the entropy is too high, the motif is likely noise and you may want to
          filter it out. You will need to tune the threshold for identifying these high
          entropy motifs for your particular setting, but you may want to start with a
          threshold of > 0.5.
    """
    validate_motif_stack_entropy(x)
    across_base_entropy = normalized_last_axis_entropy(x)  # (N, L, 1)
    position_importance = np.sum(x, axis=2, keepdims=True)  # (N, L, 1)
    return np.sum(across_base_entropy * position_importance, axis=(1, 2))  # (N, )


@calculate_metrics
def calculate_weighted_position_entropy(x: np.ndarray) -> float | np.ndarray:
    """Calculate the base-weighted across-position entropy of a motif or motif stack.

    Computes the across-position entropy for each base, and takes the weighted average
      of those entropies. The entropies of each base are weighted by the total
      importance of that position.

    Args:
        x: A non-negative, normalized (L, 4) motif or (N, L, 4) motif stack.

    Returns:
        The weighted position entropy as a float for a single motif or an array of
          floats for a motif stack. The values are bounded in [0, 1].

    Notes:
        When the entropy is too high, the motif is a broad, noisy motif, and you may
          want to filter it out. You will need to tune the threshold for identifying
          these high entropy motifs for your particular setting, but you may want to
          start with a threshold of > 0.71.
    """
    validate_motif_stack_entropy(x)
    across_position_entropy = np.stack(
        [normalized_last_axis_entropy(x[:, :, i]).squeeze(axis=-1) for i in range(x.shape[2])],
        axis=1,
    )  # (N, 4)
    base_importance = np.sum(x, axis=1)  # (N, 4)
    return np.sum(across_position_entropy * base_importance, axis=1)  # (N, )


@calculate_metrics
def calculate_position_vs_base_entropy(x: np.ndarray) -> float | np.ndarray:
    """Calculate across-position * (1 - across-base) entropy for a motif or motif stack.

    Computes the across-position entropy of each motif by summing the importance across
      all bases at each position. Then, computes the across-base entropy of each motif
      by summing the importance across all positions for each base. Then, computes the
      combined score of across-position entropy * (1 - across-base entropy).

    Args:
        x: A non-negative, normalized (L, 4) motif or (N, L, 4) motif stack.

    Returns:
        The position versus base entropy ratio as a float for a single motif or an array
          of floats for a motif stack. The values are bounded in [0, 1].

    Notes:
        When the entropy is too high, the motif is a broad, noisy motif, and you may
          want to filter it out. You will need to tune the threshold for identifying
          these high entropy motifs for your particular setting, but you may want to
          start with a threshold of > 0.45.
    """
    validate_motif_stack_entropy(x)
    across_position_entropy = normalized_last_axis_entropy(
        np.sum(x, axis=2)
    ).squeeze(axis=-1)  # (N, )
    across_base_entropy = normalized_last_axis_entropy(
        np.sum(x, axis=1)
    ).squeeze(axis=-1)  # (N, )
    return across_position_entropy * (1 - across_base_entropy)


@calculate_metrics
def calculate_copair_entropy(x: np.ndarray) -> float | np.ndarray:
    """Calculate a measure of copair entropy of a motif or motif stack.

    Transforms a motif into a co-pair format where each channel represents the
      co-occurrence of two bases at the same position. Then, the copair values are
      normalized and the across-position and across-base entropies are computed. Then,
      the combined score of across-position entropy * (1 - across-base entropy) is
      computed just like in calculate_position_vs_base_entropy().

    Args:
        x: A non-negative, normalized (L, 4) motif or (N, L, 4) motif stack.

    Returns:
        The copair entropy as a float for a single motif or an array of floats for a
          motif stack. The values are bounded in [0, 1].

    Notes:
        When the entropy is too high, the motif is likely noise and you may want to
          filter it out. You will need to tune the threshold for identifying these high
          entropy motifs for your particular setting, but you may want to start with a
          threshold of > 0.35.
    """
    validate_motif_stack_entropy(x)
    # Calculate copair
    x_cross = x[:, :, :, np.newaxis] @ x[:, :, np.newaxis, :]  # (N, L, 4, 4)
    copair_mask = np.triu(np.ones(x.shape[2]), k=1).astype(np.bool_)
    copair = x_cross[:, :, copair_mask]  # (N, L, 6)
    copair_sum = np.sum(copair, axis=(1, 2), keepdims=True)
    copair = np.divide(copair, copair_sum, out=np.zeros_like(copair), where=(copair_sum != 0))  # Normalize copair
    # across-position entropy * (1 - across-base entropy) for copair
    across_position_entropy = normalized_last_axis_entropy(
        np.sum(copair, axis=2)
    ).squeeze(axis=-1)  # (N, )
    across_base_entropy = normalized_last_axis_entropy(
        np.sum(copair, axis=1)
    ).squeeze(axis=-1)  # (N, )
    return across_position_entropy * (1 - across_base_entropy)


@calculate_metrics
def calculate_copair_composition(x: np.ndarray) -> float | np.ndarray:
    """Calculate a measure of copair composition of a motif or motif stack.

    Computes a measure of how much of a motif can be represented by co-occurring pairs
      of bases. This is done by computing the copair score at each position for a given
      copair, which is 2 * min(base1, base2) at that position. Then, the max copair
      score at each position is computed and summed across the length of the motif.

    Args:
        x: A non-negative, normalized (L, 4) motif or (N, L, 4) motif stack.

    Returns:
        The copair entropy as a float for a single motif or an array of floats for a
          motif stack. The values are bounded in [0, 1].

    Notes:
        When the composition is too high, the motif is likely noise, and you may want to
          filter it out. You will need to tune the threshold for identifying these high
          composition motifs for your particular setting, but you may want to start with a
          threshold of > 0.41.
    """
    validate_motif_stack_entropy(x)
    # Calculate copair
    N, L, K = x.shape
    num_copairs = K * (K - 1) // 2  # Number of unique copairs for K bases
    copair_scores = np.zeros((N, L, num_copairs), dtype=x.dtype)  # (N, L, 6)
    idx = 0
    for i in range(K):
        for j in range(i + 1, K):
            copair_scores[:, :, idx] = 2 * np.minimum(x[:, :, i], x[:, :, j])
            idx += 1
    # Overall copair composition
    return np.sum(np.max(copair_scores, axis=2), axis=1)  # (N, )


def _dinucleotide_entropy_even(x: np.ndarray) -> np.ndarray:
    """Dinucleotide entropy for an even-length (N, 2k, 4) motif stack."""
    x_even = x[:, 0::2, :]  # (N, k, 4)
    x_odd = x[:, 1::2, :]  # (N, k, 4)
    dinucleotide = (
        x_even[:, :, :, np.newaxis] @ x_odd[:, :, np.newaxis, :]
    )  # (N, k, 4, 4)
    dinucleotide = np.reshape(
        dinucleotide, (dinucleotide.shape[0], dinucleotide.shape[1], x.shape[2] ** 2)
    )  # (N, k, 16)
    dinucleotide_sum = np.sum(dinucleotide, axis=(1, 2), keepdims=True)
    dinucleotide = np.divide(
        dinucleotide, dinucleotide_sum, out=np.zeros_like(dinucleotide), where=(dinucleotide_sum != 0)
    )  # Normalize dinucleotide
    # across-position entropy * (1 - across-base entropy) for dinucleotide
    across_position_entropy = normalized_last_axis_entropy(
        np.sum(dinucleotide, axis=2)
    ).squeeze(axis=-1)  # (N, )
    across_base_entropy = normalized_last_axis_entropy(
        np.sum(dinucleotide, axis=1)
    ).squeeze(axis=-1)  # (N, )
    return across_position_entropy * (1 - across_base_entropy)


@calculate_metrics
def calculate_dinucleotide_entropy(x: np.ndarray) -> float | np.ndarray:
    """Calculate a measure of dinucleotide entropy of a motif or motif stack.

    Transforms a motif into a dinucleotide format where each channel represents the
      occurrence of one base at a position and another base at the next position. Then,
      the dinucleotide values are normalized and the across-position and across-base
      entropies are computed. Then, the combined score of
      across-position entropy * (1 - across-base entropy) is computed just like in
      calculate_position_vs_base_entropy().

    Args:
        x: A non-negative, normalized (L, 4) motif or (N, L, 4) motif stack.

    Returns:
        The dinucleotide entropy as a float for a single motif or an array of floats for
          a motif stack. The values are bounded in [0, 1].

    Notes:
        When the entropy is too high, the motif is likely a repeat or GC content, and
          you may want to filter it out. You will need to tune the threshold for
          identifying these high entropy motifs for your particular setting, but you may
          want to start with a threshold of > 0.42.
    """
    validate_motif_stack_entropy(x)
    L = x.shape[1]
    if L < 2:
        return np.zeros(x.shape[0], dtype=float)
    if L % 2 == 0:
        return _dinucleotide_entropy_even(x)
    # Odd lengths: average both phase offsets (dropping last vs dropping first) for strand symmetry
    return 0.5 * (
        _dinucleotide_entropy_even(x[:, :-1, :])
        + _dinucleotide_entropy_even(x[:, 1:, :])
    )


@calculate_metrics
def calculate_dinucleotide_alternating_composition(x: np.ndarray) -> float | np.ndarray:
    """Calculate a measure of dinucleotide composition of a motif or motif stack.

    Computes a measure of how much of a motif can be represented by an alternating
      dinucleotide sequence. This is done by computing the dinucleotide mass at each
      pair of positions, which is the sum of contributions by both bases. Then, the
      highest total importance across all possible non-repeating dinucleotides is
      returned.

    Args:
        x: A non-negative, normalized (L, 4) motif or (N, L, 4) motif stack.

    Returns:
        The dinucleotide composition as a float for a single motif or an array of floats for
          a motif stack. The values are bounded in [0, 1].

    Notes:
        When the composition is too high, the motif is likely a repeat or GC content,
          and you may want to filter it out. You will need to tune the threshold for
          identifying these high composition motifs for your particular setting, but you
          may want to start with a threshold of > 0.88.
        This metric does not respond to repeats that do not have a regular, even spacing
          between them like CG---CG. It is recommended to pair this metric with
          calculate_dinucleotide_score() to capture all dinucleotide patterns. You can
          be a little looser with this filter and a little stricter with
          calculate_dinucleotide_score().
    """
    validate_motif_stack_entropy(x)
    # Calculate dinucleotide
    L = x.shape[1]
    even_idxs = np.arange(0, L, 2)
    odd_idxs = np.arange(1, L, 2)
    x_even = x[:, even_idxs, :]  # (N, ceil(L/2), 4)
    x_odd = x[:, odd_idxs, :]  # (N, floor(L/2), 4)
    x_even_bases = np.sum(x_even, axis=1)  # (N, 4)
    x_odd_bases = np.sum(x_odd, axis=1)  # (N, 4)
    # Compute dinucleotide composition
    dinucleotide_composition = (
        x_even_bases[:, :, np.newaxis] + x_odd_bases[:, np.newaxis, :]
    )  # (N, 4, 4)
    dinucleotide_composition *= (
        1 - np.eye(x.shape[2])[np.newaxis, :, :]
    )  # Remove diagonal (self-pairs)
    return np.max(dinucleotide_composition, axis=(1, 2))


@calculate_metrics
def calculate_dinucleotide_score(x: np.ndarray) -> float | np.ndarray:
    """Calculate a measure of dinucleotide occurrence of a motif or motif stack.

    Computes a score of how much of the motif contains the same dinucleotide pair
      repeatedly. This is done by computing a dinucleotide score at each position
      as the geometric mean of the importance of one base at that position and the
      importance of the other base at the subsequent position. Then, this score is
      summed across the length of the motif. The highest dinucleotide score across all
      possible non-repeating dinucleotides is returned.

    Args:
        x: A non-negative, normalized (L, 4) motif or (N, L, 4) motif stack.

    Returns:
        The dinucleotide score as a float for a single motif or an array of floats for
          a motif stack. The values are bounded in [0, 1].

    Notes:
        When the composition is too high, the motif is likely a repeat or GC content,
          and you may want to filter it out. You will need to tune the threshold for
          identifying these high composition motifs for your particular setting, but you
          may want to start with a threshold of > 0.44.
        This metric can be overly sensitive to repeating patterns even if the entire
          motif is not repeating. It is recommended to pair this metric with
          calculate_dinucleotide_alternating_composition() to capture all dinucleotide
          patterns. You should be a little stricter with this filter and can be a
          little looser with calculate_dinucleotide_alternating_composition().
    """
    validate_motif_stack_entropy(x)
    # Calculate dinucleotide
    x_0 = x[:, :-1, :]  # (N, L-1, 4)
    x_1 = x[:, 1:, :]  # (N, L-1, 4)
    dinucleotide_scores = np.sqrt(
        x_0[:, :, :, np.newaxis] @ x_1[:, :, np.newaxis, :]
    )  # (N, L-1, 4, 4)
    dinucleotide_scores *= (
        1 - np.eye(x.shape[2])[np.newaxis, np.newaxis, :, :]
    )  # Remove diagonal (self-pairs)
    return np.max(np.sum(dinucleotide_scores, axis=1), axis=(1, 2))  # (N, )

@calculate_metrics
def calculate_truncated(x: np.ndarray, threshold: float = 0.1) -> bool | np.ndarray:
    """Calculate whether a motif or motif stack is truncated.

    A motif is classified as truncated if the max peak position is in the first 10%
      or last 10% of the motif. The max peak position is the position with the highest
      absolute importance, summed across all bases.

    Args:
        x: A non-negative, normalized (L, 4) motif or (N, L, 4) motif stack.
        threshold: Fraction of the motif length to consider as the start and end of the
          motif for classifying truncation.
    Returns:
        A boolean for a single motif or an array of booleans for a motif stack indicating
          whether each motif is truncated.
    """
    max_pos = np.argmax(np.sum(np.abs(x), axis=2), axis=1)  # (N, )
    motif_length = x.shape[1]
    return (max_pos < threshold * motif_length) | (motif_length - 1 - max_pos < threshold * motif_length)


@calculate_metrics
def calculate_possum_vs_negsum(x: np.ndarray) -> float | np.ndarray:
    """Calculate the ratio of the sum of positive values to the absolute value of the sum of negative values in a motif or motif stack.

    This metric is calculated by taking the sum of all positive values and the absolute value
      of the sum of all negative values across all positions and bases in the motif, then
      dividing the larger by the smaller. This metric captures how much stronger the
      overall positive signal is compared to the overall negative signal in a motif.

    Args:
        x: A (L, K) motif or (N, L, K) motif stack.

    Returns:
        The ratio of the sum of positive values vs. the absolute value of the sum of
          negative values as a float for a single motif or an array of floats for a
          motif stack. The values are bounded in [0, inf).

    Notes:
        - When this ratio is close to 1, the motif has equal positive and negative signal
          that is close in magnitude. This suggests that the motif may be noisy.
        - When either positive or negative signal is 0, the ratio will be +inf.
        - When both positive and negative signal are 0, the ratio will be 0.
    """
    validate_motif_stack_standard(x)

    sum_positive = np.sum(x * (x > 0), axis=(1, 2))         # (N,)
    abs_sum_negative = np.abs(np.sum(x * (x < 0), axis=(1, 2)))     # (N,)

    pos_dominant = sum_positive >= abs_sum_negative

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(
            pos_dominant,
            sum_positive / abs_sum_negative,
            abs_sum_negative / sum_positive,
        )

    # Handle 0/0 explicitly
    both_zero = (sum_positive == 0) & (abs_sum_negative == 0)
    ratio = np.where(both_zero, 0.0, ratio)

    return ratio


@calculate_metrics
def calculate_posmax_vs_negmax(x: np.ndarray) -> float | np.ndarray:
    """Calculate the ratio of the dominant signal to the weaker signal in a motif or motif stack.

    This metric is calculated by taking the maximum positive value and the absolute value
      of the minimum negative value across all positions and bases in the motif, then
      dividing the larger by the smaller. This metric captures how much stronger the
      dominant signal is compared to the weaker signal in a motif.

    Args:
        x: A (L, K) motif or (N, L, K) motif stack.

    Returns:
        The ratio of the dominant signal vs. the weaker signal as a float for a
          single motif or an array of floats for a motif stack. The values are bounded in
          [1, inf).

    Notes:
        - When this ratio is close to 1, the motif has equal positive and negative signal
          that is close in magnitude. This suggests that the motif may be noisy.
        - When either positive or negative signal is 0, the ratio will be +inf.
        - When both positive and negative signal are 0, the ratio will be 0.
    """
    validate_motif_stack_standard(x)

    max_positive = np.maximum(np.max(x, axis=(1, 2)), 0)        # (N,)
    abs_min_negative = np.maximum(-np.min(x, axis=(1, 2)), 0)       # (N,)

    pos_dominant = max_positive >= abs_min_negative

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(
            pos_dominant,
            max_positive / abs_min_negative,
            abs_min_negative / max_positive,
        )

    # Handle 0/0 explicitly
    both_zero = (max_positive == 0) & (abs_min_negative == 0)
    ratio = np.where(both_zero, 0.0, ratio)

    return ratio


@calculate_metrics
def calculate_max_vs_mean(x: np.ndarray) -> float | np.ndarray:
    """Calculate the ratio of the max value to the mean value in a motif or motif stack.

    This metric is calculated by taking the maximum absolute value across all positions and
      bases in the motif, and dividing it by the mean absolute value across all positions
      and bases in the motif. This metric captures how much stronger the strongest signal
      is compared to the average signal in a motif.

    Args:
        x: A (L, K) motif or (N, L, K) motif stack.

    Returns:
        The ratio of the max value to the mean value as a float for a single motif or an
          array of floats for a motif stack. The values are bounded in [0, inf).

    Notes:
        When this ratio is very high, it means that the motif has a very strong peak 
        compared to the rest of the signal. This suggests that the motif has a 
        very sharp peak.
    """
    validate_motif_stack_standard(x)
    max_abs = np.max(np.abs(x), axis=(1, 2))  # (N, )
    mean_abs = np.mean(np.abs(x), axis=(1, 2))  # (N, )
    return np.divide(
        max_abs,
        mean_abs,
        out=np.zeros_like(max_abs, dtype=x.dtype),
        where=(mean_abs != 0),
    )
