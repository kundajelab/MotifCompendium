import functools
import multiprocessing
import os
import re

import h5py
import numpy as np
import pandas as pd

import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.motif as utils_motif


####################
# PUBLIC FUNCTIONS #
####################
def which_file_load_failed(func):
    """Decorator to say which file failed to load.

    Helps identify which file load failed. Helps in multiprocessing settings.
    """

    @functools.wraps(func)
    def wrapper(file_loc, *args, **kwargs):
        if not os.path.exists(file_loc):
            raise FileNotFoundError(f"File {file_loc} not found.")
        file_size = os.path.getsize(file_loc)
        if file_loc.endswith(".h5") and file_size < 2000:
            raise ValueError(
                f"File {file_loc} is likely empty (size: {file_size} bytes)."
            )
        elif file_size <= 0:
            raise ValueError(f"File {file_loc} is empty (size: {file_size} bytes).")
        try:
            result = func(file_loc, *args, **kwargs)
            return result
        except Exception as e:
            raise ValueError(f"Failed to load file {file_loc}.") from e

    return wrapper


def load_modiscos(
    modisco_dict: dict[str, str],
    score_type: str = "contrib_scores",
    load_subpatterns: bool = False,
    modisco_region_width: int = 400,
) -> tuple[
    np.ndarray, list[str], list[int], list[str], list[str], list[float], list[float]
]:
    """Load motifs, names, and other per-motif information from multiple Modisco files.

    Motifs from each Modisco file are extracted by calling load_modisco(). The results
      are then concatenated. Parallelizes the loading if config.get_max_cpus() > 1.

    Args:
        modisco_dict: A dictionary from model name to Modisco file path.
        load_subpatterns: Whether or not to load subpatterns from the Modisco file. If
          True, motifs will be loaded at the subpattern level. If False, motifs will be
          loaded at the pattern level.
        modisco_region_width: The region width used during Modisco. This argument only
          needs to be specified if using a non-standard region width.

    Returns:
        A tuple of motifs, motif names, number of seqlets per motifs, model names,
          whether the motifs were positive or negative patterns, the mean seqlet
          distance with respect to the Modisco region start position, and the mean
          seqlet contribution.

    Notes:
        Assumes that all motifs are stored within "pos_patterns" or "neg_patterns".
        Motifs are returned as a normalized (N, 30, 4) 4 channel motif stack.
    """
    # Determine the number of processes to use
    num_processes = min(
        utils_config.get_max_cpus(), multiprocessing.cpu_count()
    )  # don't use more CPUs than available
    if num_processes == 1 or len(modisco_dict) == 1:
        # Load serially
        (
            motifs,
            motif_names,
            seqlet_counts,
            model_names,
            posnegs,
            avgdist_summits,
        ) = ([], [], [], [], [], [])
        for m_name, m_loc in modisco_dict.items():
            (
                m_motifs,
                m_motif_names,
                m_seqlet_counts,
                m_posnegs,
                m_avgdist_summits,
            ) = load_modisco(
                m_loc,
                score_type=score_type,
                load_subpatterns=load_subpatterns,
                modisco_region_width=modisco_region_width,
            )
            m_motif_names = [f"{m_name}-{x}" for x in m_motif_names]
            motifs.append(m_motifs)
            motif_names += m_motif_names
            seqlet_counts += m_seqlet_counts
            model_names += [m_name] * len(m_motif_names)
            posnegs += m_posnegs
            avgdist_summits += m_avgdist_summits
        # Pad motifs to max length
        max_length = max(x.shape[1] for x in motifs)
        motifs = [utils_motif.pad_motif(x, pad_to=max_length) for x in motifs]
        # Concatenate motifs
        motifs = np.concatenate(motifs, axis=0)
    else:
        m_names, m_locs = [], []
        for m_name, m_loc in modisco_dict.items():
            m_names.append(m_name)
            m_locs.append(m_loc)
        payloads = [
            (m_loc, score_type, load_subpatterns, modisco_region_width) for m_loc in m_locs
        ]
        with multiprocessing.Pool(processes=num_processes) as p:
            results = p.starmap(load_modisco, payloads)
        (
            motifs,
            motif_names,
            seqlet_counts,
            model_names,
            posnegs,
            avgdist_summits,
        ) = ([], [], [], [], [], [])
        for i, r in enumerate(results):
            (
                m_motifs,
                m_motif_names,
                m_seqlet_counts,
                m_posnegs,
                m_avgdist_summits,
            ) = r
            m_motif_names = [f"{m_names[i]}-{x}" for x in m_motif_names]
            motifs.append(m_motifs)
            motif_names += m_motif_names
            seqlet_counts += m_seqlet_counts
            model_names += [m_names[i]] * len(m_motif_names)
            posnegs += m_posnegs
            avgdist_summits += m_avgdist_summits
        # Pad motifs to max length
        max_length = max(x.shape[1] for x in motifs)
        motifs = [utils_motif.pad_motif(x, pad_to=max_length) for x in motifs]
        # Concatenate motifs
        motifs = np.concatenate(motifs, axis=0)
    return (
        motifs,
        motif_names,
        seqlet_counts,
        model_names,
        posnegs,
        avgdist_summits,
    )


@which_file_load_failed
def load_modisco(
    modisco_file: str,
    score_type: str = "contrib_scores",
    load_subpatterns: bool = False,
    modisco_region_width: int = 400,
) -> tuple[np.ndarray, list[str], list[int], list[str], list[float], list[float]]:
    """Load motifs, names, and other per-motif information from a single Modisco file.

    Each motif from a Modisco results file is extracted/
      The motif names, number of seqlets per motif, whether the motifs are positive or
      negative patterns, the mean seqlet distance with respect to the Modisco region
      start position, and the mean seqlet contribution are also returned.

    Args:
        modisco_file: A Modisco file path.
        score_type: The type of scores to use for motif extraction. 
          Option:"contrib_scores", "hypothetical_contribs", or "sequence".
        load_subpatterns: Whether or not to load subpatterns from the Modisco file. If
          True, motifs will be loaded at the subpattern level. If False, motifs will be
          loaded at the pattern level.
        modisco_region_width: The region width used during Modisco. This argument only
          needs to be specified if using a non-standard region width.

    Returns:
        A tuple of motifs, motif names, number of seqlets per motifs, model names,
          whether the motifs were positive or negative patterns, the mean seqlet
          distance with respect to the Modisco region start position, and the mean
          seqlet contribution.

    Notes:
        Assumes that all motifs are stored within "pos_patterns" or "neg_patterns".
        Motifs are returned as a normalized (N, 30, 4) 4 channel motif stack.
    """
    motifs, motif_names, seqlet_counts, posnegs, avgdist_summits = (
        [],
        [],
        [],
        [],
        [],
    )
    with h5py.File(modisco_file, "r") as f:
        for pattern_type in ["pos_patterns", "neg_patterns"]:
            pattern_posneg = pattern_type.split("_")[0]
            if not pattern_type in f:
                continue
            for pattern in list(f[pattern_type]):
                # Subpatterns
                if load_subpatterns:
                    for subpattern in [
                        key
                        for key in list(f[pattern_type][pattern])
                        if "subpattern" in key
                    ]:
                        motif_sim, num_seqlets = _pattern_motif(
                            f[pattern_type][pattern][subpattern], score_type
                        )
                        motifs.append(motif_sim)
                        motif_names.append(f"{pattern_posneg}.{pattern}-{subpattern}")
                        seqlet_counts.append(num_seqlets)
                        posnegs.append(pattern_posneg)
                        avgdist_summits.append(
                            _median_peak_distance(
                                f[pattern_type][pattern][subpattern]["seqlets"],
                                motif_sim,
                                modisco_region_width,
                            )
                        )
                # Main patterns
                else:
                    motif_sim, num_seqlets = _pattern_motif(
                        f[pattern_type][pattern], score_type
                    )
                    motifs.append(motif_sim)
                    motif_names.append(f"{pattern_posneg}.{pattern}")
                    seqlet_counts.append(num_seqlets)
                    posnegs.append(pattern_posneg)
                    avgdist_summits.append(
                        _median_peak_distance(
                            f[pattern_type][pattern]["seqlets"],
                            motif_sim,
                            modisco_region_width,
                        )
                    )
    if len(motifs) == 0:
        raise ValueError(f"No motifs found in Modisco file {modisco_file}.")
    motifs = np.stack(motifs, axis=0)
    return motifs, motif_names, seqlet_counts, posnegs, avgdist_summits


def load_pfms(
    pfm_dict: dict[str, str],
    motif_length: int | None = None,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Load motifs and names from multiple files containing PFMs.

    Motifs from each file containing Position Frequency Matrices (PFMs) are extracted
      by calling load_pfm(). The results are then concatenated. Files in PFM or MEME
      format are supported. Parallelizes the loading if config.get_max_cpus() > 1.

    Args:
        pfm_dict: A dictionary from model name to path of file specyfing PFMs in PFM or
          MEME format.
        motif_length: If specified, all motifs will be set to this length using
          utils_motif.resize_motif(). If None, the motifs will be resized to match the
          length of the longest motif.

    Returns:
        A tuple of motifs and motif names.

    Notes:
        Only accepts files in the PFM or MEME file formats.
        Motifs are returned as a normalized (N, 30, 4) 4 channel motif stack.
    """
    # Determine the number of processes to use
    num_processes = min(
        utils_config.get_max_cpus(), multiprocessing.cpu_count()
    )  # don't use more CPUs than available
    if num_processes == 1 or len(pfm_dict) == 1:
        # Load serially
        motifs, motif_names, file_names = [], [], []
        for p_name, p_loc in pfm_dict.items():
            p_motifs, p_motif_names = load_pfm(p_loc, motif_length=motif_length)
            p_motif_names = [f"{p_name}-{x}" for x in p_motif_names]
            motifs.append(p_motifs)
            motif_names += p_motif_names
            file_names += [p_name] * len(p_motif_names)
        # Pad motifs to max length
        max_length = max(x.shape[1] for x in motifs)
        motifs = [utils_motif.pad_motif(x, pad_to=max_length) for x in motifs]
        # Concatenate motifs
        motifs = np.concatenate(motifs, axis=0)
    else:
        p_names, p_locs = [], []
        for p_name, p_loc in pfm_dict.items():
            p_names.append(p_name)
            p_locs.append(p_loc)
        payloads = [(p_loc, motif_length) for p_loc in p_locs]
        with multiprocessing.Pool(processes=num_processes) as p:
            results = p.starmap(load_pfm, payloads)
        motifs, motif_names, file_names = [], [], []
        for i, r in enumerate(results):
            p_motifs, p_motif_names = r
            p_motif_names = [f"{p_names[i]}-{x}" for x in p_motif_names]
            motifs.append(p_motifs)
            motif_names += p_motif_names
            file_names += [p_names[i]] * len(p_motif_names)
        # Pad motifs to max length
        max_length = max(x.shape[1] for x in motifs)
        motifs = [utils_motif.pad_motif(x, pad_to=max_length) for x in motifs]
        # Concatenate motifs
        motifs = np.concatenate(motifs, axis=0)
    return motifs, motif_names, file_names


@which_file_load_failed
def load_pfm(
    pfm_file: str,
    motif_length: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Load motifs and names from a file containing PFMs.

    Each Position Frequency Matrix (PFM) from the PFM file is extracted.
      The motif names are also returned. Files in PFM or MEME format are supported.

    Args:
        pfm_file: The PFM file path. The file must be in PFM or MEME format.
        motif_length: If specified, all motifs will be set to this length using
          utils_motif.resize_motif(). If None, the motifs will be resized to match the
          length of the longest motif.

    Returns:
        A tuple of motifs and motif names.

    Notes:
        Only accepts files in the PFM or MEME file formats.
        Motifs are returned as a normalized (N, 30, 4) 4 channel motif stack.
    """
    file_basename = os.path.basename(pfm_file).lower()
    if ("meme" in file_basename) or ("meme" in pfm_file and "pfm" not in file_basename):
        try:
            return _load_meme_file_meme_format(pfm_file, motif_length)
        except Exception as e:
            raise ValueError(
                f"Attempted to load {pfm_file} as a file in MEME format (due to 'meme' in the file name), but failed."
            ) from e
    elif "pfm" in file_basename:
        try:
            return _load_pfm_file_pfm_format(pfm_file, motif_length)
        except Exception as e:
            raise ValueError(
                f"Attempted to load {pfm_file} as a file in PFM format (due to 'pfm' in the file name), but failed."
            ) from e
    else:
        raise ValueError(
            f"Could not determine file format for {pfm_file}. Please have the file name include 'pfm' or 'meme'."
        )


#####################
# PRIVATE FUNCTIONS #
#####################
def _pattern_motif(pattern: h5py.Group, score_type: str) -> tuple[np.ndarray, int]:
    """The motif of a Modisco pattern or subpattern, and its number of seqlets.

    TF-MoDISco stores each (sub)pattern's mean over its seqlets for every track
      (contrib_scores, hypothetical_contribs, sequence), so the per-seqlet arrays need not
      be read. The stored mean is cast to the dtype that averaging the seqlets gives
      (float32), as motifs were before.
    """
    seqlets = pattern["seqlets"]
    mean_dtype = np.mean(np.zeros(1, dtype=seqlets[score_type].dtype)).dtype
    if score_type in pattern:
        motif = pattern[score_type][()].astype(mean_dtype)
    else:
        # Files that do not store the (sub)pattern mean (e.g. other or older TF-MoDISco
        #   versions): average the seqlets, as the stored dataset would be
        motif = np.mean(seqlets[score_type][()], axis=0)
    if "n_seqlets" in seqlets:
        num_seqlets = int(seqlets["n_seqlets"][0])
    else:
        num_seqlets = seqlets[score_type].shape[0]
    return motif, num_seqlets


def _median_peak_distance(
    seqlets: h5py.Group, motif_sim: np.ndarray, modisco_region_width: int
) -> float:
    """Median distance of the motif peak from the Modisco region center, over seqlets.

    Seqlets are stored oriented, so for a reverse complement seqlet the motif peak at
      index p lies at position end - 1 - p of the region, not start + p.
    """
    peak = np.unravel_index(np.abs(motif_sim).argmax(), motif_sim.shape)[0]  # Motif peak
    peak_pos = seqlets["start"][:] + peak
    if "is_revcomp" in seqlets:
        peak_pos = np.where(seqlets["is_revcomp"][:], seqlets["end"][:] - 1 - peak, peak_pos)
    return np.median(np.abs(peak_pos - (modisco_region_width // 2)))  # Modisco region half-width


def _sequence_importance_from_seqlets(seqlets: np.ndarray, ic: bool) -> np.ndarray:
    """Compute a sequence importance matrix representation of a motif from seqlets.

    Seqlets are normalized, averaged, optionally information content scaled, and then renormalized.

    Args:
        x: An (N, L, 4) stack of N seqlets.

    Returns:
        An (L, 4) sequence importance matrix.

    Note:
        The returned motif will be non-negative and have a sum equal to 1.
    """
    # INPUT = (N, L, 4)
    # Normalize
    seqlet_sums = np.sum(np.abs(seqlets), axis=(1, 2), keepdims=True)
    if np.any(seqlet_sums == 0) or np.isnan(seqlet_sums).any():
        raise ValueError("Seqlets contain zero or NaN values.")
    seqlets_normalized = seqlets / seqlet_sums
    # Average and normalize
    seqlets_avg = np.mean(seqlets_normalized, axis=0)
    seqlets_avg = seqlets_avg / np.sum(np.abs(seqlets_avg))
    # Information content scaling
    if ic:
        seqlets_avg = utils_motif.ic_scale(seqlets_avg)
        seqlets_avg = seqlets_avg / np.sum(np.abs(seqlets_avg))
    return seqlets_avg


@which_file_load_failed
def _load_pfm_file_pfm_format(
    pfm_file: str, motif_length: int | None
) -> tuple[np.ndarray, list[str]]:
    """Load motifs and names from a file in PFM format."""
    # Check file
    names = []
    pfms = []
    active_pfm = False
    longest_motif_length = -1
    with open(pfm_file, "r") as f:
        for line in f:
            x = line.strip()
            if not x:  # Skip blank lines
                continue
            if active_pfm:
                if x.startswith(">"):
                    # submit (a header without matrix rows is no motif, as at the end of the file)
                    if len(current_pfm["A"]) > 0:
                        current_pfm_np = pd.DataFrame(current_pfm).to_numpy()
                        if motif_length is not None:
                            current_pfm_np = utils_motif.resize_motif(
                                current_pfm_np, motif_length, ic=True
                            )
                        longest_motif_length = max(
                            longest_motif_length, current_pfm_np.shape[0]
                        )
                        pfms.append(current_pfm_np)
                        names.append(current_pfm_name)
                    # restart
                    current_pfm_name = x[1:]
                    current_pfm = {"A": [], "C": [], "G": [], "T": []}
                else:
                    a, c, g, t = x.split()
                    a, c, g, t = float(a), float(c), float(g), float(t)
                    acgt = np.asarray([[a, c, g, t]])  # (1, 4)
                    current_pfm["A"].append(acgt[0, 0])
                    current_pfm["C"].append(acgt[0, 1])
                    current_pfm["G"].append(acgt[0, 2])
                    current_pfm["T"].append(acgt[0, 3])
            else:
                assert x.startswith(">")
                active_pfm = True
                current_pfm_name = x[1:]
                current_pfm = {"A": [], "C": [], "G": [], "T": []}
    # submit the last motif
    if active_pfm and len(current_pfm["A"]) > 0:
        current_pfm_np = pd.DataFrame(current_pfm).to_numpy()
        if motif_length is not None:
            current_pfm_np = utils_motif.resize_motif(current_pfm_np, motif_length, ic=True)
        longest_motif_length = max(longest_motif_length, current_pfm_np.shape[0])
        pfms.append(current_pfm_np)
        names.append(current_pfm_name)
    if len(pfms) == 0:
        raise ValueError(f"No motifs found in PFM file {pfm_file}.")
    # Resize
    pfms = [utils_motif.pad_motif(x, longest_motif_length) for x in pfms]
    pfms = np.stack(pfms, axis=0)
    return pfms, names


@which_file_load_failed
def _load_meme_file_meme_format(
    meme_file: str, motif_length: int | None
) -> tuple[np.ndarray, list[str]]:
    """Load motifs and names from a file in MEME format."""
    # Check file
    names = []
    pfms = []
    active_pfm = False
    looking_for_motif_info = False
    longest_motif_length = -1
    expected_w: int | None = None
    num_bases_remaining: int | None = None

    def _submit_current() -> None:
        nonlocal longest_motif_length, active_pfm
        current_pfm_np = pd.DataFrame(current_pfm).to_numpy()
        if motif_length is not None:
            current_pfm_np = utils_motif.resize_motif(
                current_pfm_np, motif_length, ic=True
            )
        longest_motif_length = max(longest_motif_length, current_pfm_np.shape[0])
        pfms.append(current_pfm_np)
        names.append(current_pfm_name)
        active_pfm = False

    with open(meme_file, "r") as f:
        for line in f:
            x = line.strip()
            if not x:  # Skip blank lines
                continue
            if active_pfm and not looking_for_motif_info:
                tokens = x.split()
                parsed = None
                if len(tokens) == 4:
                    try:
                        parsed = tuple(float(tok) for tok in tokens)
                    except ValueError:
                        parsed = None
                if num_bases_remaining is not None:
                    if parsed is None:
                        raise ValueError(
                            f"Truncated motif {current_pfm_name!r}: expected "
                            f"{expected_w} rows, got {len(current_pfm['A'])}."
                        )
                    a, c, g, t = parsed
                    current_pfm["A"].append(a)
                    current_pfm["C"].append(c)
                    current_pfm["G"].append(g)
                    current_pfm["T"].append(t)
                    num_bases_remaining -= 1
                    if num_bases_remaining == 0:
                        _submit_current()
                    continue
                if parsed is not None:
                    a, c, g, t = parsed
                    current_pfm["A"].append(a)
                    current_pfm["C"].append(c)
                    current_pfm["G"].append(g)
                    current_pfm["T"].append(t)
                    continue
                if len(current_pfm["A"]) > 0:
                    _submit_current()
                else:
                    active_pfm = False
            if (not active_pfm) or (looking_for_motif_info and x.startswith("MOTIF")):
                if x.startswith("MOTIF"):
                    active_pfm = True
                    # MOTIF identifier [alternate name]: the alternate name if it extends
                    #   the identifier, else identifier.alternate (identifier alone if none)
                    motif_tokens = x.split()
                    current_pfm_name = motif_tokens[-1]
                    if len(motif_tokens) > 2 and not motif_tokens[-1].startswith(motif_tokens[1]):
                        current_pfm_name = f"{motif_tokens[1]}.{motif_tokens[-1]}"
                    looking_for_motif_info = True
            elif looking_for_motif_info:
                if not x.startswith("letter-probability matrix"):
                    continue
                motif_info = x.split(":", 1)[1] if ":" in x else ""
                motif_info_dict = dict()
                for key, value in re.findall(r"(\S+?)=\s*(\S+)", motif_info):
                    motif_info_dict[key + "="] = (
                        int(float(value))
                        if float.is_integer(float(value))
                        else float(value)
                    )
                alength = motif_info_dict.get("alength=", 4)
                if alength != 4:
                    raise ValueError(f"Expected alength=4, got {alength}.")
                expected_w = motif_info_dict.get("w=")
                if expected_w is not None:
                    if not isinstance(expected_w, int) or expected_w <= 0:
                        raise ValueError(
                            f"Invalid motif width w={expected_w!r} for {current_pfm_name!r}."
                        )
                num_bases_remaining = expected_w
                looking_for_motif_info = False
                current_pfm = {"A": [], "C": [], "G": [], "T": []}
    if active_pfm and not looking_for_motif_info:
        if num_bases_remaining is not None and num_bases_remaining > 0:
            raise ValueError(
                f"Truncated motif {current_pfm_name!r}: expected {expected_w} rows, "
                f"got {len(current_pfm['A'])}."
            )
        if num_bases_remaining is None and len(current_pfm["A"]) > 0:
            _submit_current()
    if len(pfms) == 0:
        raise ValueError(f"No motifs found in MEME file {meme_file}.")
    # Resize
    pfms = [utils_motif.pad_motif(x, longest_motif_length) for x in pfms]
    pfms = np.stack(pfms, axis=0)
    return pfms, names
