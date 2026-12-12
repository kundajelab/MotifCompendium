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
    *,
    load_subpatterns: bool = False,
    normalize_over_seqlets: bool = False,
    modisco_region_width: int = 400,
    score_type: str = "contrib_scores",
) -> tuple[np.ndarray, pd.DataFrame]:
    """Load motifs, names, and other per-motif metadata from multiple Modisco files.

    Motifs and per-motif metadata from each Modisco file are extracted by calling
    load_modisco(). The results are then concatenated. Parallelizes the loading if
    utils_config.get_max_cpus() > 1.

    Args:
        modisco_dict: A dictionary from model name to Modisco file path.
        load_subpatterns: Whether or not to load subpatterns from the Modisco file. If
          True, motifs will be loaded at the subpattern level. If False, motifs will be
          loaded at the pattern level.
        normalize_over_seqlets: Whether or not to return motifs as normalized, seqlet-
          averaged motifs. If False, the motifs will be returned as is. If True, the
          seqlets will be normalized, averaged, and then re-normalized in order to
          construct the motifs. This option treats all seqlets as equally important
          regardless of their contribution magnitude.
        modisco_region_width: The region width used during Modisco. This argument only
          needs to be specified if using a non-standard region width.
        score_type: The Modisco track to build motifs from: "contrib_scores" (default),
          "hypothetical_contribs", or "sequence".

    Returns:
        Motifs and a metadata DataFrame. The motifs are returned as a (N, L, 4) motif
          stack. The metadata columns are: the motif name, the number of seqlets used to
          construct the motif, whether the motif was called positive or negative, the
          average contribution score of the motif, and (avgdist_summit) the median, over
          its seqlets, of the distance of the motif's peak from the center of the Modisco
          region.

    Note:
        Assumes that all motifs are stored within "pos_patterns" or "neg_patterns".
    """
    # Set up return lists
    motifs, metadatas = [], []
    # Determine the number of processes to use
    num_processes = min(
        utils_config.get_max_cpus(), multiprocessing.cpu_count()
    )  # don't use more CPUs than available
    # Load modisco files
    if num_processes == 1 or len(modisco_dict) == 1:
        # Load serially
        for m_name, m_loc in modisco_dict.items():
            m_motifs, m_metadata = load_modisco(
                m_loc,
                load_subpatterns,
                normalize_over_seqlets,
                modisco_region_width,
                score_type,
            )
            motifs.append(m_motifs)
            m_metadata["name"] = [f"{m_name}-{x}" for x in m_metadata["name"]]
            m_metadata["model"] = m_name
            metadatas.append(m_metadata)
    else:
        # Load in parallel
        m_names, m_locs = [], []
        for m_name, m_loc in modisco_dict.items():
            m_names.append(m_name)
            m_locs.append(m_loc)
        payloads = [
            (
                m_loc,
                load_subpatterns,
                normalize_over_seqlets,
                modisco_region_width,
                score_type,
            )
            for m_loc in m_locs
        ]
        with multiprocessing.Pool(processes=num_processes) as p:
            results = p.starmap(load_modisco, payloads)
        for i, r in enumerate(results):
            m_motifs, m_metadata = r
            motifs.append(m_motifs)
            m_metadata["name"] = [f"{m_names[i]}-{x}" for x in m_metadata["name"]]
            m_metadata["model"] = m_names[i]
            metadatas.append(m_metadata)
    # Pad motifs to max length
    max_length = max(x.shape[1] for x in motifs)
    motifs = [utils_motif.pad_motif(x, pad_to=max_length) for x in motifs]
    # Concatenate motifs
    motifs = np.concatenate(motifs, axis=0)
    metadata = pd.concat(metadatas, axis=0, ignore_index=True)
    # Return
    return motifs, metadata


@which_file_load_failed
def load_modisco(
    modisco_file: str,
    load_subpatterns: bool = False,
    normalize_over_seqlets: bool = False,
    modisco_region_width: int = 400,
    score_type: str = "contrib_scores",
) -> tuple[np.ndarray, pd.DataFrame]:
    """Load motifs, names, and other per-motif metadata from a single Modisco file.

    Each motif from the specified Modisco file is extracted. The motifs alongside per-
    motif metadata are returned. By default, the motifs are returned as is, but they can
    optionally be returned as normalized, seqlet-averaged motifs.

    Args:
        modisco_file: A Modisco file path.
        load_subpatterns: Whether or not to load subpatterns from the Modisco file. If
          True, motifs will be loaded at the subpattern level. If False, motifs will be
          loaded at the pattern level.
        normalize_over_seqlets: Whether or not to return motifs as normalized, seqlet-
          averaged motifs. If False, the motifs will be returned as is. If True, the
          seqlets will be normalized, averaged, and then renormalized in order to
          construct the motifs. This option treats all seqlets as equally important
          regardless of their contribution magnitude.
        modisco_region_width: The region width used during Modisco. This argument only
          needs to be specified if using a non-standard region width.
        score_type: The Modisco track to build motifs from: "contrib_scores" (default),
          "hypothetical_contribs", or "sequence".

    Returns:
        Motifs and a metadata pd.DataFrame. The motifs are returned as a (N, L, 4) motif
          stack. The metadata columns are: the motif name, the number of seqlets used to
          construct the motif, whether the motif was called positive or negative, the
          average contribution score of the motif, and (avgdist_summit) the median, over
          its seqlets, of the distance of the motif's peak from the center of the Modisco
          region.

    Note:
        Assumes that all motifs are stored within "pos_patterns" or "neg_patterns".
    """
    if score_type not in ["contrib_scores", "hypothetical_contribs", "sequence"]:
        raise ValueError(
            'score_type must be "contrib_scores", "hypothetical_contribs", or "sequence".'
        )
    # Set up return lists
    motifs, motif_names, num_seqlets, posnegs, avg_contribs, avgdist_summits = (
        [],
        [],
        [],
        [],
        [],
        [],
    )

    def _add_pattern(group: h5py.Group, name: str, posneg: str) -> None:
        # Motif: the (sub)pattern mean TF-MoDISco stores, or the normalized seqlet average
        modisco_motif = _pattern_mean(group, score_type)
        motif = (
            _normalized_motif_from_seqlets(group["seqlets"][score_type][()])
            if normalize_over_seqlets
            else modisco_motif
        )
        contrib_motif = (
            modisco_motif
            if score_type == "contrib_scores"
            else _pattern_mean(group, "contrib_scores")
        )
        motifs.append(motif)
        motif_names.append(name)
        num_seqlets.append(_num_seqlets(group["seqlets"], score_type))
        posnegs.append(posneg)
        avg_contribs.append(np.sum(contrib_motif))
        avgdist_summits.append(
            _median_peak_distance(group["seqlets"], motif, modisco_region_width)
        )

    # Load modisco file
    with h5py.File(modisco_file, "r") as f:
        for pattern_type in ["pos_patterns", "neg_patterns"]:
            pattern_posneg = pattern_type.split("_")[0]
            if pattern_type not in f:
                continue
            for pattern in list(f[pattern_type]):
                # Subpatterns
                if load_subpatterns:
                    for subpattern in [
                        key
                        for key in list(f[pattern_type][pattern])
                        if "subpattern" in key
                    ]:
                        _add_pattern(
                            f[pattern_type][pattern][subpattern],
                            f"{pattern_posneg}.{pattern}-{subpattern}",
                            pattern_posneg,
                        )
                # Main patterns
                else:
                    _add_pattern(
                        f[pattern_type][pattern],
                        f"{pattern_posneg}.{pattern}",
                        pattern_posneg,
                    )
    if len(motifs) == 0:
        raise ValueError(f"No motifs found in Modisco file {modisco_file}.")
    # Concatenate motifs and create metadata
    motifs = (
        np.stack(motifs, axis=0) if len(motifs) > 1 else motifs[0][np.newaxis, :, :]
    )
    metadata = pd.DataFrame(
        {
            "name": motif_names,
            "num_seqlets": num_seqlets,
            "posneg": posnegs,
            "avg_contrib": avg_contribs,
            "avgdist_summit": avgdist_summits,
        }
    )
    # Return
    return motifs, metadata


def load_pfms(
    pfm_dict: dict[str, str],
    *,
    motif_length: int | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Load motifs and names from multiple files containing PFMs.

    Motifs from each file containing Position Frequency Matrices (PFMs) are extracted
    by calling load_pfm(). The results are then concatenated. Files in PFM or MEME format
    are supported. Parallelizes the loading if utils_config.get_max_cpus() > 1.

    Args:
        pfm_dict: A dictionary from model name to path of file specyfing PFMs in PFM or
          MEME format.
        motif_length: If specified, all motifs will be set to this length using
          utils_motif.resize_motif(). If not provided, the motifs will be resized to
          match the length of the longest motif.

    Returns:
        A tuple of motifs and their metadata. The motifs are returned as a (N, L, 4) motif
          stack where L is motif_length if specified or the length of the longest motif
          otherwise; the metadata is a pd.DataFrame with one row per motif (its name, and in
          "file" the pfm_dict key of the file it came from).

    Note:
        Only accepts files in the PFM or MEME file formats.
    """
    # Setup return lists
    motifs, metadatas = [], []
    # Determine the number of processes to use
    num_processes = min(
        utils_config.get_max_cpus(), multiprocessing.cpu_count()
    )  # don't use more CPUs than available
    # Load
    if num_processes == 1 or len(pfm_dict) == 1:
        # Load serially
        for p_name, p_loc in pfm_dict.items():
            p_motifs, p_metadata = load_pfm(p_loc, motif_length=motif_length)
            motifs.append(p_motifs)
            p_metadata["file"] = p_name
            metadatas.append(p_metadata)
    else:
        p_names, p_locs = [], []
        for p_name, p_loc in pfm_dict.items():
            p_names.append(p_name)
            p_locs.append(p_loc)
        with multiprocessing.Pool(processes=num_processes) as p:
            # motif_length is keyword-only in load_pfm()
            results = p.map(
                functools.partial(load_pfm, motif_length=motif_length), p_locs
            )
        for i, r in enumerate(results):
            p_motifs, p_metadata = r
            motifs.append(p_motifs)
            p_metadata["file"] = p_names[i]
            metadatas.append(p_metadata)
    # Pad motifs to max length
    max_length = max(x.shape[1] for x in motifs)
    motifs = [utils_motif.pad_motif(x, pad_to=max_length) for x in motifs]
    # Concatenate motifs
    motifs = np.concatenate(motifs, axis=0)
    metadata = pd.concat(metadatas, axis=0, ignore_index=True)
    # Return
    return motifs, metadata


@which_file_load_failed
def load_pfm(
    pfm_file: str, *, motif_length: int | None = None
) -> tuple[np.ndarray, pd.DataFrame]:
    """Load motifs and per-motif metadata from a single file containing PFMs.

    Each Position Frequency Matrix (PFM) from the PFM file is extracted. The motifs are
      returned as is, whether or not they actually adhere to the PFM definition. The
      length of each motif is set to the length of the longest motif or to motif_length
      if specified. Files in PFM or MEME format are supported.

    Args:
        pfm_file: The PFM file path. The file must be in PFM or MEME format.
        motif_length: If specified, all motifs will be set to this length using
          utils_motif.resize_motif(). If None, the motifs will be resized to match the
          length of the longest motif.

    Returns:
        Motifs and a metadata pd.DataFrame. The motifs are returned as a (N, L, 4) motif
          stack.

    Note:
        Only accepts files in the PFM or MEME file formats.
    """
    if not os.path.exists(pfm_file):
        raise FileNotFoundError(f"{pfm_file} not found.")
    # Determine the format from the first non-blank line, else from the file name
    first_line = ""
    with open(pfm_file, "r") as f:
        for line in f:
            if line.strip():
                first_line = line.strip()
                break
    file_basename = os.path.basename(pfm_file).lower()
    if first_line.startswith(">"):
        return _load_pfm_file_pfm_format(pfm_file, motif_length=motif_length)
    elif first_line.startswith("MEME"):
        return _load_meme_file_meme_format(pfm_file, motif_length=motif_length)
    elif "meme" in file_basename:
        return _load_meme_file_meme_format(pfm_file, motif_length=motif_length)
    elif "pfm" in file_basename:
        return _load_pfm_file_pfm_format(pfm_file, motif_length=motif_length)
    else:
        raise ValueError(
            f"Could not determine file format for {pfm_file} from its first line or its"
            " name (PFM files start with '>', MEME files with 'MEME')."
        )


#####################
# PRIVATE FUNCTIONS #
#####################
def _normalized_motif_from_seqlets(seqlets: np.ndarray) -> np.ndarray:
    """Compute a normalized motif from seqlets.

    Seqlets are normalized, averaged, and then renormalized.

    Args:
        x: An (N, L, 4) stack of N seqlets.

    Returns:
        An (L, 4) sequence importance matrix.
    """
    dtype = seqlets.dtype if np.issubdtype(seqlets.dtype, np.floating) else np.float64
    seqlets_f = np.asarray(seqlets, dtype=dtype)
    norms = np.sum(np.abs(seqlets_f), axis=(1, 2), keepdims=True)
    normalized_seqlets = np.divide(
        seqlets_f, norms, out=np.zeros_like(seqlets_f), where=(norms != 0)
    )
    averaged_normalized_seqlets = np.mean(normalized_seqlets, axis=0)
    avg_norm = np.sum(np.abs(averaged_normalized_seqlets))
    motif = (
        averaged_normalized_seqlets / avg_norm
        if avg_norm != 0
        else np.zeros_like(averaged_normalized_seqlets)
    )
    return motif


def _pattern_mean(pattern: h5py.Group, score_type: str) -> np.ndarray:
    """The mean over seqlets of a Modisco (sub)pattern, for one track.

    TF-MoDISco stores each (sub)pattern's mean over its seqlets for every track
    (contrib_scores, hypothetical_contribs, sequence) as a float64 dataset; it is cast to
    the dtype that averaging the seqlets gives (float32 for float32 seqlets). Files that do
    not store it (e.g. other or older TF-MoDISco versions) get the mean of the seqlets.
    """
    seqlets = pattern["seqlets"][score_type]
    mean_dtype = np.mean(np.zeros(1, dtype=seqlets.dtype)).dtype
    if score_type in pattern:
        return pattern[score_type][()].astype(mean_dtype)
    return np.mean(seqlets[()], axis=0)


def _num_seqlets(seqlets: h5py.Group, score_type: str) -> int:
    """The number of seqlets of a Modisco (sub)pattern, without reading the seqlets."""
    if "n_seqlets" in seqlets:
        return int(seqlets["n_seqlets"][0])
    return seqlets[score_type].shape[0]


def _median_peak_distance(
    seqlets: h5py.Group,
    motif: np.ndarray,
    modisco_region_width: int,
) -> float:
    """Median distance of the motif peak from the Modisco region center, over seqlets.

    Seqlets are stored oriented, so for a reverse complement seqlet the motif peak at
    index p lies at position end - 1 - p of the region, not start + p.
    """
    peak = np.unravel_index(np.abs(motif).argmax(), motif.shape)[0]  # Motif peak
    peak_pos = seqlets["start"][:] + peak  # Start position + motif peak
    if "is_revcomp" in seqlets:
        peak_pos = np.where(
            seqlets["is_revcomp"][:], seqlets["end"][:] - 1 - peak, peak_pos
        )
    distances = np.abs(peak_pos - (modisco_region_width // 2))  # Region half-width
    return np.median(distances)


@which_file_load_failed
def _load_pfm_file_pfm_format(
    pfm_file: str, motif_length: int | None
) -> tuple[np.ndarray, pd.DataFrame]:
    """Load motifs and names from a file in PFM format."""
    # Set up return lists
    motifs = []
    names = []
    # Prepare file parsing
    active_motif = False
    longest_motif_length = -1

    def _submit(current_motif: dict, current_motif_name: str) -> None:
        nonlocal longest_motif_length
        current_motif_np = pd.DataFrame(current_motif).to_numpy()
        if motif_length is not None:
            current_motif_np = utils_motif.resize_motif(
                current_motif_np, motif_length, ic=True
            )
        longest_motif_length = max(longest_motif_length, current_motif_np.shape[0])
        motifs.append(current_motif_np)
        names.append(current_motif_name)

    # Parse file
    with open(pfm_file, "r") as f:
        for line in f:
            x = line.strip()
            if not x:  # Skip blank lines
                continue
            if active_motif:
                if x.startswith(">"):
                    # Submit
                    if len(current_motif["A"]) > 0:
                        _submit(current_motif, current_motif_name)
                    # Restart
                    current_motif_name = x[1:]
                    current_motif = {"A": [], "C": [], "G": [], "T": []}
                else:
                    a, c, g, t = x.split()
                    a, c, g, t = float(a), float(c), float(g), float(t)
                    current_motif["A"].append(a)
                    current_motif["C"].append(c)
                    current_motif["G"].append(g)
                    current_motif["T"].append(t)
            else:
                if not x.startswith(">"):
                    raise ValueError(f"Expected a '>' header line, found: {x}")
                active_motif = True
                current_motif_name = x[1:]
                current_motif = {"A": [], "C": [], "G": [], "T": []}
    # Submit the last motif
    if active_motif and len(current_motif["A"]) > 0:
        _submit(current_motif, current_motif_name)
    if len(motifs) == 0:
        raise ValueError(f"No motifs found in PFM file {pfm_file}.")
    # Concatenate motifs and create metadata
    motifs = [utils_motif.pad_motif(x, longest_motif_length) for x in motifs]
    motifs = (
        np.stack(motifs, axis=0) if len(motifs) > 1 else motifs[0][np.newaxis, :, :]
    )
    metadata = pd.DataFrame({"name": names})
    # Return
    return motifs, metadata


@which_file_load_failed
def _load_meme_file_meme_format(
    meme_file: str, motif_length: int | None
) -> tuple[np.ndarray, pd.DataFrame]:
    """Load motifs and names from a file in MEME format."""
    # Set up return lists
    motifs = []
    names = []
    # Prepare file parsing
    active_motif = False
    looking_for_motif_info = False
    longest_motif_length = -1
    expected_w: int | None = None
    num_bases_remaining: int | None = None

    def _submit_current() -> None:
        nonlocal longest_motif_length, active_motif
        current_motif_np = pd.DataFrame(current_motif).to_numpy()
        if motif_length is not None:
            current_motif_np = utils_motif.resize_motif(
                current_motif_np, motif_length, ic=True
            )
        longest_motif_length = max(longest_motif_length, current_motif_np.shape[0])
        motifs.append(current_motif_np)
        names.append(current_motif_name)
        active_motif = False

    # Parse file
    with open(meme_file, "r") as f:
        for line in f:
            x = line.strip()
            if not x:  # Skip blank lines
                continue
            if active_motif and not looking_for_motif_info:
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
                            f"Truncated motif {current_motif_name!r}: expected "
                            f"{expected_w} rows, got {len(current_motif['A'])}."
                        )
                    a, c, g, t = parsed
                    current_motif["A"].append(a)
                    current_motif["C"].append(c)
                    current_motif["G"].append(g)
                    current_motif["T"].append(t)
                    num_bases_remaining -= 1
                    if num_bases_remaining == 0:
                        _submit_current()
                    continue
                if parsed is not None:
                    a, c, g, t = parsed
                    current_motif["A"].append(a)
                    current_motif["C"].append(c)
                    current_motif["G"].append(g)
                    current_motif["T"].append(t)
                    continue
                if len(current_motif["A"]) > 0:
                    _submit_current()
                else:
                    active_motif = False
            # A MOTIF line starts a motif (a previous MOTIF without a matrix is dropped)
            if (not active_motif) or (looking_for_motif_info and x.startswith("MOTIF")):
                if x.startswith("MOTIF"):
                    active_motif = True
                    current_motif_name = _meme_motif_name(x)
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
                            f"Invalid motif width w={expected_w!r} for {current_motif_name!r}."
                        )
                num_bases_remaining = expected_w
                looking_for_motif_info = False
                current_motif = {"A": [], "C": [], "G": [], "T": []}
    if active_motif and not looking_for_motif_info:
        if num_bases_remaining is not None and num_bases_remaining > 0:
            raise ValueError(
                f"Truncated motif {current_motif_name!r}: expected {expected_w} rows, "
                f"got {len(current_motif['A'])}."
            )
        if num_bases_remaining is None and len(current_motif["A"]) > 0:
            _submit_current()
    if len(motifs) == 0:
        raise ValueError(f"No motifs found in MEME file {meme_file}.")
    # Concatenate motifs and create metadata
    motifs = [utils_motif.pad_motif(x, longest_motif_length) for x in motifs]
    motifs = (
        np.stack(motifs, axis=0) if len(motifs) > 1 else motifs[0][np.newaxis, :, :]
    )
    metadata = pd.DataFrame({"name": names})
    # Return
    return motifs, metadata


def _meme_motif_name(motif_line: str) -> str:
    """The name of a motif from its MEME "MOTIF identifier [alternate name]" line.

    The alternate name if it extends the identifier (e.g. MOTIF JASP.MA0002.1
    JASP.MA0002.1.RUNX1), else identifier.alternate (MOTIF MA0004.1 Arnt ->
    MA0004.1.Arnt), and the identifier alone when there is no alternate name. On lines
    with more than two names (names with spaces, outside the MEME format), the last token
    is the alternate name.
    """
    tokens = motif_line.split()
    name = tokens[-1]
    if len(tokens) > 2 and not tokens[-1].startswith(tokens[1]):
        name = f"{tokens[1]}.{tokens[-1]}"
    return name
