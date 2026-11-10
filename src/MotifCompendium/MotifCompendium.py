# DESIGNED BY SALIL DESHPANDE

from __future__ import annotations
from collections import defaultdict
import os
import warnings

from bs4 import BeautifulSoup
import h5py
import numpy as np
import pandas as pd

import MotifCompendium.utils.clustering as utils_clustering
import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.loader as utils_loader
import MotifCompendium.utils.motif as utils_motif
import MotifCompendium.utils.plotting as utils_plotting
import MotifCompendium.utils.similarity as utils_similarity
import MotifCompendium.utils.visualization as utils_visualization


#: N x N matrices are checked/reduced over blocks of about this many elements at a time
_CHUNK_ELEMENTS = 2**24

# 8-channel order: (A+, A-, C+, C-, G-, G+, T-, T+), as in utils.similarity; reversing both
# axes of an 8-channel motif gives its reverse complement
_POS_CHANNELS = [0, 2, 5, 7]
_NEG_CHANNELS = [1, 3, 4, 6]


def _motif_4_to_8(x: np.ndarray) -> np.ndarray:
    """Converts a signed 4-channel motif stack into a nonnegative 8-channel motif stack."""
    x_8 = np.zeros(x.shape[:-1] + (8,), dtype=np.result_type(x.dtype, np.float64))
    x_8[..., _POS_CHANNELS] = np.maximum(x, 0)
    x_8[..., _NEG_CHANNELS] = np.maximum(-x, 0)
    return x_8


def _motif_8_to_4_signed(x: np.ndarray) -> np.ndarray:
    """Converts an 8-channel motif stack into a signed 4-channel motif stack."""
    return x[..., _POS_CHANNELS] - x[..., _NEG_CHANNELS]


############
# SETTINGS #
############
def set_compute_options(
    *,
    max_cpus: int | None = None,
    use_gpu: bool | None = None,
    ic_scaled_similarity: bool | None = None,
    max_chunk: int | None = None,
    progress_bar: bool | None = None,
    fast_plotting: bool | None = None,
    float32: bool | None = None,
) -> None:
    """Configure package-level compute options.

    Args:
        max_cpus: The maximum number of CPUs to use. Used while loading multiple
          Modisco/PFM files, generating logos, and, when use_gpu is False, computing
          similarity.
        use_gpu: Whether or not to GPU accelerate similarity computations.
        ic_scaled_similarity: Whether or not to perform information content scaling on
          motifs before computing similarity. It is strongly recommended that this be
          set to True.
        max_chunk: The maximum number of motifs to compute pairwise similarity on at a
          time. Set to -1 to use no chunking.
        progress_bar: Whether or not to show progress bars. (Currently only used when
          computing similarity).
        fast_plotting: Whether or not to use fast plotting instead of logomaker when
          generating motif logos.
        float32: Whether or not to compute similarities in float32 (faster on GPUs with
          slow float64; results differ slightly).

    Note:
        Not setting an argument or setting an argument to None will leave the option at
        its current value.

        CuPy is required to use GPU acceleration.

        If possible, it is recommended to use GPU acceleration.

        It is recommended to set max_cpus to the maximum number of available CPUs.

        Multi-GPU calculation is currently not supported.

        If memory constraints are not an issue, set max_chunk to -1 for faster
        performance. Otherwise, set max_chunk so that calculations fit in memory. For
        a GPU with ~12GB of memory, use max_chunk=1152.
    """
    if max_cpus is not None:
        if isinstance(max_cpus, int) and max_cpus < 1:
            raise ValueError("Max CPUs must be >= 1.")
        utils_config.set_max_cpus(max_cpus)
    if use_gpu is not None:
        utils_config.set_use_gpu(use_gpu)
    if ic_scaled_similarity is not None:
        utils_config.set_ic_scaled_similarity(ic_scaled_similarity)
    if max_chunk is not None:
        utils_config.set_max_chunk(max_chunk)
    if progress_bar is not None:
        utils_config.set_progress_bar(progress_bar)
    if fast_plotting is not None:
        utils_config.set_fast_plotting(fast_plotting)
    if float32 is not None:
        utils_config.set_float32(float32)


######################################
# MOTIF COMPENDIUM FACTORY FUNCTIONS #
######################################
def load(file_loc: str, *, safe: bool = True) -> MotifCompendium:
    """Loads a MotifCompendium object from file.

    Args:
        file_loc: The path to the MotifCompendium file.
        safe: Whether or not to construct the MotifCompendium safely. Safe building
          validates object integrity but may take significantly longer for large objects.

    Returns:
        The corresponding MotifCompendium object.

    Note:
        Files saved by earlier versions of MotifCompendium are handed to load_old() (with a
        FutureWarning); save them again to update them.
    """
    if not os.path.exists(file_loc):
        raise FileNotFoundError(f"File {file_loc} does not exist.")
    generation = _file_generation(file_loc)
    if generation != "current":
        warnings.warn(
            f"{file_loc} was saved by an earlier version of MotifCompendium ({generation});"
            " loading it with load_old(). Save it again to update the file.",
            FutureWarning,
        )
        return load_old(file_loc, safe=safe)
    try:
        with h5py.File(file_loc, "r") as f:
            motifs = f["motifs"][()]
            similarity = f["similarity"][()]
            alignment_rc = f["alignment_rc"][()]
            alignment_h = f["alignment_h"][()]
        metadata = pd.read_hdf(file_loc, key="metadata")
        _images = pd.read_hdf(file_loc, key="_images")
    except Exception as e:
        raise ValueError(f"File does not specify a valid MotifCompendium: {e}") from e
    return MotifCompendium(
        motifs, similarity, alignment_rc, alignment_h, metadata, _images, safe
    )


def _file_generation(file_loc: str) -> str:
    """The MotifCompendium file layout of file_loc: "current" (objectspec 1),
    "V1.0.9 to next_version" ("__images"), "V1.0.0-V1.0.8" ("__images", 8-channel motifs)
    or "before V1.0" (no image group: images as LOGOIMAGEDATA__ metadata columns). Raises
    ValueError for a newer objectspec or a file that is not a MotifCompendium."""
    try:
        with h5py.File(file_loc, "r") as f:
            if "objectspec" in f.attrs:
                objectspec = f.attrs["objectspec"]
                if objectspec == "1":
                    return "current"
                raise ValueError(
                    f"{file_loc} was saved by a newer MotifCompendium (objectspec "
                    f"{objectspec}); load it with that version."
                )
            if "motifs" not in f or "metadata" not in f:
                raise ValueError(f"{file_loc} does not specify a MotifCompendium.")
            channels = f["motifs"].shape[-1]
            has_images = "__images" in f
    except OSError as e:
        raise ValueError(f"{file_loc} does not specify a MotifCompendium: {e}") from e
    if not has_images:
        return "before V1.0"
    return "V1.0.0-V1.0.8" if channels == 8 else "V1.0.9 to next_version"


def load_old(
    file_loc: str, *, safe: bool = True, recompute_similarity: bool | None = None
) -> MotifCompendium:
    """Loads a MotifCompendium object saved by an earlier version of MotifCompendium.

    The file's layout decides how it is read:

    - Before V1.0 (no image group; images saved as ``LOGOIMAGEDATA__`` metadata columns,
      and ``alignment_fr`` rather than ``alignment_rc``): the images are taken from the
      metadata, and the similarity and alignments are recomputed from the motifs with the
      current compute options (see set_compute_options()).
    - V1.0.0 to V1.0.8 (8-channel motifs: each base's positive and negative parts): the
      motifs are converted to signed 4-channel motifs; the saved similarity and alignments
      are kept.
    - V1.0.9 to next_version (images under ``__images``): read as saved.
    - The current layout (objectspec 1) is read as load() reads it.

    Saving the returned object writes the current layout.

    Args:
        file_loc: The path to the MotifCompendium file.
        safe: Whether or not to construct the MotifCompendium safely (validates object
          integrity, but may take significantly longer for large objects).
        recompute_similarity: Whether to recompute the similarity and alignments from the
          motifs. If None (default), they are recomputed only when the file has none to
          keep (files from before V1.0). Saved similarities keep the settings they were
          computed with (e.g. ic_scaled_similarity); recomputed ones use the current ones.

    Returns:
        The corresponding MotifCompendium object.
    """
    if not os.path.exists(file_loc):
        raise FileNotFoundError(f"File {file_loc} does not exist.")
    generation = _file_generation(file_loc)
    if generation == "current" and not recompute_similarity:
        return load(file_loc, safe=safe)
    images_key = {"current": "_images", "before V1.0": None}.get(generation, "__images")
    try:
        with h5py.File(file_loc, "r") as f:
            motifs = f["motifs"][()]
            saved = all(k in f for k in ("similarity", "alignment_rc", "alignment_h"))
            if saved:
                similarity = f["similarity"][()]
                alignment_rc = f["alignment_rc"][()]
                alignment_h = f["alignment_h"][()]
        metadata = pd.read_hdf(file_loc, key="metadata")
        if images_key is None:
            _images = pd.DataFrame(index=metadata.index)
        else:
            _images = pd.read_hdf(file_loc, key=images_key)
    except Exception as e:
        raise ValueError(f"File does not specify a MotifCompendium: {e}") from e
    if not (motifs.ndim == 3 and motifs.shape[2] in (4, 8)):
        raise ValueError(f"Motifs must be (N, L, 4) or (N, L, 8); got {motifs.shape}.")
    if motifs.shape[2] == 8:  # (A+, A-, C+, C-, G-, G+, T-, T+): every saved generation
        motifs = _motif_8_to_4_signed(motifs)
    # Images saved as metadata columns (before V1.0)
    image_columns = [c for c in metadata.columns if str(c).startswith("LOGOIMAGEDATA__")]
    for image_column in image_columns:
        _images[image_column.split("LOGOIMAGEDATA__", 1)[1]] = metadata[image_column]
    metadata = metadata.drop(columns=image_columns)
    if recompute_similarity is None:
        recompute_similarity = generation == "before V1.0" or not saved
    if recompute_similarity:
        similarity, alignment_rc, alignment_h = utils_similarity.compute_similarities(
            [motifs], [(0, 0)]
        )[0]
        np.fill_diagonal(similarity, 1)  # Sometimes diagonal is 0.999... but should be 1
        similarity = (similarity + similarity.T) / 2  # Ensure symmetric
    elif not saved:
        raise ValueError(
            f"{file_loc} has no saved similarity and alignments: use recompute_similarity=True."
        )
    return MotifCompendium(
        motifs, similarity, alignment_rc, alignment_h, metadata, _images, safe
    )

def inspect(file_loc: str) -> pd.DataFrame:
    """Inspects a MotifCompendium object from file and returns its metadata.

    Args:
        file_loc: The path to the MotifCompendium file.

    Returns:
        The metadata of the inspected MotifCompendium object.

    Note:
        This function does not ever explicitly load the full object into memory.

        Files saved by earlier versions of MotifCompendium (see load_old()) can also be
        inspected.
    """
    if not os.path.exists(file_loc):
        raise FileNotFoundError(f"File {file_loc} does not exist.")
    generation = _file_generation(file_loc)
    try:
        with h5py.File(file_loc, "r") as f:
            motifs_shape = f["motifs"].shape  # Shape only: the motifs are not read
        metadata = pd.read_hdf(file_loc, key="metadata")
        if generation == "before V1.0":  # Images as LOGOIMAGEDATA__ metadata columns
            image_columns = [c for c in metadata.columns if str(c).startswith("LOGOIMAGEDATA__")]
            image_names = [c.split("LOGOIMAGEDATA__", 1)[1] for c in image_columns]
            metadata = metadata.drop(columns=image_columns)
        else:
            images_key = "_images" if generation == "current" else "__images"
            image_names = list(pd.read_hdf(file_loc, key=images_key).columns)
    except Exception as e:
        raise ValueError(f"File does not specify a MotifCompendium: {e}") from e
    print(
        f"MotifCompendium with {len(metadata)} motifs."
        + ("" if generation == "current" else f" (saved by MotifCompendium {generation})")
        + f"\n--- Motifs = {motifs_shape} ---\n"
        + f"\n--- Metadata ---\n{metadata}"
        + f"\n--- Images ---\n{image_names}"
    )
    return metadata


def load_old_compendium(file_loc: str) -> MotifCompendium:
    """Loads an old MotifCompendium object from file, recomputing its similarity.

    Same as ``load_old(file_loc, safe=True, recompute_similarity=True)``; see load_old().

    Args:
        file_loc: The path to the out of date MotifCompendium file.

    Returns:
        A MotifCompendium object that is up to date.
    """
    return load_old(file_loc, safe=True, recompute_similarity=True)

def build(
    motifs: np.ndarray,
    metadata: pd.DataFrame | None = None,
    *,
    safe: bool = True,
) -> MotifCompendium:
    """Builds a MotifCompendium object from a stack of motifs.

    Computes pairwise similarities on a set of motifs. Creates metadata if needed. Then,
    passes everything to the MotifCompendium constructor.

    Args:
        motifs: A (N, L, 4) motif stack to build a MotifCompendium with.
        metadata: A DataFrame containing metadata for all motifs. The metadata must be
          the same length as the motifs. If not provided, it will be set to a DataFrame
          with generic motif names.
        safe: Whether or not to construct the MotifCompendium safely. Safe building
          validates object integrity but may take significantly longer for large objects.

    Returns:
        A MotifCompendium object containing the provided motifs and metadata.
    """
    # Check motifs
    utils_motif.validate_motif_stack(motifs)
    # Metadata
    if metadata is None:
        metadata = pd.DataFrame()
        metadata["name"] = [f"motif_{i}" for i in range(motifs.shape[0])]
    elif not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pd.DataFrame.")
    elif len(metadata) != motifs.shape[0]:
        raise ValueError("metadata must have the same number of rows as motifs.")
    else:
        # Rows are addressed by position: a 0..N-1 index, on a copy of the caller's frame
        metadata = metadata.reset_index(drop=True)
    # Compute similarity
    similarity, alignment_rc, alignment_h = utils_similarity.compute_similarities(
        [motifs], [(0, 0)]
    )[0]
    np.fill_diagonal(similarity, 1)  # Sometimes diagonal is 0.999... but should be 1
    similarity = (similarity + similarity.T) / 2  # Ensure symmetric
    # Images
    _images = pd.DataFrame(index=metadata.index)
    # Construct object
    return MotifCompendium(
        motifs, similarity, alignment_rc, alignment_h, metadata, _images, safe
    )


def build_from_modisco(
    modisco_dict: dict[str, str],
    *,
    load_subpatterns: bool = False,
    normalize_over_seqlets: bool = False,
    modisco_region_width: int = 400,
    safe: bool = True,
    score_type: str = "contrib_scores",
    summit_distance: str = "mean",
    match_seqlet_dtype: bool = False,
) -> MotifCompendium:
    """Builds a MotifCompendium object from a set of Modisco outputs.

    Loads motifs and metadata from all Modisco outputs and then passes them to build().

    Args:
        modisco_dict: A dictionary from model name to Modisco file path.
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
        safe: Whether or not to construct the MotifCompendium safely. Safe building
          validates object integrity but may take significantly longer for large objects.
        score_type: The Modisco track to build motifs from: "contrib_scores" (default),
          "hypothetical_contribs", or "sequence".
        summit_distance: "mean" (the default) or "median": how the avgdist_summit column
          summarizes the distances of a motif's peak from the region centers over its
          seqlets (next_version: the median, in a column named avg_dist_from_summit).
        match_seqlet_dtype: If True, motifs are cast to the dtype of their seqlets' mean
          (float32 for float32 seqlets), as next_version does. See
          utils.loader.load_modiscos().

    Returns:
        A MotifCompendium object containing all motifs in all Modisco objects.
    """
    # Load from Modisco
    motifs, metadata = utils_loader.load_modiscos(
        modisco_dict,
        load_subpatterns=load_subpatterns,
        normalize_over_seqlets=normalize_over_seqlets,
        modisco_region_width=modisco_region_width,
        score_type=score_type,
        summit_distance=summit_distance,
        match_seqlet_dtype=match_seqlet_dtype,
    )
    # Construct object
    return build(
        motifs,
        metadata,
        safe=safe,
    )


def build_from_pfm(
    pfm_dict: dict[str, str],
    *,
    safe: bool = True,
    prefix_names: bool = False,
    add_posneg: bool = False,
    file_col: str = "file",
) -> MotifCompendium:
    """Builds a MotifCompendium object from a set of PFM files.

    Loads motifs and metadata from all PFM files then passes them to build().

    Args:
        pfm_dict: A dictionary mapping motif set name to PFM file path. The PFM files
          must be in the PFM or MEME file format.
        safe: Whether or not to construct the MotifCompendium safely. Safe building
          validates object integrity but may take significantly longer for large objects.
        prefix_names: Whether to prefix each motif name with its motif set name, as
          "{set name}-{motif name}" (as next_version names them).
        add_posneg: Whether to add a "posneg" column ("pos" or "neg", by the sign of the
          motif's sum), after "name" (as next_version does).
        file_col: The name of the column holding each motif's set name. next_version
          calls it "source".

    Returns:
        A MotifCompendium object containing all motifs in all PFM files.
    """
    motifs, metadata = utils_loader.load_pfms(pfm_dict)
    if prefix_names:
        metadata["name"] = [f"{f}-{n}" for f, n in zip(metadata["file"], metadata["name"])]
    if add_posneg:
        metadata.insert(
            metadata.columns.get_loc("name") + 1,
            "posneg",
            utils_motif.motif_posneg_sum(motifs),
        )
    if file_col != "file":
        if not isinstance(file_col, str) or file_col in metadata.columns:
            raise ValueError(f"file_col must be a new column name; got {file_col!r}")
        metadata = metadata.rename(columns={"file": file_col})
    # Construct object
    return build(
        motifs,
        metadata=metadata,
        safe=safe,
    )


def combine(
    compendiums: list[MotifCompendium],
    compendium_names: list[str] | None = None,
    *,
    safe: bool = True,
    source_col: str | None = "source_compendium",
) -> MotifCompendium:
    """Combines multiple MotifCompendium objects into one MotifCompendium.

    Produces a single MotifCompendium containing all motifs in each constituent
      MotifCompendium. Metadata and images of each MotifCompendium are carried over to
      the produced MotifCompendium.

    Args:
        compendiums: A list of MotifCompendium objects to combine. Each MotifCompendium
          must have the exact same metadata columns (check with mc.columns()) and the
          exact same saved images (check with mc.images()).
        compendium_names: A list of names for each MotifCompendium. These names will be
          added as metadata to the combined MotifCompendium object in the
          'source_compendium' field. If not provided, compendiums will be given generic
          names.
        safe: Whether or not to construct the MotifCompendium safely. Safe building
          validates object integrity but may take significantly longer for large objects.
        source_col: The name of the metadata column that records which MotifCompendium
          each motif came from (compendium_names, or generic names). If None, no such
          column is added (as next_version does when compendium_names is not given),
          and compendium_names must be None.

    Returns:
        A MotifCompendium object containing all motifs from all individual
          MotifCompendium.

    Note:
        The source_col column ('source_compendium' by default) may not exist in any of
          the MotifCompendium objects passed into this function.
    """
    # Check inputs
    if not (
        isinstance(compendiums, list)
        and all(isinstance(x, MotifCompendium) for x in compendiums)
    ):
        raise TypeError("The input must be a list of MotifCompendium objects.")
    if len(compendiums) == 0:
        raise ValueError("The input list must contain at least one MotifCompendium.")
    if source_col is None and compendium_names is not None:
        raise ValueError("compendium_names are saved in source_col, which is None.")
    if not (source_col is None or isinstance(source_col, str)):
        raise TypeError("source_col must be a string or None.")
    if compendium_names is not None:
        if not (
            isinstance(compendium_names, list)
            and all(isinstance(x, str) for x in compendium_names)
        ):
            raise TypeError("compendium_names must be a list of strings.")
        if len(compendium_names) != len(compendiums):
            raise ValueError(
                "compendium_names must have the same length as compendiums."
            )
    else:
        compendium_names = [f"mc_{i}" for i in range(len(compendiums))]
    # Confirm that the metadata and _images of each MotifCompendium has the same columns
    metadata_columns = set(compendiums[0].columns())
    if not all(set(x.columns()) == metadata_columns for x in compendiums):
        raise ValueError(
            "The metadata of each MotifCompendium must have the same columns."
            + "\n(Check mc.columns() for each MotifCompendium.)"
        )
    image_columns = set(compendiums[0].images())
    if not all(set(x.images()) == image_columns for x in compendiums):
        raise ValueError(
            "Each MotifCompendium must have the same saved images."
            + "\n(Check mc.images() for each MotifCompendium.)"
        )
    # MotifCompendium cannot already have the source_col column
    if source_col is not None and source_col in metadata_columns:
        raise KeyError(
            f"The '{source_col}' column may not already exist in the source MotifCompendium."
        )
    # Prepare motifs
    motif_lengths = [mc.motifs.shape[1] for mc in compendiums]
    max_length = max(motif_lengths)
    motifs_list = [utils_motif.pad_motif(mc.motifs, max_length) for mc in compendiums]
    # Combine similarities
    N = len(compendiums)
    calculations = []
    for i in range(N):
        for j in range(i + 1, N):
            calculations.append((i, j))
    similarity_results = utils_similarity.compute_similarities(
        motifs_list, calculations
    )
    similarity_block = [[None for _ in range(N)] for _ in range(N)]
    alignment_rc_block = [[None for _ in range(N)] for _ in range(N)]
    alignment_h_block = [[None for _ in range(N)] for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if i == j:
                similarity_block[i][j] = compendiums[i].similarity
                alignment_rc_block[i][j] = compendiums[i].alignment_rc
                alignment_h_delta = (
                    compendiums[i].alignment_rc * -(max_length - motif_lengths[i])
                ).astype(
                    compendiums[i].alignment_h.dtype
                )  # To account for motif resizing
                alignment_h_block[i][j] = compendiums[i].alignment_h + alignment_h_delta
            elif i < j:
                (
                    similarity_block[i][j],
                    alignment_rc_block[i][j],
                    alignment_h_block[i][j],
                ) = similarity_results[calculations.index((i, j))]
            elif i > j:
                similarity_block[i][j] = similarity_block[j][i].T
                alignment_rc_block[i][j] = alignment_rc_block[j][i].T
                alignment_h_block[i][j] = np.where(
                    alignment_rc_block[j][i].T == 0,
                    -alignment_h_block[j][i].T,
                    alignment_h_block[j][i].T,
                )
    similarity = np.block(similarity_block)
    alignment_rc = np.block(alignment_rc_block)
    alignment_h = np.block(alignment_h_block)
    # Motifs
    motifs = np.concatenate(motifs_list, axis=0)
    # Metadata
    metadata = pd.concat([mc.metadata for mc in compendiums], ignore_index=True)
    if source_col is not None:
        source_compendium = []
        for i, mc in enumerate(compendiums):
            source_compendium.extend([compendium_names[i]] * len(mc))
        metadata[source_col] = source_compendium
    # Images
    _images = pd.DataFrame(index=metadata.index)
    for images in compendiums[0].images():
        _images[images] = pd.concat(
            [pd.Series(mc.get_images(images)) for mc in compendiums], ignore_index=True
        )
    # Construct object
    return MotifCompendium(
        motifs,
        similarity,
        alignment_rc,
        alignment_h,
        metadata,
        _images,
        safe,
    )


##########################
# MOTIF COMPENDIUM CLASS #
##########################
class MotifCompendium:
    """An object for storing information about motifs and their similarities+alignments.

    The MotifCompendium object is intended to be the best way to store, cluster,
      visualize, and manage analyses of a massive number of motifs. MotifCompendium is
      designed for flexible interfacing and can be indexed like a Pandas DataFrame.
      EX: mc_neural = mc[mc["organ"] == "brain"].

    Attributes:
        motifs: A (N, L, 4) np.ndarray representing the motifs. motifs[i]
          represents motif i.
        similarity: A np.ndarray of floats containing the pairwise similarity scores
          between each motif. Of shape (N, N). similarity[i, j] is the similarity
          between motif i and motif j and is within [0, 1].
        alignment_rc: A np.ndarray of bools containing the reverse complement
          relationship between two motifs. Of shape (N, N). alignment_rc[i, j] is True
          if motif j should be reverse complemented to best align with motif i.
          alignment_rc[i] gives a vector of how motifs should be reverse complemented to
          align with motif i.
        alignment_h: A np.ndarray of ints containing the horizontal shift information
          between two motifs. Of shape (N, N). alignment_h[i, j] represents how many
          bases to the right motif j should be shifted (after being reverse complemented
          if needed) to best align with motif i. alignment_h[i] gives a vector of how
          motifs should be shifted to align with motif i.
        metadata: A pd.DataFrame containing metadata for each motif. Of length N.
          metadata.iloc[i, :] contains metadata about motif i.
        _images: A pd.DataFrame containing UTF-8 embedded images related to each motif.
          Private. Not meant to be modified by the user.
    """

    ##################
    # CORE FUNCTIONS #
    ##################
    def __init__(
        self,
        motifs: np.ndarray,
        similarity: np.ndarray,
        alignment_rc: np.ndarray,
        alignment_h: np.ndarray,
        metadata: pd.DataFrame,
        _images: pd.DataFrame,
        safe: bool,
    ) -> None:
        """MotifCompendium constructor.

        This constructor takes in already defined instances of each class attribute. If
          safe is True, validate() is run; otherwise, it is not run.

        Args:
            motifs: A np.ndarray that is assigned to self.motifs.
            similarity: A np.ndarray that is assigned to self.similarity.
            alignment_rc: A np.ndarray that is assigned to self.alignment_rc.
            alignment_h: A np.ndarray that is assigned to self.alignment_h.
            metadata: A pd.DataFrame that is assigned to self.metadata.
            _images: A pd.DataFrame that is assigned to self._images.
            safe: Whether or not to construct the MotifCompendium safely.

        Note:
            In general, users should use factory functions and not access this
              constructor directly.
            Safe construction validates object integrity but may take significantly
              longer for large objects.
        """
        # Rows are addressed by position, so metadata and images need a 0..N-1 index
        if isinstance(metadata, pd.DataFrame) and not metadata.index.equals(
            pd.RangeIndex(len(metadata))
        ):
            metadata = metadata.reset_index(drop=True)
        if isinstance(_images, pd.DataFrame) and not _images.index.equals(
            pd.RangeIndex(len(_images))
        ):
            _images = _images.reset_index(drop=True)
        self.motifs = motifs
        self.similarity = similarity
        self.alignment_rc = alignment_rc
        self.alignment_h = alignment_h
        self.metadata = metadata
        self._images = _images
        if safe:
            self.validate()

    def save(self, save_loc: str) -> None:
        """Saves the MotifCompendium to file.

        Saves the current MotifCompendium to a compressed h5py file.

        Args:
            save_loc: Where to save the MotifCompendium to.
        """
        if not save_loc.endswith(".mc"):
            save_loc += ".mc"
        with h5py.File(save_loc, "w") as f:
            f.attrs["objectspec"] = "1"
            f.create_dataset("motifs", data=self.motifs)
            f.create_dataset("similarity", data=self.similarity.astype(np.single))
            f.create_dataset("alignment_rc", data=self.alignment_rc.astype(np.bool_))
            f.create_dataset("alignment_h", data=self.alignment_h.astype(np.short))
        # pandas (PyTables) opens the file itself, so write once h5py has closed it
        self.metadata.to_hdf(save_loc, key="metadata", mode="a")
        self._images.to_hdf(save_loc, key="_images", mode="a")

    def validate(self) -> None:
        """Verifies the integrity of the MotifCompendium.

        Checks the validity of each attribute (motifs, similarity, similarity_fb,
          similarity_h, metadata, _images).

        Note:
            This function can take a long time to run, especially for very large
              MotifCompendium.
        """

        # Elementwise N x N checks run over blocks of rows, to bound their memory
        def _all_rows(matrix, check):
            if matrix.shape[0] != matrix.shape[1]:  # not square: check it whole
                return check(slice(None), matrix, matrix.T)
            step = max(1, _CHUNK_ELEMENTS // max(1, matrix.shape[1]))
            return all(
                check(rows, matrix[rows], matrix[:, rows].T)
                for rows in (
                    slice(i, i + step) for i in range(0, matrix.shape[0], step)
                )
            )

        # motifs
        utils_motif.validate_motif_stack(self.motifs)
        # similarity
        if not (
            isinstance(self.similarity, np.ndarray)
            and self.similarity.dtype == np.single
        ):
            raise TypeError("self.similarity must be a np.ndarray of float32s.")
        if not (
            (len(self.similarity.shape) == 2)
            and _all_rows(self.similarity, lambda rows, x, x_t: (x == x_t).all())
        ):
            raise ValueError("self.similarity must be a square transpose matrix.")
        if self.similarity.size and not (
            (np.max(self.similarity) <= 1) and (np.min(self.similarity) >= 0)
        ):
            raise ValueError("self.similarity must have similarities between [0, 1].")
        if not (np.diag(self.similarity) == 1).all():
            raise ValueError("self.similarity must have 1s on the diagonal.")
        # alignment_rc
        if not (
            isinstance(self.alignment_rc, np.ndarray)
            and self.alignment_rc.dtype == np.bool_
        ):
            raise TypeError("self.alignment_rc must be a np.ndarray of bools.")
        if len(self.alignment_rc.shape) != 2:
            raise ValueError("self.alignment_rc must be a square matrix.")
        if not _all_rows(
            self.alignment_rc, lambda rows, x, x_t: ((x == 0) | (x == 1)).all()
        ):
            raise ValueError("self.alignment_rc must have values being either 0 or 1.")
        if not _all_rows(self.alignment_rc, lambda rows, x, x_t: (x == x_t).all()):
            warnings.warn(
                "self.alignment_rc is not symmetric. This can arise due to numerical instability (especially if you have very symmetric motifs like PFMs).",
                RuntimeWarning,
            )
        # alignment_h
        if not (
            isinstance(self.alignment_h, np.ndarray)
            and self.alignment_h.dtype == np.short
        ):
            raise TypeError("self.alignment_h must be a np.ndarray of ints.")
        if not (len(self.alignment_h.shape) == 2):
            raise ValueError("self.alignment_h must be a square matrix.")
        if not _all_rows(
            self.alignment_h,
            lambda rows, x, x_t: (
                x == np.where(self.alignment_rc[rows] == 0, -x_t, x_t)
            ).all(),
        ):
            warnings.warn(
                "self.alignment_h does not have canonical structure - it should be symmetric for reverse complement motifs and skew-symmetric for motifs that are already aligned. This can arise due to numerical instability (especially if you have very symmetric motifs like PFMs).",
                RuntimeWarning,
            )
        # metadata
        if not isinstance(self.metadata, pd.DataFrame):
            raise TypeError("self.metadata must be a pd.DataFrame.")
        # _images
        if not isinstance(self._images, pd.DataFrame):
            raise TypeError("self._images must be a pd.DataFrame.")
        if not set(self.metadata.columns).isdisjoint(self._images.columns):
            raise ValueError("self.metadata and self._images must share no columns.")
        # shape matches
        if not (
            (self.motifs.shape[0] == self.similarity.shape[0])
            and (self.motifs.shape[0] == self.alignment_rc.shape[0])
            and (self.motifs.shape[0] == self.alignment_h.shape[0])
            and (self.motifs.shape[0] == len(self.metadata))
            and (self.motifs.shape[0] == len(self._images))
        ):
            raise TypeError("Attribute shapes do not align.")

    def copy(self) -> MotifCompendium:
        """Returns a copy of the MotifCompendium object."""
        return MotifCompendium(
            self.motifs.copy(),
            self.similarity.copy(),
            self.alignment_rc.copy(),
            self.alignment_h.copy(),
            self.metadata.copy(deep=True),
            self._images.copy(deep=True),
            safe=False,
        )

    def __eq__(self, other: MotifCompendium) -> bool:
        """Checks object equality between MotifCompendium instances."""
        if isinstance(other, MotifCompendium):
            return (
                np.array_equal(self.motifs, other.motifs)  # motifs equal
                and np.array_equal(self.similarity, other.similarity)  # similarity equal
                and np.array_equal(
                    self.alignment_rc, other.alignment_rc
                )  # alignment_rc equal
                and np.array_equal(
                    self.alignment_h, other.alignment_h
                )  # alignment_h equal
                and self.metadata.equals(other.metadata)  # metadata equal
                and self._images.equals(other._images)  # _images equal
            )
        return False

    def __str__(self) -> str:
        """String representation of the MotifCompendium."""
        return (
            f"MotifCompendium with {len(self.metadata)} motifs."
            + f"\n--- Motifs = {self.motifs.shape} ---\n"
            + f"\n--- Metadata ---\n{self.metadata}"
            + f"\n--- Images ---\n{list(self._images.columns)}"
        )

    def _repr_html_(self) -> str:
        """HTML representation of the MotifCompendium for display in notebooks."""
        html = f"<h2>MotifCompendium with {len(self.metadata)} motifs</h2>"
        # Motifs
        html += f"<h3>Motifs = {self.motifs.shape}</h3>"
        # Metadata
        html += "<h3>Metadata</h3>"
        html += self.metadata._repr_html_()
        # Images section
        html += "<h3>Images</h3>"
        if self._images.columns.empty:
            html += "<p>No images available</p>"
        else:
            html += "<ul>"
            for col in self._images.columns:
                html += f"<li>{col}</li>"
            html += "</ul>"
        return html

    def __len__(self) -> int:
        """Length of the MotifCompendium."""
        return self.motifs.shape[0]

    #################################
    # OBJECT/ATTRIBUTE MANIPULATION #
    #################################
    # MOTIFS
    def get_standard_motif_stack(self) -> np.ndarray:
        """Returns motifs in a standard (N, L, 4) shape."""
        if self.motifs.shape[2] == 4:
            return self.motifs
        return _motif_8_to_4_signed(self.motifs)

    # METADATA
    def columns(self) -> list[str]:
        """Returns a list of the columns of the metadata."""
        return self.metadata.columns.tolist()

    def rename_columns(self, mapper: dict[str, str]) -> None:
        """Renames the columns of the metadata."""
        if not isinstance(mapper, dict):
            raise TypeError("Renaming must be done with a dictionary.")
        if not all(x in self.columns() for x in mapper.keys()):
            raise KeyError("All keys in the mapper must be columns in the metadata.")
        self.metadata.rename(columns=mapper, inplace=True)

    def delete_columns(self, column: str | list[str]) -> None:
        """Deletes the specified column(s) from the metadata."""
        if not (
            isinstance(column, str)
            or (isinstance(column, list) and all(isinstance(x, str) for x in column))
        ):
            raise TypeError("column must be a string or a list of strings.")
        self.metadata.drop(column, axis=1, inplace=True)

    def __getitem__(
        self,
        key: (
            str
            | list[str]
            | pd.Series
            | list[bool]
            | list[int]
            | np.ndarray
            | int
            | slice
        ),
    ) -> pd.Series | pd.DataFrame | MotifCompendium:
        """Get columns or subsets of the MotifCompendium.

        Args:
            key: What is being used to subset the object.

        Returns:
            If a string or list of strings is input, the corresponding column(s) from the
              metadata is/are returned. If a pd.Series, list, or 1D np.ndarray of
              booleans is given, a new MotifCompendium representing just the subset of
              motifs that were True in the key is returned. If an integer, a list or 1D
              np.ndarray of integers, or a slice is given, the motifs with those indices
              are returned as a new MotifCompendium.
        """
        # A 1D np.ndarray key acts like the equivalent list
        if isinstance(key, np.ndarray):
            if key.ndim != 1:
                raise TypeError("When indexing by a np.ndarray, it must be 1D.")
            if not (
                np.issubdtype(key.dtype, np.bool_) or np.issubdtype(key.dtype, np.integer)
            ):
                raise TypeError(
                    "When indexing by a np.ndarray, it must be of bools or ints."
                )
            key = key.tolist()
        # Get columns
        if isinstance(key, str):
            return self.metadata[key]
        if isinstance(key, list) and key and all(isinstance(k, str) for k in key):
            return self.metadata[key]
        # Get subsets
        elif isinstance(key, pd.Series) and key.dtype == bool:
            if not key.index.equals(self.metadata.index):
                raise KeyError(
                    "When indexing by a pd.Series, the index must match the object."
                )
            keep_idxs = list(self.metadata[key].index)
        elif isinstance(key, (int, np.integer)) and not isinstance(
            key, (bool, np.bool_)
        ):
            if not 0 <= key < len(self):
                raise KeyError(
                    "When indexing by an int, the index must be within 0 <= index < length of MotifCompendium."
                )
            keep_idxs = [int(key)]
        elif isinstance(key, list):
            if len(key) == 0:
                raise ValueError("Indexing list may not be empty.")
            if all(isinstance(x, (bool, np.bool_)) for x in key):
                if len(key) != len(self):
                    raise KeyError(
                        "When indexing by a list of bools, the list must be same length as object."
                    )
                keep_idxs = [i for i, v in enumerate(key) if v]
            elif all(isinstance(x, (int, np.integer)) for x in key):
                if not all(0 <= x < len(self) for x in key):
                    raise KeyError(
                        "When indexing by a list of ints, all indices must be within 0 <= index < length of MotifCompendium."
                    )
                keep_idxs = [int(x) for x in key]
            else:
                raise TypeError(
                    "When MotifCompendium is indexed by a list, it must be a list of all bools or all ints."
                )
        elif isinstance(key, slice):
            keep_idxs = list(range(*key.indices(len(self))))
            if len(keep_idxs) == 0:
                raise ValueError("Slicing results in an empty MotifCompendium.")
        else:
            raise TypeError("MotifCompendium cannot be indexed by this.")
        # metadata
        metadata_slice = self.metadata.iloc[keep_idxs].reset_index(drop=True)
        # _images
        _images_slice = self._images.iloc[keep_idxs].reset_index(drop=True)
        # matrices (fancy indexing copies; np.ix_ makes one (k, k) copy, no (k, N) one)
        motifs_slice = self.motifs[keep_idxs, :, :]
        keep_ix = np.ix_(keep_idxs, keep_idxs)
        similarity_slice = self.similarity[keep_ix]
        alignment_rc_slice = self.alignment_rc[keep_ix]
        alignment_h_slice = self.alignment_h[keep_ix]
        return MotifCompendium(
            motifs_slice,
            similarity_slice,
            alignment_rc_slice,
            alignment_h_slice,
            metadata_slice,
            _images_slice,
            safe=False,
        )

    def __setitem__(self, key: str, value) -> None:
        """Set the value of a column in the metadata.

        Args:
            key: The name of the column to set.
            value: The value to set that column assignment to.
        """
        if isinstance(key, str):
            if key in self._images.columns:
                raise ValueError(
                    f"{key} is already a saved image. Names may not overlap."
                )
            self.metadata[key] = value
        else:
            raise TypeError("MotifCompendium column names must be strings.")

    # IMAGES
    def images(self) -> list[str]:
        """Returns a list of the images saved in the MotifCompendium."""
        return self._images.columns.tolist()

    def rename_images(self, mapper: dict[str, str]) -> None:
        """Renames the saved images."""
        if not isinstance(mapper, dict):
            raise TypeError("Renaming must be done with a dictionary.")
        if not all(x in self.images() for x in mapper.keys()):
            raise KeyError(
                "All keys in the mapper must an existing set of saved images."
            )
        self._images.rename(columns=mapper, inplace=True)

    def delete_images(self, image_name: str | list[str]) -> None:
        """Deletes the specified saved image(s)."""
        if not (
            isinstance(image_name, str)
            or (
                isinstance(image_name, list)
                and all(isinstance(x, str) for x in image_name)
            )
        ):
            raise TypeError("image_name must be a string or a list of strings.")
        self._images.drop(image_name, axis=1, inplace=True)

    def get_images(self, image_name: str) -> list[str]:
        """Returns a list of saved images as utf8 str by saved images name."""
        if image_name not in self._images.columns:
            raise KeyError(f"{image_name} is not a saved image.")
        return self._images[image_name].tolist()

    def set_images(self, image_name: str, images: list[str | None]) -> None:
        """Sets the saved images (utf8 str, or None for no image) by saved images name."""
        if not isinstance(image_name, str):
            raise TypeError("image_name must be a string.")
        if image_name in self.columns():
            raise ValueError(
                f"{image_name} is already a metadata column. Names may not overlap."
            )
        if not isinstance(images, list) or not all(
            isinstance(x, str) or x is None for x in images
        ):
            raise TypeError("images must be a list of strings or None.")
        if len(images) != len(self):
            raise ValueError("Length of images must match number of motifs.")
        self._images[image_name] = images

    def add_logos(
        self,
        motifs: np.ndarray,
        image_name: str,
        *,
        logo_plotting_kws: dict = {"ic_scale": True},
    ) -> None:
        """Saves logos of the provided motifs as saved images.

        Args:
            motifs: A motif stack of shape (N, L, 4) to save logos for. N should be the
                same length as the MotifCompendium.
            image_name: The name of the images to save the logos as.
            logo_plotting_kws: A dictionary of keyword arguments that certain attributes
              about the logo plots. The allowed keys are:

              - "ic_scale": Whether or not the motifs should be IC scaled when
                plotting. If not specified, ic_scale is set to True.
              - "trim": A bool or float/int indicating how the motifs should be
                trimmed when plotting. If not specified, trim is set to False. If
                False, the motif will not be trimmed at all. If True, the motif will
                be trimmed at the flanks with a standard threshold of 1/L. If a
                number is provided, that number must be in [0, 1], and will define
                the trimming threshold. At a value of 0, only zero positions are
                trimmed and at a value of 1, all positions would be trimmed. If trim
                is not False, then the motif is not repositioned or reindexed.
              - "bgcolor": The background color of the logo plot. If not specified,
                the background color will be white.
              - "length": An int: the motif is trimmed to the window of this length
                with the maximum importance. If not specified, no such trimming is
                done. Cannot be combined with "trim".
        """
        # Check inputs
        utils_motif.validate_motif_stack(motifs)
        if not (motifs.shape[0] == len(self)):
            raise ValueError(
                "The number of motifs must be the same as the number of motifs in the MotifCompendium."
            )
        if not isinstance(image_name, str):
            raise TypeError("image_name must be a string.")
        if image_name in self.columns():
            raise ValueError(
                f"{image_name} is already a metadata column. Names may not overlap."
            )
        if not isinstance(logo_plotting_kws, dict):
            raise TypeError("logo_plotting_kws must be a dictionary.")
        # Only pass allowed kws
        allowed_kws = ["ic_scale", "trim", "bgcolor", "length"]
        logo_plotting_kws = {
            k: v for k, v in logo_plotting_kws.items() if k in allowed_kws
        }
        # Plot each distinct motif once (identical motifs give identical logos)
        distinct = {}
        inverse = [distinct.setdefault(m.tobytes(), len(distinct)) for m in motifs]
        first = np.unique(inverse, return_index=True)[1]  # Row of each distinct motif
        logo_plotting_inputs = [
            utils_plotting.LogoPlottingInput(motifs[i], encode=True, **logo_plotting_kws)
            for i in first
        ]
        logos = [
            motif_input.utf8_plot
            for motif_input in utils_plotting.plot_many_motif_logos(
                logo_plotting_inputs
            )
        ]
        # Save
        self._images[image_name] = [logos[k] for k in inverse]

    def add_logo_stacks(
        self,
        motifs_stack_list: list[np.ndarray],
        image_name: str,
        alignment_rc_list: list[np.ndarray] | None = None,
        alignment_h_list: list[np.ndarray] | None = None,
        trim: bool | float | int = False,
        length: int | None = None,
        *,
        ic_scale: bool = True,
    ) -> None:
        """Saves logos of a stack of motifs per motif as saved images.

        Args:
            motifs_stack_list: A list with one motif stack per motif in the
              MotifCompendium. Each element is a (n, L, 4) stack of motifs plotted
              together in one image.
            image_name: The name of the images to save the logos as.
            alignment_rc_list: A list of alignment_rc vectors, one per motif stack.
            alignment_h_list: A list of alignment_h vectors, one per motif stack.
            trim: A bool or float/int indicating how the motifs should be trimmed when
              plotting. If False, the motifs will not be trimmed at all. If True, the
              motifs will be trimmed at the flanks with a standard threshold of 1/L. If a
              number is provided, that number must be in [0, 1], and will define the
              trimming threshold. At a value of 0, only zero positions are trimmed and
              at a value of 1, all positions would be trimmed.
            length: An int indicating the length of the motifs to be trimmed to, with the
              maximum importance. If None, no such trimming is done.
            ic_scale: Whether or not the motifs should be IC scaled when plotting.
        """
        # Check inputs
        if not len(motifs_stack_list) == len(self):
            raise ValueError(
                "The number of motif stacks must be the same as the number of motifs in the MotifCompendium."
            )
        if alignment_rc_list is not None and not len(alignment_rc_list) == len(
            motifs_stack_list
        ):
            raise ValueError(
                "alignment_rc_list must have the same length as motifs_stack_list."
            )
        if alignment_h_list is not None and not len(alignment_h_list) == len(
            motifs_stack_list
        ):
            raise ValueError(
                "alignment_h_list must have the same length as motifs_stack_list."
            )
        if not isinstance(image_name, str):
            raise TypeError("image_name must be a string.")
        if image_name in self.columns():
            raise ValueError(
                f"{image_name} is already a metadata column. Names may not overlap."
            )
        # Plot and save
        self._images[image_name] = utils_plotting.plot_motif_stacks(
            motifs_stack_list=motifs_stack_list,
            alignment_rc_list=alignment_rc_list,
            alignment_h_list=alignment_h_list,
            trim=trim,
            length=length,
            encode=True,
            ic_scale=ic_scale,
        )

    # SIMILARITY
    def get_similarity_slice(
        self,
        slice1: pd.Series,
        slice2: pd.Series | None = None,
        motif_names: str | None = None,
    ) -> pd.DataFrame:
        """Extracts a subset of the similarity matrix.

        Takes in one or two conditions as pd.Series with dtype bool. Subsets the
        similarity matrix according to those conditions and returns the corresponding
        slice of the similarity matrix.

        Args:
            slice1: The first condition to subset on.
            slice2: The second condition to subset on.
            motif_names: The column in the metadata containing the motif names. If a
              column is provided, the values in that column will be used to annotate the
              motifs in the returned DataFrame. If None, the indices of the motifs will
              be used.

        Returns:
            A pd.DataFrame containing the similarity scores between two subsets of
              motifs.

        Note:
            If only slice1 is provided then the similarity scores between the motifs
              specified by slice1 and all other motifs are returned.
            To access the raw similarity scores without annotation, do
              .similarity_slice().to_numpy().
        """
        if not (isinstance(slice1, pd.Series) and (slice1.dtype == bool)):
            raise TypeError("slice1 must be a pd.Series of dtype bool.")
        keep_idxs_1 = self.metadata[slice1].index.tolist()
        if slice2 is None:
            similarity_slice = self.similarity[keep_idxs_1, :]
            if motif_names is not None:
                similarity_slice_df = pd.DataFrame(
                    similarity_slice,
                    index=list(self.metadata.loc[slice1, motif_names]),
                    columns=list(self.metadata[motif_names]),
                )
                return similarity_slice_df
            else:
                similarity_slice_df = pd.DataFrame(
                    similarity_slice,
                    index=list(keep_idxs_1),
                    columns=list(self.metadata.index.tolist()),
                )
                return similarity_slice_df
        else:
            if not (isinstance(slice2, pd.Series) and (slice2.dtype == bool)):
                raise TypeError("slice2 must be a pd.Series of dtype bool.")
            keep_idxs_2 = self.metadata[slice2].index.tolist()
            similarity_slice = self.similarity[keep_idxs_1, :][:, keep_idxs_2]
            if motif_names is not None:
                similarity_slice_df = pd.DataFrame(
                    similarity_slice,
                    index=list(self.metadata.loc[slice1, motif_names]),
                    columns=list(self.metadata.loc[slice2, motif_names]),
                )
                return similarity_slice_df
            else:
                similarity_slice_df = pd.DataFrame(
                    similarity_slice,
                    index=list(keep_idxs_1),
                    columns=list(keep_idxs_2),
                )
                return similarity_slice_df

    # OBJECT
    def sort(
        self,
        by: str | list[str],
        ascending: bool | list[bool] = True,
        inplace: bool = False,
    ) -> MotifCompendium | None:
        """Sort the MotifCompendium by the specified metadata columns.

        Args:
            by: The column or columns in the metadata to sort by. If multiple columns are
              provided, the sorting will be done by earlier columns, and ties will be
              broken by later columns.
            ascending: Whether or not to sort in ascending order. Must have one per
              column.
            inplace: Whether or not to sort the MotifCompendium in place. If False,
              returns a new MotifCompendium. If True, the current MotifCompendium is
              reordered to be sorted.

        """
        # Check inputs
        if not (
            isinstance(by, str)
            or (isinstance(by, list) and all(isinstance(x, str) for x in by))
        ):
            raise TypeError("by must be a string or a list of strings.")
        if isinstance(by, str):
            if by not in self.metadata.columns:
                raise KeyError(f"{by} not in metadata.")
        else:
            for x in by:
                if x not in self.metadata.columns:
                    raise KeyError(f"{x} not in metadata.")
        if not (
            isinstance(ascending, bool)
            or (
                isinstance(ascending, list)
                and all(isinstance(x, bool) for x in ascending)
            )
        ):
            raise TypeError("ascending must be a bool or a list of bools.")
        if isinstance(by, str):
            # by = string, ascending = bool --> allowed
            # by = string, ascending = list --> not allowed
            if not isinstance(ascending, bool):
                raise ValueError(
                    "ascending must be a single bool if sorting on a single column."
                )
        else:
            # by = list, ascending = bool --> expand ascending to match by
            if isinstance(ascending, bool):
                ascending = [ascending] * len(by)
            # by = list, ascending = list --> lengths must match
            if not (len(by) == len(ascending)):
                raise ValueError("by and ascending must be the same length.")
        # Sort
        metadata_sorted = self.metadata.sort_values(by=by, ascending=ascending)
        sorted_idx = list(metadata_sorted.index)
        # Create sorted attributes
        metadata_sorted.reset_index(drop=True, inplace=True)
        _images_sorted = self._images.iloc[sorted_idx].reset_index(drop=True)
        motifs_sorted = self.motifs[sorted_idx, :, :]  # Fancy indexing copies
        sorted_ix = np.ix_(sorted_idx, sorted_idx)  # One (N, N) copy, no intermediate
        similarity_sorted = self.similarity[sorted_ix]
        alignment_rc_sorted = self.alignment_rc[sorted_ix]
        alignment_h_sorted = self.alignment_h[sorted_ix]
        # Return
        if inplace:
            self.metadata = metadata_sorted
            self._images = _images_sorted
            self.motifs = motifs_sorted
            self.similarity = similarity_sorted
            self.alignment_rc = alignment_rc_sorted
            self.alignment_h = alignment_h_sorted
        else:
            return MotifCompendium(
                motifs_sorted,
                similarity_sorted,
                alignment_rc_sorted,
                alignment_h_sorted,
                metadata_sorted,
                _images_sorted,
                safe=False,
            )

    def itermotifs(self):
        """An iterator for MotifCompendium objects.

        Returns:
            Each yield returns an index, a motif, and per-motif information (similarity,
              alignment, and metadata). The data within the per-motif information can be
              accessed as motif_info['similarity'], motif_info['alignment_rc'],
              motif_info['alignment_h'], and motif_info['metadata'].

        Note:
            Use with the pattern: for index, motif, motif_info in mc.itermotifs():.
        """
        for index, row in self.metadata.iterrows():
            data_i = dict()
            data_i["similarity"] = self.similarity[index]
            data_i["alignment_rc"] = self.alignment_rc[index]
            data_i["alignment_h"] = self.alignment_h[index]
            data_i["metadata"] = row
            yield index, self.motifs[index], data_i

    ########################
    # CLUSTERING FUNCTIONS #
    ########################
    def cluster(
        self,
        algorithm: str | list[str] = "cpm_leiden",
        similarity_threshold: float = 0.9,
        save_name: str = "cluster",
        *,
        cluster_within: str | None = None,
        cluster_on: str | None = None,
        cluster_within_on: tuple[str, str] | None = None,
        cluster_on_weight: str | None = None,
        init_clustering_col: str | None = None,
        weight_col: str | None = None,
        algorithm_kwargs: dict | list[dict] | None = None,
        largest_clusters_first: bool = True,
        cluster_on_reference: str = "first",
        **kwargs,
    ) -> None:
        """Cluster motifs in the MotifCompendium based on similarity.

        Cluster motifs using the algorithm of choice and the similarity threshold. The
        cluster assignment will be saved into the metadata in column save_name.

        Args:
            algorithm: The clustering algorithm to cluster with, or a list of algorithms
              to run in turn, each initialized with the membership from the previous
              one. Please see MotifCompendium.utils.clustering.cluster() for available
              algorithms.
            similarity_threshold: The similarity threshold above which motifs should be
              considered similar. It can be overridden per algorithm step with
              algorithm_kwargs.
            save_name: The name of the column in the metadata to save motif clustering
                results into.
            cluster_within: The name of the column in metadata containing cluster
              annotations to perform clustering within. If not None, the clustering will
              be done per cluster in the cluster_within column. This will identify
              subclusters of the cluster_within column. It is guaranteed that if
              self.metadata.loc[i, cluster_within] != self.metadata.loc[j,
              cluster_within], then self.metadata.loc[i, save_name] !=
              self.metadata.loc[j, save_name].
            cluster_on: The name of the column in metadata containing cluster
              annotations to group motifs by. If not None, the clustering will be done
              on the average motifs of the clusters in this column. This will identify
              superclusters of the cluster_on column. It is guaranteed that if
              self.metadata.loc[i, cluster_on] == self.metadata.loc[j, cluster_on],
              then self.metadata.loc[i, save_name] == self.metadata.loc[j, save_name].
            cluster_within_on: A tuple of two strings both of which are columns in the
              metdata. The tuple, (cluster_within, cluster_on) will cluster within the
              cluster_within column and cluster on top of the cluster_on column.
            cluster_on_weight: The name of the column in metadata containing weights to
              use when averaging motifs while doing a cluster_on. If None, all motifs
              are equally weighted. cluster_on_weight can only be set when cluster_on or
              cluster_within_on is set. It acts as weight_col when weight_col is None.
            init_clustering_col: The name of the column in metadata containing initial
              cluster annotations, for algorithms that support initialization. If None,
              no initialization is used. Cannot be used with cluster_on or
              cluster_within_on, as the initializations would be averaged immediately.
            weight_col: The name of the column in metadata containing motif weights.
              They weight the averaging in cluster_on and cluster_within_on (summed per
              averaged cluster), and are passed to the algorithms that support weights.
              If None, all motifs are equally weighted.
            largest_clusters_first: Whether or not the first clusters (0, 1, 2, ...)
              should be the largest clusters. If True, cluster 0 will be the largest
              cluster. If False, the cluster order will not relate to cluster size.
            cluster_on_reference: The reference passed to cluster_averages() when
              averaging the cluster_on (or cluster_within_on) clusters: "first" (the
              default) or "medoid" (next_version's averages). See cluster_averages().
            algorithm_kwargs: Additional named arguments per clustering algorithm step.
              If a list is provided, each dictionary is used for the corresponding
              algorithm in the algorithm list. If a dictionary is keyed by algorithm
              name, its values are used for those algorithms; other keys are shared by
              every step. A "weight_col" entry names a metadata column of weights for
              that step. For example::

                algorithm=["cpm_leiden", "k_centroids"],
                algorithm_kwargs=[
                    {"similarity_threshold": 0.9, "resolution_parameter": 0.5},
                    {"weight_col": "col1", "assignment_threshold": 0.01},
                ]

            **kwargs: Additional named arguments specific to the clustering algorithm of
                choice. With a list of algorithms, they are passed to every algorithm.

        Note:
            Review MotifCompendium.utils.clustering.cluster() for available clustering
            algorithms and algorithm-specific arguments.

            Only one of cluster_within, cluster_on, or cluster_within_on can be used at
            once.
        """
        # Check arguments
        if not (
            isinstance(similarity_threshold, (float, int))
            and not isinstance(similarity_threshold, bool)
            and (0 <= similarity_threshold <= 1)
        ):
            raise ValueError(
                "similarity_threshold must be a float or int between [0, 1]."
            )
        if cluster_on_reference not in ("first", "medoid"):
            raise ValueError('cluster_on_reference must be "first" or "medoid".')
        if not isinstance(algorithm, (list, str)):
            raise TypeError("algorithm must be a string or a list of strings.")
        if isinstance(algorithm, str):
            algorithm = [algorithm]
        elif len(algorithm) == 0:
            raise ValueError("algorithm must contain at least one clustering algorithm.")
        if (
            (cluster_within is not None)
            and (cluster_on is None)
            and (cluster_within_on is None)
            and (cluster_on_weight is not None)
        ):
            raise ValueError(
                "cluster_on_weight can only be set when cluster_on or cluster_within_on is set."
            )
        if (init_clustering_col is not None) and (
            (cluster_on is not None) or (cluster_within_on is not None)
        ):
            raise ValueError(
                "init_clustering_col cannot be used when cluster_on or cluster_within_on is set as the initializations are averaged immediately."
            )
        # Weights: weight_col, or else cluster_on_weight
        if (weight_col is not None) and (cluster_on_weight is not None):
            if weight_col != cluster_on_weight:
                warnings.warn(
                    "Both weight_col and cluster_on_weight are set. weight_col will be used and cluster_on_weight will be ignored.",
                    UserWarning,
                )
        elif cluster_on_weight is not None:
            weight_col = cluster_on_weight
        per_algorithm_kwargs = (
            None
            if algorithm_kwargs is None
            else utils_clustering._normalize_algorithm_kwargs(
                algorithm, algorithm_kwargs
            )
        )
        algorithm_weight_cols = []
        for alg_kwargs in per_algorithm_kwargs or []:
            step_weight_col = alg_kwargs.get("weight_col")
            if step_weight_col is None:
                continue
            if not isinstance(step_weight_col, str):
                raise TypeError("algorithm_kwargs weight_col values must be strings.")
            algorithm_weight_cols.append(step_weight_col)
        weight_cols = list(
            dict.fromkeys(
                ([weight_col] if weight_col is not None else []) + algorithm_weight_cols
            )
        )
        for col in weight_cols:
            if col not in self.metadata.columns:
                raise KeyError(f"weight_col {col} not in metadata.")
        if (init_clustering_col is not None) and (
            init_clustering_col not in self.metadata.columns
        ):
            raise KeyError(f"init_clustering_col {init_clustering_col} not in metadata.")
        # Averaged clusters carry the summed weights
        weight_col_aggregations = [(col, "sum", col) for col in weight_cols]

        def run_clustering(mc: MotifCompendium, init_col: str | None) -> list[int]:
            """Clusters mc, reading weights and initializations from its metadata."""
            step_algorithm_kwargs = None
            if per_algorithm_kwargs is not None:
                step_algorithm_kwargs = []
                for alg_kwargs in per_algorithm_kwargs:
                    alg_kwargs = alg_kwargs.copy()
                    step_weight_col = alg_kwargs.pop("weight_col", None)
                    if step_weight_col is not None:
                        alg_kwargs["weights"] = mc.metadata[step_weight_col].to_numpy()
                    step_algorithm_kwargs.append(alg_kwargs)
            return utils_clustering.cluster(
                motifs=mc.motifs,
                similarity_matrix=mc.similarity,
                alignment_rc_matrix=mc.alignment_rc,
                alignment_h_matrix=mc.alignment_h,
                init_membership=(
                    mc.metadata[init_col].to_numpy() if init_col is not None else None
                ),
                weights=(
                    mc.metadata[weight_col].to_numpy() if weight_col is not None else None
                ),
                similarity_threshold=similarity_threshold,
                algorithm=algorithm,
                algorithm_kwargs=step_algorithm_kwargs,
                **kwargs,
            )

        def groups_of(column: str) -> list[list[int]]:
            """Motif indices per value of column, in sorted order (NaN rows excluded)."""
            groups = self.metadata.groupby(column, sort=False, observed=True).indices
            return [
                groups[c].tolist()
                for c in sorted(groups, key=lambda x: (type(x).__name__, x))
            ]

        # Cluster within
        if (
            (cluster_within is not None)
            and (cluster_on is None)
            and (cluster_within_on is None)
        ):
            # Check inputs
            if not cluster_within in self.metadata.columns:
                raise KeyError(f"cluster_within {cluster_within} not in metadata.")
            # Prepare clustering
            clusters = pd.Series(-1, index=self.metadata.index)  # -1 for int
            num_clusters_so_far = 0
            # Cluster within each cluster_within cluster (sorted: set order varies by run)
            for c_idxs in groups_of(cluster_within):
                c_clusters = run_clustering(self[c_idxs], init_clustering_col)
                c_clusters = [c + num_clusters_so_far for c in c_clusters]
                clusters.iloc[c_idxs] = c_clusters
                num_clusters_so_far += len(set(c_clusters))
            self.metadata[save_name] = clusters
        # Cluster on
        elif (
            (cluster_within is None)
            and (cluster_on is not None)
            and (cluster_within_on is None)
        ):
            # Check inputs
            if not cluster_on in self.metadata.columns:
                raise KeyError(f"cluster_on {cluster_on} not in metadata.")
            # Average
            mc_average = self.cluster_averages(
                clustering=cluster_on,
                aggregations=weight_col_aggregations,
                weight_col=weight_col,
                reference=cluster_on_reference,
            )
            # Cluster
            mc_average.metadata["cluster"] = run_clustering(mc_average, None)
            # Map back to self
            cluster_map = {
                row["source_cluster"]: row["cluster"]
                for _, row in mc_average.metadata.iterrows()
            }
            self.metadata[save_name] = [
                cluster_map[c] for c in self.metadata[cluster_on]
            ]
        # Cluster within+on
        elif (
            (cluster_within is None)
            and (cluster_on is None)
            and (cluster_within_on is not None)
        ):
            # Check inputs
            if not (
                (type(cluster_within_on) == tuple)
                and (len(cluster_within_on) == 2)
                and (type(cluster_within_on[0]) == str)
                and (type(cluster_within_on[1]) == str)
            ):
                raise TypeError("cluster_within_on must be a tuple of two strings.")
            if not cluster_within_on[0] in self.metadata.columns:
                raise KeyError(
                    f"cluster_within_on-->cluster_within {cluster_within_on[0]} not in metadata."
                )
            if not cluster_within_on[1] in self.metadata.columns:
                raise KeyError(
                    f"cluster_within_on-->cluster_on {cluster_within_on[1]} not in metadata."
                )
            # Prepare clustering
            clusters = pd.Series(-1, index=self.metadata.index)  # -1 for int
            num_clusters_so_far = 0
            cluster_within, cluster_on = cluster_within_on
            # Cluster within each cluster_within cluster (sorted: set order varies by run)
            for c_idxs in groups_of(cluster_within):
                # Motifs corresponding to cluster_within
                c_mc = self[c_idxs]
                # Average for cluster_on
                c_mc_average = c_mc.cluster_averages(
                    clustering=cluster_on,
                    aggregations=weight_col_aggregations,
                    weight_col=weight_col,
                    reference=cluster_on_reference,
                )
                # Cluster
                c_mc_average.metadata["cluster"] = run_clustering(c_mc_average, None)
                # Map back to c_mc
                c_cluster_map = {
                    row["source_cluster"]: row["cluster"]
                    for _, row in c_mc_average.metadata.iterrows()
                }
                c_clusters = [c_cluster_map[c] for c in c_mc[cluster_on]]
                c_clusters = [c + num_clusters_so_far for c in c_clusters]
                num_clusters_so_far += len(set(c_clusters))
                # Map back to self
                clusters.iloc[c_idxs] = c_clusters
            self.metadata[save_name] = clusters
        # If all are None, cluster on entire MotifCompendium
        elif (
            (cluster_within is None)
            and (cluster_on is None)
            and (cluster_within_on is None)
        ):
            self.metadata[save_name] = run_clustering(self, init_clustering_col)
        # Otherwise, throw error
        else:
            raise ValueError(
                "Only one of cluster_within, cluster_on, or cluster_within_on can be used at once."
            )
        # Sort clusters by number of constituents
        if largest_clusters_first:
            sorted_clusters = self.metadata[save_name].value_counts().index.tolist()
            cluster_map = {
                old_cluster: new_cluster
                for new_cluster, old_cluster in enumerate(sorted_clusters)
            }
            self.metadata[save_name] = self.metadata[save_name].map(cluster_map)

    def clustering_quality(
        self, clustering: str, with_stats: bool = False
    ) -> pd.DataFrame:
        """Produces a pd.DataFrame that summarizes the quality of particular clustering.

        Produces a matrix where diagonal entries represent lowest intra-cluster
        similarities and off-diagonal entries represent highest inter-cluster
        similarities. This is useful for evaluating the quality of a clustering
        algorithm. Having high diagonal values and low off-diagonal values is better. The
        matrix is returned as a pd.DataFrame(). To access the original matrix, do
        .clustering_quality().to_numpy(). If with_stats is True, additional columns
        explicitly identifying the motifs driving low intra-cluster and high
        inter-cluster similarities will be added.

        Args:
            clustering: The name of the column in metadata containing cluster
              annotations to group motifs by.
            with_stats: Whether or not to compute and store extra quality statistics
              columns. If True, it adds the following columns, which have per-cluster
              information to the returned pd.DataFrame:

              - "lowest_internal_similarity": The lowest internal similarity.
              - "lowest_internal_similarity_motif1_name": The name of the first motif
                contributing to the lowest internal similarity.
              - "lowest_internal_similarity_motif1_motif": The motif of the first
                motif contributing to the lowest internal similarity.
              - "lowest_internal_similarity_motif2_name": The name of the second motif
                contributing to the lowest internal similarity.
              - "lowest_internal_similarity_motif2_motif": The motif of the second
                motif contributing to the lowest internal similarity.
              - "highest_external_similarity": The highest external similarity.
              - "highest_external_similarity_cluster": The cluster within which the
                highest external similarity motif is found in.
              - "highest_external_similarity_motif_name": The name of the motif in the
                external cluster that is driving high external similarity.
              - "highest_external_similarity_motif_motif": The motif of the motif in
                the external cluster that is driving high external similarity.

        Returns:
            A pd.DataFrame containing information about the lowest intra-cluster
              similarities and the highest inter-cluster similarities per cluster. Each
              cluster has a row (index) and column corresponding to it. If with_stats is
              True, then additional columns summarizing the quality information per
              cluster are added as extra columns.

        Note:
            If with_stats is True, it is assumed that "name" is a column in the
            MotifCompendium.

            With a single cluster, the highest_external_similarity columns are NaN.
        """
        # Cache cluster --> idxs dictionary
        ci_idxs = defaultdict(list)
        for i, c in enumerate(self.metadata[clustering]):
            ci_idxs[c].append(i)
        clusters = sorted(ci_idxs.keys())
        n_clusters = len(clusters)
        member_idxs = [np.asarray(ci_idxs[c], dtype=np.intp) for c in clusters]
        quality = np.zeros((n_clusters, n_clusters))
        if with_stats:
            stats = pd.DataFrame(
                index=clusters,
                columns=[
                    "lowest_internal_similarity",
                    "lowest_internal_similarity_motif1_name",
                    "lowest_internal_similarity_motif1_motif",
                    "lowest_internal_similarity_motif2_name",
                    "lowest_internal_similarity_motif2_motif",
                    "highest_external_similarity",
                    "highest_external_similarity_cluster",
                    "highest_external_similarity_motif_name",
                    "highest_external_similarity_motif_motif",
                ],
            )
            motif_names = list(self.metadata["name"])
            external_similarity_culprit_idxs = np.zeros(
                (n_clusters, n_clusters), dtype=np.int32
            )  # [i, j] --> in cluster i, which motif (in j) drove similarity
        # Main diagonal: lowest internal similarity of each cluster
        for i, (c1, c1_idxs) in enumerate(zip(clusters, member_idxs)):
            similarity_slice_ii = self.similarity[np.ix_(c1_idxs, c1_idxs)]
            min_idxs = np.unravel_index(
                np.argmin(similarity_slice_ii), similarity_slice_ii.shape
            )  # culprits of lowest internal similarity
            quality[i, i] = similarity_slice_ii[min_idxs]
            if with_stats:
                culprit_1_idx = c1_idxs[min_idxs[0]]
                culprit_1_rc = self.alignment_rc[
                    c1_idxs[0], culprit_1_idx
                ]  # 0 b/c cluster aligned to first motif in cluster
                culprit_2_idx = c1_idxs[min_idxs[1]]
                culprit_2_rc = self.alignment_rc[
                    c1_idxs[0], culprit_2_idx
                ]  # 0 b/c cluster aligned to first motif in cluster
                stats.loc[c1, "lowest_internal_similarity"] = quality[i, i]
                stats.loc[c1, "lowest_internal_similarity_motif1_name"] = motif_names[
                    culprit_1_idx
                ]
                stats.loc[c1, "lowest_internal_similarity_motif1_motif"] = (
                    self.motifs[culprit_1_idx]
                    if not culprit_1_rc
                    else utils_motif.reverse_complement(self.motifs[culprit_1_idx])
                )
                stats.loc[c1, "lowest_internal_similarity_motif2_name"] = motif_names[
                    culprit_2_idx
                ]
                stats.loc[c1, "lowest_internal_similarity_motif2_motif"] = (
                    self.motifs[culprit_2_idx]
                    if not culprit_2_rc
                    else utils_motif.reverse_complement(self.motifs[culprit_2_idx])
                )
        # Off the diagonal: highest similarity between each pair of clusters. Block
        # maxima: motifs ordered by cluster, reduced over each cluster's rows and then its
        # columns, a few clusters' rows at a time
        if n_clusters > 1:
            order = np.concatenate(member_idxs)
            sizes = np.array([len(c_idxs) for c_idxs in member_idxs])
            ends = np.cumsum(sizes)
            starts = ends - sizes
            block_max = np.empty((n_clusters, n_clusters), dtype=self.similarity.dtype)
            step = max(1, _CHUNK_ELEMENTS // len(order))  # rows per pass
            c0 = 0
            while c0 < n_clusters:
                c1 = max(
                    c0 + 1, int(np.searchsorted(ends, starts[c0] + step, side="right"))
                )
                row_max = np.maximum.reduceat(
                    self.similarity[order[starts[c0] : ends[c1 - 1]]],
                    starts[c0:c1] - starts[c0],
                    axis=0,
                )
                block_max[c0:c1] = np.maximum.reduceat(row_max[:, order], starts, axis=1)
                c0 = c1
            upper = np.triu_indices(n_clusters, 1)
            quality[upper] = block_max[upper]
            quality[upper[::-1]] = block_max[upper]
        quality_df = pd.DataFrame(quality, index=clusters, columns=clusters)
        # Add stats if needed (with a single cluster, there is no external similarity)
        if with_stats and n_clusters > 1:
            # Look at highest external similarities
            external_sim = quality * (1 - np.eye(quality.shape[0]))
            highest_external_sim_idx = external_sim.argmax(axis=0)
            # The motifs driving them: argmax over just that pair's block, oriented as
            # (lower cluster index, higher cluster index)
            for i, x in enumerate(highest_external_sim_idx):
                if x == i:
                    continue
                a, b = min(i, x), max(i, x)
                similarity_slice_ab = self.similarity[
                    np.ix_(member_idxs[a], member_idxs[b])
                ]
                max_idxs = np.unravel_index(
                    np.argmax(similarity_slice_ab), similarity_slice_ab.shape
                )
                external_similarity_culprit_idxs[b, a] = member_idxs[a][max_idxs[0]]
                external_similarity_culprit_idxs[a, b] = member_idxs[b][max_idxs[1]]
            stats["highest_external_similarity"] = [
                quality[i, highest_external_sim_idx[i]] for i in range(n_clusters)
            ]
            stats["highest_external_similarity_cluster"] = [
                clusters[x] for x in highest_external_sim_idx
            ]
            highest_external_similarity_motif_idxs = [
                external_similarity_culprit_idxs[i, highest_external_sim_idx[i]]
                for i in range(n_clusters)
            ]
            stats["highest_external_similarity_motif_name"] = [
                motif_names[x] for x in highest_external_similarity_motif_idxs
            ]
            stats["highest_external_similarity_motif_motif"] = [
                (
                    self.motifs[y]
                    if not self.alignment_rc[member_idxs[x][0], y]
                    else utils_motif.reverse_complement(self.motifs[y])
                )
                for x, y in zip(
                    highest_external_sim_idx, highest_external_similarity_motif_idxs
                )
            ]  # aligned to the first motif of the cluster the motif is in
        if with_stats:
            # Concatenate columns
            quality_df = pd.concat([quality_df, stats], axis=1)
        # Return
        return quality_df

    def cluster_averages(
        self,
        clustering: str,
        aggregations: list[tuple[str]] = [("name", "count", "num_constituents")],
        compute_quality_stats: bool = False,
        *,
        weight_col: str | None = None,
        logo_plotting_kws: dict = {"ic_scale": True, "trim": 0},
        reference: str = "first",
        concat_split: bool = False,
    ) -> MotifCompendium:
        """Creates a MotifCompendium where each motif represents a cluster of motifs.

        For each cluster, the average aligned motif is computed. Specified metadata
        columns can be aggregated and retained in the new cluster. The average motifs and
        aggregated metadata are passed to build() and the resulting MotifCompendium in
        which each motif represents a cluster in the current MotifCompendium is returned.

        Args:
            clustering: The name of the column in metadata containing cluster
              annotations to group motifs by. Each row in the new MotifCompendium will
              correspond to a value in this column.
            aggregations: A list of tuples of strings: (source, method, save).

              source: The name of the column in the metadata to aggregate.

              method: The aggregation method to use. The possible choices are:

              - "count": This option counts the number of values in the source
                column for each cluster.
              - "unique": This option counts the number of unique values in the
                source column for each cluster.
              - "sum": This option sums the values in the source column for each
                cluster.
              - "average" or "avg" or "mean": This option averages the values in
                the source column for each cluster. NaN if a cluster has no
                values (or only zero weights).
              - "concatenate" or "concat": This option lists all the unique values
                in the source column for each cluster.
              - "concat_counted": This option lists all the unique values and
                their number of occurrences in the source column for each
                cluster.

              save: The name of the column in the new metadata to save the aggregated
              data to.
            compute_quality_stats: Whether or not to compute quality statistics for the
              clustering. If True, the quality statistics will be saved in the metadata
              of the returned MotifCompendium.
            weight_col: The name of the metadata column to be used to weight motifs when
              computing motif averages. The data in the weight_col should be numeric.
            logo_plotting_kws: A dictionary of keyword arguments to pass to the
              .add_logos() method that specify how motifs should be plotted. This will
              only be used if compute_quality_stats is True. Please refer to the
              .add_logos() method for more details.
            reference: Which member of each cluster provides the alignment frame that the
              cluster average is built in. "first" uses the lowest-indexed member.
              "medoid" uses the member with the highest (weighted) similarity to the
              rest of its cluster, and so depends only on cluster membership, not on
              motif order.
            concat_split: For "concat" aggregations, treat each value as a comma-separated
              list: its items are stripped, empty ones dropped, and the sorted unique items
              joined (as next_version did). If False (default), whole values are joined.

        Returns:
            A MotifCompendium where each entry represents a motif cluster in the current
              MotifCompendium.

        Note:
            Any non-supported aggregations types must be added manually to the cluster
            average MotifCompendium after it has been created.

            Turning compute_quality_stats off can save time but the quality statistics
            it generates are useful to have.

            With a single cluster, there is no other cluster to compare with: the
            best-match and highest-external-similarity statistics are None and their
            logos are not added.

            Aggregations cannot save to column names "name", "source_cluster",
            "best_match_similarity", "min_internal_similarity",
            "max_external_similarity" as these column names have reserved usage in this
            function.
        """
        # Set up aggregations
        aggregations_dicts = []
        for x in aggregations:
            if x[2] in [
                "name",
                "source_cluster",
                "best_match_similarity",
                "min_internal_similarity",
                "max_external_similarity",
            ]:
                raise ValueError(f"{x[2]} is a reserved column name.")
            aggregations_dicts.append(
                {"source": x[0], "method": x[1], "save": x[2], "values": []}
            )
        # Check weights
        if weight_col is not None:
            if weight_col not in self.metadata.columns:
                raise KeyError(f"{weight_col} not in metadata.")
            if not pd.api.types.is_numeric_dtype(self.metadata[weight_col]):
                raise TypeError(f"{weight_col} must be numeric.")
            weights = self.metadata[weight_col].to_numpy()
        else:
            weights = None
        if reference not in ("first", "medoid"):
            raise ValueError(
                f"{reference} is not a supported reference. Use 'first' or 'medoid'."
            )
        # Cache cluster --> idxs dictionary
        cluster_idxs = defaultdict(list)
        for i, c in enumerate(self.metadata[clustering]):
            cluster_idxs[c].append(i)
        # Perform averaging per cluster
        clusters = sorted(cluster_idxs.keys())
        cluster_names = [f"{clustering}#{c}" for c in clusters]
        member_idxs = [np.asarray(cluster_idxs[c], dtype=int) for c in clusters]
        if reference == "medoid":
            # Each motif's alignment to its cluster's medoid (utils.motif)
            alignment_rc_ref, alignment_h_ref = utils_motif.select_alignments(
                self.alignment_rc,
                self.alignment_h,
                member_idxs,
                similarity_matrix=self.similarity,
                weights=weights,
                reference="medoid",
            )
        cluster_motif_avgs = []
        for c_idxs in member_idxs:
            # Cluster average motif, aligned to the cluster's reference member
            weights_c = (
                None if weights is None else weights[c_idxs]
            )  # vector of weights (if using weights)
            motifs_c = self.motifs[c_idxs, :, :]
            if reference == "first":
                alignment_rc_c = self.alignment_rc[c_idxs[0], c_idxs]  # vector of alignment
                alignment_h_c = self.alignment_h[c_idxs[0], c_idxs]  # vector of alignment
            else:
                alignment_rc_c = alignment_rc_ref[c_idxs]
                alignment_h_c = alignment_h_ref[c_idxs]
            # Average motifs
            motif_avg_c = utils_motif.average_motifs(
                motifs_c, alignment_rc_c, alignment_h_c, weights=weights_c
            )
            cluster_motif_avgs.append(motif_avg_c)
        # Aggregations: each source column is ordered by cluster once, NaNs removed, so
        # that each cluster's values are a contiguous slice
        sizes = np.array([len(c_idxs) for c_idxs in member_idxs], dtype=int)
        ends = np.cumsum(sizes)
        starts = ends - sizes
        order = np.concatenate(member_idxs) if clusters else np.zeros(0, dtype=int)
        for agg_dict in aggregations_dicts:
            source_sorted = self.metadata[agg_dict["source"]].iloc[order]
            notna_sorted = source_sorted.notna().to_numpy()
            source_sorted = source_sorted[notna_sorted]  # Remove NaNs
            notna_cumsum = np.concatenate([[0], np.cumsum(notna_sorted)])
            for k, c_idxs in enumerate(member_idxs):
                agg_c_data = source_sorted.iloc[
                    notna_cumsum[starts[k]] : notna_cumsum[ends[k]]
                ]
                match agg_dict["method"]:
                    case "count":
                        agg_dict["values"].append(len(agg_c_data))
                    case "unique":
                        agg_dict["values"].append(len(set(agg_c_data)))
                    case "sum":
                        agg_dict["values"].append(np.sum(agg_c_data))
                    case "average" | "avg" | "mean":
                        # The weights of the values that are not NaN
                        weights_c = (
                            None
                            if weights is None
                            else weights[c_idxs][notna_sorted[starts[k] : ends[k]]]
                        )
                        if len(agg_c_data) == 0 or (
                            weights_c is not None and np.sum(weights_c) == 0
                        ):
                            agg_dict["values"].append(np.nan)  # Nothing to average
                        else:
                            agg_dict["values"].append(
                                np.average(agg_c_data, weights=weights_c)
                            )
                    case "concatenate" | "concat":
                        if concat_split:  # Values are comma-separated lists: their items
                            agg_dict["values"].append(
                                ",".join(sorted(set(
                                    x.strip() for val in agg_c_data
                                    for x in str(val).split(",") if x.strip()
                                )))
                            )
                        else:
                            agg_dict["values"].append(
                                ",".join(sorted(set(map(str, agg_c_data))))
                            )
                    case "concat_counted":
                        val_counts = defaultdict(int)
                        for x in agg_c_data:
                            val_counts[x] += 1
                        val_strings = []
                        for x in sorted(val_counts.keys()):
                            val_strings.append(f"{x} ({val_counts[x]})")
                        agg_dict["values"].append(",".join(val_strings))
                    case _:
                        raise ValueError(
                            f"{agg_dict['method']} is not a supported aggregation method."
                        )
        # Construct cluster average MotifCompendium
        cluster_motif_avgs = np.stack(cluster_motif_avgs, axis=0)
        metadata = pd.DataFrame()
        metadata["name"] = cluster_names
        metadata["source_cluster"] = clusters
        for agg_dict in aggregations_dicts:
            metadata[agg_dict["save"]] = agg_dict["values"]
        mc_avg = build(cluster_motif_avgs, metadata, safe=False)
        # Compute quality statistics
        if compute_quality_stats:
            multiple_clusters = len(clusters) > 1  # Otherwise, nothing to compare with
            # Most similar cluster
            if multiple_clusters:
                best_match_idx = np.argmax(
                    mc_avg.similarity - np.diag(np.diag(mc_avg.similarity)), axis=1
                )
                mc_avg["best_match_similarity"] = [
                    f"{mc_avg.similarity[i, idx]:.3} ({mc_avg.metadata['name'][idx]})"
                    for i, idx in enumerate(best_match_idx)
                ]
                mc_avg.add_logos(
                    np.stack(
                        [
                            (
                                mc_avg.motifs[x]
                                if not mc_avg.alignment_rc[i, x]
                                else utils_motif.reverse_complement(mc_avg.motifs[x])
                            )
                            for i, x in enumerate(best_match_idx)
                        ]
                    ),
                    "best_match_cluster",
                    logo_plotting_kws=logo_plotting_kws,
                )
            else:
                mc_avg["best_match_similarity"] = [None] * len(mc_avg)
            # Actual quality
            quality_df = self.clustering_quality(clustering, with_stats=True)
            mc_avg["lowest_internal_similarity"] = [
                f"{x:.3} ({y} vs {z})"
                for x, y, z in zip(
                    quality_df["lowest_internal_similarity"],
                    quality_df["lowest_internal_similarity_motif1_name"],
                    quality_df["lowest_internal_similarity_motif2_name"],
                )
            ]
            mc_avg.add_logos(
                np.stack(quality_df["lowest_internal_similarity_motif1_motif"]),
                "lowest_internal_similarity_motif1",
                logo_plotting_kws=logo_plotting_kws,
            )
            mc_avg.add_logos(
                np.stack(quality_df["lowest_internal_similarity_motif2_motif"]),
                "lowest_internal_similarity_motif2",
                logo_plotting_kws=logo_plotting_kws,
            )
            if not multiple_clusters:
                mc_avg["highest_external_similarity"] = [None] * len(mc_avg)
                return mc_avg
            mc_avg["highest_external_similarity"] = [
                f"{x:.3} ({y}: {z})"
                for x, y, z in zip(
                    quality_df["highest_external_similarity"],
                    quality_df["highest_external_similarity_cluster"],
                    quality_df["highest_external_similarity_motif_name"],
                )
            ]
            cluster_revcomp = {c: i for i, c in enumerate(clusters)}
            external_cluster_rc = [
                mc_avg.alignment_rc[i, cluster_revcomp[c]]
                for i, c in enumerate(quality_df["highest_external_similarity_cluster"])
            ]
            mc_avg.add_logos(
                np.stack(
                    [
                        (
                            mc_avg.motifs[cluster_revcomp[x]]
                            if not y
                            else utils_motif.reverse_complement(
                                mc_avg.motifs[cluster_revcomp[x]]
                            )
                        )
                        for x, y in zip(
                            quality_df["highest_external_similarity_cluster"],
                            external_cluster_rc,
                        )
                    ]
                ),
                "highest_external_similarity_cluster",
                logo_plotting_kws=logo_plotting_kws,
            )
            mc_avg.add_logos(
                np.stack(
                    [
                        x if not y else utils_motif.reverse_complement(x)
                        for x, y in zip(
                            quality_df["highest_external_similarity_motif_motif"],
                            external_cluster_rc,
                        )
                    ]
                ),
                "highest_external_similarity_motif",
                logo_plotting_kws=logo_plotting_kws,
            )
        return mc_avg

    ###########################
    # VIZUALIZATION FUNCTIONS #
    ###########################
    def motif_collection_html(
        self,
        html_out: str,
        group_by: str | list,
        *,
        average_motif: bool = True,
        ic_scale: bool = True,
    ) -> None:
        """Creates an HTML file displaying all motifs in the current MotifCompendium.

        Produces an HTML file at the specified location with all motifs from the current
        MotifCompendium. Motifs are grouped by the group_by field in the metadata. Group
        averages are plotted with a green background at the top of each group.

        Args:
            html_out: The path to save the HTML file.
            group_by: The column in the metadata to group motifs by for visualization.
              Alternatively, an externally provided list can fulfill the same role.
            average_motif: Whether or not to show the average motif per cluster.
            ic_scale: Whether to IC scale the motif logos (the group average is averaged
              from the logos as drawn, so it is not scaled again).

        Note:
            Assumes self.metadata has a "name" column.

            If you just want to plot cluster averages, consider doing
            mc.cluster_averages(group_by).motif_collection_html(html_out, "name").
        """
        # Prepare groups/names/motifs
        if isinstance(group_by, str):
            if group_by in self.metadata.columns:
                groups = list(self.metadata[group_by])
            else:
                raise KeyError(f"{group_by} not in metadata.")
        elif isinstance(group_by, list):
            groups = group_by
        else:
            raise TypeError(
                "group_by must either be a string (column name in metadata) or a list."
            )
        if "name" not in self.metadata.columns:
            raise KeyError("metadata must have a 'name' column.")
        names = list(self.metadata["name"])
        # Group motifs
        motif_groups = (
            dict()
        )  # group name --> {motif name --> list of LogoPlottingInput}
        group_seeds = dict()  # group name --> index of seed motif in group
        group_xmin_xmax = dict()  # group name --> group name --> (xmin, xmax) for group
        for i, x in enumerate(groups):
            if x in motif_groups:
                cluster_x_seed = group_seeds[x]
                x_rc = self.alignment_rc[cluster_x_seed, i]
                x_h = self.alignment_h[cluster_x_seed, i]
                motif_info_i = utils_plotting.LogoPlottingInput(
                    self.motifs[i],
                    revcomp=x_rc,
                    pos=x_h,
                    name=names[i],
                    ic_scale=ic_scale,
                )
                group_xmin_xmax[x] = (
                    min(group_xmin_xmax[x][0], x_h),
                    max(
                        group_xmin_xmax[x][1],
                        x_h + self.motifs.shape[1] - 1,  # bounds are inclusive
                    ),
                )
                motif_groups[x].append(motif_info_i)
            else:
                motif_info_i = utils_plotting.LogoPlottingInput(
                    self.motifs[i], name=names[i], ic_scale=ic_scale
                )
                motif_groups[x] = [motif_info_i]
                group_seeds[x] = i
                group_xmin_xmax[x] = (0, self.motifs.shape[1] - 1)  # inclusive bounds
        # Reindex all motifs + average
        for group_name, group in motif_groups.items():
            # Reindex all motifs in group
            for motif_info in group:
                motif_info.set_bounds(*group_xmin_xmax[group_name])
            # Average
            if average_motif:
                group_motifs = [motif_info.get_motif_df() for motif_info in group]
                motifs_concat = pd.concat(group_motifs)
                average_motif_df = motifs_concat.groupby(motifs_concat.index).mean()
                min_index_val = min(average_motif_df.index)
                max_index_val = max(average_motif_df.index)
                average_motif_info = utils_plotting.LogoPlottingInput(
                    average_motif_df.to_numpy(),
                    pos=min_index_val,
                    name="AVERAGE",
                    bgcolor="palegreen",
                    ic_scale=False,  # Averaged from the logos as drawn (already scaled)
                )
                average_motif_info.set_bounds(min_index_val, max_index_val)
                group.insert(0, average_motif_info)
        # Submit to plotting function
        utils_visualization.motif_collection_html(motif_groups, html_out)

    def summary_table_html(
        self,
        html_out: str,
        columns: None | list[str] = None,
        editable=False,
        *,
        logo_plotting_kws: dict = {"ic_scale": True, "trim": False},
        column_desc_dict: dict[str, str] | None = None,
    ) -> None:
        """Creates an HTML file summarizing all motifs and metadata about them.

        Creates an HTML file at the specified location with all motifs from the current
        MotifCompendium. Each motif has one row in the summary table. Logos for the
        forward and reverse complement of each motif will be displayed in the first two
        columns. Columns from the current metadata as well as other images saved in the
        object (which can be viewed with MotifCompendium.images()) can be displayed as
        columns in the summary table.

        Args:
            html_out: The path to save the HTML file.
            columns: The list of column names in the metadata or saved images to display
              as columns in the summary table. If not provided, uses all columns.
            editable: Whether or not the table is editable.
            logo_plotting_kws: A dictionary of keyword arguments to pass to the
              .add_logos() method that specify how motifs should be plotted. This will
              only be used if `logo (fwd)` and `logo (rev)` are not already in the saved
              images. Please refer to the .add_logos() method for more details.
            column_desc_dict: A dictionary from column name to a description, shown as
              the tooltip of that column's header. Columns without one get no tooltip.

        Note:
            It is highly suggested that this function just be run on a MotifCompendium
              of motif clusters. Consider doing
              mc.cluster_averages(cluster).summary_table_html(html_out, summary_cols).
        """
        if column_desc_dict is not None and not (
            isinstance(column_desc_dict, dict)
            and all(isinstance(v, str) for v in column_desc_dict.values())
        ):
            raise TypeError("column_desc_dict must be a dict from column name to str.")
        # Check columns
        all_columns = self.metadata.columns.tolist() + self._images.columns.tolist()
        if columns is None:
            columns = list(self.metadata.columns)
        elif not all(c in all_columns for c in columns):
            missing_columns = [c for c in columns if c not in all_columns]
            raise KeyError(f"{missing_columns} not in metadata or saved images.")
        # If forward and reverse logos aren't in _images, create and add them
        if "logo (fwd)" not in self.images():
            self.add_logos(
                self.motifs,
                "logo (fwd)",
                logo_plotting_kws=logo_plotting_kws,
            )
        if "logo (rev)" not in self.images():
            self.add_logos(
                utils_motif.reverse_complement(self.motifs),
                "logo (rev)",
                logo_plotting_kws=logo_plotting_kws,
            )
        # Build table
        columns = ["logo (fwd)", "logo (rev)"] + columns
        table_columns = []
        image_column = []
        for c in columns:
            if c in self.metadata.columns:
                if c in self._images.columns:
                    raise KeyError(
                        f"Column {c} is a column in metadata and _images. Object invalid."
                    )
                else:
                    table_columns.append(self.metadata[c])
                    image_column.append(False)
            elif c in self._images.columns:
                table_columns.append(self._images[c])
                image_column.append(True)
            else:
                raise KeyError(
                    f"{c} must be a column in metadata or a generated image."
                )
        table_df = pd.concat(table_columns, axis=1)
        utils_visualization.table_html(
            table_df, image_column, html_out, editable, column_desc_dict=column_desc_dict
        )

    def update_from_summary_table(self, html_loc: str) -> None:
        """Updates object based on edited HTML summary table.

        Takes an HTML summary table as input. This summary table should have been
        generated by the .summary_table_html() method with the editable=True parameter.
        The edited values in the HTML table will be read and used to update the metadata
        of the calling MotifCompendium.

        Args:
            html_loc: The location of the edited HTML summary table.

        Note:
            Only cells whose text differs from what summary_table_html() writes for the
              current metadata are updated, so untouched cells keep their values and
              types. A cleared cell becomes NaN.
        """
        # Read the summary table HTML
        if not os.path.exists(html_loc):
            raise FileNotFoundError(f"{html_loc} does not exist.")
        with open(html_loc, "r") as f:
            html_content = f.read()
        # Get DataTable
        soup = BeautifulSoup(html_content, "html.parser")
        table = soup.find("table", {"id": "DataTable"})
        # Get headers (first row)
        headers = []
        image_columns = []
        for i, th in enumerate(table.find_all("th")):
            # If index column, skip
            if i == 0:
                headers.append("index")
                image_columns.append(True)  # Index acts as an image column
                continue
            # Check if column has sort buttons (non-image column)
            if th.find("button"):
                # Non-image columns have buttons that need to be removed
                header_name = th.text.strip().split("\n")[0]
                headers.append(header_name)
                image_columns.append(False)
            else:
                headers.append(th.text.strip())
                image_columns.append(True)
        # Cell text --> value
        def parse(val: str) -> int | float | str:
            try:
                return int(val)
            except:
                try:
                    return float(val)
                except:
                    return val

        # Get data rows (ignore first and second row)
        rows = []
        index = []
        for tr in table.find_all("tr")[2:]:  # Skip header and filter rows
            row_data = []
            for i, td in enumerate(tr.find_all("td")):
                if i == 0:
                    # First column is index
                    index.append(td.text.strip())
                elif not image_columns[i]:
                    # Skip image columns
                    row_data.append(parse(td.text.strip()))
            rows.append(row_data)
        # Create DataFrame
        non_image_headers = [
            h for h, is_img in zip(headers, image_columns) if not is_img
        ]
        index = pd.Index(index, dtype=int)
        df = pd.DataFrame(rows, index=index, columns=non_image_headers)
        df.sort_index(inplace=True)

        # A metadata value as its cell in summary_table_html() reads back: its text
        # (HTML-escaped tables), or, for tables written without escaping, the text left
        # once any markup in the value is parsed
        def exported(value) -> list[int | float | str]:
            if isinstance(value, np.generic):
                value = value.item()  # The table is rendered from native values
            text = str(value)
            readbacks = [parse(text.strip())]
            if "<" in text or "&" in text:
                unescaped = BeautifulSoup(
                    f"<table><tr><td>{text}</td></tr></table>", "html.parser"
                ).td.text
                readbacks.append(parse(unescaped.strip()))
            return readbacks

        def same(a, b) -> bool:
            return a == b or (
                isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b)
            )

        # Update metadata: write only the cells the HTML changed (untouched cells keep
        # their values and dtypes); a cleared cell becomes NaN
        positions = self.metadata.index.get_indexer(df.index)
        in_metadata = positions >= 0  # Rows not in the metadata are ignored
        for col in df.columns:
            values = [np.nan if (isinstance(x, str) and x == "") else x for x in df[col]]
            if col not in self.metadata.columns:
                self.metadata[col] = pd.Series(values, index=df.index)
                continue
            current = self.metadata[col]
            changes = [
                (pos, value)
                for pos, value, html_value in zip(
                    positions[in_metadata],
                    np.array(values, dtype=object)[in_metadata],
                    df[col].to_numpy(dtype=object)[in_metadata],
                )
                if not any(same(html_value, x) for x in exported(current.iat[pos]))
            ]
            if changes:
                column = current.astype(object)
                for pos, value in changes:
                    column.iat[pos] = value
                self.metadata[col] = (
                    column if current.dtype == object else column.infer_objects()
                )

    def summary_table_excel(
        self,
        xlsx_out: str,
        columns: None | list[str] = None,
        logo_plotting_kws: dict = {"ic_scale": True, "trim": False},
    ) -> None:
        """Creates an Excel (.xlsx) file summarizing all motifs and metadata about them.

        Creates a .xlsx file at the specified location with all motifs from the current
        MotifCompendium. Each motif has one row in the summary table. Logos for the
        forward and reverse complement of each motif will be displayed in the first two
        columns. Columns from the current metadata as well as other images saved in the
        object (which can be viewed with MotifCompendium.images()) can be displayed as
        columns in the summary table.

        Args:
            xlsx_out: The path to save the .xlsx file.
            columns: The list of column names in the metadata or saved images to display
              as columns in the summary table. If not, uses all columns.
            logo_plotting_kws: A dictionary of keyword arguments to pass to the
              .add_logos() method that specify how motifs should be plotted. This will
              only be used if `logo (fwd)` and `logo (rev)` are not already in the saved
              images.  Please refer to the .add_logos() method for more details.

        Note:
            It is highly suggested that this function just be run on a MotifCompendium
              of motif clusters. Consider doing
              mc.cluster_averages(cluster).summary_table_excel(xlsx_out, summary_cols).
        """
        # Check columns
        all_columns = self.metadata.columns.tolist() + self._images.columns.tolist()
        if columns is None:
            columns = list(self.metadata.columns)
        elif not all(c in all_columns for c in columns):
            missing_columns = [c for c in columns if c not in all_columns]
            raise KeyError(f"{missing_columns} not in metadata or saved images.")
        # If forward and reverse logos aren't in _images, create and add them
        if "logo (fwd)" not in self.images():
            self.add_logos(
                self.motifs,
                "logo (fwd)",
                logo_plotting_kws=logo_plotting_kws,
            )
        if "logo (rev)" not in self.images():
            self.add_logos(
                utils_motif.reverse_complement(self.motifs),
                "logo (rev)",
                logo_plotting_kws=logo_plotting_kws,
            )
        # Build table
        columns = ["logo (fwd)", "logo (rev)"] + columns
        table_columns = []
        image_column = []
        for c in columns:
            if c in self.metadata.columns:
                if c in self._images.columns:
                    raise KeyError(
                        f"Column {c} is a column in metadata and _images. Object invalid."
                    )
                else:
                    table_columns.append(self.metadata[c])
                    image_column.append(False)
            elif c in self._images.columns:
                table_columns.append(self._images[c])
                image_column.append(True)
            else:
                raise KeyError(
                    f"{c} must be a column in metadata or a generated image."
                )
        table_df = pd.concat(table_columns, axis=1)
        utils_visualization.df_to_xlsx(table_df, image_column, xlsx_out)

    def heatmap(
        self,
        similarity_threshold: float | None = None,
        *,
        annot: bool = False,
        label: bool = False,
        show: bool = False,
        save_loc: str | None = None,
    ) -> None:
        """Creates a heatmap of the similarity matrix.

        Creates a heatmap of the similarity matrix of this MotifCompendium with various
        formatting, display, and save options.

        Args:
            similarity_threshold: The minimum score below which no similarity values are
              shown. If not provided, all values are shown.
            annot: Whether or not to display the similarity score value in each cell in
              the heatmap.
            label: Whether or not to label rows and columns with motif names.
            show: Whether or not to show the heatmap with plt.show().
            save_loc: Where to save the heatmap to. If None, the heatmap is not saved.

        Note:
            Assumes self.metadata has a "name" column.

            Consider visualizing just one cluster at a time with
            mc[mc["cluster"] == "cluster_1"].heatmap().
        """
        if similarity_threshold is not None:
            if not (
                isinstance(similarity_threshold, float)
                and 0 <= similarity_threshold <= 1
            ):
                raise ValueError(
                    "similarity_threshold must be a float between 0 and 1."
                )
            heatmap_data = self.similarity * (self.similarity >= similarity_threshold)
        else:
            heatmap_data = self.similarity
        if label:
            if "name" not in self.metadata.columns:
                raise KeyError("metadata must have a 'name' column.")
            utils_plotting.plot_heatmap(
                heatmap_data,
                annot=annot,
                labels=list(self.metadata["name"]),
                show=show,
                save_loc=save_loc,
            )
        else:
            utils_plotting.plot_heatmap(
                heatmap_data, annot=annot, show=show, save_loc=save_loc
            )

    ###################
    # OTHER FUNCTIONS #
    ###################
    def add_motif_strings(
        self,
        name: str = "motif_string",
        *,
        specificity: float = 0.7,
        importance: float | bool = 1 / 30,
        ic_scale: bool = True,
    ) -> None:
        """Adds a column to the metadata that is a string representation of each motif.

        Adds a column to the metadata that contains a text version of the forward and
        reverse complement of each motif in the MotifCompendium.

        Args:
            name: The name of the column to add to the metadata.
            specificity: The percentage of importance a base must have at a position to
              be included in the string.
            importance: The minimum level of importance a position must have to be
              included in the string. If True, 1 / L for motifs of length L.
            ic_scale: Whether the motifs are IC-scaled first. If False, next_version's
              motif strings (see utils.motif.motif_to_string()).
        """
        unsigned_motifs = np.abs(self.motifs)
        if importance is True:
            importance = 1 / unsigned_motifs.shape[1]
        motif_str_revstrs = utils_motif.motif_to_string(
            unsigned_motifs,
            specificity=specificity,
            importance=importance,
            ic_scale=ic_scale,
        )
        self.metadata[name] = [f"{x[0]}<br/>{x[1]}" for x in motif_str_revstrs]

    def symmetricness(self, name: str = "symmetricness") -> None:
        """Adds a column to the metadata that is the symmetricness of each motif.

        The symmetricness of a motif is its similarity with its reverse complement.

        Args:
            name: The name of the column to add to the metadata.

        Note:
            The motifs are prepared as for similarity calculations (IC scaled if
              ic_scaled_similarity is set, 8-channel, L2 normalized), and the best
              forward-only shift against the reverse complement is taken. (Comparing
              with compute_similarities() would also try reverse complementing the
              reverse complement, i.e. the motif itself, which always gives 1.) An
              all-zero motif has symmetricness 0.
        """
        x = (
            utils_motif.ic_scale(self.motifs)
            if utils_config.get_ic_scaled_similarity()
            else self.motifs
        )
        x = _motif_4_to_8(x).astype(np.float64)
        norms = np.linalg.norm(x, axis=(1, 2), keepdims=True)
        x = np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)
        x_rc = x[:, ::-1, ::-1]  # Reverse complement (8-channel order)
        L = x.shape[1]
        self.metadata[name] = np.max(
            [
                np.einsum(
                    "nlk,nlk->n",
                    x[:, max(s, 0) : L + min(s, 0)],
                    x_rc[:, max(-s, 0) : L - max(s, 0)],
                )
                for s in range(1 - L, L)
            ],
            axis=0,
        ).astype(np.single)

    def extend(self):
        """Add new motifs to the current MotifCompendium."""
        raise NotImplementedError("extend() has not been implemented yet.")
