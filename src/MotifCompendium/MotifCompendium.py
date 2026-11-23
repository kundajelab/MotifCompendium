# DESIGNED BY SALIL DESHPANDE

from __future__ import annotations
from collections import defaultdict
from collections.abc import Callable
import json
import os
import re
import warnings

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
        file_col: The name of the column holding each motif's set name. next_version
          calls it "source".

    Returns:
        A MotifCompendium object containing all motifs in all PFM files.
    """
    motifs, metadata = utils_loader.load_pfms(pfm_dict)
    if prefix_names:
        metadata["name"] = [f"{f}-{n}" for f, n in zip(metadata["file"], metadata["name"])]
    # Whether each motif is positive or negative (by the sign of its sum), after "name"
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
    source_col: str = "source_compendium",
) -> MotifCompendium:
    """Combines multiple MotifCompendium objects into one MotifCompendium.

    Produces a single MotifCompendium containing all motifs in each constituent
      MotifCompendium. Metadata and images of each MotifCompendium are carried over to
      the produced MotifCompendium.

    Args:
        compendiums: A list of MotifCompendium objects to combine. Each MotifCompendium
          must have the exact same metadata columns (check with mc.columns()) and the
          exact same saved images (check with mc.images()).
        compendium_names: A list of names for each MotifCompendium. If provided, these
          names are added as metadata to the combined MotifCompendium, in the source_col
          column ('source_compendium' by default). If not provided, no such column is
          added.
        safe: Whether or not to construct the MotifCompendium safely. Safe building
          validates object integrity but may take significantly longer for large objects.
        source_col: The name of the metadata column that records which MotifCompendium
          each motif came from, when compendium_names is given.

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
    if not isinstance(source_col, str):
        raise TypeError("source_col must be a string.")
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
    if compendium_names is not None and source_col in metadata_columns:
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
    if compendium_names is not None:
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
            | pd.Index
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
              are returned as a new MotifCompendium. If a pd.Index is given, the motifs
              with those metadata index labels are returned as a new MotifCompendium.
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
        elif isinstance(key, pd.Index):  # Index labels of the metadata
            if len(key) == 0:
                raise ValueError("Indexing pd.Index may not be empty.")
            keep_idxs = self.metadata.index.get_indexer(key).tolist()
            if any(i == -1 for i in keep_idxs):
                missing = [k for k, i in zip(key, keep_idxs) if i == -1]
                raise KeyError(f"Labels not found in index: {missing}")
        elif isinstance(key, pd.Series) and pd.api.types.is_bool_dtype(key):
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

    def update(
        self,
        other: pd.DataFrame | pd.Series | MotifCompendium,
        *,
        on: str | None = None,
        overwrite: bool = True,
        filter_func: Callable[[np.ndarray], np.ndarray] | None = None,
        errors: str = "ignore",
    ) -> None:
        """Modifies the metadata in place using non-NA values from another table.

        Updates the metadata as pandas.DataFrame.update() does: the rows of other are
        aligned with the motifs on the metadata index (or on a key column, on), and in
        each column that the metadata and other both have, the non-NA values of other
        overwrite the metadata's values. NA values in other never overwrite. Only the
        metadata's own columns are updated: columns of other that the metadata does not
        have are ignored (no column is added, as in pandas), as are rows of other that
        match no motif (a left join). Saved images are not changed.

        A column keeps its dtype when its new values fit it (an int column receiving
        ints stays int, also when other has NA in the rows it does not update);
        otherwise it takes the dtype that holds both (float for ints and floats, object
        for mixed types).

        Args:
            other: The new values: a pd.DataFrame, a named pd.Series (one column), or a
              MotifCompendium, whose metadata is used. Without on, its index labels are
              the motifs' metadata index labels (0 to N-1).
            on: A column of both the metadata and other to align the rows on instead of
              the index, such as "name". Its values must be unique in each (NA values
              are not matched); the column itself is not updated.
            overwrite: How to handle the metadata's non-NA values: if True, they are
              overwritten by other's non-NA values; if False, only NA values of the
              metadata are filled.
            filter_func: A function that takes a column of the metadata (as an array)
              and returns a boolean array of the same length, True where values may be
              updated (by other's non-NA values). If given, overwrite and errors are not
              used (as in pandas).
            errors: "ignore" or "raise". If "raise", a ValueError is raised, before
              anything is updated, if the metadata and other both have a non-NA value
              in the same cell (of a column they both have), as in pandas (also with
              overwrite=False).

        Raises:
            TypeError: If other is not a pd.DataFrame, pd.Series or MotifCompendium, or
              filter_func does not return booleans.
            KeyError: If on is not a column of the metadata and of other.
            ValueError: If errors is neither "ignore" nor "raise", other is a pd.Series
              without a name, the index of other (without on) or the values of on (in
              the metadata or in other) are not unique, filter_func does not return one
              value per motif, or, with errors="raise", values overlap.

        Note:
            Unlike pandas, the values of other are used as they are: pandas first makes
            an int column of other a float column when other has no row for some motifs
            (and then writes 5.0 for 5 into an object column). A column whose new values
            fit its dtype keeps it (pandas gives int64 for an int32 column), and a value
            that is not a category of a categorical column makes it an object column
            (pandas raises a TypeError).

        Example:
            >>> labels = pd.DataFrame({"name": ["m3", "m1"], "label": ["CTCF", np.nan]})
            >>> mc.update(labels, on="name")  # m3's label is CTCF; m1's is unchanged
            >>> mc.update(labels, on="name", overwrite=False)  # Only NA labels are set
            >>> mc.update(mc_annotated, on="name")  # From another compendium's metadata
        """
        # Check inputs
        if errors not in ("ignore", "raise"):
            raise ValueError('errors must be "ignore" or "raise".')
        if isinstance(other, MotifCompendium):
            other = other.metadata
        elif isinstance(other, pd.Series):
            if other.name is None:
                raise ValueError("A pd.Series other must have a name (its column).")
            other = other.to_frame()
        elif not isinstance(other, pd.DataFrame):
            raise TypeError(
                "other must be a pd.DataFrame, a pd.Series or a MotifCompendium."
            )
        # Row of other per motif (-1: no row)
        if on is None:
            if not other.index.is_unique:
                raise ValueError("The index of other must be unique.")
            rows = other.index.get_indexer(self.metadata.index)
        else:
            if on not in self.metadata.columns or on not in other.columns:
                raise KeyError(f"on {on} must be a column of the metadata and other.")
            keys = self.metadata[on]
            other = other[other[on].notna()]
            if not (keys.dropna().is_unique and other[on].is_unique):
                raise ValueError(f"The values of {on} must be unique in each table.")
            rows = pd.Index(other[on]).get_indexer(keys)
        matched = rows >= 0
        # Cells to keep (mask) per column, checked before anything is updated
        updates = {}
        for col in self.metadata.columns.intersection(other.columns):
            if col == on:
                continue
            this = self.metadata[col]
            that = np.full(len(self), np.nan, dtype=object)
            that[matched] = other[col].astype(object).to_numpy()[rows[matched]]
            that = pd.Series(that, index=self.metadata.index)
            that_na = that.isna().to_numpy()
            if filter_func is not None:
                update = filter_func(this.values)
                if isinstance(update, pd.api.extensions.ExtensionArray):
                    update = update.to_numpy(dtype=bool, na_value=False)  # NA: no
                update = np.asarray(update)
                if update.shape != (len(self),):
                    raise ValueError("filter_func must return one value per motif.")
                if update.dtype != bool:
                    raise TypeError("filter_func must return booleans.")
                mask = ~update | that_na
            else:
                this_na = this.isna().to_numpy()
                if errors == "raise" and (~that_na & ~this_na).any():
                    raise ValueError(f"Data overlaps in column {col}.")
                mask = that_na if overwrite else ~this_na
            if not mask.all():  # Don't overwrite columns unnecessarily
                updates[col] = (mask, that)
        # Update
        for col, (mask, that) in updates.items():
            this = self.metadata[col]
            with warnings.catch_warnings():  # Downcasting in where, as pandas
                warnings.filterwarnings(
                    "ignore", message="Downcasting", category=FutureWarning
                )
                try:
                    new = this.where(mask, that)
                except (TypeError, ValueError):  # Such as a new category
                    new = this.astype(object).where(mask, that)
            if new.dtype == object and this.dtype != object:
                new = new.infer_objects()
            # Numbers that fit the column's numpy dtype keep it (as pandas)
            numeric = [
                isinstance(s.dtype, np.dtype) and s.dtype.kind in "iuf"
                for s in (this, new)
            ]
            if all(numeric) and new.dtype != this.dtype:
                values = new.to_numpy()
                with np.errstate(all="ignore"):
                    cast = values.astype(this.dtype)
                back = cast.astype(values.dtype)
                if np.array_equal(back, values, equal_nan=True):
                    new = pd.Series(cast, index=new.index, name=new.name)
            self.metadata[col] = new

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
        logo_plotting_kws: dict = {},
    ) -> None:
        """Saves logos of the provided motifs as saved images.

        The logos are plotted with utils_plotting.plot_motifs(), each distinct motif
        once.

        Args:
            motifs: A motif stack of shape (N, L, 4) to save logos for. N should be the
                same length as the MotifCompendium.
            image_name: The name of the images to save the logos as.
            logo_plotting_kws: A dictionary of keyword arguments that specify certain
              attributes of the logo plots (see
              utils_plotting.validate_logo_plotting_kws()). The allowed keys are:

              - "ic_scale": Whether or not the motifs should be IC scaled when
                plotting. If not specified, ic_scale is set to False.
              - "trim": How the motifs should be trimmed when plotting: None (no
                trimming), ("trim", value) to trim the flanks, or ("length", n) (see
                utils_plotting.validate_trim()). If not specified, trim is set to None.
                With ("trim", True), the motif is trimmed at the flanks with a
                standard threshold of 1/L. With ("trim", value) and a number in [0, 1],
                that number defines the trimming threshold: at a value of 0, only zero
                positions are trimmed and at a value of 1, all positions would be
                trimmed. ("trim", False) is the same as None. With ("length", n), the
                motif is trimmed to the window of length n with the maximum importance
                (or zero padded to n positions). If the motif is trimmed, then it is
                not repositioned or reindexed.
              - "bgcolor": The background color of the logo plot. If not specified,
                the background color will be white.

        Raises:
            TypeError: If a logo_plotting_kws value has the wrong type, such as a bare
              "trim": True instead of "trim": ("trim", True).
            ValueError: If logo_plotting_kws has a key that is not allowed (such as the
              former "length": use "trim": ("length", n)) or a wrong "trim" tuple.

        Example:
            >>> kws = {"trim": ("trim", True)}
            >>> mc.add_logos(mc.motifs, "logo (fwd)", logo_plotting_kws=kws)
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
        logo_plotting_kws = utils_plotting.validate_logo_plotting_kws(logo_plotting_kws)
        # Plot each distinct motif once (identical motifs give identical logos)
        distinct = {}
        inverse = [distinct.setdefault(m.tobytes(), len(distinct)) for m in motifs]
        first = np.unique(inverse, return_index=True)[1]  # Row of each distinct motif
        logos = utils_plotting.plot_motifs(motifs[first], encode=True, **logo_plotting_kws)
        self._images[image_name] = [logos[k] for k in inverse]

    def add_logo_stacks(
        self,
        motifs_stack_list: list[np.ndarray],
        image_name: str,
        alignment_rc_list: list[np.ndarray] | None = None,
        alignment_h_list: list[np.ndarray] | None = None,
        *,
        logo_plotting_kws: dict = {},
    ) -> None:
        """Saves logos of a stack of motifs per motif as saved images.

        The logos are plotted with utils_plotting.plot_motif_stacks().

        Args:
            motifs_stack_list: A list with one motif stack per motif in the
              MotifCompendium. Each element is a (n, L, 4) stack of motifs plotted
              together in one image.
            image_name: The name of the images to save the logos as.
            alignment_rc_list: A list of alignment_rc vectors, one per motif stack.
            alignment_h_list: A list of alignment_h vectors, one per motif stack.
            logo_plotting_kws: A dictionary of keyword arguments that specify certain
              attributes of the logo plots, with the same keys as for .add_logos():
              "ic_scale", "trim" and "bgcolor" (see
              utils_plotting.validate_logo_plotting_kws()). "trim" applies to each
              stack as a whole (see utils_plotting.plot_motif_stack()).

        Raises:
            TypeError: If a logo_plotting_kws value has the wrong type.
            ValueError: If logo_plotting_kws has a key that is not allowed or a wrong
              "trim" tuple, or the lists do not have one entry per motif.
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
        logo_plotting_kws = utils_plotting.validate_logo_plotting_kws(logo_plotting_kws)
        # Plot and save
        self._images[image_name] = utils_plotting.plot_motif_stacks(
            motifs_stack_list=motifs_stack_list,
            alignment_rc_list=alignment_rc_list,
            alignment_h_list=alignment_h_list,
            encode=True,
            **logo_plotting_kws,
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
        algorithm: str | list[str] = ["cpm_leiden", "k_centroids"],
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
        **kwargs,
    ) -> None:
        """Cluster motifs in the MotifCompendium based on similarity.

        Cluster motifs using the algorithm of choice and the similarity threshold. The
        cluster assignment will be saved into the metadata in column save_name.

        Args:
            algorithm: The clustering algorithm to cluster with, or a list of algorithms
              to run in turn, each initialized with the membership from the previous
              one (by default, CPM Leiden followed by K-centroids refinement). Please see
              MotifCompendium.utils.clustering.cluster() for available algorithms.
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
              are equally weighted. It acts as weight_col when weight_col is None, so
              with cluster_within (or without cluster_on and cluster_within_on) its
              weights are passed to the algorithms that support weights, per
              cluster_within group, as weight_col's are.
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
        if not isinstance(algorithm, (list, str)):
            raise TypeError("algorithm must be a string or a list of strings.")
        if isinstance(algorithm, str):
            algorithm = [algorithm]
        elif len(algorithm) == 0:
            raise ValueError("algorithm must contain at least one clustering algorithm.")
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
        self,
        clustering: str,
        with_stats: bool = False,
        *,
        mc_avg: MotifCompendium | None = None,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Produces a pd.DataFrame that summarizes the quality of particular clustering.

        Produces a matrix where diagonal entries represent lowest intra-cluster
        similarities and off-diagonal entries represent highest inter-cluster
        similarities. This is useful for evaluating the quality of a clustering
        algorithm. Having high diagonal values and low off-diagonal values is better. The
        matrix is returned as a pd.DataFrame(). To access the original matrix, do
        .clustering_quality().to_numpy(). If with_stats is True, per-cluster statistics
        identifying the motifs (and cluster averages) that drive low intra-cluster and
        high inter-cluster similarities are returned as well.

        Args:
            clustering: The name of the column in metadata containing cluster
              annotations to group motifs by.
            with_stats: Whether or not to also compute per-cluster quality statistics.
              If True, two more pd.DataFrames indexed by cluster are returned. The first
              (metadata) has the columns:

              - "min_internal_motif-motif_similarity_score": The lowest similarity
                between two motifs within the cluster.
              - "min_internal_motif-motif_similarity_motif1_name",
                "min_internal_motif-motif_similarity_motif2_name": The names of those
                two motifs.
              - "min_internal_centroid-motif_similarity_score": The lowest similarity
                between the cluster's average and a motif within the cluster.
              - "min_internal_centroid-motif_similarity_motif_name": The name of that
                motif.
              - "max_external_motif-motif_similarity_score": The highest similarity
                between a motif in the cluster and a motif outside it.
              - "max_external_motif-motif_similarity_motif1_cluster",
                "max_external_motif-motif_similarity_motif1_name": This cluster and its
                motif driving that similarity.
              - "max_external_motif-motif_similarity_motif2_cluster",
                "max_external_motif-motif_similarity_motif2_name": The other cluster and
                its motif driving that similarity.
              - "max_external_centroid-motif_similarity_score": The highest similarity
                between the cluster's average and a motif outside the cluster.
              - "max_external_centroid-motif_similarity_motif_cluster",
                "max_external_centroid-motif_similarity_motif_name": That motif's cluster
                and name.
              - "max_external_centroid-centroid_similarity_score": The highest similarity
                between the cluster's average and another cluster's average.
              - "max_external_centroid-centroid_similarity_cluster": The name of that
                other cluster's average.

              The second (motifs) has the motifs behind those statistics, each oriented
              as its cluster's reference motif (or as the cluster's average):
              "min_internal_motif-motif_similarity_motif1",
              "min_internal_motif-motif_similarity_motif2",
              "min_internal_centroid-motif_similarity_motif",
              "max_external_motif-motif_similarity_motif1",
              "max_external_motif-motif_similarity_motif2",
              "max_external_centroid-motif_similarity_motif" and
              "max_external_centroid-centroid_similarity_motif".
            mc_avg: The cluster averages (cluster_averages(clustering)) to compute the
              centroid statistics with. If None, they are computed. Only used if
              with_stats is True.

        Returns:
            A pd.DataFrame containing information about the lowest intra-cluster
              similarities and the highest inter-cluster similarities per cluster. Each
              cluster has a row (index) and column corresponding to it. If with_stats is
              True, a tuple of that pd.DataFrame and the statistics metadata and motifs
              pd.DataFrames described above.

        Note:
            If with_stats is True, it is assumed that "name" is a column in the
            MotifCompendium.

            With a single cluster, the external statistics are NaN.
        """
        # Cache cluster --> idxs dictionary
        ci_idxs = defaultdict(list)
        for motif_idx, cluster in enumerate(self.metadata[clustering]):
            ci_idxs[cluster].append(motif_idx)
        clusters = sorted(ci_idxs)
        clusters_arr = np.array(clusters)
        n_clusters = len(clusters)
        source_idx = np.arange(n_clusters)
        cluster_member_idxs = [
            np.asarray(ci_idxs[cluster], dtype=np.intp) for cluster in clusters
        ]
        cluster_ref_idxs = np.array(
            [member_idxs[0] for member_idxs in cluster_member_idxs], dtype=np.intp
        )
        # Initialize quality, stats (metadata, motifs)
        quality = np.zeros((n_clusters, n_clusters))
        if with_stats:
            stats_metadata = pd.DataFrame(
                index=clusters,
                columns=[
                    "min_internal_motif-motif_similarity_score",
                    "min_internal_motif-motif_similarity_motif1_name",
                    "min_internal_motif-motif_similarity_motif2_name",
                    "min_internal_centroid-motif_similarity_score",
                    "min_internal_centroid-motif_similarity_motif_name",
                    "max_external_motif-motif_similarity_score",
                    "max_external_motif-motif_similarity_motif1_cluster",
                    "max_external_motif-motif_similarity_motif1_name",
                    "max_external_motif-motif_similarity_motif2_cluster",
                    "max_external_motif-motif_similarity_motif2_name",
                    "max_external_centroid-motif_similarity_score",
                    "max_external_centroid-motif_similarity_motif_cluster",
                    "max_external_centroid-motif_similarity_motif_name",
                    "max_external_centroid-centroid_similarity_score",
                    "max_external_centroid-centroid_similarity_cluster",
                ],
            )
            stats_motifs = pd.DataFrame(
                index=clusters,
                columns=[
                    "min_internal_motif-motif_similarity_motif1",
                    "min_internal_motif-motif_similarity_motif2",
                    "min_internal_centroid-motif_similarity_motif",
                    "max_external_motif-motif_similarity_motif1",
                    "max_external_motif-motif_similarity_motif2",
                    "max_external_centroid-motif_similarity_motif",
                    "max_external_centroid-centroid_similarity_motif",
                ],
            )
            # [i, j] is the motif index in cluster j that drove quality[i, j]
            external_similarity_culprit_idxs = np.empty(
                (n_clusters, n_clusters), dtype=np.intp
            )
            internal_culprit_idxs = np.empty((n_clusters, 2), dtype=np.intp)
            motif_names_arr = np.array(self.metadata["name"])
            # Cluster averages
            if mc_avg is None:
                mc_avg = self.cluster_averages(clustering=clustering)
        # Main diagonal: lowest internal similarity of each cluster
        for i, member_idxs in enumerate(cluster_member_idxs):
            similarity_block = self.similarity[np.ix_(member_idxs, member_idxs)]
            row_idx, col_idx = np.unravel_index(
                similarity_block.argmin(), similarity_block.shape
            )
            quality[i, i] = similarity_block[row_idx, col_idx]
            if with_stats:
                internal_culprit_idxs[i] = (member_idxs[row_idx], member_idxs[col_idx])
        # Off the diagonal: highest similarity between each pair of clusters. Block
        # maxima: motifs ordered by cluster, reduced over each cluster's rows and then its
        # columns, a few clusters' rows at a time
        if n_clusters > 1:
            order = np.concatenate(cluster_member_idxs)
            sizes = np.array([len(member_idxs) for member_idxs in cluster_member_idxs])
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
            if with_stats:
                # The motifs driving each cluster's highest external similarity: argmax
                # over just that block, oriented as (i < j)
                external_sim = quality.copy()
                np.fill_diagonal(external_sim, -np.inf)
                for j, i in enumerate(external_sim.argmax(axis=0)):
                    i, j = min(i, j), max(i, j)
                    member_idxs_i = cluster_member_idxs[i]
                    member_idxs_j = cluster_member_idxs[j]
                    similarity_block = self.similarity[
                        np.ix_(member_idxs_i, member_idxs_j)
                    ]
                    row_idx, col_idx = np.unravel_index(
                        similarity_block.argmax(), similarity_block.shape
                    )
                    external_similarity_culprit_idxs[i, j] = member_idxs_j[col_idx]
                    external_similarity_culprit_idxs[j, i] = member_idxs_i[row_idx]
        quality_df = pd.DataFrame(quality, index=clusters, columns=clusters)
        if not with_stats:
            return quality_df

        def aligned_motifs(
            alignment_rc: np.ndarray,
            ref_idxs: np.ndarray,
            motif_idxs: np.ndarray,
            motifs: np.ndarray | None = None,
        ) -> list[np.ndarray]:
            """motifs[motif_idxs] (default: this MotifCompendium's), oriented as ref_idxs."""
            motifs = self.motifs if motifs is None else motifs
            is_rc = alignment_rc[ref_idxs, motif_idxs]
            return [
                utils_motif.reverse_complement(motifs[motif_idx]) if rc else motifs[motif_idx]
                for motif_idx, rc in zip(motif_idxs, is_rc)
            ]

        # Lowest internal motif-motif similarity
        internal_motif1_idxs = internal_culprit_idxs[:, 0]
        internal_motif2_idxs = internal_culprit_idxs[:, 1]
        stats_metadata["min_internal_motif-motif_similarity_score"] = quality.diagonal()
        stats_metadata["min_internal_motif-motif_similarity_motif1_name"] = motif_names_arr[
            internal_motif1_idxs
        ]
        stats_metadata["min_internal_motif-motif_similarity_motif2_name"] = motif_names_arr[
            internal_motif2_idxs
        ]
        stats_motifs["min_internal_motif-motif_similarity_motif1"] = aligned_motifs(
            self.alignment_rc, cluster_ref_idxs, internal_motif1_idxs
        )
        stats_motifs["min_internal_motif-motif_similarity_motif2"] = aligned_motifs(
            self.alignment_rc, cluster_ref_idxs, internal_motif2_idxs
        )
        # Cluster averages, in the order of clusters
        mc_avg_idx = pd.Index(mc_avg.metadata["source_cluster"]).get_indexer(clusters)
        if np.any(mc_avg_idx < 0):
            raise ValueError("mc_avg does not contain an average motif for every cluster.")
        mc_avg_motifs = mc_avg.motifs[mc_avg_idx]
        mc_avg_names = mc_avg.metadata["name"].to_numpy()[mc_avg_idx]
        cluster_labels = self.metadata[clustering].to_numpy()
        membership = cluster_labels[None, :] == clusters_arr[:, None]  # (C, N)
        cluster_motif_similarity, cluster_motif_rc, _ = (
            utils_similarity.compute_similarities([mc_avg_motifs, self.motifs], [(0, 1)])[0]
        )
        # Lowest internal centroid-motif similarity
        internal_average_similarity = np.where(membership, cluster_motif_similarity, np.inf)
        min_centroid_motif_idxs = internal_average_similarity.argmin(axis=1)
        stats_metadata["min_internal_centroid-motif_similarity_score"] = (
            internal_average_similarity.min(axis=1)
        )
        stats_metadata["min_internal_centroid-motif_similarity_motif_name"] = (
            motif_names_arr[min_centroid_motif_idxs]
        )
        stats_motifs["min_internal_centroid-motif_similarity_motif"] = aligned_motifs(
            cluster_motif_rc, source_idx, min_centroid_motif_idxs
        )
        # With a single cluster, there is nothing external to compare with
        if n_clusters < 2:
            return quality_df, stats_metadata, stats_motifs
        # Highest external motif-motif similarity
        external_sim = quality.copy()
        np.fill_diagonal(external_sim, -np.inf)
        max_external_idx = external_sim.argmax(axis=0)
        motif1_idx = external_similarity_culprit_idxs[max_external_idx, source_idx]
        motif2_idx = external_similarity_culprit_idxs[source_idx, max_external_idx]
        stats_metadata["max_external_motif-motif_similarity_score"] = quality[
            max_external_idx, source_idx
        ]
        stats_metadata["max_external_motif-motif_similarity_motif1_cluster"] = clusters_arr
        stats_metadata["max_external_motif-motif_similarity_motif2_cluster"] = clusters_arr[
            max_external_idx
        ]
        stats_metadata["max_external_motif-motif_similarity_motif1_name"] = motif_names_arr[
            motif1_idx
        ]
        stats_metadata["max_external_motif-motif_similarity_motif2_name"] = motif_names_arr[
            motif2_idx
        ]
        stats_motifs["max_external_motif-motif_similarity_motif1"] = aligned_motifs(
            self.alignment_rc, cluster_ref_idxs, motif1_idx
        )
        stats_motifs["max_external_motif-motif_similarity_motif2"] = aligned_motifs(
            self.alignment_rc, cluster_ref_idxs[max_external_idx], motif2_idx
        )
        # Highest external centroid-motif similarity
        external_average_similarity = np.where(
            membership, -np.inf, cluster_motif_similarity
        )
        max_external_centroid_motif_idxs = external_average_similarity.argmax(axis=1)
        stats_metadata["max_external_centroid-motif_similarity_score"] = (
            external_average_similarity.max(axis=1)
        )
        stats_metadata["max_external_centroid-motif_similarity_motif_cluster"] = (
            cluster_labels[max_external_centroid_motif_idxs]
        )
        stats_metadata["max_external_centroid-motif_similarity_motif_name"] = (
            motif_names_arr[max_external_centroid_motif_idxs]
        )
        stats_motifs["max_external_centroid-motif_similarity_motif"] = aligned_motifs(
            cluster_motif_rc, source_idx, max_external_centroid_motif_idxs
        )
        # Highest external centroid-centroid similarity
        cluster_cluster_similarity = mc_avg.similarity[np.ix_(mc_avg_idx, mc_avg_idx)]
        cluster_cluster_rc = mc_avg.alignment_rc[np.ix_(mc_avg_idx, mc_avg_idx)]
        np.fill_diagonal(cluster_cluster_similarity, -np.inf)
        max_external_centroid_cluster_idxs = cluster_cluster_similarity.argmax(axis=1)
        stats_metadata["max_external_centroid-centroid_similarity_score"] = (
            cluster_cluster_similarity.max(axis=1)
        )
        stats_metadata["max_external_centroid-centroid_similarity_cluster"] = mc_avg_names[
            max_external_centroid_cluster_idxs
        ]
        stats_motifs["max_external_centroid-centroid_similarity_motif"] = aligned_motifs(
            cluster_cluster_rc,
            source_idx,
            max_external_centroid_cluster_idxs,
            mc_avg_motifs,
        )
        return quality_df, stats_metadata, stats_motifs

    def cluster_averages(
        self,
        clustering: str,
        aggregations: list[tuple[str]] = [("name", "count", "num_constituents")],
        compute_quality_stats: bool = False,
        *,
        weight_col: str | None = None,
        logo_plotting_kws: dict = {},
        reference: str = "medoid",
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
                in the source column for each cluster. Each value is read as a
                comma-separated list: its items are stripped, empty ones dropped, and
                the sorted unique items joined with commas.
              - "concat_counted": This option lists all the unique values and
                their number of occurrences in the source column for each
                cluster.

              save: The name of the column in the new metadata to save the aggregated
              data to.
            compute_quality_stats: Whether or not to compute quality statistics for the
              clustering. If True, the statistics of clustering_quality(with_stats=True)
              are saved in the metadata of the returned MotifCompendium, and the motifs
              behind them as its images.
            weight_col: The name of the metadata column to be used to weight motifs when
              computing motif averages. The data in the weight_col should be numeric.
            logo_plotting_kws: A dictionary of keyword arguments to pass to the
              .add_logos() method that specify how motifs should be plotted. This will
              only be used if compute_quality_stats is True. Please refer to the
              .add_logos() method for more details.
            reference: Which member of each cluster provides the alignment frame that the
              cluster average is built in. "medoid" (the default) uses the member with
              the highest (weighted) similarity to the rest of its cluster, and so
              depends only on cluster membership, not on motif order. "first" uses the
              lowest-indexed member.

        Returns:
            A MotifCompendium where each entry represents a motif cluster in the current
              MotifCompendium.

        Note:
            Any non-supported aggregations types must be added manually to the cluster
            average MotifCompendium after it has been created.

            Turning compute_quality_stats off can save time but the quality statistics
            it generates are useful to have.

            With a single cluster, there is no other cluster to compare with: the
            external statistics are NaN and their logos are not added.

            Aggregations cannot save to column names "name", "source_cluster",
            "min_internal_similarity", "max_external_similarity" as these column names
            have reserved usage in this function.
        """
        if compute_quality_stats:  # Before the statistics, which take a while
            utils_plotting.validate_logo_plotting_kws(logo_plotting_kws)
        # Set up aggregations
        aggregations_dicts = []
        for x in aggregations:
            if x[2] in [
                "name",
                "source_cluster",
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
        # Cache cluster --> idxs dictionary
        cluster_idxs = defaultdict(list)
        for i, c in enumerate(self.metadata[clustering]):
            cluster_idxs[c].append(i)
        clusters = sorted(cluster_idxs.keys())
        cluster_names = [f"{clustering}#{c}" for c in clusters]
        member_idxs = [np.asarray(cluster_idxs[c], dtype=int) for c in clusters]
        # Each motif's alignment to its cluster's reference member (utils.motif), then the
        # cluster averages in those frames
        alignment_rc_ref, alignment_h_ref = utils_motif.select_alignments(
            self.alignment_rc,
            self.alignment_h,
            member_idxs,
            similarity_matrix=self.similarity,
            weights=weights,
            reference=reference,
        )
        cluster_motif_avgs = utils_motif.average_motifs(
            self.motifs,
            alignment_rc_ref,
            alignment_h_ref,
            weights=weights,
            cluster_idxs=member_idxs,
        )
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
                        # Values are comma-separated lists: their items
                        agg_dict["values"].append(
                            ",".join(sorted(set(
                                x.strip() for val in agg_c_data
                                for x in str(val).split(",") if x.strip()
                            )))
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
        metadata = pd.DataFrame()
        metadata["name"] = cluster_names
        metadata["source_cluster"] = clusters
        for agg_dict in aggregations_dicts:
            metadata[agg_dict["save"]] = agg_dict["values"]
        mc_avg = build(cluster_motif_avgs, metadata, safe=False)
        # Compute quality statistics
        if compute_quality_stats:
            _, stats_metadata, stats_motifs = self.clustering_quality(
                clustering, with_stats=True, mc_avg=mc_avg
            )
            # Statistics are indexed by cluster, in the same sorted order as mc_avg
            assert list(stats_metadata.index) == list(mc_avg.metadata["source_cluster"])
            for col in stats_metadata.columns:
                mc_avg[col] = stats_metadata[col].to_numpy()
            # Their motifs as images (with a single cluster, the external ones are empty)
            for col in stats_motifs.columns:
                logos = stats_motifs[col].to_list()
                if not all(isinstance(logo, np.ndarray) for logo in logos):
                    continue
                mc_avg.add_logos(
                    np.stack(logos, axis=0), col, logo_plotting_kws=logo_plotting_kws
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
        ic_scale: bool = False,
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
        logo_plotting_kws: dict = {"trim": ("trim", True)},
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
              images. Please refer to the .add_logos() method for more details. The
              default, {"trim": ("trim", True)}, trims the logos at 1/L.
            column_desc_dict: A dictionary from column name to a description, shown as
              the tooltip of that column's header. Columns without one get no tooltip.

        Note:
            It is highly suggested that this function just be run on a MotifCompendium
              of motif clusters. Consider doing
              mc.cluster_averages(cluster).summary_table_html(html_out, summary_cols).
        """
        table_df, image_column = self._summary_table(
            columns, logo_plotting_kws, column_desc_dict
        )
        utils_visualization.table_html(
            table_df, image_column, html_out, editable, column_desc_dict=column_desc_dict
        )

    def update_from_summary_table(self, html_loc: str) -> None:
        """Updates object based on edited HTML summary table.

        Takes an HTML summary table as input. This summary table should have been
        generated by the .summary_table_html() method with the editable=True parameter,
        and its edits saved into a new HTML file with the table's "Save Edits" button.
        The edited values in that HTML file are read and used to update the metadata of
        the calling MotifCompendium.

        Args:
            html_loc: The location of the edited HTML summary table.

        Raises:
            FileNotFoundError: If html_loc does not exist.
            ValueError: If the file has no embedded table data (e.g. it was made by an
              older version; regenerate it with summary_table_html()), or its rows do not
              match the metadata.

        Note:
            Only cells whose value differs from what summary_table_html() writes for the
              current metadata are updated, so untouched cells keep their values and
              types. A cleared cell becomes NaN, and a number typed into a numeric column
              is read as a number.
        """

        if not os.path.exists(html_loc):
            raise FileNotFoundError(f"{html_loc} does not exist.")
        with open(html_loc, "r", encoding="utf-8") as f:
            html_content = f.read()

        chunks = re.findall(
            r'<script[^>]*class="rc"[^>]*>\s*(\[[\s\S]*?\])\s*<\/script>',
            html_content
        )
        if not chunks:
            raise ValueError("No rc chunks found in HTML file.")

        meta_match = re.search(r'const _META\s*=\s*(\{[\s\S]*?\});', html_content)
        if not meta_match:
            raise ValueError("Could not find _META in HTML file.")
        meta = json.loads(meta_match.group(1))

        columns = meta['columns']
        image_column = meta['image_column']

        rows_data = []
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            rows_data.extend(json.loads(chunk))
        
        if len(rows_data) != len(self.metadata):
            raise ValueError(
                f"Row count mismatch: HTML file has {len(rows_data)} rows, "
                f"but metadata has {len(self.metadata)} rows. "
                "Ensure the HTML was generated from the current metadata."
            )

        index_col = columns[0]
        text_cols = [
            c for c, is_img in zip(columns[1:], image_column[1:])
            if not is_img and c in self.metadata.columns
        ]

        index_values = [int(row[index_col]) for row in rows_data]
        positions = self.metadata.index.get_indexer(index_values)
        if (positions < 0).any():
            raise ValueError("HTML file has rows whose index is not in the metadata.")

        def exported(value):
            """A metadata value as summary_table_html() writes it into the HTML (as JSON)."""
            if isinstance(value, np.ndarray):
                value = value.tolist()
            if isinstance(value, (list, tuple)):
                return [exported(v) for v in value]
            if isinstance(value, dict):
                return {k: exported(v) for k, v in value.items()}
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, float) and not np.isfinite(value):
                return None
            if not isinstance(value, str) and pd.api.types.is_scalar(value) and pd.isna(value):
                return None
            return value

        # Write back only the cells the HTML changed: compare each cell with what the current
        # metadata exports (JSON values compare numerically, as the browser re-serializes
        # them), so untouched cells keep their values and dtypes (arrays stay arrays)
        edits = {}
        for col in text_cols:
            current = self.metadata[col]
            changes = [
                (pos, row.get(col))
                for pos, row in zip(positions, rows_data)
                if row.get(col) != exported(current.iat[pos])
            ]
            if changes:
                edits[col] = changes
        self._write_table_edits(edits)

    def summary_table_excel(
        self,
        xlsx_out: str,
        columns: None | list[str] = None,
        *,
        logo_plotting_kws: dict = {"trim": ("trim", True)},
        column_desc_dict: dict[str, str] | None = None,
    ) -> None:
        """Creates an Excel (.xlsx) file summarizing all motifs and metadata about them.

        Creates a .xlsx file at the specified location with all motifs from the current
        MotifCompendium. Each motif has one row in the summary table. Logos for the
        forward and reverse complement of each motif will be displayed in the first two
        columns. Columns from the current metadata as well as other images saved in the
        object (which can be viewed with MotifCompendium.images()) can be displayed as
        columns in the summary table.

        The table is the table of .summary_table_html(), written with
        utils_visualization.df_to_xlsx(): the first column holds the motifs' metadata
        index, image columns hold their images placed over the cells, and text columns
        are formatted as text. Edits made to the file in a spreadsheet program can be
        read back with .update_from_excel().

        Args:
            xlsx_out: The path to save the .xlsx file (".xlsx" is appended if missing).
            columns: The list of column names in the metadata or saved images to display
              as columns in the summary table. If not provided, uses all columns.
            logo_plotting_kws: A dictionary of keyword arguments to pass to the
              .add_logos() method that specify how motifs should be plotted. This will
              only be used if `logo (fwd)` and `logo (rev)` are not already in the saved
              images. Please refer to the .add_logos() method for more details. The
              default, {"trim": ("trim", True)}, trims the logos at 1/L.
            column_desc_dict: A dictionary from column name to a description, added as
              the comment (note) of that column's header cell. Columns without one get
              no comment.

        Raises:
            KeyError: If a column is not in the metadata or saved images.
            TypeError: If column_desc_dict is not a dict from column name to str, or a
              logo_plotting_kws value has the wrong type (see .add_logos()).
            ValueError: If logo_plotting_kws has a key that is not allowed or a wrong
              "trim" tuple (see .add_logos()).

        Note:
            It is highly suggested that this function just be run on a MotifCompendium
              of motif clusters. Consider doing
              mc.cluster_averages(cluster).summary_table_excel(xlsx_out, summary_cols).

        Example:
            >>> mc.summary_table_excel("summary.xlsx", ["name", "num_seqlets"])
            >>> # Edit summary.xlsx in a spreadsheet program and save it, then
            >>> mc.update_from_excel("summary.xlsx")
        """
        table_df, image_column = self._summary_table(
            columns, logo_plotting_kws, column_desc_dict
        )
        utils_visualization.df_to_xlsx(
            table_df, image_column, xlsx_out, column_desc_dict=column_desc_dict
        )

    def update_from_excel(self, xlsx_loc: str) -> None:
        """Updates object based on an edited Excel summary table.

        Takes an Excel (.xlsx) summary table as input. This summary table should have
        been generated by the .summary_table_excel() method, and edited and saved in a
        spreadsheet program (or with openpyxl). The values in that file are read and
        used to update the metadata of the calling MotifCompendium, as
        .update_from_summary_table() does for an HTML summary table.

        The rows are matched to the motifs by the file's first column (the motifs'
        metadata index, as .summary_table_excel() writes it), so rows may be sorted or
        filtered in the spreadsheet but must all be kept. The columns are matched by
        their header: the columns named after metadata columns are read (in any order),
        and other columns (the image columns, renamed or added columns) are ignored.

        Args:
            xlsx_loc: The location of the edited .xlsx summary table.

        Raises:
            FileNotFoundError: If xlsx_loc does not exist.
            ValueError: If the file has no header row or two columns with the same
              name, or its rows do not match the metadata (the first column must hold
              each motif's metadata index once).

        Note:
            Only cells whose value differs from what .summary_table_excel() writes for
              the current metadata are updated (numbers to a relative precision of
              1e-14, as a .xlsx file keeps 15 to 17 significant digits), so untouched
              cells keep their values and types. A cleared cell becomes NaN, and text
              that is a number in a numeric column is read as a number. Other values
              keep the type the spreadsheet program stores them with: numbers, booleans
              (TRUE/FALSE), text (text columns are formatted as text, so what is typed
              into them stays text, as in the HTML table) and dates. Formulas are read
              as the values the spreadsheet program last computed for them.

        Example:
            >>> mc.summary_table_excel("summary.xlsx", ["name", "label"])
            >>> # Edit labels in summary.xlsx in a spreadsheet program and save it, then
            >>> mc.update_from_excel("summary.xlsx")
        """
        if not os.path.exists(xlsx_loc):
            raise FileNotFoundError(f"{xlsx_loc} does not exist.")
        table = utils_visualization.read_xlsx(xlsx_loc)
        if len(table) != len(self.metadata):
            raise ValueError(
                f"Row count mismatch: Excel file has {len(table)} rows, "
                f"but metadata has {len(self.metadata)} rows. "
                "Ensure the Excel file was generated from the current metadata."
            )
        # Match the rows by the index column (the first)
        index_col = table.columns[0]
        try:
            index_values = [int(v) for v in table[index_col]]
        except (TypeError, ValueError):
            raise ValueError(
                f"Excel file column {index_col} does not hold the metadata index."
            ) from None
        positions = self.metadata.index.get_indexer(index_values)
        if (positions < 0).any() or len(set(index_values)) != len(index_values):
            raise ValueError(
                "Excel file rows do not match the metadata: each motif's index must be "
                f"in column {index_col} once."
            )
        text_cols = [c for c in table.columns[1:] if c in self.metadata.columns]
        # Write back only the cells the file changed: compare each cell with what the
        # current metadata exports, so untouched cells keep their values and dtypes
        edits = {}
        for col in text_cols:
            current = self.metadata[col]
            changes = [
                (pos, value)
                for pos, value in zip(positions, table[col])
                if not utils_visualization.same_xlsx_value(value, current.iat[pos])
            ]
            if changes:
                edits[col] = changes
        self._write_table_edits(edits)

    def _summary_table(
        self,
        columns: None | list[str],
        logo_plotting_kws: dict,
        column_desc_dict: dict[str, str] | None,
    ) -> tuple[pd.DataFrame, list[bool]]:
        """The table of .summary_table_html() and .summary_table_excel().

        Checks the arguments, and adds the "logo (fwd)" and "logo (rev)" images if they
        are not saved images yet.

        Args:
            columns: The metadata columns and saved images to show after the logos (all
              metadata columns if None).
            logo_plotting_kws: The logo_plotting_kws of .add_logos() for the logos.
            column_desc_dict: The column descriptions (checked only).

        Returns:
            The table (one column per shown column) and, per column, whether it is an
            image column.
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
        return pd.concat(table_columns, axis=1), image_column

    def _write_table_edits(self, edits: dict[str, list[tuple[int, object]]]) -> None:
        """Writes the edited cells of a summary table into the metadata.

        A cleared cell (None, or text that is empty or only whitespace) becomes NaN, and
        text that is a number in a numeric column is read as a number. An object column
        stays an object column; another column takes the dtype of its new values.

        Args:
            edits: A dictionary from metadata column to its edited cells, as (row
              position, value) pairs.
        """
        for col, changes in edits.items():
            current = self.metadata[col]
            is_bool = pd.api.types.is_bool_dtype(current)
            numeric = pd.api.types.is_numeric_dtype(current) and not is_bool
            column = current.astype(object)
            for pos, value in changes:
                if value is None or (isinstance(value, str) and value.strip() == ""):
                    value = np.nan  # Cleared
                elif isinstance(value, str) and numeric:
                    try:  # A number typed into a numeric column
                        value = pd.to_numeric(value)
                    except (ValueError, TypeError):
                        pass
                column.iat[pos] = value
            self.metadata[col] = (
                column if current.dtype == object else column.infer_objects()
            )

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
        importance: float | bool = True,
        ic_scale: bool = False,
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
            ic_scale: Whether the motifs are IC-scaled first. If False (the default),
              next_version's motif strings (see utils.motif.motif_to_string()).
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
