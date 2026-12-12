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


#: safety cap on the rounds of greedy composite matching (max_submotifs=-1):
#: every round subtracts a matched component, but the round-i score is scaled by
#: sqrt(i + 1), so a shrinking residual alone does not guarantee termination
GREEDY_MAX_SUBMOTIFS = 50

#: N x N matrices are checked/reduced over blocks of about this many elements at a time
_CHUNK_ELEMENTS = 2**24


############
# SETTINGS #
############
def set_compute_options(
    max_cpus: int | None = None,
    use_gpu: bool | None = None,
    max_chunk: int | None = None,
    ic_scale: bool | None = None,
    fast_plotting: bool | None = None,
    progress_bar: bool | None = None,
    float32: bool | None = None,
):
    """Set default values for max_chunk, max_cpus, and use_gpu.

    Args:
        max_cpus: The maximum number of CPUs to use. Used while loading multiple Modisco
          files, generating plots, and, when use_gpu is False, computing similarity.
        use_gpu: Whether or not to GPU accelerate similarity computations.
        max_chunk: The maximum number of motifs to compute similarity on at a time. SET
          TO -1 TO USE NO CHUNKING.
        fast_plotting: Whether or not to use fast plotting instead of logomaker when
          generating motif plots.
        progress_bar: Whether or not to show progress bars. (Currently only used when
          computing similarity).
        float32: Whether or not to compute similarities in float32 (faster on GPUs with
          slow float64; results differ slightly).

    Notes:
        Use GPU if possible to accelerate calculation (CuPy required.) Otherwise,
          parallelize across CPUs by setting max_cpus to the number of available
          CPUs.
        Currently, multi-GPU calculation is not supported.
        If memory constraints are not an issue, set max_chunk to -1 for faster
          performance. Otherwise, set max_chunk so that calculations fit in memory. For
          a GPU with ~12GB of memory, use max_chunk=1152.
    """
    if max_cpus is not None:
        utils_config.set_max_cpus(max_cpus)
    if use_gpu is not None:
        utils_config.set_use_gpu(use_gpu)
    if max_chunk is not None:
        utils_config.set_max_chunk(max_chunk)
    if ic_scale is not None:
        utils_config.set_ic_scale(ic_scale)
    if fast_plotting is not None:
        utils_config.set_fast_plotting(fast_plotting)
    if progress_bar is not None:
        utils_config.set_progress_bar(progress_bar)
    if float32 is not None:
        utils_config.set_float32(float32)


######################################
# MOTIF COMPENDIUM FACTORY FUNCTIONS #
######################################
def load(file_loc: str, safe: bool = True) -> MotifCompendium:
    """Loads a MotifCompendium object from file.

    Args:
        file_loc: The MotifCompendium file path.
        safe: Whether or not to construct the MotifCompendium safely.

    Returns:
        The corresponding MotifCompendium object.

    Notes:
        Assumes the file is an h5py file with datasets 'motifs', 'similarity',
          'alignment_rc', and 'alignment_h', as well as a DataFrame called 'metadata'
          and another DataFrame called '__images'.
        Old objects may be incompatable with the newest version of the load function.
        Safe loading validates object integrity but may take significantly longer for
          large objects.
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
            motifs = f["motifs"][:]
            similarity = f["similarity"][:]
            alignment_rc = f["alignment_rc"][:]
            alignment_h = f["alignment_h"][:]
        metadata = pd.read_hdf(file_loc, key="metadata")
        __images = pd.read_hdf(file_loc, key="__images")
    except Exception as e:
        raise ValueError(f"File does not specify a MotifCompendium: {e}") from e
    return MotifCompendium(
        motifs, similarity, alignment_rc, alignment_h, metadata, __images, safe
    )


def _file_generation(file_loc: str) -> str:
    """The MotifCompendium file layout of file_loc: "current", "V1.0.0-V1.0.8" (8-channel
    motifs) or "before V1.0" (no "__images": images as LOGOIMAGEDATA__ metadata columns).
    Raises ValueError for files saved by a newer MotifCompendium (objectspec) or not a
    MotifCompendium."""
    try:
        with h5py.File(file_loc, "r") as f:
            if "objectspec" in f.attrs:
                raise ValueError(
                    f"{file_loc} was saved by a newer MotifCompendium (objectspec "
                    f"{f.attrs['objectspec']}); load it with that version."
                )
            if "motifs" not in f or "metadata" not in f:
                raise ValueError(f"{file_loc} does not specify a MotifCompendium.")
            channels = f["motifs"].shape[-1]
            has_images = "__images" in f
    except OSError as e:
        raise ValueError(f"{file_loc} does not specify a MotifCompendium: {e}") from e
    if not has_images:
        return "before V1.0"
    return "V1.0.0-V1.0.8" if channels == 8 else "current"


def inspect(file_loc: str) -> pd.DataFrame:
    """Inspects and returns the metadata of a MotifCompendium object from file.

    Args:
        file_loc: The MotifCompendium file path.

    Returns:
        The corresponding MotifCompendium object.

    Notes:
        Does not ever explicitly load the object, just the metadata from the object.
    """
    if not os.path.exists(file_loc):
        raise FileNotFoundError(f"File {file_loc} does not exist.")
    generation = _file_generation(file_loc)
    try:
        with h5py.File(file_loc, "r") as f:
            motifs_shape = f["motifs"].shape
        metadata = pd.read_hdf(file_loc, key="metadata")
        if generation == "before V1.0":  # Images as LOGOIMAGEDATA__ metadata columns
            image_columns = [c for c in metadata.columns if str(c).startswith("LOGOIMAGEDATA__")]
            image_names = [c.split("LOGOIMAGEDATA__", 1)[1] for c in image_columns]
            metadata = metadata.drop(columns=image_columns)
        else:
            image_names = list(pd.read_hdf(file_loc, key="__images").columns)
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


def load_old(
    file_loc: str, *, safe: bool = True, recompute_similarity: bool | None = None
) -> MotifCompendium:
    """Loads a MotifCompendium object saved by an earlier version of MotifCompendium.

    The file's layout decides how it is read:
        - Before V1.0 (no "__images"; images saved as "LOGOIMAGEDATA__" metadata columns,
          and "alignment_fr" rather than "alignment_rc"): the images are taken from the
          metadata, and the similarity and alignments are recomputed from the motifs
          with the current compute options (see set_compute_options()).
        - V1.0.0 to V1.0.8 (8-channel motifs: each base's positive and negative parts):
          the motifs are converted to signed 4-channel motifs; the saved similarity and
          alignments are kept.
        - The current layout is read as load() reads it.

    Saving the returned object writes the current layout.

    Args:
        file_loc: The MotifCompendium file path.
        safe: Whether or not to construct the MotifCompendium safely (validates object
          integrity, but may take significantly longer for large objects).
        recompute_similarity: Whether to recompute the similarity and alignments from the
          motifs. If None (default), they are recomputed only when the file has none to
          keep (files from before V1.0).

    Returns:
        The corresponding MotifCompendium object.
    """
    if not os.path.exists(file_loc):
        raise FileNotFoundError(f"File {file_loc} does not exist.")
    generation = _file_generation(file_loc)
    try:
        with h5py.File(file_loc, "r") as f:
            motifs = f["motifs"][()]
            saved = all(k in f for k in ("similarity", "alignment_rc", "alignment_h"))
            if saved:
                similarity = f["similarity"][()]
                alignment_rc = f["alignment_rc"][()]
                alignment_h = f["alignment_h"][()]
        metadata = pd.read_hdf(file_loc, key="metadata")
        if generation == "before V1.0":
            __images = pd.DataFrame(index=metadata.index)
        else:
            __images = pd.read_hdf(file_loc, key="__images")
    except Exception as e:
        raise ValueError(f"File does not specify a MotifCompendium: {e}") from e
    if not (motifs.ndim == 3 and motifs.shape[2] in (4, 8)):
        raise ValueError(f"Motifs must be (N, L, 4) or (N, L, 8); got {motifs.shape}.")
    if motifs.shape[2] == 8:  # (A+, A-, C+, C-, G-, G+, T-, T+): every saved generation
        motifs = utils_motif.motif_8_to_4_signed(motifs)
    # Images saved as metadata columns (before V1.0)
    image_columns = [c for c in metadata.columns if str(c).startswith("LOGOIMAGEDATA__")]
    for image_column in image_columns:
        __images[image_column.split("LOGOIMAGEDATA__", 1)[1]] = metadata[image_column]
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
        motifs, similarity, alignment_rc, alignment_h, metadata, __images, safe
    )


def load_old_compendium(file_loc: str) -> MotifCompendium:
    """Loads an old MotifCompendium object from file, recomputing its similarity.

    Same as load_old(file_loc, safe=True, recompute_similarity=True); see load_old().

    Args:
        file_loc: The file path of the out of date MotifCompendium object.

    Returns:
        A MotifCompendium object that is up to date.
    """
    return load_old(file_loc, safe=True, recompute_similarity=True)

def build(
    motifs: np.ndarray,
    metadata: pd.DataFrame | None = None,
    safe: bool = True,
) -> MotifCompendium:
    """Builds a MotifCompendium object from a set of motifs.

    Computes pairwise similarities on a set of motifs. Creates metadata if needed. Then,
      passes everything to the MotifCompendium constructor.

    Args:
        motifs: A stack of motifs of shape (N, L, 8/4).
        metadata: The metadata for all motifs. If None, it will be set to a DataFrame
          with generic motif names.
        safe: Whether or not to construct the MotifCompendium safely.

    Returns:
        A MotifCompendium object containing all motifs in motifs.

    Notes:
        Motifs are assumed to be in ACGT order if 4-channel or A+A-C+C-G-G+T-T+ order if
          8-channel.
        Safe building validates object integrity but may take significantly longer for
          large objects.
    """
    # Check motifs
    utils_motif.validate_motif_stack_standard(motifs)
    # Metadata
    if metadata is None:
        metadata = pd.DataFrame()
        metadata["name"] = [f"motif_{i}" for i in range(motifs.shape[0])]
    elif not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pd.DataFrame.")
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
    __images = pd.DataFrame(index=metadata.index)
    # Construct object
    return MotifCompendium(
        motifs, similarity, alignment_rc, alignment_h, metadata, __images, safe
    )


def build_from_modisco(
    modisco_dict: dict[str, str],
    score_type: str = "contrib_scores",
    load_subpatterns: bool = False,
    modisco_region_width: int = 400,
    safe: bool = True,
) -> MotifCompendium:
    """Builds a MotifCompendium object from a set of Modisco outputs.

    Loads motifs and metadata from all Modisco outputs then passes them to build().

    Args:
        modisco_dict: A dictionary from model name to Modisco file path.
        load_subpatterns: Whether or not to load subpatterns from the Modisco file. If
          True, motifs will be loaded at the subpattern level. If False, motifs will be
          loaded at the pattern level.
        modisco_region_width: The region width used during Modisco. This argument only
          needs to be specified if using a non-standard region width.
        safe: Whether or not to construct the MotifCompendium safely.

    Returns:
        A MotifCompendium object containing all motifs in all Modisco objects.

    Notes:
        Assumes the model names have no '-'s or '.'s in them.
        Using information content scaling is highly recommended.
        Safe building validates object integrity but may take significantly longer for
          large objects.
    """
    # Load from Modisco
    (   motifs,
        motif_names,
        seqlet_counts,
        model_names,
        posnegs,
        avgdist_summits,
    ) = utils_loader.load_modiscos(
        modisco_dict,
        score_type=score_type,
        load_subpatterns=load_subpatterns,
        modisco_region_width=modisco_region_width,
    )
    # Build metadata
    metadata = pd.DataFrame(
        {
            "name": motif_names,
            "num_seqlets": seqlet_counts,
            "model": model_names,
            "posneg": posnegs,
            "avg_dist_from_summit": avgdist_summits,
        }
    )
    # Construct object
    return build(
        motifs,
        metadata=metadata,
        safe=safe,
    )


def build_from_pfm(
    pfm_dict: dict[str, str],
    safe: bool = True,
) -> MotifCompendium:
    """Builds a MotifCompendium object from a set of PFM files.

    Loads motifs and names from all PFM files then passes them to build().

    Args:
        pfm_dict: A dictionary mapping motif set name to PFM file path.
        safe: Whether or not to construct the MotifCompendium safely.

    Returns:
        A MotifCompendium object containing all motifs in all PFM files.

    Notes:
        Only accepts files in the PFM or MEME file formats.
        Safe building validates object integrity but may take significantly longer for
          large objects.
    """
    motifs, motif_names, file_names = utils_loader.load_pfms(pfm_dict)
    posneg = utils_motif.motif_posneg_sum(motifs)
    # Build metadata
    metadata = pd.DataFrame(
        {
            "name": motif_names,
            "posneg": posneg,
            "source": file_names,
        }
    )
    return build(
        motifs=motifs,
        metadata=metadata,
        safe=safe,
    )


def combine(
    compendiums: list[MotifCompendium],
    compendium_names: list[str] | None = None,
    safe: bool = True,
) -> MotifCompendium:
    """Combines multiple MotifCompendium into one MotifCompendium.

    Computes similarity between each MotifCompendium's motifs to construct a single
      large similarity matrix. The metadata and images from each MotifCompendium are
      combined, as well, but an error will be thrown if the metadata and images of each
      MotifCompendium do not have the same columns. Then, the motifs, similarity and
      alignment matrices, and metadata are passed to the MotifCompendium constructor.

    Args:
        compendiums: A list of MotifCompendium objects to combine.
        compendium_names: A list of names for each MotifCompendium. These names will be
          added as metadata to the combined MotifCompendium object in the
          'source_compendium' field.
        safe: Whether or not to construct the MotifCompendium safely.

    Returns:
        A MotifCompendium object containing all motifs from all individual
          MotifCompendium.

    Notes:
        The 'source_compendium' column may not exist in any of the MotifCompendium
          objects passed into this function.
        The metadata and __images of each MotifCompendium must contain the same columns.
        Safe building validates object integrity but may take significantly longer for
          large objects.
    """
    # Check inputs
    if not (
        isinstance(compendiums, list)
        and all([isinstance(x, MotifCompendium) for x in compendiums])
    ):
        raise TypeError("The input must be a list of MotifCompendium objects.")
    if len(compendiums) == 0:
        raise ValueError("The input list must contain at least one MotifCompendium.")
    if compendium_names is not None:
        if not (
            isinstance(compendium_names, list)
            and all([isinstance(x, str) for x in compendium_names])
        ):
            raise TypeError("compendium_names must be a list of strings.")
        if len(compendium_names) != len(compendiums):
            raise ValueError(
                "compendium_names must have the same length as compendiums."
            )
    # else:
    #     compendium_names = [f"compendium_{i}" for i in range(len(compendiums))]
    # Confirm that the motifs from each MotifCompendium are compatible
    # motifs_length = compendiums[0].motifs.shape[1]
    # if not all([x.motifs.shape[1] == motifs_length for x in compendiums]):
    #     raise ValueError(
    #         "The motifs of the MotifCompendium objects must have the same length."
    #     )
    motifs_channels = compendiums[0].motifs.shape[2]
    if not all([x.motifs.shape[2] == motifs_channels for x in compendiums]):
        raise ValueError(
            "The motifs of the MotifCompendium objects must have the same channels."
        )
    # Confirm that the metadata and __images of each MotifCompendium has the same columns
    metadata_columns = set(compendiums[0].columns())
    if not all(set(x.columns()) == metadata_columns for x in compendiums):
        raise ValueError(
            "The metadata of each MotifCompendium must have the same columns."
            + "\n(Check mc.columns() for each MotifCompendium.)"
        )
    image_columns = set(compendiums[0].images())
    if not all([set(x.images()) == image_columns for x in compendiums]):
        raise ValueError(
            "Each MotifCompendium must have the same saved images."
            + "\n(Check mc.images() for each MotifCompendium.)"
        )
    n = len(compendiums)
    # Prepare motifs
    motif_lengths = [mc.motifs.shape[1] for mc in compendiums]
    max_length = max(motif_lengths)
    motifs_list = [utils_motif.pad_motif(mc.motifs, max_length) for mc in compendiums]
    # Combine similarities
    calculations = []
    for i in range(n):
        for j in range(i + 1, n):
            calculations.append((i, j))
    similarity_results = utils_similarity.compute_similarities(
        motifs_list, calculations
    )
    similarity_block = [[None for _ in range(n)] for _ in range(n)]
    alignment_rc_block = [[None for _ in range(n)] for _ in range(n)]
    alignment_h_block = [[None for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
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
    source_compendium = []
    if compendium_names is not None:
        for i, mc in enumerate(compendiums):
            source_compendium.extend([compendium_names[i]] * len(mc))
        metadata["source_compendium"] = source_compendium
    # Images
    __images = pd.DataFrame(index=metadata.index)
    for images in compendiums[0].images():
        __images[images] = pd.concat(
            [pd.Series(mc.get_images(images)) for mc in compendiums], ignore_index=True
        )
    # Construct object
    return MotifCompendium(
        motifs,
        similarity,
        alignment_rc,
        alignment_h,
        metadata,
        __images,
        safe,
    )


##########################
# MOTIF COMPENDIUM CLASS #
##########################
class MotifCompendium:
    """An object for storing information about motifs and their mutual similarities.

    The MotifCompendium object is intended to be the best way to store, cluster,
      visualize, and analyze patterns in a massive number of motifs. MotifCompendium is
      designed for flexible interfacing and can be indexed like a Pandas DataFrame.
      EX: mc_neural = mc[mc["organ"] == "brain"].

    Attributes:
        motifs: A np.ndarray representing the motifs. Of shape (N, 30, 8/4).
          motifs[i, :, :] represents motif i.
        similarity: A np.ndarray of floats containing the pairwise similarity scores
          between each motif. Of shape (N, N). similarity[i, j] is the similarity
          between motif i and motif j and can be within [0, 1].
        alignment_rc: A np.ndarray of bools containing the reverse complement
          relationship between two motifs. Of shape (N, N). alignment_rc[i, j] is True
          if motif i should be reverse complemented to best align with motif j.
          alignment_rc[i] gives a vector of how motifs should be reverse complemented to
          align with motif i.
        alignment_h: A np.ndarray of ints containing the horizontal shift information
          between two motifs. Of shape (N, N). alignment_h[i, j] represents how many
          bases to the right motif j should be shifted (after being reverse complemented
          if needed) to best align with motif i. alignment_h[i] gives a vector of how
          motifs should be shifted to align with motif i.
        metadata: A pd.DataFrame containing metadata for each motif. Of length N.
          metadata.iloc[i, :] contains metadata about motif i.
        __images: A pd.DataFrame containing UTF-8 embedded images related to each motif.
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
        __images: pd.DataFrame,
        safe: bool,
    ) -> None:
        """MotifCompendium constructor.

        This constructor takes in already defined versions of each class attribute. If
          safe is True, validate() is run; otherwise, it is not run.

        Args:
            motifs: A np.ndarray that is assigned to self.motifs.
            similarity: A np.ndarray that is assigned to self.similarity.
            alignment_rc: A np.ndarray that is assigned to self.alignment_rc.
            alignment_h: A np.ndarray that is assigned to self.alignment_h.
            metadata: A pd.DataFrame that is assigned to self.metadata.
            __images: A pd.DataFrame that is assigned to self.__images.
            safe: Whether or not to construct the MotifCompendium safely.

        Notes:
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
        if isinstance(__images, pd.DataFrame) and not __images.index.equals(
            pd.RangeIndex(len(__images))
        ):
            __images = __images.reset_index(drop=True)
        self.motifs = motifs
        self.similarity = similarity
        self.alignment_rc = alignment_rc
        self.alignment_h = alignment_h
        self.metadata = metadata
        self.__images = __images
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
            f.create_dataset("motifs", data=self.motifs)
            f.create_dataset("similarity", data=self.similarity.astype(np.single))
            f.create_dataset("alignment_rc", data=self.alignment_rc.astype(np.bool_))
            f.create_dataset("alignment_h", data=self.alignment_h.astype(np.short))
        self.metadata.to_hdf(save_loc, key="metadata", mode="a")
        self.__images.to_hdf(save_loc, key="__images", mode="a")

    def validate(self) -> None:
        """Verifies the integrity of the MotifCompendium.

        Checks the validity of each attribute (motifs, similarity, similarity_fb,
          similarity_h).

        Notes:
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
        utils_motif.validate_motif_stack_standard(self.motifs)
        # similarity
        if not (
            isinstance(self.similarity, np.ndarray)
            and self.similarity.dtype == np.single
        ):
            raise TypeError("self.similarity must be a np.ndarray of floats.")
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
                "self.alignment_rc is not symmetric. This may be due to numerical instability (especially if you have very symmetric motifs).",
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
                "self.alignment_h should be symmetric for reverse complement motifs and skew-symmetric for motifs that are already aligned, but it is not. This is very rare and should not occur (unless you are working with PFMs, for which it happens often).",
                RuntimeWarning,
            )
        # metadata
        if not isinstance(self.metadata, pd.DataFrame):
            raise TypeError("self.metadata must be a pd.DataFrame.")
        # __images
        if not isinstance(self.__images, pd.DataFrame):
            raise TypeError("self.__images must be a pd.DataFrame.")
        if not set(self.metadata.columns).isdisjoint(self.__images.columns):
            raise ValueError("self.metadata and self.__images must share no columns.")
        # shape matches
        if not (
            (self.motifs.shape[0] == self.similarity.shape[0])
            and (self.motifs.shape[0] == self.alignment_rc.shape[0])
            and (self.motifs.shape[0] == self.alignment_h.shape[0])
            and (self.motifs.shape[0] == len(self.metadata))
            and (self.motifs.shape[0] == len(self.__images))
        ):
            raise TypeError("Attribute shapes do not align.")

    def __eq__(self, other: MotifCompendium) -> bool:
        """Checks object equality between MotifCompendium."""
        if isinstance(other, MotifCompendium):
            return (
                np.array_equal(self.motifs, other.motifs)  # motifs equal
                and np.array_equal(self.similarity, other.similarity)  # similarity equal
                and np.array_equal(
                    self.alignment_rc, other.alignment_rc
                )  # alignment_rc equal
                and np.array_equal(self.alignment_h, other.alignment_h)  # alignment_h equal
                and self.metadata.equals(other.metadata)  # metadata equal
                and (
                    (sorted(self.images()) == sorted(other.images()))
                    and all(
                        [
                            self.get_images(x) == other.get_images(x)
                            for x in self.images()
                        ]
                    )
                )  # images equal (columns equal and each column value equal)
            )
        return False

    def __str__(self) -> str:
        """String representation of the MotifCompendium."""
        return (
            f"MotifCompendium with {len(self.metadata)} motifs."
            + f"\n--- Motifs = {self.motifs.shape} ---\n"
            + f"\n--- Metadata ---\n{self.metadata}"
            + f"\n--- Images ---\n{list(self.__images.columns)}"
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
        if self.__images.columns.empty:
            html += "<p>No images available</p>"
        else:
            html += "<ul>"
            for col in self.__images.columns:
                html += f"<li>{col}</li>"
            html += "</ul>"
        return html

    def __len__(self) -> int:
        """Length of the MotifCompendium."""
        return self.motifs.shape[0]

    ########################
    # OBJECT MANIPULATIONS #
    ########################
    # MOTIFS
    def get_standard_motif_stack(self) -> np.ndarray:
        """Returns motifs in a standard (N, L, 4) shape."""
        if self.motifs.shape[2] == 4:
            return self.motifs
        return utils_motif.motif_8_to_4_signed(self.motifs)

    # METADATA
    def columns(self) -> list[str]:
        """Returns the columns of the metadata."""
        return list(self.metadata.columns)

    def rename_columns(self, mapper: dict[str, str]) -> None:
        """Renames the columns of the metadata in a Pandas-like syntax."""
        if not isinstance(mapper, dict):
            raise TypeError("Renaming must be done with a dictionary.")
        if not all([x in self.columns() for x in mapper.keys()]):
            raise KeyError("All keys in the mapper must be columns in the metadata.")
        self.metadata.rename(columns=mapper, inplace=True)

    def delete_columns(self, column: str | list[str]) -> None:
        """Deletes the specified column(s) from the metadata."""
        if not (
            isinstance(column, str)
            or (isinstance(column, list) and all([isinstance(x, str) for x in column]))
        ):
            raise TypeError("column must be a string or a list of strings.")
        self.metadata.drop(column, axis=1, inplace=True)

    # IMAGES
    def images(self) -> list[str]:
        """Returns a list of the images saved in the MotifCompendium."""
        return list(self.__images.columns)

    def get_images(self, image_name: str) -> list[str]:
        """Returns a list of saved images as utf8 str in the MotifCompendium by column name."""
        if image_name not in self.__images.columns:
            raise KeyError(f"{image_name} is not a saved image.")
        return self.__images[image_name].tolist()

    def set_images(self, image_name: str, images: list[str | None]) -> None:
        """Sets the saved images in the MotifCompendium for a given column name."""
        if not isinstance(image_name, str):
            raise TypeError("image_name must be a string.")
        if image_name in self.columns():
            raise ValueError(
                f"{image_name} is already a metadata column. Names may not overlap."
            )
        if not isinstance(images, list) or not all(
            [isinstance(x, str) or x is None for x in images]
        ):
            raise TypeError("images must be a list of strings or None.")
        if len(images) != len(self):
            raise ValueError("Length of images must match number of motifs.")
        self.__images[image_name] = images

    def add_logos(
        self,
        motifs: np.ndarray,
        image_name: str,
        trim: bool | float | int = False,
        length: int | None = None,
    ) -> None:
        """Saves logos of the provided motifs as saved images.

        Args:
            motifs: The motifs to save logos for. Of shape (N, L, 4).
            image_name: The name of the images to save the logos as.
            trim: A bool or float/int indicating how the motif should be trimmed when
              plotting. If False, the motif will not be trimmed at all. If True, the
              motif will be trimmed at the flanks with a standard threshold of 1/L. If a
              number is provided, that number must be in [0, 1], and will define the
              trimming threshold. At a value of 0, only zero positions are trimmed and
              at a value of 1, all positions would be trimmed.
            length: An int indicating the length of the motif to be trimmed to, with the
              maximum importance. If None, no trimming is done.
        """
        # Check inputs
        utils_motif.validate_motif_stack_standard(motifs)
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
        # Plot each distinct motif once (identical motifs give identical logos), and save
        distinct = {}
        inverse = [distinct.setdefault(m.tobytes(), len(distinct)) for m in motifs]
        first = np.unique(inverse, return_index=True)[1].astype(int)  # Row of each first
        logos = utils_plotting.plot_motifs(
            motifs=motifs[first],
            trim=trim,
            length=length,
            encode=True,
        )
        self.__images[image_name] = [logos[k] for k in inverse]

    def add_logo_stacks(
        self,
        motifs_stack_list: list[np.ndarray],
        image_name: str,
        alignment_rc_list: list[np.ndarray] | None = None,
        alignment_h_list: list[np.ndarray] | None = None,
        trim: bool | float | int = False,
        length: int | None = None,
    ) -> None:
        """Saves logos of the provided list of motif stacks as saved images.

        Args:
            motifs_stack_list: A list of motif stacks to save logos for. Each element is of
              shape (N, L, 4). All motif stacks must have the same number of motifs N.
            alignment_rc_list: A list of alignment_rc matrices corresponding to each motif stack.
            alignment_h_list: A list of alignment_h matrices corresponding to each motif stack.
            image_name: The name of the images to save the logos as.
            trim: A bool or float/int indicating how the motif should be trimmed when
              plotting. If False, the motif will not be trimmed at all. If True, the
              motif will be trimmed at the flanks with a standard threshold of 1/L. If a
              number is provided, that number must be in [0, 1], and will define the
              trimming threshold. At a value of 0, only zero positions are trimmed and
              at a value of 1, all positions would be trimmed.
            length: An int indicating the length of the motif to be trimmed to, with the
              maximum importance. If None, no trimming is done.
        """
        # Check inputs
        if not len(motifs_stack_list) == len(self):
            raise ValueError(
                "The number of motif stacks must be the same as the number of motifs in the MotifCompendium."
            )
        if alignment_rc_list is not None and not len(alignment_rc_list) == len(motifs_stack_list):
            raise ValueError(
                "alignment_rc_list must have the same length as motifs_stack_list."
            )
        if alignment_h_list is not None and not len(alignment_h_list) == len(motifs_stack_list):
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
        self.__images[image_name] = utils_plotting.plot_motif_stacks(
            motifs_stack_list=motifs_stack_list,
            alignment_rc_list=alignment_rc_list,
            alignment_h_list=alignment_h_list,
            trim=trim,
            length=length,
            encode=True,
        )

    def rename_images(self, mapper: dict[str, str]) -> None:
        """Renames the saved images in the MotifCompendium in a Pandas-like syntax."""
        if not isinstance(mapper, dict):
            raise TypeError("Renaming must be done with a dictionary.")
        if not all([x in self.images() for x in mapper.keys()]):
            raise KeyError(
                "All keys in the mapper must an existing set of saved images."
            )
        self.__images.rename(columns=mapper, inplace=True)

    def delete_images(self, image_name: str | list[str]) -> None:
        """Deletes the specified saved images."""
        if not (
            isinstance(image_name, str)
            or (
                isinstance(image_name, list)
                and all([isinstance(x, str) for x in image_name])
            )
        ):
            raise TypeError("image_name must be a string or a list of strings.")
        self.__images.drop(image_name, axis=1, inplace=True)

    # SLICING AND SORTING
    def __getitem__(self, key: str | pd.Series | slice | int | list[int]) -> pd.Series | MotifCompendium:
        """Get columns or subsets of the MotifCompendium.

        Allows indexing into the MotifCompendium with the same syntax as a Pandas
          DataFrame.

        Args:
            key: What is being used to subset the object.

        Returns:
            If a string is input, the corresponding column from the metadata is
              returned. If a pd.Series of booleans is given, a new MotifCompendium
              representing just the subset of motifs that were True in the key
              is returned.

        Note:
            When a subset of the MotifCompendium is returned, it is returned as a new
              MotifCompendium object and is not built safely.
        """
        if isinstance(key, str):
            return self.metadata[key]
        elif isinstance(key, list) and key and all(isinstance(k, str) for k in key):
            return self.metadata[key]
        elif isinstance(key, pd.Index):
            keep_idxs = list(self.metadata.index.get_indexer(key))
            if any(i == -1 for i in keep_idxs):
                missing = [k for k, i in zip(key, keep_idxs) if i == -1]
                raise KeyError(f"Labels not found in index: {missing}")
        elif isinstance(key, pd.Series) and pd.api.types.is_bool_dtype(key):
            keep_idxs = list(self.metadata[key].index)
        elif isinstance(key, np.ndarray) and np.issubdtype(key.dtype, np.bool_):
            if len(key) != len(self.metadata):
                raise ValueError("Boolean mask must be same length as metadata.")
            keep_idxs = list(np.where(key)[0])
        elif isinstance(key, list) and key and all(isinstance(x, (bool, np.bool_)) for x in key):
            if len(key) != len(self.metadata):
                raise ValueError("Boolean mask must be 1D and same length as metadata.")
            keep_idxs = [i for i, x in enumerate(key) if x]
        elif isinstance(key, slice):
            keep_idxs = list(range(*key.indices(len(self.metadata))))
        elif isinstance(key, (int, np.integer)):
            keep_idxs = [int(key)]
        elif isinstance(key, (list, np.ndarray)) and all(
            isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_))
            for i in key
        ):
            keep_idxs = [int(i) for i in key]
        elif len(key) == 0:
            keep_idxs = []
        else:
            raise TypeError("MotifCompendium cannot be indexed by this.")

        # metadata
        metadata_slice = self.metadata.iloc[keep_idxs].reset_index(drop=True)
        # __images
        __images_slice = self.__images.iloc[keep_idxs].reset_index(drop=True)
        # matrices
        motifs_slice = self.motifs[keep_idxs, :, :]
        keep_ix = np.ix_(keep_idxs, keep_idxs)  # one (k, k) copy, no (k, N) intermediate
        similarity_slice = self.similarity[keep_ix]
        alignment_rc_slice = self.alignment_rc[keep_ix]
        alignment_h_slice = self.alignment_h[keep_ix]

        return MotifCompendium(
            motifs_slice,
            similarity_slice,
            alignment_rc_slice,
            alignment_h_slice,
            metadata_slice,
            __images_slice,
            safe=False,
        )

    def __setitem__(self, key: str, value) -> None:
        """Set the value of a column in the metadata.

        Allows adding or setting columns of the MotifCompendium with the same syntax as
          a Pandas DataFrame.

        Args:
            key: The name of the column to set.
            value: The value to set that column assignment to.

        Note:
            Works exactly like setting a Pandas DataFrame column does.
        """
        if isinstance(key, str):
            if key in self.__images.columns:
                raise ValueError(
                    f"{key} is already a saved image. Names may not overlap."
                )
            self.metadata[key] = value
        else:
            raise TypeError("MotifCompendium column names must be strings.")

    def sort(
        self,
        by: str | list[str],
        ascending: bool | list[bool] = True,
        inplace: bool = False,
    ) -> MotifCompendium | None:
        """Sort the MotifCompendium.

        Sorts the MotifCompendium by the specified columns in the metadata.

        Args:
            by: The column or columns to sort by.
            ascending: Whether or not to sort in ascending order. Must have one per
              column.
            inplace: Whether or not to sort the MotifCompendium in place. If False,
              returns a new MotifCompendium. If True, the current MotifCompendium is
              reordered to be sorted.

        """
        # Check inputs
        if not (
            isinstance(by, str)
            or (isinstance(by, list) and all([isinstance(x, str) for x in by]))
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
                and all([isinstance(x, bool) for x in ascending])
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
        __images_sorted = self.__images.iloc[sorted_idx].reset_index(drop=True)
        motifs_sorted = self.motifs[sorted_idx, :, :]
        sorted_ix = np.ix_(sorted_idx, sorted_idx)  # one (N, N) copy, no intermediate
        similarity_sorted = self.similarity[sorted_ix]
        alignment_rc_sorted = self.alignment_rc[sorted_ix]
        alignment_h_sorted = self.alignment_h[sorted_ix]
        # Return
        if inplace:
            self.metadata = metadata_sorted
            self.__images = __images_sorted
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
                __images_sorted,
                safe=False,
            )

    def copy(self) -> MotifCompendium:
        """Creates a copy of the MotifCompendium object."""
        return MotifCompendium(
            self.motifs.copy(),
            self.similarity.copy(),
            self.alignment_rc.copy(),
            self.alignment_h.copy(),
            self.metadata.copy(deep=True),
            self.__images.copy(deep=True),
            safe=False,
        )

    def get_similarity_slice(
        self,
        slice1: pd.Series,
        slice2: pd.Series | None = None,
        with_names: bool = False,
    ) -> pd.DataFrame:
        """Extracts a subset of the similarity matrix.

        Takes in one or two conditions as pd.Series with dtype bool. Subsets the
          similarity matrix according to those conditions and returns the corresponding
          slice of the similarity matrix.

        Args:
            slice1: The first condition to subset on.
            slice2: The second condition to subset on.
            with_names: Whether or not to annotate the index/columns of the output
              DataFrame with motif names.

        Returns:
            A pd.DataFrame containing the similarity scores between two subsets of
              motifs.

        Notes:
            If only slice1 is provided then the similarity scores between the motifs
              specified by slice1 and all other motifs are returned.
            If with_names is provided then it is assumed that the metadata has a "name"
              column.
        """
        if not (isinstance(slice1, pd.Series) and (slice1.dtype == bool)):
            raise TypeError("slice1 must be a pd.Series of dtype bool.")
        keep_idxs_1 = self.metadata[slice1].index.tolist()
        if slice2 is None:
            similarity_slice = self.similarity[keep_idxs_1, :]
            if with_names:
                similarity_slice_df = pd.DataFrame(
                    similarity_slice,
                    index=list(self.metadata[slice1]["name"]),
                    columns=list(self.metadata["name"]),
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
            if with_names:
                similarity_slice_df = pd.DataFrame(
                    similarity_slice,
                    index=list(self.metadata.loc[slice1, "name"]),
                    columns=list(self.metadata.loc[slice2, "name"]),
                )
                return similarity_slice_df
            else:
                similarity_slice_df = pd.DataFrame(
                    similarity_slice,
                    index=list(keep_idxs_1),
                    columns=list(keep_idxs_2),
                )
                return similarity_slice_df

    ########################
    # CLUSTERING FUNCTIONS #
    ########################
    def cluster(
        self,
        algorithm: list[str] | str = ["cpm_leiden", "k_centroids"],
        similarity_threshold: float | int = 0.9,
        save_name: str = "cluster",
        cluster_within: str | None = None,
        cluster_on: str | None = None,
        cluster_within_on: tuple[str, str] | None = None,
        cluster_on_weight: str | None = None,
        init_clustering_col: str | None = None,
        weight_col: str | None = None,
        largest_clusters_first: bool = True,
        algorithm_kwargs: dict | list[dict] | None = None,
        **kwargs,
    ) -> None:
        """Cluster motifs.

        Cluster motifs using the algorithm of choice and the similarity threshold. The
            cluster assignment will be saved into the metadata in column save_name.

        Args:
            algorithm: The clustering algorithm(s) to cluster with. When provided as a list, 
              each algorithm will run, initialized with the memmbership from the previous algorithm.
              Please see MotifCompendium.utils.clustering.cluster() for available algorithms.
            similarity_threshold: The default similarity threshold above which motifs should be
              considered similar. Advanced users can override this per algorithm step with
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
              cluster_within_on is set.
            init_clustering_col: The name of the column in metadata containing initial cluster
              annotations to use as the initial clusters for algorithms that support
              initialization. If None, no initialization is used. (Cannot be used with 
              cluster_on or cluster_within_on as the initializations are averaged immediately;
              Only used if algorithm supports weighting. See 
              MotifCompendium.utils.clustering.cluster() for details.)
            weight_col: The name of the column in metadata containing weights to
              use when averaging motifs while doing a cluster_on. If None, all motifs
              are equally weighted. weight_col can only be set when cluster_on or
              cluster_within_on is set. (Only used if algorithm supports weighting. 
              See MotifCompendium.utils.clustering.cluster() for details.)
            largest_clusters_first: Whether or not the first clusters (0, 1, 2, ...)
              should be the largest clusters. If True, cluster 0 will be the largest
              cluster. If False, the cluster order will not relate to cluster size.
            algorithm_kwargs: Additional named arguments specific to the clustering algorithm of
              choice. If a list is provided, each dictionary will be used for the
              corresponding algorithm in the algorithm list. If a dictionary is keyed by
              algorithm name, values are used for those algorithms. Non-algorithm keys are
              treated as shared kwargs for every algorithm step. For example:
                algorithm=["cpm_leiden", "k_centroids"],
                algorithm_kwargs=[
                    {"similarity_threshold": 0.9, "resolution_parameter": 0.5},
                    {"weight_col": "col1", "assignment_threshold": 0.01},
                ]
            **kwargs: Additional named arguments specific to the clustering algorithm of
                choice. If used with a list of algorithms, passed to all algorithms.

        Notes:
            Review MotifCompendium.utils.clustering.cluster() for available clustering
              algorithms and algorithm-specific arguments.
            Only one of cluster_within, cluster_on, or cluster_within_on can be used at
              once.
        """
        # Check arguments
        if not (
            isinstance(similarity_threshold, (float, int)) and (0 <= similarity_threshold <= 1)
        ):
            raise ValueError("similarity_threshold must be a float or int between [0, 1].")
        if not isinstance(algorithm, (list, str)):
            raise TypeError("Algorithm must be a string or a list of strings.")
        if isinstance(algorithm, str):
            algorithm = [algorithm]
        elif len(algorithm) == 0:
            raise ValueError("algorithm must contain at least one clustering algorithm.")
        if algorithm_kwargs is None:
            per_algorithm_kwargs = None
        else:
            per_algorithm_kwargs = utils_clustering._normalize_algorithm_kwargs(
                algorithm, algorithm_kwargs
            )
        algorithm_weight_cols = []
        if per_algorithm_kwargs is not None:
            for alg_kwargs in per_algorithm_kwargs:
                if "weight_col" not in alg_kwargs:
                    continue
                step_weight_col = alg_kwargs["weight_col"]
                if step_weight_col is None:
                    continue
                if not isinstance(step_weight_col, str):
                    raise TypeError("algorithm_kwargs weight_col values must be strings.")
                algorithm_weight_cols.append(step_weight_col)
            algorithm_weight_cols = list(dict.fromkeys(algorithm_weight_cols))
        if weight_col and cluster_on_weight:
            cluster_on_weight = weight_col
            warnings.warn(
                "Both weight_col and cluster_on_weight are set. weight_col will be used and cluster_on_weight will be ignored. " \
                "Note that cluster_on_weight will be deprecated in favor of weight_col in the future.",
                FutureWarning,
            )
        elif cluster_on_weight:
            weight_col = cluster_on_weight
            warnings.warn(
                "cluster_on_weight is set. Note that cluster_on_weight will be deprecated in favor of weight_col in the future.",
                FutureWarning,
            )
        weight_col_aggregations = [
            (col, "sum", col)
            for col in dict.fromkeys(
                ([weight_col] if weight_col is not None else [])
                + algorithm_weight_cols
            )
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
            if (weight_col is not None) and (
                weight_col not in self.metadata.columns
            ):
                raise KeyError(
                    f"weight_col {weight_col} not in metadata."
                )
            for algorithm_weight_col in algorithm_weight_cols:
                if algorithm_weight_col not in self.metadata.columns:
                    raise KeyError(f"weight_col {algorithm_weight_col} not in metadata.")
            if (init_clustering_col is not None) and (
                init_clustering_col not in self.metadata.columns
            ):
                raise KeyError(
                    f"init_clustering_col {init_clustering_col} not in metadata."
                )
            # if cluster_on_weight is not None:
            #     raise ValueError(
            #         "cluster_on_weight can only be set when cluster_on or cluster_within_on is set."
            #     )
            # Prepare clustering
            clusters = pd.Series(-1, index=self.metadata.index)  # -1 for int
            num_clusters_so_far = 0
            # Cluster within each cluster_within cluster (sorted: set order varies between runs)
            c_groups = self.metadata.groupby(cluster_within, sort=False, observed=True).indices
            for c in sorted(c_groups, key=lambda x: (type(x).__name__, x)):
                c_idxs = c_groups[c].tolist()
                c_mc = self[c_idxs]
                c_algorithm_kwargs = None
                if per_algorithm_kwargs is not None:
                    c_algorithm_kwargs = []
                    for alg_kwargs in per_algorithm_kwargs:
                        c_alg_kwargs = alg_kwargs.copy()
                        if "weight_col" in c_alg_kwargs:
                            step_weight_col = c_alg_kwargs.pop("weight_col")
                            if step_weight_col is not None:
                                if step_weight_col not in c_mc.metadata.columns:
                                    raise KeyError(
                                        f"weight_col {step_weight_col} not in metadata."
                                    )
                                c_alg_kwargs["weights"] = c_mc.metadata[
                                    step_weight_col
                                ].to_numpy()
                        c_algorithm_kwargs.append(c_alg_kwargs)
                # c_similarity = self.similarity[c_idxs, :][:, c_idxs]
                c_clusters = utils_clustering.cluster(
                    motifs=c_mc.motifs,
                    similarity_matrix=c_mc.similarity,
                    alignment_rc_matrix=c_mc.alignment_rc,
                    alignment_h_matrix=c_mc.alignment_h,
                    init_membership=c_mc.metadata[init_clustering_col].to_numpy() if init_clustering_col else None,
                    weights=c_mc.metadata[weight_col].to_numpy() if weight_col else None,
                    similarity_threshold=similarity_threshold,
                    algorithm=algorithm,
                    algorithm_kwargs=c_algorithm_kwargs,
                    **kwargs,
                )
                c_clusters = [c + num_clusters_so_far for c in c_clusters]
                clusters[c_idxs] = c_clusters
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
            if (weight_col is not None) and (
                weight_col not in self.metadata.columns
            ):
                raise KeyError(
                    f"weight_col {weight_col} not in metadata."
                )
            for algorithm_weight_col in algorithm_weight_cols:
                if algorithm_weight_col not in self.metadata.columns:
                    raise KeyError(f"weight_col {algorithm_weight_col} not in metadata.")
            if init_clustering_col:
                raise ValueError(
                    "init_clustering_col cannot be used when cluster_on is set as the initializations are averaged immediately."
                )
            # Average
            mc_average = self.cluster_averages(
                clustering=cluster_on,
                weight_col=weight_col,
                aggregations=weight_col_aggregations,
            )
            mc_average_algorithm_kwargs = None
            if per_algorithm_kwargs is not None:
                mc_average_algorithm_kwargs = []
                for alg_kwargs in per_algorithm_kwargs:
                    mc_average_alg_kwargs = alg_kwargs.copy()
                    if "weight_col" in mc_average_alg_kwargs:
                        step_weight_col = mc_average_alg_kwargs.pop("weight_col")
                        if step_weight_col is not None:
                            if step_weight_col not in mc_average.metadata.columns:
                                raise KeyError(
                                    f"weight_col {step_weight_col} not in metadata."
                                )
                            mc_average_alg_kwargs["weights"] = mc_average.metadata[
                                step_weight_col
                            ].to_numpy()
                    mc_average_algorithm_kwargs.append(mc_average_alg_kwargs)
            # Cluster
            mc_average.metadata["cluster"] = utils_clustering.cluster(
                motifs=mc_average.motifs,
                similarity_matrix=mc_average.similarity,
                alignment_rc_matrix=mc_average.alignment_rc,
                alignment_h_matrix=mc_average.alignment_h,
                weights=mc_average.metadata[weight_col].to_numpy() if weight_col else None,
                similarity_threshold=similarity_threshold,
                algorithm=algorithm,
                algorithm_kwargs=mc_average_algorithm_kwargs,
                **kwargs,
            )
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
            if (weight_col is not None) and (
                weight_col not in self.metadata.columns
            ):
                raise KeyError(
                    f"weight_col {weight_col} not in metadata."
                )
            for algorithm_weight_col in algorithm_weight_cols:
                if algorithm_weight_col not in self.metadata.columns:
                    raise KeyError(f"weight_col {algorithm_weight_col} not in metadata.")
            if init_clustering_col:
                raise ValueError(
                    "init_clustering_col cannot be used when cluster_on is set as the initializations are averaged immediately."
                )
            # Prepare clustering
            clusters = pd.Series(-1, index=self.metadata.index)  # -1 for int
            num_clusters_so_far = 0
            cluster_within, cluster_on = cluster_within_on
            # Cluster within each cluster_within cluster (sorted: set order varies between runs)
            c_groups = self.metadata.groupby(cluster_within, sort=False, observed=True).indices
            for c in sorted(c_groups, key=lambda x: (type(x).__name__, x)):
                # Identify motifs corresponding to cluster_within
                c_idxs = c_groups[c].tolist()
                c_mc = self[c_idxs]
                # Average for cluster_on
                c_mc_average = c_mc.cluster_averages(
                    clustering=cluster_on,
                    weight_col=weight_col,
                    aggregations=weight_col_aggregations,
                )
                c_mc_average_algorithm_kwargs = None
                if per_algorithm_kwargs is not None:
                    c_mc_average_algorithm_kwargs = []
                    for alg_kwargs in per_algorithm_kwargs:
                        c_mc_average_alg_kwargs = alg_kwargs.copy()
                        if "weight_col" in c_mc_average_alg_kwargs:
                            step_weight_col = c_mc_average_alg_kwargs.pop("weight_col")
                            if step_weight_col is not None:
                                if step_weight_col not in c_mc_average.metadata.columns:
                                    raise KeyError(
                                        f"weight_col {step_weight_col} not in metadata."
                                    )
                                c_mc_average_alg_kwargs["weights"] = c_mc_average.metadata[
                                    step_weight_col
                                ].to_numpy()
                        c_mc_average_algorithm_kwargs.append(c_mc_average_alg_kwargs)
                # Cluster
                c_mc_average.metadata["cluster"] = utils_clustering.cluster(
                    motifs=c_mc_average.motifs,
                    similarity_matrix=c_mc_average.similarity,
                    alignment_rc_matrix=c_mc_average.alignment_rc,
                    alignment_h_matrix=c_mc_average.alignment_h,
                    weights=c_mc_average.metadata[weight_col].to_numpy() if weight_col else None,
                    similarity_threshold=similarity_threshold,
                    algorithm=algorithm,
                    algorithm_kwargs=c_mc_average_algorithm_kwargs,
                    **kwargs,
                )
                # Map back to c_mc
                c_cluster_map = {
                    row["source_cluster"]: row["cluster"]
                    for _, row in c_mc_average.metadata.iterrows()
                }
                c_clusters = [c_cluster_map[c] for c in c_mc[cluster_on]]
                c_clusters = [c + num_clusters_so_far for c in c_clusters]
                num_clusters_so_far += len(set(c_clusters))
                # Map back to self
                clusters[c_idxs] = c_clusters
            self.metadata[save_name] = clusters
        # If all are None, cluster on entire MotifCompendium
        elif (
            (cluster_within is None)
            and (cluster_on is None)
            and (cluster_within_on is None)
        ):
            # Check inputs
            if (weight_col is not None) and (
                weight_col not in self.metadata.columns
            ):
                raise KeyError(
                    f"weight_col {weight_col} not in metadata."
                )
            for algorithm_weight_col in algorithm_weight_cols:
                if algorithm_weight_col not in self.metadata.columns:
                    raise KeyError(f"weight_col {algorithm_weight_col} not in metadata.")
            if (init_clustering_col is not None) and (
                init_clustering_col not in self.metadata.columns
            ):
                raise KeyError(
                    f"init_clustering_col {init_clustering_col} not in metadata."
                )
            self_algorithm_kwargs = None
            if per_algorithm_kwargs is not None:
                self_algorithm_kwargs = []
                for alg_kwargs in per_algorithm_kwargs:
                    self_alg_kwargs = alg_kwargs.copy()
                    if "weight_col" in self_alg_kwargs:
                        step_weight_col = self_alg_kwargs.pop("weight_col")
                        if step_weight_col is not None:
                            if step_weight_col not in self.metadata.columns:
                                raise KeyError(
                                    f"weight_col {step_weight_col} not in metadata."
                                )
                            self_alg_kwargs["weights"] = self.metadata[
                                step_weight_col
                            ].to_numpy()
                    self_algorithm_kwargs.append(self_alg_kwargs)
            # Cluster
            self.metadata[save_name] = utils_clustering.cluster(
                motifs=self.motifs,
                similarity_matrix=self.similarity,
                alignment_rc_matrix=self.alignment_rc,
                alignment_h_matrix=self.alignment_h,
                init_membership=self.metadata[init_clustering_col].to_numpy() if init_clustering_col else None,
                weights=self.metadata[weight_col].to_numpy() if weight_col else None,
                similarity_threshold=similarity_threshold,
                algorithm=algorithm,
                algorithm_kwargs=self_algorithm_kwargs,
                **kwargs,
            )
        # Otherwise, throw error
        else:
            raise ValueError(
                "Only one of cluster_within, cluster_on, or cluster_within_on can be used at once."
            )
        # Sort clusters by number of constituents (preserving -1 sentinel)
        if largest_clusters_first:
            sorted_clusters = [
                c for c in self.metadata[save_name].value_counts().index.tolist() if c != -1
            ]
            cluster_map = {
                old_cluster: new_cluster
                for new_cluster, old_cluster in enumerate(sorted_clusters)
            }
            if (self.metadata[save_name] == -1).any():
                cluster_map[-1] = -1
            self.metadata[save_name] = self.metadata[save_name].map(cluster_map)

    def clustering_quality(
        self,
        clustering: str,
        mc_avg: MotifCompendium | None = None,
        with_stats: bool = False,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Produces a pd.DataFrame that summarizes the quality of particular clustering.

        Produces a matrix where diagonal entries represent lowest intra-cluster
          similarities and off-diagonal entries represent highest inter-cluster
          similarities. This is useful for evaluating the quality of a clustering
          algorithm. Having high diagonal values and low off-diagonal values is better.
          The matrix is returned as a pd.DataFrame(). To access the original matrix, do
          .clustering_quality().to_numpy(). If with_stats is True, additional columns
          explicitly identifying the motifs driving low intra-cluster and high inter-
          cluster similarities will be added.

        Args:
            clustering: The name of the column in metadata containing cluster
              annotations to group motifs by.
            with_stats: Whether or not to compute and store extra quality statistics
              columns. If True, it adds the following columns, which have per-cluster
              information to the returned pd.DataFrame:
                - "min_internal_motif-motif_similarity_score": The lowest internal motif-motif 
                  similarity score between motifs within the cluster.
                - "min_internal_motif-motif_similarity_motif1_name": The name of the first motif
                  contributing to the lowest internal motif-motif similarity.
                - "min_internal_motif-motif_similarity_motif1": The motif of the first
                  motif contributing to the lowest internal motif-motif similarity.
                - "min_internal_motif-motif_similarity_motif2_name": The name of the second motif
                  contributing to the lowest internal motif-motif similarity.
                - "min_internal_motif-motif_similarity_motif2": The logo of the second
                  motif contributing to the lowest internal motif-motif similarity.
                - "min_internal_centroid-motif_similarity_score": The lowest internal centroid-motif 
                  similarity score between the cluster's centroid and motifs within the cluster.
                - "min_internal_centroid-motif_similarity_motif_name": The name of the motif
                  contributing to the lowest internal centroid-motif similarity.
                - "min_internal_centroid-motif_similarity_motif": The logo of the motif
                  contributing to the lowest internal centroid-motif similarity.
                - "max_external_motif-motif_similarity_score": The highest external motif-motif similarity 
                  score between motifs in the cluster and motifs outside the cluster.
                - "max_external_motif-motif_similarity_motif1_cluster": The external cluster within which
                   the motif of the highest external motif-motif similarity motif is found in.
                - "max_external_motif-motif_similarity_motif1_name": The name of the motif in the external
                  cluster contributing to the highest external motif-motif similarity.
                - "max_external_motif-motif_similarity_motif1": The logo of the motif in the external
                  cluster contributing to the highest external motif-motif similarity.
                - "max_external_motif-motif_similarity_motif1_cluster": The internal cluster within which
                    the motif of the highest external motif-motif similarity motif is found in.
                - "max_external_motif-motif_similarity_motif1_name": The name of the motif in the internal
                    cluster contributing to the highest external motif-motif similarity.
                - "max_external_motif-motif_similarity_motif1": The logo of the motif in the internal
                    cluster contributing to the highest external motif-motif similarity.
                - "max_external_centroid-motif_similarity_score": The highest external centroid-motif similarity
                  score between the cluster's centroid and motifs outside the cluster.
                - "max_external_centroid-motif_similarity_motif_cluster": The external cluster within which
                  the motif of the highest external centroid-motif similarity motif is found in.
                - "max_external_centroid-motif_similarity_motif_name": The name of the motif in the external 
                  cluster contributing to the highest external centroid-motif similarity.
                - "max_external_centroid-motif_similarity_motif": The logo of the motif in the external
                  cluster contributing to the highest external centroid-motif similarity.
                - "max_external_centroid-centroid_similarity_score": The highest external centroid-centroid similarity
                  score between the cluster's centroid and centroids of other clusters.
                - "max_external_centroid-centroid_similarity_cluster": The name of the external cluster contributing to 
                   the highest centroid-centroid similarity.

        Returns:
            A pd.DataFrame containing information about the lowest intra-cluster
              similarities and the highest inter-cluster similarities per cluster. Each
              cluster has a row (index) and column corresponding to it. If with_stats is
              True, then additional columns summarizing the quality information per
              cluster are added as extra columns.

        Notes:
            If with_stats is True, it is assumed that "name" is a column in the
              MotifCompendium.
        """
        if self.metadata[clustering].isna().any():
            raise ValueError(f"Clustering column '{clustering}' contains NaN values.")
        # Cache cluster --> idxs dictionary
        ci_idxs = defaultdict(list)
        for motif_idx, cluster in enumerate(self.metadata[clustering]):
            ci_idxs[cluster].append(motif_idx)

        clusters = sorted(ci_idxs)
        clusters_arr = np.array(clusters)
        n_clusters = len(clusters)
        source_idx = np.arange(n_clusters)
        cluster_member_idxs = [
            np.asarray(ci_idxs[cluster], dtype=np.intp)
            for cluster in clusters
        ]
        cluster_ref_idxs = np.array(
            [member_idxs[0] for member_idxs in cluster_member_idxs],
            dtype=np.intp,
        )

        # Initialize quality, stats (metadata, images)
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

            # [i, j] is the motif index in cluster j that drove quality[i, j].
            external_similarity_culprit_idxs = np.empty(
                (n_clusters, n_clusters),
                dtype=np.intp,
            )
            internal_culprit_idxs = np.empty(
                (n_clusters, 2),
                dtype=np.intp,
            )
            motif_names = self.metadata["name"]
            motif_names_arr = np.array(motif_names)
            motif_motifs = self.motifs

            # Cache cluster averages
            if mc_avg is None:
                mc_avg = self.cluster_averages(clustering=clustering)

        # Quality: Diagonal = min similarity within each cluster.
        for i, member_idxs in enumerate(cluster_member_idxs):
            similarity_block = self.similarity[np.ix_(member_idxs, member_idxs)]
            row_idx, col_idx = np.unravel_index(
                similarity_block.argmin(),
                similarity_block.shape,
            )

            quality[i, i] = similarity_block[row_idx, col_idx]

            if with_stats:
                internal_culprit_idxs[i] = (
                    member_idxs[row_idx],
                    member_idxs[col_idx],
                )

        # Quality: Upper triangle = max similarity between each pair of clusters, mirrored.
        # Block maxima: motifs ordered by cluster, reduced over each cluster's rows and then
        # its columns, a few clusters' rows at a time
        if n_clusters > 1:
            order = np.concatenate(cluster_member_idxs)
            sizes = np.array([len(member_idxs) for member_idxs in cluster_member_idxs])
            ends = np.cumsum(sizes)
            starts = ends - sizes
            block_max = np.empty((n_clusters, n_clusters), dtype=self.similarity.dtype)
            step = max(1, _CHUNK_ELEMENTS // len(order))  # rows per pass
            c0 = 0
            while c0 < n_clusters:
                c1 = max(c0 + 1, int(np.searchsorted(ends, starts[c0] + step, side="right")))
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
                # The motifs driving each cluster's highest external similarity (all the
                # stats below read): argmax over just that block, oriented as (i < j)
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
                        similarity_block.argmax(),
                        similarity_block.shape,
                    )
                    external_similarity_culprit_idxs[i, j] = member_idxs_j[col_idx]
                    external_similarity_culprit_idxs[j, i] = member_idxs_i[row_idx]

        # Populate quality
        quality_df = pd.DataFrame(quality, index=clusters, columns=clusters)

        # Return: Quality only
        if not with_stats:
            return quality_df

        # Add stats_metadata, stats_motifs
        def aligned_logos(
            alignment_rc: np.ndarray,
            ref_idxs: np.ndarray,
            motif_idxs: np.ndarray,
            motifs: np.ndarray | None = None,
        ) -> list[np.ndarray]:
            """Orient motifs relative to their cluster's reference motif.

            motif_idxs index into motifs, which defaults to this MotifCompendium's motifs.
            """
            motifs = motif_motifs if motifs is None else motifs
            is_rc = alignment_rc[ref_idxs, motif_idxs]
            return [
                utils_motif.reverse_complement(motifs[motif_idx])
                if rc
                else motifs[motif_idx]
                for motif_idx, rc in zip(motif_idxs, is_rc)
            ]

        ## Min internal motif-motif similarity
        internal_motif1_idxs = internal_culprit_idxs[:, 0]
        internal_motif2_idxs = internal_culprit_idxs[:, 1]

        # Populate: Metadata, Images
        stats_metadata["min_internal_motif-motif_similarity_score"] = quality.diagonal()
        stats_metadata["min_internal_motif-motif_similarity_motif1_name"] = motif_names_arr[internal_motif1_idxs]
        stats_metadata["min_internal_motif-motif_similarity_motif2_name"] = motif_names_arr[internal_motif2_idxs]
        stats_motifs["min_internal_motif-motif_similarity_motif1"] = aligned_logos(
            self.alignment_rc, cluster_ref_idxs[source_idx], internal_motif1_idxs
        )
        stats_motifs["min_internal_motif-motif_similarity_motif2"] = aligned_logos(
            self.alignment_rc, cluster_ref_idxs[source_idx], internal_motif2_idxs
        )

        ## Cluster averages
        mc_avg_idx = pd.Index(mc_avg.metadata["source_cluster"]).get_indexer(clusters)
        if np.any(mc_avg_idx < 0):
            raise ValueError("`mc_avg` does not contain an average motif for every cluster.")
        mc_avg_motifs = mc_avg.motifs[mc_avg_idx]  # Reorder rows
        mc_avg_names = mc_avg.metadata["name"].to_numpy()[mc_avg_idx]  # Reorder rows

        cluster_labels = self.metadata[clustering].to_numpy()
        membership = cluster_labels[None, :] == clusters_arr[:, None]

        # Calculate similarity
        cluster_motif_similarity, cluster_motif_rc, _ = utils_similarity.compute_similarities(
            [mc_avg_motifs, self.motifs],
            [(0, 1)],
        )[0]

        ## Min internal cluster-motif similarity
        internal_average_similarity = np.where(membership, cluster_motif_similarity, np.inf)
        min_centroid_scores = internal_average_similarity.min(axis=1)
        min_centroid_motif_idxs = internal_average_similarity.argmin(axis=1)

        stats_metadata["min_internal_centroid-motif_similarity_score"] = min_centroid_scores
        stats_metadata["min_internal_centroid-motif_similarity_motif_name"] = motif_names_arr[min_centroid_motif_idxs]
        stats_motifs["min_internal_centroid-motif_similarity_motif"] = aligned_logos(
            cluster_motif_rc, source_idx, min_centroid_motif_idxs
        )

        # No external comparison: Return None
        if n_clusters < 2:
            return quality_df, stats_metadata, stats_motifs

        ## Max external motif-motif similarity
        external_sim = quality.copy()
        np.fill_diagonal(external_sim, -np.inf)

        max_external_idx = external_sim.argmax(axis=0)
        max_external_sim_score = quality[max_external_idx, source_idx]
        motif1_idx = external_similarity_culprit_idxs[max_external_idx, source_idx]
        motif2_idx = external_similarity_culprit_idxs[source_idx, max_external_idx]

        # Populate: Metadata, Images
        stats_metadata["max_external_motif-motif_similarity_score"] = max_external_sim_score
        stats_metadata["max_external_motif-motif_similarity_motif1_cluster"] = clusters_arr[source_idx]
        stats_metadata["max_external_motif-motif_similarity_motif2_cluster"] = clusters_arr[max_external_idx]
        stats_metadata["max_external_motif-motif_similarity_motif1_name"] = motif_names_arr[motif1_idx]
        stats_metadata["max_external_motif-motif_similarity_motif2_name"] = motif_names_arr[motif2_idx]
        stats_motifs["max_external_motif-motif_similarity_motif1"] = aligned_logos(
            self.alignment_rc, cluster_ref_idxs[source_idx], motif1_idx,
        )
        stats_motifs["max_external_motif-motif_similarity_motif2"] = aligned_logos(
            self.alignment_rc, cluster_ref_idxs[max_external_idx], motif2_idx,
        )

        ## Max external cluster-motif similarity
        external_average_similarity = np.where(membership, -np.inf, cluster_motif_similarity)
        max_external_centroid_scores = external_average_similarity.max(axis=1)
        max_external_centroid_motif_idxs = external_average_similarity.argmax(axis=1)

        stats_metadata["max_external_centroid-motif_similarity_score"] = max_external_centroid_scores
        stats_metadata["max_external_centroid-motif_similarity_motif_cluster"] = cluster_labels[max_external_centroid_motif_idxs]
        stats_metadata["max_external_centroid-motif_similarity_motif_name"] = motif_names_arr[max_external_centroid_motif_idxs]
        stats_motifs["max_external_centroid-motif_similarity_motif"] = aligned_logos(
            cluster_motif_rc, source_idx, max_external_centroid_motif_idxs
        )

        ## Max external cluster-cluster similarity
        cluster_cluster_similarity = mc_avg.similarity[mc_avg_idx, :][:, mc_avg_idx]
        cluster_cluster_rc = mc_avg.alignment_rc[mc_avg_idx, :][:, mc_avg_idx]
        np.fill_diagonal(cluster_cluster_similarity, -np.inf)

        max_external_centroid_scores = cluster_cluster_similarity.max(axis=1)
        max_external_centroid_cluster_idxs = cluster_cluster_similarity.argmax(axis=1)
        stats_metadata["max_external_centroid-centroid_similarity_score"] = max_external_centroid_scores
        stats_metadata["max_external_centroid-centroid_similarity_cluster"] = mc_avg_names[max_external_centroid_cluster_idxs]
        stats_motifs["max_external_centroid-centroid_similarity_motif"] = aligned_logos(
            cluster_cluster_rc, source_idx, max_external_centroid_cluster_idxs, mc_avg_motifs
        )

        return quality_df, stats_metadata, stats_motifs


    def cluster_averages(
        self,
        clustering: str,
        aggregations: list[tuple[str]] = [("name", "count", "num_constituents")],
        weight_col: str | None = None,
        compute_quality_stats: bool = False,
        reference: str = "medoid",
    ) -> MotifCompendium:
        """Creates a MotifCompendium where each motif represents a cluster of motifs.

        For each cluster, the average aligned motif is computed. Specified metadata
          columns can be aggregated and retained in the new cluster. The average motifs
          and aggregated metadata are passed to build() and the resulting
          MotifCompendium in which each motif represents a cluster in the current
          MotifCompendium is returned.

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
                        the source column for each cluster.
                    - "concatenate" or "concat": This option lists all the unique values
                        in the source column for each cluster.
                    - "concat_counted": This option lists all the unique values and
                        their number of occurrences in the source column for each
                        cluster.
                save: The name of the column in the new metadata to save the aggregated
                  data to.
            weight_col: The name of the metadata column to be used to weight motifs when
              computing motif averages. The data in the weight_col should be numeric.
            compute_quality_stats: Whether or not to compute quality statistics for the
              clustering. If True, the quality statistics will be saved in the metadata
              of the returned MotifCompendium.
            reference: Which member of each cluster provides the alignment frame that the
              cluster average is built in. "medoid" uses the member with the highest
              weighted similarity to the rest of its cluster, and so depends only on
              cluster membership. "first" uses the lowest-indexed member, reproducing
              historical behaviour at the cost of depending on motif ordering.
                - "min_internal_motif-motif_similarity_score": The lowest internal motif-motif 
                    similarity score between motifs within the cluster.
                - "min_internal_motif-motif_similarity_motif1_name": The name of the first motif
                    contributing to the lowest internal motif-motif similarity.
                - "min_internal_motif-motif_similarity_motif1": The motif of the first
                    motif contributing to the lowest internal motif-motif similarity.
                - "min_internal_motif-motif_similarity_motif2_name": The name of the second motif
                    contributing to the lowest internal motif-motif similarity.
                - "min_internal_motif-motif_similarity_motif2": The logo of the second
                    motif contributing to the lowest internal motif-motif similarity.
                - "min_internal_centroid-motif_similarity_score": The lowest internal centroid-motif 
                    similarity score between the cluster's centroid and motifs within the cluster.
                - "min_internal_centroid-motif_similarity_motif_name": The name of the motif
                    contributing to the lowest internal centroid-motif similarity.
                - "min_internal_centroid-motif_similarity_motif": The logo of the motif
                    contributing to the lowest internal centroid-motif similarity.
                - "max_external_motif-motif_similarity_score": The highest external motif-motif similarity 
                    score between motifs in the cluster and motifs outside the cluster.
                - "max_external_motif-motif_similarity_motif1_cluster": The external cluster within which
                    the motif of the highest external motif-motif similarity motif is found in.
                - "max_external_motif-motif_similarity_motif1_name": The name of the motif in the external
                    cluster contributing to the highest external motif-motif similarity.
                - "max_external_motif-motif_similarity_motif1": The logo of the motif in the external
                    cluster contributing to the highest external motif-motif similarity.
                - "max_external_motif-motif_similarity_motif1_cluster": The internal cluster within which
                    the motif of the highest external motif-motif similarity motif is found in.
                - "max_external_motif-motif_similarity_motif1_name": The name of the motif in the internal
                    cluster contributing to the highest external motif-motif similarity.
                - "max_external_motif-motif_similarity_motif1": The logo of the motif in the internal
                    cluster contributing to the highest external motif-motif similarity.
                - "max_external_centroid-motif_similarity_score": The highest external centroid-motif similarity
                    score between the cluster's centroid and motifs outside the cluster.
                - "max_external_centroid-motif_similarity_motif_cluster": The external cluster within which
                    the motif of the highest external centroid-motif similarity motif is found in.
                - "max_external_centroid-motif_similarity_motif_name": The name of the motif in the external 
                    cluster contributing to the highest external centroid-motif similarity.
                - "max_external_centroid-motif_similarity_motif": The logo of the motif in the external
                    cluster contributing to the highest external centroid-motif similarity.
                - "max_external_centroid-centroid_similarity_score": The highest external centroid-centroid similarity
                    score between the cluster's centroid and centroids of other clusters.
                - "max_external_centroid-centroid_similarity_cluster": The name of the external cluster contributing to 
                    the highest centroid-centroid similarity.

        Returns:
            A MotifCompendium where each entry represents a motif cluster in the current
              MotifCompendium.

        Notes:
            Any non-supported aggregations types must be added manually to the cluster
              average MotifCompendium after it has been created.
            Turning compute_quality_stats off can save time but the quality statistics
              it generates are useful to have.
        """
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
        if self.metadata[clustering].isna().any():
            raise ValueError(f"Clustering column '{clustering}' contains NaN values.")
        # Cache cluster --> idxs dictionary
        cluster_idxs = defaultdict(list)
        for i, c in enumerate(self.metadata[clustering]):
            cluster_idxs[c].append(i)
        # Perform averaging per cluster
        clusters = sorted(cluster_idxs.keys())
        cluster_member_idxs = [np.asarray(cluster_idxs[c]) for c in clusters]
        cluster_names = [f"{clustering}#{c}" for c in clusters]
        # Select each cluster's alignment reference frame, then average within that frame
        alignment_rc_ref, alignment_h_ref = utils_motif.select_alignments(
            self.alignment_rc,
            self.alignment_h,
            cluster_member_idxs,
            similarity_matrix=self.similarity,
            weights=weights,
            reference=reference,
        )
        cluster_motif_avgs = utils_motif.average_motifs(
            self.motifs,
            alignment_rc_ref,
            alignment_h_ref,
            weights=weights,
            cluster_idxs=cluster_member_idxs,
        )
        # Aggregate metadata per cluster: each source column is ordered by cluster once, NaNs
        # removed, so that each cluster's values are a contiguous slice
        sizes = np.array([len(c_idxs) for c_idxs in cluster_member_idxs], dtype=int)
        ends = np.cumsum(sizes)
        starts = ends - sizes
        order = np.concatenate(cluster_member_idxs) if len(clusters) else np.zeros(0, dtype=int)
        for agg_dict in aggregations_dicts:
            source_sorted = self.metadata[agg_dict["source"]].iloc[order]
            notna_sorted = source_sorted.notna().to_numpy()
            source_sorted = source_sorted[notna_sorted]  # Remove NaNs (and their weights)
            notna_cumsum = np.concatenate([[0], np.cumsum(notna_sorted)])
            for k, c_idxs in enumerate(cluster_member_idxs):
                agg_c_data = source_sorted.iloc[notna_cumsum[starts[k]] : notna_cumsum[ends[k]]]
                agg_c_notna = notna_sorted[starts[k] : ends[k]]
                weights_c = None if weights is None else weights[c_idxs][agg_c_notna]
                match agg_dict["method"]:
                    case "count":
                        agg_dict["values"].append(len(agg_c_data))
                    case "unique":
                        agg_dict["values"].append(len(set(agg_c_data)))
                    case "sum":
                        agg_dict["values"].append(np.sum(agg_c_data))
                    case "average" | "avg" | "mean":
                        if len(agg_c_data) == 0 or (
                            weights_c is not None and np.sum(weights_c) == 0
                        ):
                            agg_dict["values"].append(np.nan)  # Nothing to average
                        else:
                            agg_dict["values"].append(np.average(agg_c_data, weights=weights_c))
                    case "concatenate" | "concat":
                        agg_dict["values"].append(
                            ",".join(sorted(set(x.strip()
                                for val in agg_c_data
                                for x in str(val).split(",")
                                if x.strip())))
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
            quality_df, stats_metadata, stats_motifs = self.clustering_quality(
                clustering=clustering,
                mc_avg=mc_avg,
                with_stats=True,
            )
            # Add stats into metadata: stats are indexed by cluster label, in the same sorted order
            # as mc_avg, so align by position (an index join adds a row per unmatched label)
            assert list(stats_metadata.index) == list(mc_avg.metadata["source_cluster"])
            mc_avg.metadata = pd.concat(
                [mc_avg.metadata, stats_metadata.set_axis(mc_avg.metadata.index)], axis=1
            )
            # Add logos into images (with a single cluster, the external-comparison logos are empty)
            for stats_logo in stats_motifs.columns:
                logos = stats_motifs[stats_logo].to_list()
                if not all(isinstance(logo, np.ndarray) for logo in logos):
                    continue
                mc_avg.add_logos(
                    motifs=np.stack(logos, axis=0),
                    image_name=stats_logo,
                )
        return mc_avg

    ###########################
    # VIZUALIZATION FUNCTIONS #
    ###########################
    def motif_collection_html(
        self, html_out: str, group_by: str | list, average_motif: bool = True
    ) -> None:
        """Creates an html file displaying all motifs in the current MotifCompendium.

        Produces an html file at the specified location with all motifs from the current
          MotifCompendium. Motifs are grouped by the group_by field in the metadata.
          Group averages are plotted with a green background at the top of each group.

        Args:
            html_out: The path to save the html file.
            group_by: The column in the metadata to group motifs by for visualization.
              Alternatively, an externally provided list can fulfill the same role.
            average_motif: Whether or not to show the average motif per cluster.

        Notes:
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
        motifs = (
            utils_motif.motif_8_to_4_signed(self.motifs)
            if self.motifs.shape[2] == 8
            else self.motifs
        )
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
                    motifs[i],
                    revcomp=x_rc,
                    pos=x_h,
                    name=names[i],
                )
                group_xmin_xmax[x] = (
                    min(group_xmin_xmax[x][0], x_h),
                    max(
                        group_xmin_xmax[x][1],
                        x_h + motifs.shape[1] - 1,  # bounds are inclusive
                    ),
                )
                motif_groups[x].append(motif_info_i)
            else:
                motif_info_i = utils_plotting.LogoPlottingInput(
                    motifs[i], name=names[i]
                )
                motif_groups[x] = [motif_info_i]
                group_seeds[x] = i
                group_xmin_xmax[x] = (0, motifs.shape[1] - 1)  # bounds are inclusive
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
                )
                average_motif_info.set_bounds(min_index_val, max_index_val)
                group.insert(0, average_motif_info)
        # Submit to plotting function
        utils_visualization.motif_collection_html(motif_groups, html_out)

    def summary_table_html(
        self,
        html_out: str,
        columns: None | list[str] = None,
        logo_trimming: bool | float | int = True,
        editable=False,
        column_desc_dict: dict[str, str] | None = None,
    ) -> None:
        """Creates an html file summarizing all motifs and metadata about them.

        Produces an html file at the specified location with all motifs from the current
          MotifCompendium. Each motif has one row in the summary table. Logos for the
          forward and reverse complement of each motif will be displayed in the first
          two columns. Columns from the current metadata as well as other images saved
          in the object (which can be viewed with MotifCompendium.images())
          can be displayed as columns in the summary table.

        Args:
            html_out: The path to save the html file.
            columns: The list of column names in the metadata or saved images to display
              as columns in the summary table. If None, uses all columns.
            logo_trimming: This argument is only relevant if save_images is True. A bool
              or float/int indicating how the motif should be trimmed when plotting. If
              False, the motif will not be trimmed at all. If True, the motif will be
              trimmed at the flanks with a standard threshold of 1/L. If a number is
              provided, that number must be in [0, 1], and will define the trimming
              threshold. At a value of 0, only zero positions are trimmed and at a value
              of 1, all positions would be trimmed.
            editable: Whether or not the table is editable.
            column_desc_dict: A dictionary mapping column names to descriptions. If provided,
              these descriptions will be shown as tooltips when hovering over the column headers 
              in the HTML table.

        Notes:
            It is highly suggested that this function just be run on a MotifCompendium
              of motif clusters. Consider doing
              mc.cluster_averages(cluster).summary_table_html(html_out, summary_cols).
        """
        # Check columns
        all_columns = self.metadata.columns.tolist() + self.__images.columns.tolist()
        if columns is None:
            columns = list(self.metadata.columns)
        elif not all(c in all_columns for c in columns):
            missing_columns = [c for c in columns if c not in all_columns]
            raise KeyError(f"{missing_columns} not in metadata or saved images.")
        # If forward and reverse logos aren't in __images, create and add them
        if "logo (fwd)" not in self.images():
            self.add_logos(
                self.get_standard_motif_stack(),
                "logo (fwd)",
                logo_trimming,
            )
        if "logo (rev)" not in self.images():
            self.add_logos(
                utils_motif.reverse_complement(self.get_standard_motif_stack()),
                "logo (rev)",
                logo_trimming,
            )
        # Build table
        columns = ["logo (fwd)", "logo (rev)"] + [
            c for c in columns if c not in ("logo (fwd)", "logo (rev)")
        ]
        table_columns = []
        image_column = []
        for c in columns:
            if c in self.metadata.columns:
                if c in self.__images.columns:
                    raise KeyError(
                        f"Column {c} is a column in metadata and __images. Object invalid."
                    )
                else:
                    table_columns.append(self.metadata[c])
                    image_column.append(False)
            elif c in self.__images.columns:
                table_columns.append(self.__images[c])
                image_column.append(True)
            else:
                raise KeyError(
                    f"{c} must be a column in metadata or a generated image."
                )
        table_df = pd.concat(table_columns, axis=1)
        utils_visualization.table_html(
            table=table_df, 
            image_column=image_column, 
            html_out=html_out, 
            editable=editable,
            column_desc_dict=column_desc_dict,
        )

    def update_from_summary_table(self, html_loc: str) -> None:
        """Read edited metadata back from a summary table HTML file.

        Parses the rc chunk data embedded in the HTML file and updates
        self.metadata with any changes found in non-image columns.

        To capture in-browser edits, use the "Save Edits" button in the table
        (only visible when editable=True), which downloads a new HTML file with
        the modified data embedded. Pass that downloaded file to this method.

        Args:
            html_loc: Path to the HTML file previously generated by summary_table_html.

        Raises:
            FileNotFoundError: If html_loc does not exist.
            ValueError: If no rc chunks or _META payload can be found (e.g. file
                from an older version of the tool; regenerate via summary_table_html).
        """
        import re, json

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

        meta_marker = re.search(r"const _META\s*=\s*", html_content)
        if not meta_marker:
            raise ValueError("Could not find _META in HTML file.")
        try:
            meta, _ = json.JSONDecoder().raw_decode(html_content, meta_marker.end())
        except json.JSONDecodeError as e:
            raise ValueError("Could not parse _META JSON in HTML file.") from e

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
        for col in text_cols:
            current = self.metadata[col]
            numeric = pd.api.types.is_numeric_dtype(current) and not pd.api.types.is_bool_dtype(current)
            changes = []
            for pos, row in zip(positions, rows_data):
                value = row.get(col)
                if value == exported(current.iat[pos]):
                    continue
                if value is None or (isinstance(value, str) and value.strip() == ""):
                    value = np.nan  # Cleared in the browser
                elif isinstance(value, str) and numeric:
                    try:  # A number typed into a numeric column
                        value = pd.to_numeric(value)
                    except (ValueError, TypeError):
                        pass
                changes.append((pos, value))
            if changes:
                column = current.astype(object)
                for pos, value in changes:
                    column.iat[pos] = value
                self.metadata[col] = column if current.dtype == object else column.infer_objects()

    def heatmap(
        self,
        similarity_threshold: float | None = None,
        annot: bool = False,
        label: bool = False,
        show: bool = False,
        save_loc: str | None = None,
    ) -> None:
        """Creates a heatmap of the similarity matrix.

        Produces a heatmap of the similarity matrix of this MotifCompendium with various
          formatting, display, and save options.

        Args:
            similarity_threshold: The minimum score below which no similarity values are
              shown. If None, all values are shown.
            annot: Whether or not to display the similarity score value in each cell in
              the heatmap.
            label: Whether or not to label rows and columns with motif names.
            show: Whether or not to show the heatmap with plt.show().
            save_loc: Where to save the heatmap to. If None, the heatmap is not saved.

        Notes:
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

    ######################
    # ANALYSIS FUNCTIONS #
    ######################
    def add_motif_strings(
        self,
        name: str = "motif_string",
        specificity: float = 0.7,
        importance: float | bool = True,
    ) -> None:
        """Adds a column to the metadata that is a string representation of each motif.

        Adds a column to the metadata that contains a text version of the forward and
          reverse complement of each motif in the MotifCompendium.

        Args:
            name: The name of the column to add to the metadata.
            specificity: The percentage of importance a base must have at a position to
              be included in the string.
            importance: The minimum level of importance a position must have to be
              included in the string.
        """
        unsigned_motifs = np.abs(self.get_standard_motif_stack())
        if importance is True:
            importance = 1 / unsigned_motifs.shape[1]
        motif_str_revstrs = utils_motif.motif_to_string(
            unsigned_motifs, specificity, importance
        )
        self.metadata[name] = [f"{x[0]}<br/>{x[1]}" for x in motif_str_revstrs]

    def symmetricness(self, name: str = "symmetricness") -> None:
        """Adds a column to the metadata that is the symmetricness of each motif.

        The symmetricness of a motif is its similarity with its reverse complement.

        Args:
            name: The name of the column to add to the metadata.
        """
        # Forward-only best shift of each motif against its own reverse complement, prepared
        # as compute_similarities() does. (compute_similarities() also tries reverse
        # complementing the reverse complement, i.e. the motif itself, so it always gives 1.)
        x = utils_motif.ic_scale(self.motifs) if utils_config.get_ic_scale() else self.motifs
        x = utils_motif.motif_4_to_8(x).astype(np.float64)
        x = x / np.linalg.norm(x, axis=(1, 2), keepdims=True)
        x_rc = x[:, ::-1, ::-1]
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

    def assign_label_from_motifs(
        self,
        reference_motifs: np.ndarray,
        labels: list[str],
        min_score: float,
        save_col_prefix: str = "match",
        save_all_matches: bool = False,
        max_submotifs: int = 1,
        label_unsigned: bool = True,
        save_images: bool = True,
        logo_trimming: bool | float | int | None = None,
        logo_length: int | None = None,
        utf8_images: dict | None = None,
        keep_other_rounds: bool = True,
    ) -> None:
        """
        Assign labels to motifs based on an external set of labeled motifs.

        Given an external reference set of motifs with labels, for each motif in this
          MotifCompendium, find the closest match that appears in the reference set. The
          match score and the label of the best match are saved in the metadata.
          Optionally, the logos of the matched motifs can be saved as images. These
          logos can be computed on the fly or passed in as utf8 images if they have been
          precomputed. Composite matching can be enabled by setting max_submotifs > 1,
          or max_submotifs = -1 to keep matching until no more matches are found.

        Args:
            reference_motifs: A np.ndarray motif stack of shape (M, L, 4) to compare
              against.
            labels: A list of labels for each motif in reference_motifs.
            min_score: The minimum similarity score to consider a match.
            save_all_matches: Whether to save all matches above the minimum score, or just the best match. 
              If True, all matches above the minimum score will be saved as a list.
              If False, only the best match will be saved.
            max_submotifs: The maximum number of submotifs to consider in a match. If
              max_submotifs = 1, only a single match is given to each motif. If
              max_submotifs > 1, the best match for each motif can be from a combination
              of multiple reference motifs. If max_submotifs = -1, matching is greedy:
              the best match is subtracted and the residual matched again until a round
              finds no match for any motif (at most GREEDY_MAX_SUBMOTIFS rounds). The
              first round is always kept, so the columns are those of max_submotifs = 1
              when nothing matches; later rounds compare only the motifs still matching.
              One set of columns is saved per round that found a match.
            label_unsigned: Whether or not to label indifferent of positive and negative
              signs. If True, negative motifs can be labeled by a positive reference motif.
              (i.e., indifferent to sign), by comparing the absolute value of both motifs. 
              If False, negative motifs can only labeled by a negative reference motif
              (i.e., sign matters).
            save_images: Whether or not to save the logos of the matched motifs. If
              True, the logos will appear as a saved image. If False, logos will not be
              saved as saved images.
            logo_trimming: This argument is only relevant if save_images is True. A bool
              or float/int indicating how the motif should be trimmed when plotting. If
              False, the motif will not be trimmed at all. If True, the motif will be
              trimmed at the flanks with a standard threshold of 1/L. If a number is
              provided, that number must be in [0, 1], and will define the trimming
              threshold. At a value of 0, only zero positions are trimmed and at a value
              of 1, all positions would be trimmed. If None, 0 (or False when logo_length is
              given).
            logo_length: An int indicating the length of the motifs to be trimmed to, with the
              maximum importance. If None, no trimming is done. 
            (Note: Cannot give both logo_length and logo_trimming.)
            utf8_images: A dict of utf8 images for each motif in reference_motifs, with keys
              "logo (fwd)" and "logo (rev)" for the forward and reverse complement logos.
              If saved_images is True and utf8_images is None, the logos will be generated
              on the fly using the trimming option logo_trimming. If saved_images is
              True and utf8_images is a dict of utf8 images, these images will be used
              as the logos for the matched motifs.
            save_col_prefix: The prefix to use for the saved columns. All saved columns
              and saved images generated from the labeling process will begin with
              save_col_prefix. These columns will have the structure:
              - f"{save_col_prefix}_score{i}": Similarity score
              - f"{save_col_prefix}_name{i}": Name of the matched motif
              - f"{save_col_prefix}_alignment_h{i}": Alignment of the matched motif
              - f"{save_col_prefix}_alignment_rc{i}": Whether the matched motif is reverse complemented
              - f"{save_col_prefix}_logo (fwd){i}": Forward logo of the matched motif
            keep_other_rounds: Whether to keep the columns and logos of match rounds beyond the ones this
              call saves (from an earlier call with more rounds and the same save_col_prefix). If True
              (default), they stay, e.g. to redo round 0 alone (max_submotifs = 1, another min_score) after
              a composite match; if False, they are deleted, so a rerun with fewer rounds leaves none
              behind.
        """
        # Check arguments
        if logo_trimming is None:  # Default: zero positions trimmed, unless a length is given
            logo_trimming = 0 if logo_length is None else False
        if not (
            isinstance(max_submotifs, (int, np.integer))
            and (max_submotifs >= 1 or max_submotifs == -1)
        ):
            raise ValueError(
                f"max_submotifs must be a positive integer or -1 (greedy); got {max_submotifs!r}"
            )
        greedy = max_submotifs == -1
        max_rounds = GREEDY_MAX_SUBMOTIFS if greedy else int(max_submotifs)
        if (utf8_images is not None) and not (
            (isinstance(utf8_images, dict))
            and all(key in utf8_images for key in ["logo (fwd)", "logo (rev)"])
            and len(utf8_images["logo (fwd)"]) == len(reference_motifs)
            and len(utf8_images["logo (rev)"]) == len(reference_motifs)
        ):
            raise ValueError(
                "utf8_images must be a dict with keys 'logo (fwd)' and 'logo (rev)' that contain lists of the same length as reference_motifs."
            )
        if len(labels) != len(reference_motifs):
            raise ValueError(
                f"labels must have one label per reference motif; got {len(labels)} labels for {len(reference_motifs)} motifs."
            )
        # Store as copys
        my_motifs = self.motifs.copy()
        reference_motifs = reference_motifs.copy()
        # Length dimensions: Resize motifs to match length
        max_length = max(my_motifs.shape[1], reference_motifs.shape[1])
        if my_motifs.shape[1] < max_length:
            my_pad = max_length - my_motifs.shape[1]
            my_motifs = np.pad(my_motifs, ((0, 0), (0, my_pad), (0, 0)))
        if reference_motifs.shape[1] < max_length:
            reference_pad = max_length - reference_motifs.shape[1]
            reference_motifs = np.pad(
                reference_motifs, ((0, 0), (0, reference_pad), (0, 0))
            )
        # Saved alignments are in each reference motif's own frame: reverse complementing a right-padded
        # reference moves its padding to the front, shifting it by max_length - its own length (up to its
        # last non-zero position: references come padded to their file's longest motif or the motifs'
        # length, then to max_length). The padded-frame alignments are kept for plotting and removal.
        reference_nonzero = np.any(reference_motifs != 0, axis=2)  # (M, max_length)
        reference_offsets = np.where(
            reference_nonzero.any(axis=1), np.argmax(reference_nonzero[:, ::-1], axis=1), 0
        )  # (M,) max_length - own length
        # Sign: Use absolute values
        if label_unsigned:
            my_motifs = np.abs(my_motifs)
            reference_motifs = np.abs(reference_motifs)

        # Initial: IC-scale (only once)
        reference_motifs_raw = reference_motifs
        if utils_config.get_ic_scale():
            ic_scale = True
            my_motifs = utils_motif.ic_scale(my_motifs)
            reference_motifs = utils_motif.ic_scale(reference_motifs)
            utils_config.set_ic_scale(False)  # Turn off IC scale for rest of function
        else:
            ic_scale = False
        try:
            # Initial: L2 normalize motifs (for motif-motif subtraction)
            my_motifs_norm = np.linalg.norm(my_motifs, axis=(1, 2), keepdims=True)
            my_motifs = np.divide(my_motifs, my_motifs_norm, out=np.zeros_like(my_motifs, dtype=np.result_type(my_motifs, my_motifs_norm)), where=my_motifs_norm!=0)
            reference_motifs_norm = np.linalg.norm(reference_motifs, axis=(1, 2), keepdims=True)
            reference_motifs = np.divide(reference_motifs, reference_motifs_norm, out=np.zeros_like(reference_motifs, dtype=np.result_type(reference_motifs, reference_motifs_norm)), where=reference_motifs_norm!=0)

            # Find best match, per iteration
            match_scores = []
            match_labels = []
            match_motifs = []
            match_idxs = []
            match_alignment_hs = []
            match_alignment_rcs = []
            match_mask = np.ones((my_motifs.shape[0],), dtype=bool)  # My motifs remaining for matching (N,)

            for i in range(max_rounds):
                # Greedy: stop once no motif is left to match
                if greedy and i > 0 and not match_mask.any():
                    break
                # Initialize:
                if save_all_matches:
                    match_score = [np.array([]) for _ in range(my_motifs.shape[0])]  # list of length (N,) of arrays of shape (K_n,) scores
                    match_idx = [np.array([]) for _ in range(my_motifs.shape[0])]  # list of length (N,) of arrays of shape (K_n,) indices
                    match_motif = [np.array([]) for _ in range(my_motifs.shape[0])]  # list of length (N,) of arrays of shape (K_n, L, 4) motifs
                    match_label = [[] for _ in range(my_motifs.shape[0])]  # list of length (N,) of lists of length (K_n,) of labels
                    match_alignment_h = [np.array([]) for _ in range(my_motifs.shape[0])]  # list of length (N,) of arrays of shape (K_n,) alignments
                    match_alignment_rc = [np.array([]) for _ in range(my_motifs.shape[0])]  # list of length (N,) of arrays of shape (K_n,) alignments
                else:
                    match_score = np.zeros((my_motifs.shape[0],), dtype=float)  # (N,)
                    match_idx = -np.ones((my_motifs.shape[0],), dtype=int)  # (N,)
                    match_motif = np.zeros((my_motifs.shape[0], max_length, my_motifs.shape[2]), dtype=float)  # (N, L, 4)
                    match_label = [""] * my_motifs.shape[0]  # (N,)
                    match_alignment_h = np.zeros((my_motifs.shape[0],), dtype=int)  # (N,)
                    match_alignment_rc = np.zeros((my_motifs.shape[0],), dtype=bool)  # (N,)

                # Compute similarity (L2 norm included during similarity calculation)
                if i > 0:
                    # Rounds after the first compare only the motifs still matching; the
                    # others are all-zero, which compute_similarities() would score 0 anyway
                    active = np.flatnonzero(match_mask)
                    sim_a, rc_a, h_a = utils_similarity.compute_similarities(
                        [my_motifs[active], reference_motifs], [(0, 1)]
                    )[0]
                    sim = np.zeros((my_motifs.shape[0], sim_a.shape[1]), dtype=sim_a.dtype)
                    alignment_rc = np.zeros(sim.shape, dtype=rc_a.dtype)
                    alignment_h = np.zeros(sim.shape, dtype=h_a.dtype)
                    sim[active], alignment_rc[active], alignment_h[active] = sim_a, rc_a, h_a
                else:
                    sim, alignment_rc, alignment_h = utils_similarity.compute_similarities(
                        [my_motifs, reference_motifs], [(0, 1)]
                    )[0]
                # Unscale L2 norm
                my_motifs_norm = np.linalg.norm(my_motifs, axis=(1, 2))[:, np.newaxis]
                reference_motifs_norm = np.linalg.norm(reference_motifs, axis=(1, 2))[np.newaxis, :]
                sim = sim * (
                    my_motifs_norm * reference_motifs_norm
                )  # (N, M)
                # Scale score by i
                sim *= np.sqrt(i + 1)  # (N, M)
                # Remove matches below threshold
                sim_threshold = np.where(sim >= min_score, sim, 0)  # (N, M)
                if greedy and i > 0 and not (sim_threshold > 0).any():
                    break  # Greedy: this round found nothing; do not keep it
                match_mask = match_mask & (sim_threshold > 0).any(axis=1)  # (N,)
                my_motifs[~match_mask] = 0
            
                if sim_threshold.sum() > 0:
                    # Identify best matches, all matches
                    has_match = (sim_threshold > 0).any(axis=1)  # (N,)
                    safe_idx = np.where(has_match, np.argmax(sim_threshold, axis=1), 0)  # (N,), 0 is placeholder
                    top_match_idx = np.where(has_match, safe_idx, -1)  # (N,), -1 if no match
                    top_match_score = np.max(sim_threshold, axis=1)  # (N,)
                    top_match_motif = reference_motifs_raw[safe_idx]  # (N, L, 4)
                    top_match_motif[~has_match] = 0  # zero out placeholder lookups
                    top_match_motif_scaled = reference_motifs[safe_idx]  # (N, L, 4)
                    top_match_motif_scaled[~has_match] = 0
                    top_match_label = [labels[idx] if idx >= 0 else "" for idx in top_match_idx]  # (N,)
                    top_alignment_h = alignment_h[np.arange(alignment_h.shape[0]), safe_idx]   # (N,)
                    top_alignment_rc = alignment_rc[np.arange(alignment_rc.shape[0]), safe_idx]  # (N,)

                    if save_all_matches:
                        # Return all matches above threshold per motif
                        match_idx = [
                            np.where(sim_threshold[n] > 0)[0]
                            for n in range(sim_threshold.shape[0])
                        ]  # list of length (N,) of arrays of shape (K_n,) indices
                        match_score = [
                            sim_threshold[n, match_idx[n]]
                            for n in range(sim_threshold.shape[0])
                        ]  # list of length (N,) of arrays of shape (K_n,) scores
                        match_motif = [
                            reference_motifs_raw[match_idx[n]]
                            for n in range(sim_threshold.shape[0])
                        ]  # list of length (N,) of arrays of shape (K_n, L, 4) motifs
                        match_label = [
                            [labels[idx] for idx in match_idx[n]]
                            for n in range(sim_threshold.shape[0])
                        ]  # list of length (N,) of lists of length (K_n,) of labels
                        match_alignment_h = [
                            alignment_h[n, match_idx[n]]
                            for n in range(sim_threshold.shape[0])
                        ]  # list of length (N,) of arrays of shape (K_n,) alignments
                        match_alignment_rc = [
                            alignment_rc[n, match_idx[n]]
                            for n in range(sim_threshold.shape[0])
                        ]  # list of length (N,) of arrays of shape (K_n,) alignments
                    else:
                        match_idx = top_match_idx      # (N,)
                        match_score = top_match_score  # (N,)
                        match_motif = top_match_motif  # (N, L, 4)
                        match_label = top_match_label  # (N,)
                        match_alignment_h = top_alignment_h  # (N,)
                        match_alignment_rc = top_alignment_rc  # (N,)

                    # Subtract best match component in the same (IC-scaled, if enabled) space
                    my_motifs = utils_motif.remove_motif_component(
                        my_motifs,
                        top_match_motif_scaled,
                        top_alignment_rc,
                        top_alignment_h,
                    )
            
                # Save match information
                match_idxs.append(match_idx)
                match_scores.append(match_score)
                match_motifs.append(match_motif)
                match_labels.append(match_label)
                match_alignment_hs.append(match_alignment_h)
                match_alignment_rcs.append(match_alignment_rc)
            else:
                if greedy:
                    warnings.warn(
                        f"greedy matching stopped after GREEDY_MAX_SUBMOTIFS = "
                        f"{GREEDY_MAX_SUBMOTIFS} rounds with matches still being found.",
                        RuntimeWarning,
                    )
        finally:
            # Restore IC-scale setting (also on errors)
            if ic_scale:
                utils_config.set_ic_scale(True)

        # Drop columns left by an earlier call that kept more rounds (unless keep_other_rounds: this call
        # only updates its own rounds, e.g. round 0 again after a call with more rounds)
        i = len(match_scores)
        while not keep_other_rounds and f"{save_col_prefix}_score{i}" in self.metadata.columns:
            self.delete_columns([c for c in (f"{save_col_prefix}_{x}{i}" for x in ("score", "name", "alignment_h", "alignment_rc")) if c in self.metadata.columns])
            if f"{save_col_prefix}_logo{i}" in self.images():
                self.delete_images(f"{save_col_prefix}_logo{i}")
            i += 1
        # Save match information to metadata and images (one set per round kept)
        for i in range(len(match_scores)):
            self.metadata[f"{save_col_prefix}_score{i}"] = match_scores[i]  # Save score
            self.metadata[f"{save_col_prefix}_name{i}"] = match_labels[i]  # Save label
            if save_all_matches:
                alignment_h_saved = [h + rc * reference_offsets[np.asarray(idx, dtype=int)]
                                     for h, rc, idx in zip(match_alignment_hs[i], match_alignment_rcs[i], match_idxs[i])]
            else:
                # -1 (no match: forward, h 0) picks the appended 0; so does every row when there are no
                # reference motifs at all (reference_offsets empty: a reference subset that matched no names)
                matched = np.asarray(match_idxs[i], dtype=int)
                alignment_h_saved = match_alignment_hs[i] + match_alignment_rcs[i] * np.append(reference_offsets, 0)[matched]
            self.metadata[f"{save_col_prefix}_alignment_h{i}"] = alignment_h_saved  # Save alignment
            self.metadata[f"{save_col_prefix}_alignment_rc{i}"] = match_alignment_rcs[i]  # Save reverse complement status
            # Save logos
            if save_images:
                self.__images[f"{save_col_prefix}_logo{i}"] = ""  # Initialize images
                if utf8_images is not None and not save_all_matches:
                    # Copy forward logos if provided
                    match_image = []
                    for n, idx in enumerate(match_idxs[i]):
                        if idx < 0:
                            match_image.append(None)
                        else:
                            image_key = "logo (rev)" if match_alignment_rcs[i][n] else "logo (fwd)"
                            match_image.append(utf8_images[image_key][idx])
                    self.__images[f"{save_col_prefix}_logo{i}"] = match_image
                else:
                    # Generate forward logos if not provided
                    if save_all_matches:
                        self.add_logo_stacks(
                            motifs_stack_list=match_motifs[i],
                            alignment_h_list=match_alignment_hs[i],
                            alignment_rc_list=match_alignment_rcs[i],
                            image_name=f"{save_col_prefix}_logo{i}", 
                            trim=logo_trimming,
                            length=logo_length,
                        )
                    else:
                        motifs_to_plot = match_motifs[i].copy()
                        rc_mask = np.asarray(match_alignment_rcs[i], dtype=bool)
                        if rc_mask.any():
                            motifs_to_plot[rc_mask] = utils_motif.reverse_complement(
                                motifs_to_plot[rc_mask]
                            )
                        self.add_logos(
                            motifs=motifs_to_plot,
                            image_name=f"{save_col_prefix}_logo{i}", 
                            trim=logo_trimming,
                            length=logo_length,
                        )
