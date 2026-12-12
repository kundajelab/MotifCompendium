import contextlib
import hashlib
import itertools
import math
from types import SimpleNamespace
from typing import Literal
import warnings

import logomaker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from MotifCompendium import MotifCompendium as MotifCompendiumClass
import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.loader as utils_loader
import MotifCompendium.utils.motif as utils_motif
import MotifCompendium.utils.plotting as utils_plotting
import MotifCompendium.utils.similarity as utils_similarity


class _LazyArrayModule:
    """The Bellman-Ford section's array module (cp): CuPy when it imports and sees a GPU, else NumPy.

    Chosen on first use, so that importing this module neither imports CuPy nor initializes CUDA (a process that has
    initialized CUDA cannot hand the GPU to forked workers). Attribute access is forwarded to the chosen module.
    """

    def __init__(self):
        self._module = None

    def module(self):
        """The chosen array module: cupy or numpy."""
        if self._module is None:
            try:  # GPU is optional: without CuPy or a GPU, NumPy runs the same code on the CPU
                import cupy

                if cupy.cuda.runtime.getDeviceCount() < 1:
                    raise RuntimeError("no CUDA device")
                self._module = cupy
            except (ImportError, RuntimeError):  # (CUDARuntimeError is a RuntimeError)
                self._module = np
        return self._module

    def __getattr__(self, name):
        return getattr(self.module(), name)


cp = _LazyArrayModule()


__all__ = [
    # Annotation
    "AnnotationType",
    "AnnotationMethod",
    "GREEDY_MAX_SUBMOTIFS",
    "annotate_from_compendium",
    "annotate_from_pfm_file",
    "annotate_from_labeled_motifs",
    "annotate_with_direct_motifs",
    # Bellman-Ford composites and the ZNF alignment
    "run_modified_bellman_ford_composite",
    "subunit_trim_spans",
    "ZNF_MIN_MBF_SCORE",
    "run_modified_bellman_ford_alignment",
    "compute_aligned_similarity",
    "calculate_modified_bellman_ford",
    "calculate_modified_smith_waterman_znf",
    "get_alignment_modified_bellman_ford",
    "visualize_motif",
    "visualize_motifs_n",
]


AnnotationType = Literal["single", "homocomposite", "heterocomposite", "all"]
AnnotationMethod = Literal["composite", "per_round"]

#: Safety cap on the rounds of greedy per-round annotation (method="per_round",
#: max_composite_size=-1): every round subtracts a matched component, but the round-i
#: score is scaled by sqrt(i + 1), so a shrinking residual alone does not guarantee an end
GREEDY_MAX_SUBMOTIFS = 50


def annotate_from_compendium(
    mc: MotifCompendiumClass,
    reference_mc: MotifCompendiumClass,
    reference_label_col: str = "name",
    save_col_prefix: str = "match",
    annotation_type: AnnotationType = "all",
    *,  # Keyword-only arguments
    min_match_similarity: float = 0.8,
    sufficient_match_similarity: float = 0.95,
    min_monomeric_match_score: float = 0.6,
    multi_match: int = 1,
    max_composite_size: int | None = None,
    label_unsigned: bool = True,
    save_images: bool = True,
    logo_plotting_kws: dict = {"trim": ("trim", True)},
    method: AnnotationMethod = "per_round",
    save_all_matches: bool = False,
    use_reference_logos: bool | None = None,
    keep_other_rounds: bool = True,
) -> None:
    """Annotate motifs using a reference MotifCompendium with already labeled motifs.

    Perform auto-annotation of motifs in a MotifCompendium using already labeled motifs
    in a reference MotifCompendium. The annotation is performed by finding similar motifs
    or by building similar composite motifs using motifs in the reference
    MotifCompendium. Annotation relies on motif similarity calculations and benefits from
    GPU acceleration. The provided MotifCompendium is modified in-place to add annotation
    information in new columns.

    Args:
        mc: MotifCompendium to annotate.
        reference_mc: MotifCompendium to use as reference for annotation. Must have a
          column with labels for each motif.
        reference_label_col: The column in reference_mc to use for labels.
        save_col_prefix: The prefix to use for saving annotation information in mc.
          Columns "{save_col_prefix}_motifs_{i}" and "{save_col_prefix}_similarity_{i}"
          and, if save_images is True, "{save_col_prefix}_logo_{i}" will be added for
          each multimatch i. The columns will contain the annotation name, the annotation
          similarity score, and the annotation logo, respectively. If the columns already
          exist, they will be overwritten.
        annotation_type: The type of annotation to perform. "single" will only annotate
          based on the closest single reference motif. "homocomposite" will annotate
          motifs as a homocomposite of multiple copies of the same reference motif.
          "heterocomposite" will annotate motifs as a heterocomposite of multiple motifs
          (this can include multiple copies of the same motif and may capture
          homocomposite motifs). "all" will first look to annotate motifs as single
          reference motifs and will attempt to annotate unlabeled motifs as homocomposite
          and will attempt to annotate unlabeled motifs as heterocomposite.
        min_match_similarity: The minimum similarity for a match to be considered valid.
        sufficient_match_similarity: The similarity at which a match is considered
          sufficient and no further annotation is needed. This is used in composite
          matching to determine when no further motifs need to be added to the composite
          and in "all" annotation to determine if a motif that has been annotated as a
          single/homocomposite match has been sufficiently annotated or needs further
          consideration as a homocomposite/heterocomposite match.
        min_monomeric_match_score: The minimum match score that a monomer must have to be
          able to be added to a composite: the fraction of what is left of the motif that
          the monomer explains where it matches (weighted by the monomer's importance at
          each position). A composite whose first monomer falls short is no match, and a
          composite stops growing at the first monomer that falls short.
        multi_match: The number of possible motif matches to save for each motif. If
          annotation_type is "homocomposite", each multi_match will be composed of a
          different motif. If annotation_type is "heterocomposite", each multi_match will
          have a different seed motif. If annotation_type is "all", multi_match will be
          applied at each stage and the highest similarity matches across all stages will
          be saved.
        max_composite_size: The maximum number of motifs to include in a composite motif
          (method="composite"), or the number of rounds (method="per_round"). If None
          (the default), 2 with method="composite" and 1 with method="per_round" (as
          next_version's max_submotifs=1).
        label_unsigned: Whether to label motifs in an unsigned way. If True, the absolute
          value of the motifs and reference motifs are used for annotation. This means
          that a negative motif can be annotated by a positive reference motif.
        save_images: Whether to save images of the matches in addition to the match
          labels. If True, the logos of the matches will be a saved image with the name
          "{save_col_prefix}_logo_{i}" for each multimatch i.
        logo_plotting_kws: A dictionary of keyword arguments to pass to the .add_logos()
          method that specify how motifs should be plotted. This will only be used (and
          is checked before the annotation) if save_images is True. Please refer to the
          MotifCompendium.add_logos() method for more details.
        method: "per_round" (the default; next_version's per-round labeling; columns "{save_col_prefix}_name{i}",
          "{save_col_prefix}_score{i}", "{save_col_prefix}_alignment_h{i}",
          "{save_col_prefix}_alignment_rc{i}" and the image "{save_col_prefix}_logo{i}"
          per round i) or "composite" (as described above). See
          annotate_from_labeled_motifs().
        save_all_matches: Only with method="per_round". See annotate_from_labeled_motifs().
        keep_other_rounds: Only with method="per_round". See annotate_from_labeled_motifs().
        use_reference_logos: Only with method="per_round". Whether to copy the logos of
          the matched reference motifs from reference_mc's "logo (fwd)" and "logo (rev)"
          images (in the orientation of each match) instead of plotting them. If None (the
          default), they are copied when reference_mc has both images.
    """
    # Check arguments
    if not isinstance(mc, MotifCompendiumClass):
        raise ValueError("mc must be a MotifCompendium object")
    if not isinstance(reference_mc, MotifCompendiumClass):
        raise ValueError("reference_mc must be a MotifCompendium object")
    # Extract reference motifs and reference labels
    reference_motifs = reference_mc.motifs
    reference_labels = reference_mc[reference_label_col].tolist()
    # Reference logos (per round only)
    has_logos = all(x in reference_mc.images() for x in ["logo (fwd)", "logo (rev)"])
    if use_reference_logos is None:
        use_reference_logos = method == "per_round" and save_images and has_logos
    if use_reference_logos and method != "per_round":
        raise ValueError("use_reference_logos needs method='per_round'")
    if use_reference_logos and not has_logos:
        raise ValueError("reference_mc has no 'logo (fwd)' and 'logo (rev)' images")
    reference_logos = (
        {
            "logo (fwd)": reference_mc.get_images("logo (fwd)"),
            "logo (rev)": reference_mc.get_images("logo (rev)"),
        }
        if use_reference_logos
        else None
    )
    # Annotate motifs
    annotate_from_labeled_motifs(
        mc,
        reference_motifs,
        reference_labels,
        save_col_prefix,
        annotation_type,
        min_match_similarity=min_match_similarity,
        sufficient_match_similarity=sufficient_match_similarity,
        min_monomeric_match_score=min_monomeric_match_score,
        multi_match=multi_match,
        max_composite_size=max_composite_size,
        label_unsigned=label_unsigned,
        save_images=save_images,
        logo_plotting_kws=logo_plotting_kws,
        method=method,
        save_all_matches=save_all_matches,
        reference_logos=reference_logos,
        keep_other_rounds=keep_other_rounds,
    )


def annotate_from_pfm_file(
    mc: MotifCompendiumClass,
    pfm_file: str,
    save_col_prefix: str = "match",
    annotation_type: AnnotationType = "all",
    *,  # Keyword-only arguments
    min_match_similarity: float = 0.8,
    sufficient_match_similarity: float = 0.95,
    min_monomeric_match_score: float = 0.6,
    multi_match: int = 1,
    max_composite_size: int | None = None,
    label_unsigned: bool = True,
    save_images: bool = True,
    logo_plotting_kws: dict = {"trim": ("trim", 0)},
    method: AnnotationMethod = "per_round",
    save_all_matches: bool = False,
    keep_other_rounds: bool = True,
) -> None:
    """Annotate motifs using a PFM file of reference motifs.

    Perform auto-annotation of motifs in a MotifCompendium using reference motifs
    specified in a PFM file. The annotation is performed by finding similar motifs or by
    building similar composite motifs using motifs in the PFM file. Annotation relies on
    motif similarity calculations and benefits from GPU acceleration. The provided
    MotifCompendium is modified in-place to add annotation information in new columns.

    Args:
        mc: MotifCompendium to annotate.
        pfm_file: The path to the PFM file containing reference motifs. This file must be
          in the PFM or MEME file format.
        save_col_prefix: The prefix to use for saving annotation information in mc.
          Columns "{save_col_prefix}_motifs_{i}" and "{save_col_prefix}_similarity_{i}"
          and, if save_images is True, "{save_col_prefix}_logo_{i}" will be added for
          each multimatch i. The columns will contain the annotation name, the annotation
          similarity score, and the annotation logo, respectively. If the columns already
          exist, they will be overwritten.
        annotation_type: The type of annotation to perform. "single" will only annotate
          based on the closest single reference motif. "homocomposite" will annotate
          motifs as a homocomposite of multiple copies of the same reference motif.
          "heterocomposite" will annotate motifs as a heterocomposite of multiple motifs
          (this can include multiple copies of the same motif and may capture
          homocomposite motifs). "all" will first look to annotate motifs as single
          reference motifs and will attempt to annotate unlabeled motifs as homocomposite
          and will attempt to annotate unlabeled motifs as heterocomposite.
        min_match_similarity: The minimum similarity for a match to be considered valid.
        sufficient_match_similarity: The similarity at which a match is considered
          sufficient and no further annotation is needed. This is used in composite
          matching to determine when no further motifs need to be added to the composite
          and in "all" annotation to determine if a motif that has been annotated as a
          single/homocomposite match has been sufficiently annotated or needs further
          consideration as a homocomposite/heterocomposite match.
        min_monomeric_match_score: The minimum match score that a monomer must have to be
          able to be added to a composite: the fraction of what is left of the motif that
          the monomer explains where it matches (weighted by the monomer's importance at
          each position). A composite whose first monomer falls short is no match, and a
          composite stops growing at the first monomer that falls short.
        multi_match: The number of possible motif matches to save for each motif. If
          annotation_type is "homocomposite", each multi_match will be composed of a
          different motif. If annotation_type is "heterocomposite", each multi_match will
          have a different seed motif. If annotation_type is "all", multi_match will be
          applied at each stage and the highest similarity matches across all stages will
          be saved.
        max_composite_size: The maximum number of motifs to include in a composite motif
          (method="composite"), or the number of rounds (method="per_round"). If None
          (the default), 2 with method="composite" and 1 with method="per_round" (as
          next_version's max_submotifs=1).
        label_unsigned: Whether to label motifs in an unsigned way. If True, the absolute
          value of the motifs and reference motifs are used for annotation. This means
          that a negative motif can be annotated by a positive reference motif.
        save_images: Whether to save images of the matches in addition to the match
          labels. If True, the logos of the matches will be a saved image with the name
          "{save_col_prefix}_logo_{i}" for each multimatch i.
        logo_plotting_kws: A dictionary of keyword arguments to pass to the .add_logos()
          method that specify how motifs should be plotted. This will only be used (and
          is checked before the annotation) if save_images is True. Please refer to the
          MotifCompendium.add_logos() method for more details.
        method: "per_round" (the default; next_version's per-round labeling; columns "{save_col_prefix}_name{i}",
          "{save_col_prefix}_score{i}", "{save_col_prefix}_alignment_h{i}",
          "{save_col_prefix}_alignment_rc{i}" and the image "{save_col_prefix}_logo{i}"
          per round i) or "composite" (as described above). See
          annotate_from_labeled_motifs().
        save_all_matches: Only with method="per_round". See annotate_from_labeled_motifs().
        keep_other_rounds: Only with method="per_round". See annotate_from_labeled_motifs().
    """
    # Check arguments
    if not isinstance(mc, MotifCompendiumClass):
        raise ValueError("mc must be a MotifCompendium object")
    # Extract reference motifs and reference labels, resized to the motifs' length (shorter ones
    # right-padded, longer ones cut to their most informative window); _annotate_per_round saves
    # reverse-complement alignments in each reference's own frame
    try:
        reference_motifs, reference_metadata = utils_loader.load_pfm(
            pfm_file, motif_length=mc.motifs.shape[1]
        )
    except Exception as e:
        raise ValueError(f"Error loading PFM file: {e}")
    reference_labels = reference_metadata["name"].tolist()
    # Annotate motifs
    annotate_from_labeled_motifs(
        mc,
        reference_motifs,
        reference_labels,
        save_col_prefix,
        annotation_type,
        min_match_similarity=min_match_similarity,
        sufficient_match_similarity=sufficient_match_similarity,
        min_monomeric_match_score=min_monomeric_match_score,
        multi_match=multi_match,
        max_composite_size=max_composite_size,
        label_unsigned=label_unsigned,
        save_images=save_images,
        logo_plotting_kws=logo_plotting_kws,
        method=method,
        save_all_matches=save_all_matches,
        keep_other_rounds=keep_other_rounds,
    )


def annotate_from_labeled_motifs(
    mc: MotifCompendiumClass,
    reference_motifs: np.ndarray,
    reference_labels: list[str],
    save_col_prefix: str = "match",
    annotation_type: AnnotationType = "all",
    *,  # Keyword-only arguments
    min_match_similarity: float = 0.8,
    sufficient_match_similarity: float = 0.95,
    min_monomeric_match_score: float = 0.6,
    multi_match: int = 1,
    max_composite_size: int | None = None,
    label_unsigned: bool = True,
    save_images: bool = True,
    logo_plotting_kws: dict = {"trim": ("trim", 0)},
    method: AnnotationMethod = "per_round",
    save_all_matches: bool = False,
    reference_logos: dict[str, list[str | None]] | None = None,
    keep_other_rounds: bool = True,
) -> None:
    """Annotate motifs using a labeled set of motifs.

    Perform auto-annotation of motifs in a MotifCompendium using a provided set of
    reference motifs. The annotation is performed by finding similar motifs or by
    building similar composite motifs using the reference motifs. Annotation relies on
    motif similarity calculations and benefits from GPU acceleration. The provided
    MotifCompendium is modified in-place to add annotation information in new columns.

    Args:
        mc: MotifCompendium to annotate.
        reference_motifs: A (M, L', 4) motif stack of M reference motifs used for
          annotation. The length can be different from the motifs in the provided
          MotifCompendium.
        reference_labels: A list of length M containing the labels for the reference
          motifs.
        save_col_prefix: The prefix to use for saving annotation information in mc.
          Columns "{save_col_prefix}_motifs_{i}" and "{save_col_prefix}_similarity_{i}"
          and, if save_images is True, "{save_col_prefix}_logo_{i}" will be added for
          each multimatch i. The columns will contain the annotation name, the annotation
          similarity score, and the annotation logo, respectively. If the columns already
          exist, they will be overwritten.
        annotation_type: The type of annotation to perform. "single" will only annotate
          based on the closest single reference motif. "homocomposite" will annotate
          motifs as a homocomposite of multiple copies of the same reference motif.
          "heterocomposite" will annotate motifs as a heterocomposite of multiple motifs
          (this can include multiple copies of the same motif and may capture
          homocomposite motifs). "all" will first look to annotate motifs as single
          reference motifs and will attempt to annotate unlabeled motifs as homocomposite
          and will attempt to annotate unlabeled motifs as heterocomposite.
        min_match_similarity: The minimum similarity for a match to be considered valid.
        sufficient_match_similarity: The similarity at which a match is considered
          sufficient and no further annotation is needed. This is used in composite
          matching to determine when no further motifs need to be added to the composite
          and in "all" annotation to determine if a motif that has been annotated as a
          single/homocomposite match has been sufficiently annotated or needs further
          consideration as a homocomposite/heterocomposite match.
        min_monomeric_match_score: The minimum match score that a monomer must have to be
          able to be added to a composite: the fraction of what is left of the motif that
          the monomer explains where it matches (weighted by the monomer's importance at
          each position). A composite whose first monomer falls short is no match, and a
          composite stops growing at the first monomer that falls short.
        multi_match: The number of possible motif matches to save for each motif. If
          annotation_type is "homocomposite", each multi_match will be composed of a
          different motif. If annotation_type is "heterocomposite", each multi_match will
          have a different seed motif. If annotation_type is "all", multi_match will be
          applied at each stage and the highest similarity matches across all stages will
          be saved.
        max_composite_size: The maximum number of motifs to include in a composite motif
          (method="composite"), or the number of rounds (method="per_round"). If None
          (the default), 2 with method="composite" and 1 with method="per_round" (as
          next_version's max_submotifs=1).
        label_unsigned: Whether to label motifs in an unsigned way. If True, the absolute
          value of the motifs and reference motifs are used for annotation. This means
          that a negative motif can be annotated by a positive reference motif.
        save_images: Whether to save images of the matches in addition to the match
          labels. If True, the logos of the matches will be a saved image with the name
          "{save_col_prefix}_logo_{i}" for each multimatch i.
        logo_plotting_kws: A dictionary of keyword arguments to pass to the .add_logos()
          method that specify how motifs should be plotted. This will only be used (and
          is checked before the annotation) if save_images is True. Please refer to the
          MotifCompendium.add_logos() method for more details.
        method: How to annotate. "per_round" (the default) is next_version's per-round
          labeling (its
          MotifCompendium.assign_label_from_motifs()): each round matches every motif to
          its best reference motif, saves that match and removes its component from the
          motif (clipping values of the opposite sign to the motif), for up to
          max_composite_size rounds (1 if annotation_type is "single"; -1: until a round
          finds no match, at most GREEDY_MAX_SUBMOTIFS rounds). The motifs and reference
          motifs are IC-scaled once (if IC-scaled similarity is on) and L2-normalized; the
          round-i score is sqrt(i + 1) times the dot product of what is left of the motif
          with the aligned reference motif (round 0: the similarity), and a match needs a
          score of at least min_match_similarity. A motif without a match in a round is
          not matched in later rounds. The columns "{save_col_prefix}_name{i}",
          "{save_col_prefix}_score{i}", "{save_col_prefix}_alignment_h{i}" and
          "{save_col_prefix}_alignment_rc{i}" (how the matched reference motif aligns to
          the motif, in the motif's positions; meaningful where name is not empty) and, if
          save_images is True, the image "{save_col_prefix}_logo{i}" are saved for each
          round i (see keep_other_rounds for the further rounds of an earlier call).
          sufficient_match_similarity and min_monomeric_match_score are not used,
          multi_match must be 1, and annotation_type "homocomposite" is not available.
        save_all_matches: Only with method="per_round". If True, every reference motif
          that scores at least min_match_similarity in a round is saved, as lists (in the
          order of the reference motifs) in that round's columns, and their logos are
          plotted together; what is removed is still the best match.
        reference_logos: Only with method="per_round". Precomputed logos of the reference
          motifs: a dict with keys "logo (fwd)" and "logo (rev)" holding a list of images
          (one per reference motif) each, used as the logos of the matches (in the
          orientation of each match) instead of plotting them. Not used with
          save_all_matches.
        keep_other_rounds: Only with method="per_round". Whether to keep the columns and
          logos of rounds beyond the ones this call saves, left by an earlier call with more
          rounds and the same save_col_prefix. If True (the default), they stay: a call
          writes only its own rounds (e.g. round 0 again, with another
          min_match_similarity, after a composite labeling). If False, they are deleted, so
          that a rerun with fewer rounds leaves none behind.
    """
    # Check arguments
    if not isinstance(mc, MotifCompendiumClass):
        raise ValueError("mc must be a MotifCompendium object")
    utils_motif.validate_motif_stack(reference_motifs)
    if save_images:  # Before the annotation, which can take a while
        utils_plotting.validate_logo_plotting_kws(logo_plotting_kws)
    if max_composite_size is None:
        max_composite_size = 1 if method == "per_round" else 2
    if method == "per_round":
        if annotation_type not in ("single", "heterocomposite", "all"):
            raise ValueError(
                f"Invalid annotation_type for method='per_round': {annotation_type}"
            )
        if multi_match != 1:
            raise ValueError(
                "method='per_round' saves one match per round: multi_match must be 1"
            )
        _annotate_per_round(
            mc,
            reference_motifs,
            reference_labels,
            save_col_prefix,
            min_score=min_match_similarity,
            max_rounds=1 if annotation_type == "single" else max_composite_size,
            save_all_matches=save_all_matches,
            label_unsigned=label_unsigned,
            save_images=save_images,
            logo_plotting_kws=logo_plotting_kws,
            reference_logos=reference_logos,
            keep_other_rounds=keep_other_rounds,
        )
        return
    if method != "composite":
        raise ValueError(f"Invalid method: {method}")
    if save_all_matches or reference_logos is not None or not keep_other_rounds:
        raise ValueError(
            "save_all_matches, reference_logos and keep_other_rounds=False need method='per_round'"
        )
    if max_composite_size < 1:
        raise ValueError(
            "max_composite_size must be at least 1 (-1, greedy, needs method='per_round')"
        )
    # Extract motifs
    motifs = mc.motifs
    # Resize motifs
    max_length = max(motifs.shape[1], reference_motifs.shape[1])
    motifs = utils_motif.resize_motif(motifs, max_length)
    reference_motifs = utils_motif.resize_motif(reference_motifs, max_length)
    # Annotate motifs
    match annotation_type:
        case "single":
            match_triples = _annotate_single(
                motifs,
                reference_motifs,
                reference_labels,
                min_match_similarity,
                multi_match,
                label_unsigned,
            )
        case "homocomposite" | "heterocomposite" | "all":
            annotate_composite = {
                "homocomposite": _annotate_homocomposite,
                "heterocomposite": _annotate_heterocomposite,
                "all": _annotate_all,
            }[annotation_type]
            match_triples = annotate_composite(
                motifs,
                reference_motifs,
                reference_labels,
                min_match_similarity=min_match_similarity,
                sufficient_match_similarity=sufficient_match_similarity,
                min_monomeric_match_score=min_monomeric_match_score,
                multi_match=multi_match,
                max_composite_size=max_composite_size,
                label_unsigned=label_unsigned,
            )
        case _:
            raise ValueError(f"Invalid annotation_type: {annotation_type}")
    # Save match information
    for i, (match_motifs, match_label, match_similarity) in enumerate(match_triples):
        mc[f"{save_col_prefix}_motifs_{i}"] = match_label
        mc[f"{save_col_prefix}_similarity_{i}"] = match_similarity
        if save_images:
            mc.add_logos(
                match_motifs,
                f"{save_col_prefix}_logo_{i}",
                logo_plotting_kws=logo_plotting_kws,
            )


def annotate_with_direct_motifs(
    mc: MotifCompendiumClass,
    direct_motifs: np.ndarray,
    direct_labels: list[str],
    other_motifs: np.ndarray,
    other_labels: list[str],
    save_col_prefix: str = "match",
    annotation_type: AnnotationType = "all",
    *,  # Keyword-only arguments
    min_match_similarity: float = 0.8,
    sufficient_match_similarity: float = 0.95,
    min_monomeric_match_score: float = 0.6,
    multi_match: int = 1,
    max_composite_size: int = 2,
    label_unsigned: bool = True,
    save_images: bool = True,
    logo_plotting_kws: dict = {"trim": ("trim", 0)},
):
    """Annotate motifs using a labeled set of direct motifs in addition to other motifs.

    Perform auto-annotation of motifs in a MotifCompendium using a provided set of
    reference motifs, split into direct motifs and other motifs. Direct motifs are motifs
    that every match should include some component of. Single matches will only come from
    direct motifs, homocomposite matches will only be made of direct motifs, and
    heterocomposite matches will be made of at least one direct motif but can also
    include any number of additional direct or other motifs. The annotation is performed
    by finding similar motifs or by building similar composite motifs using the reference
    motifs. Annotation relies on motif similarity calculations and benefits from GPU
    acceleration. The provided MotifCompendium is modified in-place to add annotation
    information in new columns.

    Args:
        mc: MotifCompendium to annotate.
        direct_motifs: A (M, L', 4) motif stack of M direct reference motifs used for
          annotation. The length can be different from the motifs in the provided
          MotifCompendium or in the other_motifs set.
        direct_labels: A list of length M containing the labels for the direct
          motifs.
        other_motifs: A (M', L'', 4) motif stack of M' other reference motifs used for
          annotation. The length can be different from the motifs in the provided
          MotifCompendium or in the direct_motifs set.
        other_labels: A list of length M' containing the labels for the other
          motifs.
        save_col_prefix: The prefix to use for saving annotation information in mc.
          Columns "{save_col_prefix}_motifs_{i}" and "{save_col_prefix}_similarity_{i}"
          and, if save_images is True, "{save_col_prefix}_logo_{i}" will be added for
          each multimatch i. The columns will contain the annotation name, the annotation
          similarity score, and the annotation logo, respectively. If the columns already
          exist, they will be overwritten.
        annotation_type: The type of annotation to perform. "single" will only annotate
          based on the closest single direct motif. "homocomposite" will annotate motifs
          as a homocomposite of multiple copies of the same direct motif.
          "heterocomposite" will annotate motifs as a heterocomposite of multiple motifs
          which must include at least one direct motif but can contain other direct or
          other reference motifs. "all" will first look to annotate motifs as single
          reference motifs and will attempt to annotate unlabeled motifs as homocomposite
          and will attempt to annotate unlabeled motifs as heterocomposite.
        min_match_similarity: The minimum similarity for a match to be considered valid.
        sufficient_match_similarity: The similarity at which a match is considered
          sufficient and no further annotation is needed. This is used in composite
          matching to determine when no further motifs need to be added to the composite
          and in "all" annotation to determine if a motif that has been annotated as a
          single/homocomposite match has been sufficiently annotated or needs further
          consideration as a homocomposite/heterocomposite match.
        min_monomeric_match_score: The minimum match score that a monomer must have to be
          able to be added to a composite: the fraction of what is left of the motif that
          the monomer explains where it matches (weighted by the monomer's importance at
          each position). A composite whose first monomer falls short is no match, and a
          composite stops growing at the first monomer that falls short.
        multi_match: The number of possible motif matches to save for each motif. If
          annotation_type is "homocomposite", each multi_match will be composed of a
          different direct motif. If annotation_type is "heterocomposite", each
          multi_match will have a different seed direct motif. If annotation_type is
          "all", multi_match will be applied at each stage and the highest similarity
          matches across all stages will be saved.
        max_composite_size: The maximum number of motifs to include in a composite motif.
        label_unsigned: Whether to label motifs in an unsigned way. If True, the absolute
          value of the motifs and reference motifs are used for annotation. This means
          that a negative motif can be annotated by a positive reference motif.
        save_images: Whether to save images of the matches in addition to the match
          labels. If True, the logos of the matches will be a saved image with the name
          "{save_col_prefix}_logo_{i}" for each multimatch i.
        logo_plotting_kws: A dictionary of keyword arguments to pass to the .add_logos()
          method that specify how motifs should be plotted. This will only be used (and
          is checked before the annotation) if save_images is True. Please refer to the
          MotifCompendium.add_logos() method for more details.
    """
    # Check arguments
    if not isinstance(mc, MotifCompendiumClass):
        raise ValueError("mc must be a MotifCompendium object")
    utils_motif.validate_motif_stack(direct_motifs)
    utils_motif.validate_motif_stack(other_motifs)
    if save_images:  # Before the annotation, which can take a while
        utils_plotting.validate_logo_plotting_kws(logo_plotting_kws)
    # Extract motifs
    motifs = mc.motifs
    # Resize motifs
    max_length = max(motifs.shape[1], direct_motifs.shape[1], other_motifs.shape[1])
    motifs = utils_motif.resize_motif(motifs, max_length)
    direct_motifs = utils_motif.resize_motif(direct_motifs, max_length)
    other_motifs = utils_motif.resize_motif(other_motifs, max_length)
    # Annotate motifs
    match annotation_type:
        case "single":
            match_triples = _annotate_single(
                motifs,
                direct_motifs,
                direct_labels,
                min_match_similarity,
                multi_match,
                label_unsigned,
            )
        case "homocomposite":
            match_triples = _annotate_homocomposite(
                motifs,
                direct_motifs,
                direct_labels,
                min_match_similarity=min_match_similarity,
                sufficient_match_similarity=sufficient_match_similarity,
                min_monomeric_match_score=min_monomeric_match_score,
                multi_match=multi_match,
                max_composite_size=max_composite_size,
                label_unsigned=label_unsigned,
            )
        case "heterocomposite" | "all":
            annotate_composite = {
                "heterocomposite": _annotate_heterocomposite_direct,
                "all": _annotate_all_direct,
            }[annotation_type]
            match_triples = annotate_composite(
                motifs,
                direct_motifs,
                direct_labels,
                other_motifs,
                other_labels,
                min_match_similarity=min_match_similarity,
                sufficient_match_similarity=sufficient_match_similarity,
                min_monomeric_match_score=min_monomeric_match_score,
                multi_match=multi_match,
                max_composite_size=max_composite_size,
                label_unsigned=label_unsigned,
            )
        case _:
            raise ValueError(f"Invalid annotation_type: {annotation_type}")
    # Save match information
    for i, (match_motifs, match_label, match_similarity) in enumerate(match_triples):
        mc[f"{save_col_prefix}_motifs_{i}"] = match_label
        mc[f"{save_col_prefix}_similarity_{i}"] = match_similarity
        if save_images:
            mc.add_logos(
                match_motifs,
                f"{save_col_prefix}_logo_{i}",
                logo_plotting_kws=logo_plotting_kws,
            )


#################################
# INTERNAL ANNOTATION FUNCTIONS #
#################################
def _annotate_single(
    motifs: np.ndarray,
    reference_motifs: np.ndarray,
    reference_labels: list[str],
    min_match_similarity: float,
    multi_match: int,
    label_unsigned: bool,
) -> list[tuple[np.ndarray, list[str], np.ndarray]]:
    """Annotate motifs based on similarity to single reference motifs.

    Args:
        motifs: A (N, L, 4) motif stack to annotate.
        reference_motifs: A (M, L, 4) motif stack of reference motifs.
        reference_labels: A list of M labels for each of the reference motifs.
        min_match_similarity: The minimum similarity for a match to be considered valid.
        multi_match: The number of top matches to consider.
        label_unsigned: Whether to annotate motifs in an unsigned manner.

    Returns:
        A list of tuples containing the matched motifs, their labels, and similarities.
          The length of the list is equal to multi_match. The matches are sorted by
          match similarity so that match_triples[i][2] >= match_triples[j][2] for i < j.
    """
    # Check arguments
    utils_motif.validate_motif_stack(motifs)
    utils_motif.validate_motif_stack(reference_motifs)
    if motifs.shape[1] != reference_motifs.shape[1]:
        raise ValueError("Motifs and reference motifs must have the same length")
    if len(reference_labels) != reference_motifs.shape[0]:
        raise ValueError(
            "Number of reference labels must match number of reference motifs"
        )
    # Compute similarity
    similarity, _, _ = utils_similarity.compute_similarities(
        [motifs, reference_motifs], [(0, 1)], unsigned=label_unsigned
    )[0]
    # NOTE: right now, with the way unsigned is, flipped sign motifs will have flipped sign reconstructions
    # Identify top matches
    match_idxs, match_similarity = _top_k_per_row(
        similarity, multi_match
    )  # (N, multi_match)
    # Prepare return
    match_triples = []
    for i in range(multi_match):
        # Get match i
        match_idxs_i = match_idxs[:, i]  # (N,)
        match_similarity_i = match_similarity[:, i]  # (N,)
        match_motif_i = reference_motifs[match_idxs_i]  # (N, L, 4)
        # Remove matches below min threshold
        match_mask_i = match_similarity_i >= min_match_similarity  # (N,)
        match_idxs_i[~match_mask_i] = -1
        match_similarity_i[~match_mask_i] = 0
        match_motif_i[~match_mask_i] = 0
        # Get labels
        match_label_i = [reference_labels[x] if x >= 0 else "" for x in match_idxs_i]
        # Save match triple
        match_triples.append((match_motif_i, match_label_i, match_similarity_i))
    # Return
    return match_triples


def _annotate_homocomposite(
    motifs: np.ndarray,
    reference_motifs: np.ndarray,
    reference_labels: list[str],
    min_match_similarity: float,
    sufficient_match_similarity: float,
    min_monomeric_match_score: float,
    multi_match: int,
    max_composite_size: int,
    label_unsigned: bool,
) -> list[tuple[np.ndarray, list[str], np.ndarray]]:
    """Annotate motifs based on similarity to homocomposites of reference motifs.

    Args:
        motifs: A (N, L, 4) motif stack to annotate.
        reference_motifs: A (M, L, 4) motif stack of reference motifs.
        reference_labels: A list of M labels for each of the reference motifs.
        min_match_similarity: The minimum similarity for a match to be considered valid.
        sufficient_match_similarity: The similarity threshold for a composite to be
          considered sufficient. If a composite motif reaches this similarity while
          max_composite_size has not been reached, no further motifs will be added to the
          composite. Conversely, the composite will continue to grow until it reaches
          sufficient_match_similarity or until it reaches max_composite_size, whichever
          comes first.
        min_monomeric_match_score: The minimum match score that a monomer must have to be
          able to be added to a composite (see _remove_monomer()).
        multi_match: The number of top matches to consider.
        max_composite_size: The maximum number of reference motifs to stitch together
          into a composite motif.
        label_unsigned: Whether to annotate motifs in an unsigned manner.

    Returns:
        A list of tuples containing the matched motifs, their labels, and similarities.
          The length of the list is equal to multi_match. The matches are sorted by
          match similarity so that match_triples[i][2] >= match_triples[j][2] for i < j.
    """
    _check_annotation_inputs(motifs, reference_motifs, reference_labels)
    return _annotate_composite(
        motifs,
        reference_motifs,
        reference_labels,
        None,  # Homocomposite: each composite repeats its seed monomer
        None,
        min_match_similarity=min_match_similarity,
        sufficient_match_similarity=sufficient_match_similarity,
        min_monomeric_match_score=min_monomeric_match_score,
        multi_match=multi_match,
        max_composite_size=max_composite_size,
        label_unsigned=label_unsigned,
    )


def _annotate_heterocomposite(
    motifs: np.ndarray,
    reference_motifs: np.ndarray,
    reference_labels: list[str],
    min_match_similarity: float,
    sufficient_match_similarity: float,
    min_monomeric_match_score: float,
    multi_match: int,
    max_composite_size: int,
    label_unsigned: bool,
) -> list[tuple[np.ndarray, list[str], np.ndarray]]:
    """Annotate motifs based on similarity to heterocomposites of reference motifs.

    Args:
        motifs: A (N, L, 4) motif stack to annotate.
        reference_motifs: A (M, L, 4) motif stack of reference motifs.
        reference_labels: A list of M labels for each of the reference motifs.
        min_match_similarity: The minimum similarity for a match to be considered valid.
        sufficient_match_similarity: The similarity threshold for a composite to be
          considered sufficient. If a composite motif reaches this similarity while
          max_composite_size has not been reached, no further motifs will be added to the
          composite. Conversely, the composite will continue to grow until it reaches
          sufficient_match_similarity or until it reaches max_composite_size, whichever
          comes first.
        min_monomeric_match_score: The minimum match score that a monomer must have to be
          able to be added to a composite (see _remove_monomer()).
        multi_match: The number of top matches to consider.
        max_composite_size: The maximum number of reference motifs to stitch together
          into a composite motif.
        label_unsigned: Whether to annotate motifs in an unsigned manner.

    Returns:
        A list of tuples containing the matched motifs, their labels, and similarities.
          The length of the list is equal to multi_match. The matches are sorted by
          match similarity so that match_triples[i][2] >= match_triples[j][2] for i < j.
    """
    _check_annotation_inputs(motifs, reference_motifs, reference_labels)
    return _annotate_composite(
        motifs,
        reference_motifs,
        reference_labels,
        reference_motifs,  # Heterocomposite: any reference motif can be added
        reference_labels,
        min_match_similarity=min_match_similarity,
        sufficient_match_similarity=sufficient_match_similarity,
        min_monomeric_match_score=min_monomeric_match_score,
        multi_match=multi_match,
        max_composite_size=max_composite_size,
        label_unsigned=label_unsigned,
    )


def _annotate_composite(
    motifs: np.ndarray,
    seed_motifs: np.ndarray,
    seed_labels: list[str],
    added_motifs: np.ndarray | None,
    added_labels: list[str] | None,
    *,
    min_match_similarity: float,
    sufficient_match_similarity: float,
    min_monomeric_match_score: float,
    multi_match: int,
    max_composite_size: int,
    label_unsigned: bool,
) -> list[tuple[np.ndarray, list[str], np.ndarray]]:
    """Build composite matches: a seed monomer, then monomers that explain the residual.

    For each of the multi_match best seed monomers of each motif, the seed's component is
    removed from the motif, and the monomer that best matches the residual is removed in
    turn, until the composite reaches sufficient_match_similarity or max_composite_size
    monomers. A monomer must have a match score of at least min_monomeric_match_score
    (see _remove_monomer()): a composite whose seed falls short is no match, and a
    composite stops growing at the first monomer that falls short (which is not added).

    Args:
        motifs: A (N, L, 4) motif stack to annotate.
        seed_motifs: A (M, L, 4) motif stack of the monomers that composites start from.
        seed_labels: A list of M labels for each of the seed monomers.
        added_motifs: A (M', L, 4) motif stack of the monomers that can be added to a
          composite after its seed. If None, each composite repeats its seed
          (homocomposite).
        added_labels: A list of M' labels for each of added_motifs (None if added_motifs
          is None).
        min_match_similarity, sufficient_match_similarity, min_monomeric_match_score,
          multi_match, max_composite_size, label_unsigned: As in
          _annotate_heterocomposite().

    Returns:
        A list of multi_match tuples containing the matched motifs (reconstructions),
          their labels, and similarities, sorted by similarity across tuples.
    """
    # Identify first round monomers
    N = motifs.shape[0]
    similarity, alignment_rc, alignment_h = utils_similarity.compute_similarities(
        [motifs, seed_motifs], [(0, 1)], unsigned=label_unsigned
    )[0]
    match_idxs, _ = _top_k_per_row(similarity, multi_match)  # (N, multi_match)
    # Prepare outputs
    match_triples = []
    # Go through seed monomers
    for i in range(multi_match):
        seed_idxs_i = match_idxs[:, i]  # Seed monomer index for each motif
        seeds_i = seed_motifs[seed_idxs_i].copy()  # Seed monomer for each motif
        seed_labels_i = [seed_labels[x] for x in seed_idxs_i]
        labels_i = list(seed_labels_i)  # Composite label for each motif
        considering = np.arange(N)  # All matches that have not reached sufficiency
        residual, reconstruction, good_seed = _remove_monomer(
            motifs,
            seeds_i,
            alignment_rc[considering, seed_idxs_i],
            alignment_h[considering, seed_idxs_i],
            min_monomeric_match_score,
        )  # Residuals + reconstructions will be used for future iterations
        # A composite whose seed is not a good match is no match
        considering = considering[good_seed]
        residual = residual[good_seed]
        monomers_i = seeds_i[
            good_seed
        ]  # Homocomposite: the monomer each composite repeats
        # Go through composite iterations
        for j in range(1, max_composite_size):
            if len(considering) == 0:
                break
            # Keep matching for motifs that have not yet reached sufficient similarity
            considering_reconstruction_similarities = (
                utils_similarity.compute_similarity_prealigned(
                    motifs[considering].copy(),
                    reconstruction[considering].copy(),
                    unsigned=label_unsigned,
                )
            )
            not_sufficient = (
                considering_reconstruction_similarities < sufficient_match_similarity
            )
            considering = considering[not_sufficient]
            if len(considering) == 0:
                break
            residual = residual[not_sufficient].copy()
            monomers_i = monomers_i[not_sufficient].copy()
            # Next monomer for each motif
            if added_motifs is None:  # Its seed, aligned to the residual
                _, alignment_rc_i_j, alignment_h_i_j = (
                    utils_similarity.compute_similarities(
                        [residual, monomers_i], [(0, 1)], unsigned=label_unsigned
                    )[0]
                )
                alignment_rc_i_j = np.diag(alignment_rc_i_j)
                alignment_h_i_j = np.diag(alignment_h_i_j)
                monomers_i_j = monomers_i
                labels_i_j = [seed_labels_i[x] for x in considering]
            else:  # The best match to the residual
                similarity_i_j, alignment_rc_i_j, alignment_h_i_j = (
                    utils_similarity.compute_similarities(
                        [residual, added_motifs], [(0, 1)], unsigned=label_unsigned
                    )[0]
                )
                monomer_idxs_i_j = np.argmax(similarity_i_j, axis=1)
                monomers_i_j = added_motifs[monomer_idxs_i_j].copy()
                labels_i_j = [added_labels[x] for x in monomer_idxs_i_j]
                alignment_rc_i_j = alignment_rc_i_j[
                    np.arange(len(considering)), monomer_idxs_i_j
                ]
                alignment_h_i_j = alignment_h_i_j[
                    np.arange(len(considering)), monomer_idxs_i_j
                ]
            # Get residual + reconstruction for this iteration
            residual, reconstruction_j, good_monomer = _remove_monomer(
                residual,
                monomers_i_j,
                alignment_rc_i_j,
                alignment_h_i_j,
                min_monomeric_match_score,
            )
            reconstruction[
                considering
            ] += reconstruction_j  # Update reconstruction to include this iteration's monomer
            for idx, x in enumerate(considering):
                if good_monomer[idx]:
                    labels_i[x] += f" + {labels_i_j[idx]}"  # Update label
            # A composite stops growing at a monomer that is not a good match
            considering = considering[good_monomer]
            residual = residual[good_monomer]
            monomers_i = monomers_i[good_monomer]
        # Check final similarity meets min threshold
        final_similarity = np.zeros(N)
        if good_seed.any():
            final_similarity[good_seed] = (
                utils_similarity.compute_similarity_prealigned(
                    motifs[good_seed].copy(),
                    reconstruction[good_seed].copy(),
                    unsigned=label_unsigned,
                )
            )
        match_mask_i = good_seed & (final_similarity >= min_match_similarity)
        labels_i = [labels_i[x] if match_mask_i[x] else "" for x in range(N)]
        reconstruction[~match_mask_i] = 0
        final_similarity[~match_mask_i] = 0
        # Save match triple
        match_triples.append((reconstruction, labels_i, final_similarity))
    # Re-sort match_triples by similarity, across iterations
    match_triples_sorted = _sort_across_tuples(match_triples)
    # Return
    return match_triples_sorted


def _annotate_all(
    motifs: np.ndarray,
    reference_motifs: np.ndarray,
    reference_labels: list[str],
    min_match_similarity: float,
    sufficient_match_similarity: float,
    min_monomeric_match_score: float,
    multi_match: int,
    max_composite_size: int,
    label_unsigned: bool,
) -> list[tuple[np.ndarray, list[str], np.ndarray]]:
    """Annotate motifs with single motifs, homocomposites, or heterocomposites.

    Args:
        motifs: A (N, L, 4) motif stack to annotate.
        reference_motifs: A (M, L, 4) motif stack of reference motifs.
        reference_labels: A list of M labels for each of the reference motifs.
        min_match_similarity: The minimum similarity for a match to be considered valid.
        sufficient_match_similarity: The similarity threshold for a composite to be
          considered sufficient. If a composite motif reaches this similarity while
          max_composite_size has not been reached, no further motifs will be added to the
          composite. Conversely, the composite will continue to grow until it reaches
          sufficient_match_similarity or until it reaches max_composite_size, whichever
          comes first.
        min_monomeric_match_score: The minimum match score that a monomer must have to be
          able to be added to a composite (see _remove_monomer()).
        multi_match: The number of top matches to consider.
        max_composite_size: The maximum number of reference motifs to stitch together
          into a composite motif.
        label_unsigned: Whether to annotate motifs in an unsigned manner.

    Returns:
        A list of tuples containing the matched motifs, their labels, and similarities.
          The length of the list is equal to multi_match. The matches are sorted by
          match similarity so that match_triples[i][2] >= match_triples[j][2] for i < j.
    """
    # Check arguments
    utils_motif.validate_motif_stack(motifs)
    utils_motif.validate_motif_stack(reference_motifs)
    if motifs.shape[1] != reference_motifs.shape[1]:
        raise ValueError("Motifs and reference motifs must have the same length")
    if len(reference_labels) != reference_motifs.shape[0]:
        raise ValueError(
            "Number of reference labels must match number of reference motifs"
        )
    # Single annotation
    N = motifs.shape[0]
    motif_shape = motifs[0].shape
    single_match_triples = _annotate_single(
        motifs,
        reference_motifs,
        reference_labels,
        min_match_similarity=min_match_similarity,
        multi_match=multi_match,
        label_unsigned=label_unsigned,
    )  # Check which ones meet sufficiency
    sufficient_matches = (
        single_match_triples[0][2] >= sufficient_match_similarity
    )  # only need to check 0 because already sorted
    considering_idxs = np.arange(N)[~sufficient_matches]
    motifs_to_annotate = motifs[~sufficient_matches].copy()
    # Homocomposite annotation
    homocomposite_match_triples_expanded = []
    if len(considering_idxs) > 0:
        homocomposite_match_triples = _annotate_homocomposite(
            motifs_to_annotate,
            reference_motifs,
            reference_labels,
            min_match_similarity=min_match_similarity,
            sufficient_match_similarity=sufficient_match_similarity,
            min_monomeric_match_score=min_monomeric_match_score,
            multi_match=multi_match,
            max_composite_size=max_composite_size,
            label_unsigned=label_unsigned,
        )
        # Expand triples to full motif sets
        homocomposite_match_triples_expanded_split = []
        considering_idxs_reverse_map = {idx: i for i, idx in enumerate(considering_idxs)}
        for i in range(N):
            # TODO: SEARCH SORTED
            if i in considering_idxs_reverse_map:
                idx = considering_idxs_reverse_map[i]
                homocomposite_match_triples_expanded_split.append(
                    [
                        (
                            homocomposite_match_triples[k][0][idx],
                            homocomposite_match_triples[k][1][idx],
                            homocomposite_match_triples[k][2][idx],
                        )
                        for k in range(len(homocomposite_match_triples))
                    ]
                )
            else:
                homocomposite_match_triples_expanded_split.append(
                    [
                        (np.zeros(motif_shape), "", 0)
                        for k in range(len(homocomposite_match_triples))
                    ]
                )
        homocomposite_match_triples_expanded = [
            (
                np.stack(
                    [homocomposite_match_triples_expanded_split[i][k][0] for i in range(N)]
                ),
                [homocomposite_match_triples_expanded_split[i][k][1] for i in range(N)],
                np.array(
                    [homocomposite_match_triples_expanded_split[i][k][2] for i in range(N)]
                ),
            )
            for k in range(len(homocomposite_match_triples))
        ]
        # Check which ones meet sufficiency
        sufficient_matches = (
            homocomposite_match_triples[0][2] >= sufficient_match_similarity
        )  # only need to check 0 because already sorted
        considering_idxs = considering_idxs[~sufficient_matches]
        motifs_to_annotate = motifs_to_annotate[~sufficient_matches].copy()
    # Heterocomposite annotation
    heterocomposite_match_triples_expanded = []
    if len(considering_idxs) > 0:
        heterocomposite_match_triples = _annotate_heterocomposite(
            motifs_to_annotate,
            reference_motifs,
            reference_labels,
            min_match_similarity=min_match_similarity,
            sufficient_match_similarity=sufficient_match_similarity,
            min_monomeric_match_score=min_monomeric_match_score,
            multi_match=multi_match,
            max_composite_size=max_composite_size,
            label_unsigned=label_unsigned,
        )
        # Expand triples to full motif sets
        heterocomposite_match_triples_expanded_split = []
        considering_idxs_reverse_map = {idx: i for i, idx in enumerate(considering_idxs)}
        for i in range(N):
            if i in considering_idxs_reverse_map:
                idx = considering_idxs_reverse_map[i]
                heterocomposite_match_triples_expanded_split.append(
                    [
                        (
                            heterocomposite_match_triples[k][0][idx],
                            heterocomposite_match_triples[k][1][idx],
                            heterocomposite_match_triples[k][2][idx],
                        )
                        for k in range(len(heterocomposite_match_triples))
                    ]
                )
            else:
                heterocomposite_match_triples_expanded_split.append(
                    [
                        (np.zeros(motif_shape), "", 0)
                        for k in range(len(heterocomposite_match_triples))
                    ]
                )
        heterocomposite_match_triples_expanded = [
            (
                np.stack(
                    [
                        heterocomposite_match_triples_expanded_split[i][k][0]
                        for i in range(N)
                    ]
                ),
                [heterocomposite_match_triples_expanded_split[i][k][1] for i in range(N)],
                np.array(
                    [
                        heterocomposite_match_triples_expanded_split[i][k][2]
                        for i in range(N)
                    ]
                ),
            )
            for k in range(len(heterocomposite_match_triples))
        ]
    # Combine all triples
    all_triples = (
        single_match_triples
        + homocomposite_match_triples_expanded
        + heterocomposite_match_triples_expanded
    )
    # Re-sort match_triples by similarity, across iterations
    all_triples_sorted = _sort_across_tuples(all_triples)
    # Return top multi_match triples
    return all_triples_sorted[:multi_match]


def _annotate_heterocomposite_direct(
    motifs: np.ndarray,
    direct_motifs: np.ndarray,
    direct_labels: list[str],
    other_motifs: np.ndarray,
    other_labels: list[str],
    min_match_similarity: float,
    sufficient_match_similarity: float,
    min_monomeric_match_score: float,
    multi_match: int,
    max_composite_size: int,
    label_unsigned: bool,
) -> list[tuple[np.ndarray, list[str], np.ndarray]]:
    """Annotate motifs as heterocompsites with at least one direct motif.

    Args:
        motifs: A (N, L, 4) motif stack to annotate.
        direct_motifs: A (M, L, 4) motif stack of direct motifs.
        direct_labels: A list of M labels for each of the direct motifs.
        other_motifs: A (M', L, 4) motif stack of other reference motifs.
        other_labels: A list of M' labels for each of the other reference motifs.
        min_match_similarity: The minimum similarity for a match to be considered valid.
        sufficient_match_similarity: The similarity threshold for a composite to be
          considered sufficient. If a composite motif reaches this similarity while
          max_composite_size has not been reached, no further motifs will be added to the
          composite. Conversely, the composite will continue to grow until it reaches
          sufficient_match_similarity or until it reaches max_composite_size, whichever
          comes first.
        min_monomeric_match_score: The minimum match score that a monomer must have to be
          able to be added to a composite (see _remove_monomer()).
        multi_match: The number of top matches to consider.
        max_composite_size: The maximum number of reference motifs to stitch together
          into a composite motif.
        label_unsigned: Whether to annotate motifs in an unsigned manner.

    Returns:
        A list of tuples containing the matched motifs, their labels, and similarities.
          The length of the list is equal to multi_match. The matches are sorted by
          match similarity so that match_triples[i][2] >= match_triples[j][2] for i < j.
    """
    _check_annotation_inputs(motifs, direct_motifs, direct_labels)
    _check_annotation_inputs(motifs, other_motifs, other_labels)
    return _annotate_composite(
        motifs,
        direct_motifs,  # Seeded with a direct motif
        direct_labels,
        np.concatenate([direct_motifs, other_motifs], axis=0),  # Then any motif
        direct_labels + other_labels,
        min_match_similarity=min_match_similarity,
        sufficient_match_similarity=sufficient_match_similarity,
        min_monomeric_match_score=min_monomeric_match_score,
        multi_match=multi_match,
        max_composite_size=max_composite_size,
        label_unsigned=label_unsigned,
    )


def _annotate_all_direct(
    motifs: np.ndarray,
    direct_motifs: np.ndarray,
    direct_labels: list[str],
    other_motifs: np.ndarray,
    other_labels: list[str],
    min_match_similarity: float,
    sufficient_match_similarity: float,
    min_monomeric_match_score: float,
    multi_match: int,
    max_composite_size: int,
    label_unsigned: bool,
) -> list[tuple[np.ndarray, list[str], np.ndarray]]:
    """Annotate motifs with single/homocomposites/heterocomposites with direct motifs.

    Args:
        motifs: A (N, L, 4) motif stack to annotate.
        direct_motifs: A (M, L, 4) motif stack of direct motifs.
        direct_labels: A list of M labels for each of the direct motifs.
        other_motifs: A (M', L, 4) motif stack of other reference motifs.
        other_labels: A list of M' labels for each of the other reference motifs.
        min_match_similarity: The minimum similarity for a match to be considered valid.
        sufficient_match_similarity: The similarity threshold for a composite to be
          considered sufficient. If a composite motif reaches this similarity while
          max_composite_size has not been reached, no further motifs will be added to the
          composite. Conversely, the composite will continue to grow until it reaches
          sufficient_match_similarity or until it reaches max_composite_size, whichever
          comes first.
        min_monomeric_match_score: The minimum match score that a monomer must have to be
          able to be added to a composite (see _remove_monomer()).
        multi_match: The number of top matches to consider.
        max_composite_size: The maximum number of reference motifs to stitch together
          into a composite motif.
        label_unsigned: Whether to annotate motifs in an unsigned manner.

    Returns:
        A list of tuples containing the matched motifs, their labels, and similarities.
          The length of the list is equal to multi_match. The matches are sorted by
          match similarity so that match_triples[i][2] >= match_triples[j][2] for i < j.
    """
    # Check arguments
    utils_motif.validate_motif_stack(motifs)
    utils_motif.validate_motif_stack(direct_motifs)
    if motifs.shape[1] != direct_motifs.shape[1]:
        raise ValueError("Motifs and reference motifs must have the same length")
    if len(direct_labels) != direct_motifs.shape[0]:
        raise ValueError(
            "Number of reference labels must match number of reference motifs"
        )
    utils_motif.validate_motif_stack(other_motifs)
    if motifs.shape[1] != other_motifs.shape[1]:
        raise ValueError("Motifs and reference motifs must have the same length")
    if len(other_labels) != other_motifs.shape[0]:
        raise ValueError(
            "Number of reference labels must match number of reference motifs"
        )
    # Single annotation
    N = motifs.shape[0]
    motif_shape = motifs[0].shape
    single_match_triples = _annotate_single(
        motifs,
        direct_motifs,
        direct_labels,
        min_match_similarity=min_match_similarity,
        multi_match=multi_match,
        label_unsigned=label_unsigned,
    )
    # Check which ones meet sufficiency
    sufficient_matches = (
        single_match_triples[0][2] >= sufficient_match_similarity
    )  # only need to check 0 because already sorted
    considering_idxs = np.arange(N)[~sufficient_matches]
    motifs_to_annotate = motifs[~sufficient_matches].copy()
    # Homocomposite annotation
    homocomposite_match_triples_expanded = []
    if len(considering_idxs) > 0:
        homocomposite_match_triples = _annotate_homocomposite(
            motifs_to_annotate,
            direct_motifs,
            direct_labels,
            min_match_similarity=min_match_similarity,
            sufficient_match_similarity=sufficient_match_similarity,
            min_monomeric_match_score=min_monomeric_match_score,
            multi_match=multi_match,
            max_composite_size=max_composite_size,
            label_unsigned=label_unsigned,
        )
        # Expand triples to full motif sets
        homocomposite_match_triples_expanded_split = []
        considering_idxs_reverse_map = {idx: i for i, idx in enumerate(considering_idxs)}
        for i in range(N):
            # TODO: SEARCH SORTED
            if i in considering_idxs_reverse_map:
                idx = considering_idxs_reverse_map[i]
                homocomposite_match_triples_expanded_split.append(
                    [
                        (
                            homocomposite_match_triples[k][0][idx],
                            homocomposite_match_triples[k][1][idx],
                            homocomposite_match_triples[k][2][idx],
                        )
                        for k in range(len(homocomposite_match_triples))
                    ]
                )
            else:
                homocomposite_match_triples_expanded_split.append(
                    [
                        (np.zeros(motif_shape), "", 0)
                        for k in range(len(homocomposite_match_triples))
                    ]
                )
        homocomposite_match_triples_expanded = [
            (
                np.stack(
                    [homocomposite_match_triples_expanded_split[i][k][0] for i in range(N)]
                ),
                [homocomposite_match_triples_expanded_split[i][k][1] for i in range(N)],
                np.array(
                    [homocomposite_match_triples_expanded_split[i][k][2] for i in range(N)]
                ),
            )
            for k in range(len(homocomposite_match_triples))
        ]
        # Check which ones meet sufficiency
        sufficient_matches = (
            homocomposite_match_triples[0][2] >= sufficient_match_similarity
        )  # only need to check 0 because already sorted
        considering_idxs = considering_idxs[~sufficient_matches]
        motifs_to_annotate = motifs_to_annotate[~sufficient_matches].copy()
    # Heterocomposite annotation
    heterocomposite_match_triples_expanded = []
    if len(considering_idxs) > 0:
        heterocomposite_match_triples = _annotate_heterocomposite_direct(
            motifs_to_annotate,
            direct_motifs,
            direct_labels,
            other_motifs,
            other_labels,
            min_match_similarity=min_match_similarity,
            sufficient_match_similarity=sufficient_match_similarity,
            min_monomeric_match_score=min_monomeric_match_score,
            multi_match=multi_match,
            max_composite_size=max_composite_size,
            label_unsigned=label_unsigned,
        )
        # Expand triples to full motif sets
        heterocomposite_match_triples_expanded_split = []
        considering_idxs_reverse_map = {idx: i for i, idx in enumerate(considering_idxs)}
        for i in range(N):
            if i in considering_idxs_reverse_map:
                idx = considering_idxs_reverse_map[i]
                heterocomposite_match_triples_expanded_split.append(
                    [
                        (
                            heterocomposite_match_triples[k][0][idx],
                            heterocomposite_match_triples[k][1][idx],
                            heterocomposite_match_triples[k][2][idx],
                        )
                        for k in range(len(heterocomposite_match_triples))
                    ]
                )
            else:
                heterocomposite_match_triples_expanded_split.append(
                    [
                        (np.zeros(motif_shape), "", 0)
                        for k in range(len(heterocomposite_match_triples))
                    ]
                )
        heterocomposite_match_triples_expanded = [
            (
                np.stack(
                    [
                        heterocomposite_match_triples_expanded_split[i][k][0]
                        for i in range(N)
                    ]
                ),
                [heterocomposite_match_triples_expanded_split[i][k][1] for i in range(N)],
                np.array(
                    [
                        heterocomposite_match_triples_expanded_split[i][k][2]
                        for i in range(N)
                    ]
                ),
            )
            for k in range(len(heterocomposite_match_triples))
        ]
    # Combine all triples
    all_triples = (
        single_match_triples
        + homocomposite_match_triples_expanded
        + heterocomposite_match_triples_expanded
    )
    # Re-sort match_triples by similarity, across iterations
    all_triples_sorted = _sort_across_tuples(all_triples)
    # Return top multi_match triples
    return all_triples_sorted[:multi_match]


########################
# PER-ROUND ANNOTATION #
########################
def _annotate_per_round(
    mc: MotifCompendiumClass,
    reference_motifs: np.ndarray,
    reference_labels: list[str],
    save_col_prefix: str,
    min_score: float,
    max_rounds: int,
    save_all_matches: bool,
    label_unsigned: bool,
    save_images: bool,
    logo_plotting_kws: dict,
    reference_logos: dict | None,
    keep_other_rounds: bool = True,
) -> None:
    """Per-round labeling (next_version's MotifCompendium.assign_label_from_motifs).

    Each round matches every motif still matching to its best reference motif, saves the
    match and removes its component from the motif (clipped to the motif's sign). Scores:
    the motifs and reference motifs are IC-scaled once (if IC-scaled similarity is on) and
    L2-normalized, and the round-i score is sqrt(i + 1) times the residual's dot product with
    the aligned reference (round 0: the similarity). A match needs a score of at least
    min_score; a motif without one is not matched in later rounds. max_rounds = -1 is
    greedy: rounds continue until one finds no match (round 0 is always kept), at most
    GREEDY_MAX_SUBMOTIFS rounds. See annotate_from_labeled_motifs() for the columns saved.

    Args:
        mc: MotifCompendium to annotate (modified in place).
        reference_motifs: A (M, L', 4) motif stack of reference motifs.
        reference_labels: A list of M labels for the reference motifs.
        save_col_prefix: The prefix of the saved columns and images.
        min_score: The minimum score of a match.
        max_rounds: The number of rounds (a positive int), or -1 (greedy).
        save_all_matches: Save every match above min_score of each round, as lists.
        label_unsigned: Whether to compare the absolute values of the motifs.
        save_images: Whether to save the logos of the matches.
        logo_plotting_kws: How logos are plotted (as MotifCompendium.add_logos()).
        reference_logos: None, or a dict with keys "logo (fwd)" and "logo (rev)" of lists of
          M images, used as the logos of the matches (not with save_all_matches).
        keep_other_rounds: Whether to keep the columns and logos of rounds beyond the ones
          this call saves (from an earlier call with more rounds and the same prefix).
    """
    # Check arguments
    if not (
        isinstance(max_rounds, (int, np.integer))
        and not isinstance(max_rounds, (bool, np.bool_))
        and (max_rounds >= 1 or max_rounds == -1)
    ):
        raise ValueError(
            f"The number of rounds (max_composite_size) must be a positive integer or -1 (greedy); got {max_rounds!r}"
        )
    greedy = max_rounds == -1
    max_rounds = GREEDY_MAX_SUBMOTIFS if greedy else int(max_rounds)
    if (reference_logos is not None) and not (
        isinstance(reference_logos, dict)
        and all(key in reference_logos for key in ["logo (fwd)", "logo (rev)"])
        and len(reference_logos["logo (fwd)"]) == len(reference_motifs)
        and len(reference_logos["logo (rev)"]) == len(reference_motifs)
    ):
        raise ValueError(
            "reference_logos must be a dict with keys 'logo (fwd)' and 'logo (rev)' that contain lists of the same length as reference_motifs."
        )
    if len(reference_labels) != len(reference_motifs):
        raise ValueError(
            f"There must be one label per reference motif; got {len(reference_labels)} labels for {len(reference_motifs)} motifs."
        )
    # Store as copies
    my_motifs = mc.motifs.copy()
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
    if utils_config.get_ic_scaled_similarity():
        ic_scale = True
        my_motifs = utils_motif.ic_scale(my_motifs)
        reference_motifs = utils_motif.ic_scale(reference_motifs)
        utils_config.set_ic_scaled_similarity(
            False
        )  # Turn off IC scale for rest of function
    else:
        ic_scale = False
    try:
        # Initial: L2 normalize motifs (for motif-motif subtraction)
        my_motifs_norm = np.linalg.norm(my_motifs, axis=(1, 2), keepdims=True)
        my_motifs = np.divide(
            my_motifs,
            my_motifs_norm,
            out=np.zeros_like(
                my_motifs, dtype=np.result_type(my_motifs, my_motifs_norm)
            ),
            where=my_motifs_norm != 0,
        )
        reference_motifs_norm = np.linalg.norm(
            reference_motifs, axis=(1, 2), keepdims=True
        )
        reference_motifs = np.divide(
            reference_motifs,
            reference_motifs_norm,
            out=np.zeros_like(
                reference_motifs,
                dtype=np.result_type(reference_motifs, reference_motifs_norm),
            ),
            where=reference_motifs_norm != 0,
        )

        # Find best match, per iteration
        match_scores = []
        match_labels = []
        match_motifs = []
        match_idxs = []
        match_alignment_hs = []
        match_alignment_rcs = []
        match_mask = np.ones(
            (my_motifs.shape[0],), dtype=bool
        )  # My motifs remaining for matching (N,)

        for i in range(max_rounds):
            # Greedy: stop once no motif is left to match
            if greedy and i > 0 and not match_mask.any():
                break
            # Initialize:
            if save_all_matches:
                match_score = [
                    np.array([]) for _ in range(my_motifs.shape[0])
                ]  # list of length (N,) of arrays of shape (K_n,) scores
                match_idx = [
                    np.array([]) for _ in range(my_motifs.shape[0])
                ]  # list of length (N,) of arrays of shape (K_n,) indices
                match_motif = [
                    np.array([]) for _ in range(my_motifs.shape[0])
                ]  # list of length (N,) of arrays of shape (K_n, L, 4) motifs
                match_label = [
                    [] for _ in range(my_motifs.shape[0])
                ]  # list of length (N,) of lists of length (K_n,) of labels
                match_alignment_h = [
                    np.array([]) for _ in range(my_motifs.shape[0])
                ]  # list of length (N,) of arrays of shape (K_n,) alignments
                match_alignment_rc = [
                    np.array([]) for _ in range(my_motifs.shape[0])
                ]  # list of length (N,) of arrays of shape (K_n,) alignments
            else:
                match_score = np.zeros((my_motifs.shape[0],), dtype=float)  # (N,)
                match_idx = -np.ones((my_motifs.shape[0],), dtype=int)  # (N,)
                match_motif = np.zeros(
                    (my_motifs.shape[0], max_length, my_motifs.shape[2]), dtype=float
                )  # (N, L, 4)
                match_label = [""] * my_motifs.shape[0]  # (N,)
                match_alignment_h = np.zeros((my_motifs.shape[0],), dtype=int)  # (N,)
                match_alignment_rc = np.zeros((my_motifs.shape[0],), dtype=bool)  # (N,)

            # Compute similarity (L2 norm included during similarity calculation). Only the
            # motifs still matching that are not all zero are compared: the others score 0
            # (similarity 0, alignment 0 and forward, as compute_similarities() scores an
            # all-zero motif), and an exactly explained motif leaves an all-zero residual
            active = np.flatnonzero(match_mask & np.any(my_motifs != 0, axis=(1, 2)))
            if len(active) == my_motifs.shape[0]:
                sim, alignment_rc, alignment_h = utils_similarity.compute_similarities(
                    [my_motifs, reference_motifs], [(0, 1)]
                )[0]
            elif len(active) > 0:
                sim_a, rc_a, h_a = utils_similarity.compute_similarities(
                    [my_motifs[active], reference_motifs], [(0, 1)]
                )[0]
                sim = np.zeros((my_motifs.shape[0], sim_a.shape[1]), dtype=sim_a.dtype)
                alignment_rc = np.zeros(sim.shape, dtype=rc_a.dtype)
                alignment_h = np.zeros(sim.shape, dtype=h_a.dtype)
                sim[active], alignment_rc[active], alignment_h[active] = (
                    sim_a,
                    rc_a,
                    h_a,
                )
            else:  # Nothing to compare: no match this round
                sim = np.zeros((my_motifs.shape[0], reference_motifs.shape[0]))
                alignment_rc = np.zeros(sim.shape, dtype=bool)
                alignment_h = np.zeros(sim.shape, dtype=int)
            # Unscale L2 norm
            my_motifs_norm = np.linalg.norm(my_motifs, axis=(1, 2))[:, np.newaxis]
            reference_motifs_norm = np.linalg.norm(reference_motifs, axis=(1, 2))[
                np.newaxis, :
            ]
            sim = sim * (my_motifs_norm * reference_motifs_norm)  # (N, M)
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
                safe_idx = np.where(
                    has_match, np.argmax(sim_threshold, axis=1), 0
                )  # (N,), 0 is placeholder
                top_match_idx = np.where(
                    has_match, safe_idx, -1
                )  # (N,), -1 if no match
                top_match_score = np.max(sim_threshold, axis=1)  # (N,)
                top_match_motif = reference_motifs_raw[safe_idx]  # (N, L, 4)
                top_match_motif[~has_match] = 0  # zero out placeholder lookups
                top_match_motif_scaled = reference_motifs[safe_idx]  # (N, L, 4)
                top_match_motif_scaled[~has_match] = 0
                top_match_label = [
                    reference_labels[idx] if idx >= 0 else "" for idx in top_match_idx
                ]  # (N,)
                top_alignment_h = alignment_h[
                    np.arange(alignment_h.shape[0]), safe_idx
                ]  # (N,)
                top_alignment_rc = alignment_rc[
                    np.arange(alignment_rc.shape[0]), safe_idx
                ]  # (N,)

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
                        [reference_labels[idx] for idx in match_idx[n]]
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
                    match_idx = top_match_idx  # (N,)
                    match_score = top_match_score  # (N,)
                    match_motif = top_match_motif  # (N, L, 4)
                    match_label = top_match_label  # (N,)
                    match_alignment_h = top_alignment_h  # (N,)
                    match_alignment_rc = top_alignment_rc  # (N,)

                # Subtract best match component in the same (IC-scaled, if enabled) space
                my_motifs, _ = utils_motif.remove_motif_component(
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
            utils_config.set_ic_scaled_similarity(True)

    # Drop columns left by an earlier call that kept more rounds (unless keep_other_rounds: this call
    # only updates its own rounds, e.g. round 0 again after a call with more rounds)
    i = len(match_scores)
    while not keep_other_rounds and f"{save_col_prefix}_score{i}" in mc.columns():
        mc.delete_columns(
            [
                c
                for c in (
                    f"{save_col_prefix}_{x}{i}"
                    for x in ("score", "name", "alignment_h", "alignment_rc")
                )
                if c in mc.columns()
            ]
        )
        if f"{save_col_prefix}_logo{i}" in mc.images():
            mc.delete_images(f"{save_col_prefix}_logo{i}")
        i += 1
    # Save match information to metadata and images (one set per round kept)
    for i in range(len(match_scores)):
        mc[f"{save_col_prefix}_score{i}"] = match_scores[i]  # Save score
        mc[f"{save_col_prefix}_name{i}"] = match_labels[i]  # Save label
        if save_all_matches:
            alignment_h_saved = [
                h + rc * reference_offsets[np.asarray(idx, dtype=int)]
                for h, rc, idx in zip(
                    match_alignment_hs[i], match_alignment_rcs[i], match_idxs[i]
                )
            ]
        else:
            # -1 (no match: forward, h 0) picks the appended 0; so does every row when there are no
            # reference motifs at all (reference_offsets empty: a reference subset that matched no names)
            matched = np.asarray(match_idxs[i], dtype=int)
            alignment_h_saved = (
                match_alignment_hs[i]
                + match_alignment_rcs[i] * np.append(reference_offsets, 0)[matched]
            )
        mc[f"{save_col_prefix}_alignment_h{i}"] = alignment_h_saved  # Save alignment
        mc[f"{save_col_prefix}_alignment_rc{i}"] = match_alignment_rcs[
            i
        ]  # Save reverse complement status
        # Save logos
        if save_images:
            image_name = f"{save_col_prefix}_logo{i}"
            if reference_logos is not None and not save_all_matches:
                # Copy the reference logos, in the orientation of each match
                match_image = []
                for n, idx in enumerate(match_idxs[i]):
                    if idx < 0:
                        match_image.append(None)
                    else:
                        image_key = (
                            "logo (rev)" if match_alignment_rcs[i][n] else "logo (fwd)"
                        )
                        match_image.append(reference_logos[image_key][idx])
                _set_images(mc, image_name, match_image)
            elif save_all_matches:
                # Plot all matches of each motif together
                mc.add_logo_stacks(
                    motifs_stack_list=match_motifs[i],
                    image_name=image_name,
                    alignment_rc_list=match_alignment_rcs[i],
                    alignment_h_list=match_alignment_hs[i],
                    logo_plotting_kws=logo_plotting_kws,
                )
            else:
                motifs_to_plot = match_motifs[i].copy()
                rc_mask = np.asarray(match_alignment_rcs[i], dtype=bool)
                if rc_mask.any():
                    motifs_to_plot[rc_mask] = utils_motif.reverse_complement(
                        motifs_to_plot[rc_mask]
                    )
                mc.add_logos(
                    motifs_to_plot, image_name, logo_plotting_kws=logo_plotting_kws
                )


def _set_images(mc: MotifCompendiumClass, image_name: str, images: list) -> None:
    """Save a list of images (one per motif, or None) under image_name."""
    if hasattr(mc, "set_images"):
        mc.set_images(image_name, images)
    else:  # Before MotifCompendium.set_images()
        if image_name in mc.columns():
            raise ValueError(
                f"{image_name} is already a metadata column. Names may not overlap."
            )
        mc._images[image_name] = images


def _top_k_per_row(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Get the top k values and indices for each row in a 2D array.

    Args:
        X: A (N, M) np.ndarray of values
        k: The number of top values to return for each row

    Returns:
        A tuple of (idxs, values) where idxs is a (N, k) np.ndarray of the indices of the
          top k values for each row and values is a (N, k) np.ndarray of the top k values
          for each row.
    """
    idxs_unsorted = np.argpartition(X, -k, axis=1)[:, -k:]
    X_unsorted = np.take_along_axis(X, idxs_unsorted, axis=1)
    order = np.argsort(X_unsorted, axis=1)[:, ::-1]
    idxs_sorted = np.take_along_axis(idxs_unsorted, order, axis=1)  # (N, k)
    X_sorted = np.take_along_axis(X, idxs_sorted, axis=1)  # (N, k)
    return idxs_sorted, X_sorted


def _sort_across_tuples(
    data: list[tuple[np.ndarray, list[str], np.ndarray]],
) -> list[tuple[np.ndarray, list[str], np.ndarray]]:
    """Sort instances across tuples of (motifs, labels, similarities) by similarities."""
    K = len(data)
    N = data[0][0].shape[0]

    data_split = [
        [(data[k][0][i], data[k][1][i], data[k][2][i]) for k in range(K)]
        for i in range(N)
    ]
    data_split_sorted = [
        sorted(x, key=lambda t: t[2], reverse=True) for x in data_split
    ]
    data_sorted_joined = [
        (
            np.stack([data_split_sorted[i][k][0] for i in range(N)]),
            [data_split_sorted[i][k][1] for i in range(N)],
            np.array([data_split_sorted[i][k][2] for i in range(N)]),
        )
        for k in range(K)
    ]

    return data_sorted_joined


def _check_annotation_inputs(
    motifs: np.ndarray, reference_motifs: np.ndarray, reference_labels: list[str]
) -> None:
    """Check a motif stack to annotate against a reference motif stack and its labels."""
    utils_motif.validate_motif_stack(motifs)
    utils_motif.validate_motif_stack(reference_motifs)
    if motifs.shape[1] != reference_motifs.shape[1]:
        raise ValueError("Motifs and reference motifs must have the same length")
    if len(reference_labels) != reference_motifs.shape[0]:
        raise ValueError(
            "Number of reference labels must match number of reference motifs"
        )


def _monomer_match_goodness(
    old_motif: np.ndarray, new_motif: np.ndarray, match: np.ndarray
) -> np.ndarray:
    """A score of how good a monomer match is.

    The fraction of the residual's importance that removing the monomer's component removes,
    where the component lies: the importance at each position is the sum of squares of the
    IC-scaled motif there, and each position is weighted by the importance of the removed
    component (match) there. 1: the monomer explains the residual where it matched; 0 (or
    less): it does not (also when the removed component is zero).

    Args:
        old_motif: A (N, L, 4) motif stack, the residuals before removing the monomers.
        new_motif: A (N, L, 4) motif stack, the residuals after removing the monomers.
        match: A (N, L, 4) motif stack, the removed components (aligned and scaled).

    Returns:
        A (N,) np.ndarray of scores.
    """
    old_motif_importance = np.sum(
        np.square(utils_motif.ic_scale(old_motif)), axis=2
    )  # (N, L)
    new_motif_importance = np.sum(
        np.square(utils_motif.ic_scale(new_motif)), axis=2
    )  # (N, L)
    match_importance = np.sum(np.square(utils_motif.ic_scale(match)), axis=2)  # (N, L)
    old_times_match = np.sum(old_motif_importance * match_importance, axis=1)  # (N,)
    new_times_match = np.sum(new_motif_importance * match_importance, axis=1)  # (N,)
    return np.divide(
        old_times_match - new_times_match,
        old_times_match,
        out=np.zeros_like(old_times_match),
        where=old_times_match > 0,
    )


def _remove_monomer(
    previous_residual: np.ndarray,
    monomers: np.ndarray,
    alignment_rc: np.ndarray,
    alignment_h: np.ndarray,
    min_monomeric_match_score: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove each monomer's component from its residual, if the monomer is a good match.

    A monomer is a good match if its match score (_monomer_match_goodness()) is at least
    min_monomeric_match_score. Where it is not, the residual is kept and nothing is removed.

    Args:
        previous_residual: A (N, L, 4) motif stack of residuals.
        monomers: A (N, L, 4) motif stack of the monomers to remove.
        alignment_rc: A (N, ) vector: whether each monomer is reverse complemented to align
          with its residual.
        alignment_h: A (N, ) vector: how far each monomer is shifted to align with its
          residual.
        min_monomeric_match_score: The minimum match score of a good match.

    Returns:
        The (N, L, 4) residuals after the removal, the (N, L, 4) removed components (0
          where the monomer is not a good match) and the (N,) bool mask of good matches.
    """
    # The removed component, and what is left of the motif (not clipped, as
    # utils_motif.remove_motif_component(clip=False): the composite's match score reads
    # both)
    potential_reconstruction = utils_motif.motif_component(
        previous_residual, monomers, alignment_rc, alignment_h
    )
    potential_residual = previous_residual - potential_reconstruction
    monomeric_match_score = _monomer_match_goodness(
        previous_residual, potential_residual, potential_reconstruction
    )
    good_monomer = monomeric_match_score >= min_monomeric_match_score
    new_residual = np.where(
        good_monomer[:, None, None], potential_residual, previous_residual
    )
    new_reconstruction = np.where(
        good_monomer[:, None, None], potential_reconstruction, 0
    )
    return new_residual, new_reconstruction, good_monomer


#############################################
# BELLMAN-FORD COMPOSITES AND ZNF ALIGNMENT #
#############################################
# Formerly MotifCompendium.utils.composite (next_version: utils/composite.py).
# run_modified_bellman_ford_composite() decomposes a motif into subunit motifs (a
# composite); run_modified_bellman_ford_alignment() aligns a ZNF's B1H finger chain to a
# motif. Arrays are on the GPU with CuPy (cp) when one is found, else NumPy.


def _to_numpy(x):
    """x as a NumPy array (copied from the GPU when CuPy is in use)."""
    return np.asarray(x) if cp.module() is np else cp.asnumpy(x)


def _device_id():
    """The current GPU (prepared candidates are cached per device), or -1 on the CPU."""
    return -1 if cp.module() is np else cp.cuda.Device().id


@contextlib.contextmanager
def _ic_scale_off():
    """The global IC-scale setting off, so that compute_similarities() does not IC-scale (the motifs are IC-scaled
    once already, by ic_scale), and restored after, also on errors."""
    setting = utils_config.get_ic_scaled_similarity()
    utils_config.set_ic_scaled_similarity(False)
    try:
        yield
    finally:
        utils_config.set_ic_scaled_similarity(setting)


#########################
# MODIFIED BELLMAN-FORD #
#########################
def run_modified_bellman_ford_composite(
    target_motif,
    subunit_motif_stack,
    sim_threshold=0.0,
    overlap_penalty_fraction=0.0,
    match_count_max=2,
    match_count_penalty=0.05,
    match_count_fraction=1.0,
    subunit_motif_trim=True,
    return_match_profile=False,
    label_unsigned=True,
    allow_reverse_comp=True,
    ic_scale=True,
    target_similarity=0.9,
    collapse="sum_norm",
    match_pos_penalty=0.0,
    subunit_groups=None,
    exact_profile=False,
):
    """
    Aligns a composite of subunit motifs of any lengths against a motif: each subunit is trimmed
    to its own length (subunit_motif_trim), and the matches are ordered by position on the motif alone.

    A candidate is a subunit, as given or reverse complemented (allow_reverse_comp), placed at a
    start on the motif; it may overhang either end, overlapping the motif by as little as 1 bp. Its
    window must have a similarity (cosine) above sim_threshold. An alignment is up to
    match_count_max candidates (1 or 2; any number with "sum_norm" and "none") with strictly
    increasing starts: any subunits, in any orientation, repeated or not. The best alignment is
    found exactly for each number of matches, N = 1 to match_count_max (mbf_profile), and the
    number kept is chosen among them (match_count_penalty, target_similarity). With subunit_groups (G = 2 or 3
    groups), exactly G: one subunit of each group (e.g. a composite's core, flank and subflank motifs), the best such
    set, exactly.

    Each candidate is scaled by its least-squares weight, b = <motif, candidate>, the cosine of the
    candidate (placed at its start, zero elsewhere) to the whole L2-normalized motif. The scaled
    candidates are collapsed into one motif r, and the alignment's score is the cosine similarity
    of the motif with r, L2-normalized, cos(motif, r) = <motif, r> / ``|r|``. One candidate scores b,
    and candidates that do not overlap score sqrt(sum_k b_k^2), whatever the collapse. Where two
    candidates overlap, collapse sets r there:

        "sum_norm": the sum of the two (the collapsed alignment returned): a subunit placed over
        another adds only what it explains in addition. Exact: 2 subunits by a pair search
        (see _best_collapsed_pair()), 3 or more by branch and bound (see _best_collapsed_set())

        "lsq_norm": the sum of the two with both scales refit together by non-negative least
        squares (r is then the best fit of the two, already at its least-squares scale), in
        place of each subunit's own b. Exact (see _best_collapsed_pair())

        "max_norm": the larger of the two, entry by entry: a subunit placed over another changes
        r only where it exceeds it, so overlapping costs nothing. Exact (see _best_max_pair())

        "none": no collapse: the candidates' squared scores b^2 add, as if they did not overlap
        (only overlap_penalty_fraction charges overlaps). Exact, for any number of candidates
        (see _chain_composite_union())

    overlap_penalty_fraction (0, the default: none) charges an overlap through the incoming
    (later-starting) candidate's own match score, subtracted from the squared score (the masked
    overlap penalty): its window similarity, over its whole window, still decides whether it is
    matchable (sim_threshold), but its match score b^2 = <motif, b u>, a sum over the positions of
    its window, loses overlap_penalty_fraction * b * <motif, u> summed over the positions the
    earlier candidates cover (any of them; their windows' union); b and u are not rescaled. With 1,
    the overlap is masked from the incoming candidate's dot product: with collapse="none" each
    position counts once, for the first candidate covering it, and a candidate inside earlier ones
    adds nothing. Exact with every collapse (see _chain_composite_union() and the pair searches).

    match_pos_penalty charges each overlapping position, also subtracted from the squared score
    (with the collapse and the overlap penalty): match_pos_penalty^2 / L per position, L the target
    length, for each position of a candidate that the earlier candidates cover (any of them: the
    positions the overlap penalty masks, whether or not overlap_penalty_fraction is set; with two
    candidates, the bp their windows share, overhangs included). Exact with every collapse.

    Arguments:
        target_motif: Target motif - np.array of shape (L, D)
        subunit_motif_stack: Stack of subunit motifs, padded to a common length M - np.array of
            shape (F, M, D)
        sim_threshold: Minimum similarity of a subunit to its window (cosine) to consider a
            match - float
        overlap_penalty_fraction: Fraction of the incoming candidate's own match score taken back on
            the positions earlier candidates cover (see above), subtracted from the squared score; the
            collapsed score scores overlaps by itself, so 0 (the default) adds nothing - float >= 0
        match_count_max: Most subunits matched (default: 2) - 1 or 2; with collapse="sum_norm", any
            positive int, but above 2 much slower (a warning says so, but with subunit_groups;
            collapse="none" with an overlap penalty is fast for any number); with "none", any
            positive int, or None for no limit; with subunit_groups, the number of groups G
        match_count_penalty: Penalty per subunit matched, in cosine units: keeps the alignment with
            the N that maximizes its best score with N matches - match_count_penalty * N, and
            subtracts match_count_penalty * N from mbf_score; a second subunit is kept only if it
            raises the cosine by more than this (default: 0.05) - float >= 0
        match_count_fraction: Keep the fewest matches whose penalized best score reaches this
            fraction of the maximum; 1 keeps the maximum (default: 1) - float in (0, 1]
        target_similarity: Stop adding subunits once the best alignment reaches this cosine: the
            number of matches is the fewer of the penalized choice and the fewest whose best
            score reaches it (None: no stop) (default: 0.9) - float or None
        return_match_profile: Also return mbf_profile - bool
        subunit_motif_trim: How to trim each subunit, with the thresholds of the logo option
            "trim": ("trim", value) (logo_plotting_kws), given as the bare value: False keeps
            all M positions; True trims the flanks at the standard threshold of 1/M; a number
            in [0, 1] is the threshold of utils_motif.trim_motif() (0 trims only all-zero
            positions) (default: True) - bool, float or int
        label_unsigned: Compare the absolute values of the motifs (unsigned); if False, compare
            the signed motifs on 8 channels, so that a negative region only matches a negative
            subunit (default: True) - bool
        allow_reverse_comp: Also match the subunits reverse complemented - bool
        ic_scale: IC-scale the target and the subunits (once, before trimming and any
            calculation), so that every similarity, match score and scaling uses the IC-scaled
            motifs; pass motifs that are not IC-scaled already. The global IC-scale setting is
            ignored (default: True) - bool
        collapse: How two overlapping subunits are collapsed: "sum_norm", "lsq_norm", "max_norm"
            or "none" (see above) (default: "sum_norm") - str
        match_pos_penalty: Penalty per overlapping position (see above): match_pos_penalty^2 / L
            each, subtracted from the squared score; 0 (the default) adds nothing - float >= 0
        subunit_groups: Group of each subunit, 0 to G - 1 for G = 2 or 3 groups, each used (None: no
            groups): the alignment is then the best set of exactly G matches, one subunit of each
            group (in any order along the motif and any orientations, with strictly increasing starts,
            overhanging as without groups; a subunit given in two groups may be matched twice, once
            as each), scored as any alignment of G matches: match_count_penalty, match_count_fraction
            and target_similarity do not choose the number of matches (mbf_score is still the cosine
            minus G * match_count_penalty); only if no such set is matchable, the usual choice among
            fewer, each of a different group (mbf_profile[N], N < G: the best N subunits of N
            different groups). Needs match_count_max=G; 2 groups with any collapse, 3 with "sum_norm"
            or "none" (default: None) - np.array of shape (F,) of int, or None
        exact_profile: With collapse="sum_norm" and 3 or more subunits, find the best alignment of
            every N (mbf_profile exact for all N). If False (the default), N >= 3 is searched only for
            alignments that could change the choice: beating the smaller N's best penalized score (plus
            match_count_penalty * N), or, while no smaller N reaches target_similarity, reaching it.
            The alignment returned is the same; mbf_profile[N] is then exact where it clears that bar,
            and a lower bound (the best alignment found) where it does not. With subunit_groups, N = G
            is always searched (the number of matches) - bool

    Returns:
        mbf_score: Score of the optimal alignment (cosine), minus match_count_penalty * N - float

        sim_score: MotifCompendium similarity score of the optimal alignment (collapse "none" with
        an overlap penalty: with each incoming subunit, times overlap_penalty_fraction, taken out
        where earlier subunits cover it, as scored) - float

        aligned_subunit_stack: Each matched subunit (IC-scaled, if ic_scale, and trimmed),
        scaled, in the orientation it matched in, left to right. The target spans columns M-1 to L+M-2, leaving M-1
        columns past either end - np.array of shape (N, 2*M + L - 2, D)

        aligned_subunit_idx: Subunit of each match, as an index into subunit_motif_stack
        - np.array of shape (N,) of int

        aligned_subunit_alignment_rc: Orientation of each match (0: forward, 1: reverse
        complement) - np.array of shape (N,) of int

        aligned_subunit_alignment_h: Column of aligned_subunit_stack where each match starts
        (as oriented, trimmed) - np.array of shape (N,) of int

        aligned_subunit_scale: Scaling of each match: its least-squares weight b, times the
        least-squares weight of the collapsed alignment, <motif, r> / ``|r|^2`` (1 without overlaps),
        so that the summed aligned subunits are the best fit of the collapsed alignment to the
        target (collapse="none": b) - np.array of shape (N,)

        mbf_profile: Best score (cosine) of an alignment with exactly N matches, by N (0: empty;
        -inf: impossible), before match_count_penalty (sum_norm, N >= 3: see exact_profile), up to
        match_count_max (collapse="none" with match_count_max=None: up to the most matches the target
        allows) - np.array, only if return_match_profile
    """
    ## Check arguments
    F, M, D = subunit_motif_stack.shape
    L = target_motif.shape[0]
    overlap_penalty_fraction = _check_penalty(
        overlap_penalty_fraction, "overlap_penalty_fraction"
    )
    match_count_penalty = _check_penalty(match_count_penalty, "match_count_penalty")
    match_pos_penalty = _check_penalty(match_pos_penalty, "match_pos_penalty")
    assert (
        match_count_fraction is not None and 0 < match_count_fraction <= 1
    ), f"match_count_fraction must be in (0, 1], got {match_count_fraction}"
    assert sim_threshold < 1
    if collapse not in ("sum_norm", "lsq_norm", "max_norm", "none"):
        raise ValueError(
            f"collapse must be 'sum_norm', 'lsq_norm', 'max_norm' or 'none', got {collapse!r}"
        )
    masked = overlap_penalty_fraction > 0  # The (masked) overlap penalty is on
    position_cost = match_pos_penalty**2 / L  # Per overlapping position
    if collapse == "none":
        _check_match_count_max(match_count_max)
    elif collapse == "sum_norm":  # Any number of subunits
        if match_count_max is None:
            raise ValueError(
                f"match_count_max must be a positive integer with collapse={collapse!r}, got None"
            )
        _check_match_count_max(match_count_max)
        if (
            match_count_max > 2 and subunit_groups is None
        ):  # (subunit_groups: the number of groups, one of each)
            warnings.warn(
                f"collapse={collapse!r} with match_count_max={match_count_max} searches sets of 3 or more subunits exactly, "
                f"by branch and bound, which is much slower than 2 subunits (HDMA: about 6x for 3 and 60x for 4). For 3 or "
                f"more subunits, consider collapse='none' with an overlap penalty (overlap_penalty_fraction), which "
                f"aligns any number of subunits by the chain DP.",
                stacklevel=2,
            )
    elif isinstance(match_count_max, (bool, np.bool_)) or match_count_max not in (1, 2):
        raise ValueError(
            f"match_count_max must be 1 or 2 with collapse={collapse!r} (any number with 'sum_norm' "
            f"or 'none'), got {match_count_max!r}"
        )
    num_groups = None  # G, with subunit_groups
    if subunit_groups is not None:
        subunit_groups = np.asarray(subunit_groups)
        if subunit_groups.shape != (F,) or not np.isin(subunit_groups, (0, 1, 2)).all():
            raise ValueError(
                f"subunit_groups must give each of the {F} subunits a group, 0, 1 or 2, got {subunit_groups!r}"
            )
        num_groups = int(subunit_groups.max()) + 1 if F else 0
        if num_groups < 2 or not all(
            (subunit_groups == g).any() for g in range(num_groups)
        ):
            raise ValueError(
                f"subunit_groups must have subunits in every group, 0 to G - 1 for G = 2 or 3 groups, got "
                f"groups {sorted(set(subunit_groups.tolist()))}"
            )
        if num_groups == 3 and collapse not in ("sum_norm", "none"):
            raise ValueError(
                f"subunit_groups with 3 groups needs collapse 'sum_norm' or 'none', got {collapse!r}"
            )
        if match_count_max != num_groups:
            raise ValueError(
                f"subunit_groups with {num_groups} groups needs match_count_max={num_groups} (one subunit "
                f"of each group), got {match_count_max!r}"
            )
        subunit_groups = subunit_groups.astype(int)
    if target_similarity is not None and not (
        isinstance(target_similarity, (int, float, np.integer, np.floating))
        and not isinstance(target_similarity, (bool, np.bool_))
    ):
        raise ValueError(
            f"target_similarity must be a number or None, got {target_similarity!r}"
        )

    # IC-scale: Only once, here (the target; the subunits in _subunit_candidates()); unsigned: absolute values
    if ic_scale:
        target_motif = utils_motif.ic_scale(target_motif)
    if label_unsigned:
        target_motif = np.abs(target_motif)

    ## Candidates: Each subunit, trimmed, as given and reverse complemented (cached by the stack)
    candidates = _subunit_candidates(
        subunit_motif_stack,
        subunit_motif_trim,
        ic_scale,
        label_unsigned,
        allow_reverse_comp,
    )
    cand_subunit, cand_rc, cand_motif, cand_len = (
        candidates.cand_subunit,
        candidates.cand_rc,
        candidates.cand_motif,
        candidates.cand_len,
    )

    ## Target: Pad M-1 zeros on either side, so that a subunit may overhang either end
    target_padded = np.pad(target_motif, ((M - 1, M - 1), (0, 0)))  # (L+2M-2, D)
    target_norm = target_padded / np.linalg.norm(target_padded)
    num_starts = len(target_norm)

    ## Similarities and projections, by candidate and start (padded positions)
    # One product: every candidate, zero-padded to the longest (J_c), against every window of that length;
    #   each window's energy over a candidate's length from cumulative sums, then the cosine
    J_c = int(cand_len.max())
    target_sim = (
        target_norm if label_unsigned else utils_similarity._motif_4_to_8(target_norm)
    )  # Signed: 8 channels
    windows_sim = _unroll_motif(
        np.pad(target_sim, ((0, J_c - 1), (0, 0))), J_c, np
    )  # (L+2M-2, J_c, D'): Window l
    dots = _to_numpy(
        _padded_candidates(candidates)
        @ cp.asarray(windows_sim.reshape(num_starts, -1)).T
    )  # (C, S)
    cum = np.concatenate(
        [[0.0], np.cumsum((target_norm * target_norm).sum(axis=1))]
    )  # Energy before each position
    win_end = (
        np.arange(num_starts)[None, :] + cand_len[:, None]
    )  # (C, S): End of each window
    valid = win_end <= num_starts
    energy = np.where(
        valid, cum[np.minimum(win_end, num_starts)] - cum[:num_starts][None, :], 0.0
    )
    sim = np.where(
        valid & (energy > 0), dots / np.sqrt(np.where(energy > 0, energy, 1.0)), 0.0
    )  # Cosine
    windows_sim_by_length = {m: windows_sim[:, :m] for m, _, _ in candidates.by_length}
    matchable = (
        valid & (energy > 0) & (sim > sim_threshold)
    )  # Not a window of padding only (sim 0)
    pairs_c, pairs_l = np.nonzero(matchable)  # (K,), (K,): The matchable placements
    proj = np.sqrt(energy[pairs_c, pairs_l]) * np.maximum(
        sim[pairs_c, pairs_l], 0.0
    )  # (K,): b = |w| * cosine
    ends = pairs_l + cand_len[pairs_c]  # (K,)
    groups = (
        None if subunit_groups is None else subunit_groups[cand_subunit[pairs_c]]
    )  # (K,): Group of each placement

    ## Overlap costs: cost[k, j], the cost of placement k when earlier subunits cover its first j positions (None: no
    ## penalty): p * b_k * its <motif, candidate> summed over those positions (the masked penalty), plus position_cost * j
    covered = np.arange(int(cand_len.max()) + 1)  # j
    cost = None
    if masked or position_cost > 0:
        cost = np.zeros((len(proj), len(covered)))
        if masked:
            prefix = np.zeros(
                (len(proj), len(covered))
            )  # (K, max(cand_len)+1): Running <motif, candidate>, by position
            for m, cands, stack_m in candidates.by_length:  # In the similarity space
                sel = np.flatnonzero(cand_len[pairs_c] == m)
                if len(sel):
                    per_position = np.einsum(
                        "kxd,kxd->kx",
                        stack_m[np.searchsorted(cands, pairs_c[sel])],
                        windows_sim_by_length[m][pairs_l[sel]],
                    )  # (K_m, m)
                    prefix[sel, 1 : m + 1] = np.cumsum(per_position, axis=1)
                    prefix[sel, m + 1 :] = prefix[sel, m : m + 1]
            cost = overlap_penalty_fraction * proj[:, None] * prefix
        if position_cost > 0:
            cost = cost + position_cost * covered  # (K, max(cand_len)+1)

    ## Align: The best alignment with each number of matches, as squared scores (explained energy)
    position_energy = (target_norm * target_norm).sum(axis=1)  # (L+2M-2,), sums to 1
    if collapse == "none":
        # Each candidate charged for what any earlier subunit covers (their windows' union, up to the furthest end)
        cost_rows = np.zeros(
            matchable.shape, dtype=int
        )  # The row of cost of each placement (no penalty: zeros)
        if cost is not None:
            cost_rows[pairs_c, pairs_l] = np.arange(len(pairs_c))
        if subunit_groups is None:
            explained, trace = _chain_composite_union(
                energy * sim**2,
                matchable,
                cand_len,
                cost if cost is not None else np.zeros((1, len(covered))),
                match_count_max,
                cost_rows=cost_rows,
            )
        else:  # One subunit of each group, over every order of the groups (see _chain_composite_groups())
            explained, trace = _chain_composite_groups(
                energy * sim**2,
                matchable,
                cand_len,
                cost if cost is not None else np.zeros((1, len(covered))),
                subunit_groups[cand_subunit],
                num_groups,
                cost_rows=cost_rows,
            )
        if (
            match_count_max is not None
        ):  # By N up to match_count_max, as the other collapses (-inf: impossible)
            explained = np.pad(
                explained,
                (0, match_count_max + 1 - len(explained)),
                constant_values=-np.inf,
            )
        index = np.full(matchable.shape, -1)  # The placement of each (candidate, start)
        index[pairs_c, pairs_l] = np.arange(len(pairs_c))
        best = {
            N: ([int(index[m]) for m in trace(N)], 1.0)
            for N in range(len(explained))
            if np.isfinite(explained[N])
        }
    else:
        explained = np.full(match_count_max + 1, -np.inf)
        explained[0] = 0.0
        best = {
            0: ([], 1.0)
        }  # N: (placements, least-squares weight of the collapsed alignment)
        if len(proj):
            k1 = int(np.argmax(proj))
            explained[1], best[1] = proj[k1] ** 2, ([k1], 1.0)
        if len(proj) and match_count_max >= 2:
            sim_space = (
                (lambda x: x) if label_unsigned else utils_similarity._motif_4_to_8
            )
            unit = candidates.unit  # Candidates in the similarity space (unit norm)
            if collapse == "max_norm":
                value, pair, scale = _best_max_pair(
                    proj,
                    pairs_l,
                    ends,
                    pairs_c,
                    unit,
                    sim_space(target_norm),
                    position_energy,
                    overlap_cost_prefix=cost,
                    groups=groups,
                )
            else:  # sum_norm, lsq_norm
                value, pair, scale = _best_collapsed_pair(
                    proj,
                    pairs_l,
                    ends,
                    pairs_c,
                    unit,
                    score=collapse,
                    overlap_cost_prefix=cost,
                    groups=groups,
                )
            if pair is not None:
                explained[2], best[2] = value, (pair, scale)
        if (
            len(proj) and match_count_max >= 3 and 2 in best
        ):  # sum_norm, 3 or more: exactly (see _best_collapsed_set())
            # Lower bounds: The best sets without overlaps (the chain DP, overlaps forbidden; subunit_groups: the best set
            # of one of each group without overlaps, below), and the seed + 1
            no_overlap = np.full(
                (1, len(covered)), np.inf
            )  # Every placement: no position may be covered
            no_overlap[0, 0] = 0.0
            if subunit_groups is None:
                disjoint, disjoint_trace = _chain_composite_union(
                    energy * sim**2,
                    matchable,
                    cand_len,
                    no_overlap,
                    match_count_max,
                    cost_rows=np.zeros(matchable.shape, dtype=int),
                )
            index = np.full(
                matchable.shape, -1
            )  # The placement of each (candidate, start)
            index[pairs_c, pairs_l] = np.arange(len(pairs_c))

            def member_cost(
                E_before, b
            ):  # The overlap penalty of placements b, the earlier members reaching E_before
                j = np.minimum(E_before, ends[b]) - pairs_l[b]
                return np.where(j > 0, cost[b, np.clip(j, 0, cost.shape[1] - 1)], 0.0)

            for N in range(3, match_count_max + 1):
                floor = (
                    -np.inf
                )  # Only sets above it matter (exact_profile=False; subunit_groups: N = G, always searched)
                if not exact_profile and subunit_groups is None:
                    # N matters only if it beats the smaller N's best penalized score (it can then be chosen, or set the
                    # maximum the choice compares with), or, while no smaller N reaches target_similarity, if it reaches it
                    cos_prev = np.where(
                        np.isfinite(explained[:N]),
                        np.sqrt(np.maximum(explained[:N], 0.0)),
                        -np.inf,
                    )
                    bar = (
                        cos_prev - match_count_penalty * np.arange(N)
                    ).max() + match_count_penalty * N
                    if (
                        target_similarity is not None
                        and cos_prev.max() < target_similarity
                    ):
                        bar = min(bar, target_similarity)
                    floor = (
                        np.nextafter(bar * bar, -np.inf) if bar > 0 else -np.inf
                    )  # Reaching the bar counts (target_similarity: >=)
                value, chosen = -np.inf, []
                if (
                    subunit_groups is not None
                ):  # N = G: one of each group (see _best_disjoint_group_set())
                    value, chosen = _best_disjoint_group_set(
                        proj * proj, pairs_l, ends, groups, num_groups
                    )
                elif N < len(disjoint) and np.isfinite(disjoint[N]):
                    value, chosen = float(disjoint[N]), [
                        int(index[x]) for x in disjoint_trace(N)
                    ]
                value, chosen, scale = _best_collapsed_set(
                    proj,
                    pairs_l,
                    ends,
                    pairs_c,
                    unit,
                    N,
                    value,
                    chosen,
                    seed=best[N - 1][0] if N - 1 in best else None,
                    member_cost=member_cost if cost is not None else None,
                    floor=floor,
                    groups=groups,
                )
                if not chosen:
                    if floor == -np.inf or N >= len(np.unique(pairs_l)):
                        break  # No set of N, nor of more (N + 1 matches need N + 1 starts)
                    continue  # None above floor, which N cannot change the choice below: more matches still may
                explained[N], best[N] = value, (chosen, scale)
    mbf_profile = np.where(
        np.isfinite(explained), np.sqrt(np.maximum(explained, 0.0)), -np.inf
    )  # Cosines

    ## Number of matches: The penalized best, then the fewest reaching target_similarity (subunit_groups: G, one of each)
    if subunit_groups is not None and np.isfinite(explained[num_groups]):
        n = num_groups
    else:
        n = _select_match_count(mbf_profile, match_count_penalty, match_count_fraction)
        if target_similarity is not None:
            reached = [N for N in range(1, n) if mbf_profile[N] >= target_similarity]
            n = reached[0] if reached else n
    matches, collapsed_scale = best[n]
    mbf_score = float(mbf_profile[n] - match_count_penalty * n)

    ## Aligned subunits: One per match, scaled by its projection and the collapsed alignment's weight
    aligned_subunit_stack = np.zeros((n, num_starts, D))
    aligned_subunit_scale = np.zeros(n)
    for i, k in enumerate(matches):
        c, l = pairs_c[k], pairs_l[k]
        aligned_subunit_scale[i] = proj[k] * (
            collapsed_scale[i] if np.ndim(collapsed_scale) else collapsed_scale
        )
        aligned_subunit_stack[i, l : l + cand_len[c]] = (
            cand_motif[c] * aligned_subunit_scale[i]
        )
    aligned_subunit_idx = np.array(
        [cand_subunit[pairs_c[k]] for k in matches], dtype=int
    )
    aligned_subunit_alignment_rc = np.array(
        [cand_rc[pairs_c[k]] for k in matches], dtype=int
    )
    aligned_subunit_alignment_h = np.array([pairs_l[k] for k in matches], dtype=int)

    ## Similarity score: The collapsed alignment against the target (max_norm: their maximum, in the similarity space)
    if n == 0:
        sim_score = 0.0
    else:
        collapsed = aligned_subunit_stack.sum(axis=0)
        if (
            masked and collapse == "none"
        ):  # Each incoming subunit loses, by the fraction, what earlier subunits cover
            for i in range(1, n):
                lo, hi = pairs_l[matches[i]], min(
                    max(ends[matches[x]] for x in range(i)), ends[matches[i]]
                )
                if hi > lo:
                    collapsed[lo:hi] -= (
                        overlap_penalty_fraction * aligned_subunit_stack[i, lo:hi]
                    )
        if collapse == "max_norm" and n == 2:
            if label_unsigned:
                collapsed = np.maximum(
                    aligned_subunit_stack[0], aligned_subunit_stack[1]
                )
            else:  # 8 channels: Each base's positive and negative part pooled apart, then signed again
                eight = utils_similarity._motif_4_to_8(aligned_subunit_stack)
                pooled = np.maximum(eight[0], eight[1])  # (S, 8)
                collapsed = (
                    pooled @ utils_similarity._MOTIF_4_TO_8_POS.T
                    - pooled @ utils_similarity._MOTIF_4_TO_8_NEG.T
                )
        with _ic_scale_off():
            sim_score, _, _ = utils_similarity.compute_similarities(
                [collapsed[np.newaxis], target_padded[np.newaxis]], [(0, 1)]
            )[0]
        sim_score = float(
            np.asarray(sim_score).reshape(-1)[0]
        )  # A float, not a (1, 1) array

    outputs = (
        mbf_score,
        sim_score,
        aligned_subunit_stack,
        aligned_subunit_idx,
        aligned_subunit_alignment_rc,
        aligned_subunit_alignment_h,
        aligned_subunit_scale,
    )
    return outputs + (mbf_profile,) if return_match_profile else outputs


_CANDIDATE_CACHE = (
    {}
)  # Prepared candidates of the most recent subunit stacks (_subunit_candidates()), oldest first
_CANDIDATE_CACHE_SIZE = 4


def _subunit_candidates(
    subunit_motif_stack,
    subunit_motif_trim,
    ic_scale,
    label_unsigned,
    allow_reverse_comp,
):
    """
    The candidates of a subunit stack, which do not depend on the target: each subunit IC-scaled (ic_scale),
    absolute (label_unsigned), trimmed (subunit_motif_trim), as given and reverse complemented (allow_reverse_comp),
    and L2-normalized; and grouped by length in the similarity space (8 channels if signed), also on the GPU. A stack
    is usually aligned against many targets: the last few are cached, by their content and these settings (and the
    GPU). The arrays returned are read-only.

    Returns:
        SimpleNamespace of
            cand_subunit, cand_rc, cand_len: Subunit, orientation (1: reverse complemented) and length of each
                candidate - np.array (C,) of int
            cand_motif: Each candidate, unit norm - list of np.array (M_c, D)
            unit: Each candidate in the similarity space - list of np.array (M_c, D')
            by_length: For each length m, (m, its candidates, their stack in the similarity space)
                - list of (int, np.array (C_m,) of int, np.array (C_m, m, D'))
    """
    stack = np.array(subunit_motif_stack)  # A copy: the cache holds views of it
    key = (
        hashlib.blake2b(np.ascontiguousarray(stack).tobytes(), digest_size=16).digest(),
        stack.shape,
        stack.dtype.str,
        repr(subunit_motif_trim),
        bool(ic_scale),
        bool(label_unsigned),
        bool(allow_reverse_comp),
        _device_id(),
    )
    if key in _CANDIDATE_CACHE:
        _CANDIDATE_CACHE[key] = _CANDIDATE_CACHE.pop(key)  # The most recent last
        return _CANDIDATE_CACHE[key]
    if ic_scale:
        stack = utils_motif.ic_scale(stack)
    if label_unsigned:
        stack = np.abs(stack)
    subunits = _trim_subunits(stack, subunit_motif_trim)
    orients = (0, 1) if allow_reverse_comp else (0,)
    cand_subunit = np.array(
        [f for f in range(len(subunits)) for _ in orients], dtype=int
    )
    cand_rc = np.array([rc for _ in range(len(subunits)) for rc in orients], dtype=int)
    cand_motif = []
    for f, rc in zip(cand_subunit, cand_rc):
        motif = subunits[f][::-1, ::-1] if rc else subunits[f]
        norm = np.linalg.norm(motif)
        cand_motif.append(
            motif / norm if norm > 0 else motif
        )  # L2 normalize (all-zero subunits stay zero)
    cand_len = np.array([len(motif) for motif in cand_motif], dtype=int)
    unit = (
        cand_motif
        if label_unsigned
        else [utils_similarity._motif_4_to_8(c) for c in cand_motif]
    )
    by_length = []
    for m in np.unique(cand_len):
        cands = np.flatnonzero(cand_len == m)
        stack_m = np.stack([cand_motif[c] for c in cands])
        if (
            not label_unsigned
        ):  # 8 channels: Each base's positive and negative part apart
            stack_m = utils_similarity._motif_4_to_8(stack_m)
        by_length.append((int(m), cands, stack_m))
    for x in [cand_subunit, cand_rc, cand_len, *cand_motif, *unit] + [
        x for _, c, s_ in by_length for x in (c, s_)
    ]:
        x.flags.writeable = False
    out = SimpleNamespace(
        cand_subunit=cand_subunit,
        cand_rc=cand_rc,
        cand_len=cand_len,
        cand_motif=cand_motif,
        unit=unit,
        by_length=by_length,
    )
    _CANDIDATE_CACHE[key] = out
    while len(_CANDIDATE_CACHE) > _CANDIDATE_CACHE_SIZE:
        del _CANDIDATE_CACHE[next(iter(_CANDIDATE_CACHE))]  # The oldest
    return out


def _padded_candidates(candidates):
    """
    The candidates of _subunit_candidates() in the similarity space, zero-padded to the longest and
    flattened, on the GPU (for the one similarity product): made once per cached stack, on first use.

    Returns:
        padded - cp.array of shape (C, max(cand_len) * D')
    """
    if getattr(candidates, "padded_gpu", None) is None:
        unit = candidates.unit
        padded = np.zeros((len(unit), int(candidates.cand_len.max()), unit[0].shape[1]))
        for c, u in enumerate(unit):
            padded[c, : len(u)] = u
        candidates.padded_gpu = cp.asarray(padded.reshape(len(unit), -1))
    return candidates.padded_gpu


def _trim_threshold(subunit_motif_trim, M):
    """The trimming threshold of subunit_motif_trim (see run_modified_bellman_ford_composite()): None
    (False: no trimming), 1/M (True) or the number given, in [0, 1]."""
    if isinstance(subunit_motif_trim, (bool, np.bool_)):
        return 1 / M if subunit_motif_trim else None
    if (
        isinstance(subunit_motif_trim, (int, float, np.integer, np.floating))
        and 0 <= subunit_motif_trim <= 1
    ):
        return float(subunit_motif_trim)
    raise ValueError(
        f"subunit_motif_trim must be a bool or a number in [0, 1], got {subunit_motif_trim!r}"
    )


def _trim_spans(subunit_motif_stack, threshold, subunit_motif_trim):
    """
    [start, end) of each subunit trimmed at threshold, all at once, as utils_motif.trim_motif() trims
    each: the first and last positions whose total absolute value is above threshold times the
    subunit's total (or at it, up to rounding: unlike trim_motif(), which then trims them all).

    Returns:
        spans - np.array of shape (F, 2) of int
    """
    utils_motif.validate_motif(subunit_motif_stack)
    M = subunit_motif_stack.shape[1]
    totals = np.sum(np.abs(subunit_motif_stack), axis=2)  # (F, M)
    # (F, M): A position at the threshold, up to rounding, is kept (positions of equal importance, at 1/M, are all kept)
    included = totals > threshold * np.sum(totals, axis=1, keepdims=True) * (1 - 1e-12)
    empty = ~included.any(axis=1)
    if empty.any():
        raise ValueError(
            f"Subunit {int(np.argmax(empty))} is trimmed away entirely (subunit_motif_trim={subunit_motif_trim!r})"
        )
    return np.stack(
        [np.argmax(included, axis=1), M - np.argmax(included[:, ::-1], axis=1)], axis=1
    )


def _trim_subunits(subunit_motif_stack, subunit_motif_trim):
    """
    Each subunit, trimmed by subunit_motif_trim (see run_modified_bellman_ford_composite()): False
    keeps it whole, True trims at 1/M, and a number in [0, 1] is the threshold of trim_motif().

    Returns:
        subunits: Trimmed subunits - list of np.array of shape (M_f, D)
    """
    F, M, _ = subunit_motif_stack.shape
    threshold = _trim_threshold(subunit_motif_trim, M)
    if threshold is None:
        return [subunit_motif_stack[f] for f in range(F)]
    spans = _trim_spans(subunit_motif_stack, threshold, subunit_motif_trim)
    return [subunit_motif_stack[f, a:b] for f, (a, b) in enumerate(spans.tolist())]


def subunit_trim_spans(subunit_motif_stack, subunit_motif_trim=True, ic_scale=True):
    """
    Where run_modified_bellman_ford_composite() trims each subunit (_trim_subunits()): the subunits
    IC-scaled as it does (ic_scale), then trimmed by subunit_motif_trim (the same threshold, on the
    absolute values, as utils_motif.trim_motif()), as positions of each subunit as given (forward).

    Arguments:
        subunit_motif_stack: Stack of subunit motifs, padded to a common length M - np.array of
            shape (F, M, D)
        subunit_motif_trim, ic_scale: As run_modified_bellman_ford_composite()
    Returns:
        spans: [start, end) of each trimmed subunit, in its own positions - np.array of shape
            (F, 2) of int
    """
    F, M, _ = subunit_motif_stack.shape
    stack = (
        utils_motif.ic_scale(subunit_motif_stack) if ic_scale else subunit_motif_stack
    )
    threshold = _trim_threshold(subunit_motif_trim, M)
    if threshold is None:
        return np.tile(np.array([0, M]), (F, 1))
    return _trim_spans(stack, threshold, subunit_motif_trim)


def _check_match_count_max(match_count_max):
    """match_count_max: None, or a positive integer."""
    if match_count_max is not None and (
        isinstance(match_count_max, (bool, np.bool_))
        or not isinstance(match_count_max, (int, np.integer))
        or match_count_max < 1
    ):
        raise ValueError(
            f"match_count_max must be a positive integer or None, got {match_count_max!r}"
        )


def _first_running_max(values):
    """
    Running maximum of values, and the index of its first occurrence (np.argmax of each prefix).
    """
    running = np.maximum.accumulate(values)
    new = np.empty(len(values), dtype=bool)
    new[0] = True
    new[1:] = values[1:] > running[:-1]
    return running, np.maximum.accumulate(np.where(new, np.arange(len(values)), 0))


def _chain_composite_union(
    match_scores,
    matchable,
    cand_len,
    overlap_costs,
    max_count,
    cost_rows=None,
    layers=None,
):
    """
    Best chain of candidates with exactly N matches, for every N, exactly, when an incoming candidate
    is charged for the positions any earlier candidate covers (the overlap penalty and match_pos_penalty;
    an infinite cost forbids overlaps). Starts strictly increase, so to the right of a candidate's start l
    the earlier windows cover exactly [l, E), E the furthest end so far: the chain DP runs over states
    (E, n). A candidate c at l, ending at t, after a chain reaching E costs its overlap cost at
    j = min(E, t) - l covered positions (nothing if E <= l), and the chain then reaches max(E, t):
        E <= l: no overlap - a running maximum over E; the chain reaches t
        l < E <= t: its first E - l positions charged; the chain reaches t
        E > t: covered, all its positions charged; the chain still reaches E (each E apart)
    The chains of a start are offered at once, against the chains of earlier starts: each state keeps
    the first best (as offered in order: n, then the three cases). Each chain kept is a record (its last
    candidate and the record before it), for the traceback.

    Arguments:
        match_scores: Match score of each candidate at each start - np.array (C, S)
        matchable: Similarity above sim_threshold - np.array of bool (C, S)
        cand_len: Length of each candidate - np.array (C,) of int
        overlap_costs: Cost of an overlap of the first j positions of each candidate at each start
            - np.array (C, S, >= max(cand_len)+1); with cost_rows, a table of rows - np.array (R, >= max(cand_len)+1)
        max_count: Most matches (None: no limit) - int or None
        cost_rows: Row of overlap_costs of each candidate at each start (None: overlap_costs by
            candidate and start) - np.array (C, S) of int, or None
        layers: (group of each candidate, order of the groups): the n-th match of a chain, by start,
            must be a candidate of the order's n-th group (chains up to len(order) matches; None: any
            candidate) - (np.array (C,) of int, tuple of int), or None
    Returns:
        mbf_profile: Best score with exactly N matches, by N (0: the empty alignment; -inf:
            impossible) - np.array
        trace: The (candidate, start) of the best alignment with N matches, left to right, for
            N - function
    """
    S = match_scores.shape[1]
    pairs_c, pairs_l = np.nonzero(matchable.T)[
        ::-1
    ]  # (K,), (K,): Matchable (candidate, start), by start
    starts = np.unique(pairs_l)
    num_n = len(starts) if max_count is None else min(len(starts), max_count)
    ends = pairs_l + cand_len[pairs_c]
    P = S + 1 + int(cand_len.max())
    best = np.full(
        (P, num_n + 1), -np.inf
    )  # (P, num_n+1): Best chain by the furthest end it reaches, and n
    best_record = np.full((P, num_n + 1), -1)  # Its record
    record_k, record_before = (
        [],
        [],
    )  # By record (in blocks): its last candidate (pair index), the record before it
    num_records = 0
    order = np.argsort(pairs_l, kind="stable")
    bounds = np.searchsorted(pairs_l[order], starts)
    Es = np.arange(P)
    J_all = int(cand_len.max())  # Chains of earlier starts reach E <= l - 1 + J_all
    for s_i, l in enumerate(starts):
        ks = order[
            bounds[s_i] : bounds[s_i + 1] if s_i + 1 < len(starts) else len(order)
        ]  # (K_l,)
        t = ends[ks]
        scores = match_scores[pairs_c[ks], l]
        lens = t - l
        J = int(lens.max())
        cost = (
            overlap_costs[pairs_c[ks], l]
            if cost_rows is None
            else overlap_costs[cost_rows[pairs_c[ks], l]]
        )  # (K_l, >= J+1)
        cost_full = cost[np.arange(len(ks)), lens]  # (K_l,): Covered
        # layers: A candidate is offered only as the match of its group's layer (elsewhere -inf, never kept)
        group_k = None if layers is None else layers[0][pairs_c[ks]]
        scores_at = lambda n: (
            scores
            if group_k is None
            else np.where(group_k == layers[1][n - 1], scores, -np.inf)
        )
        offers = [
            (np.ones(len(ks), dtype=int), t, scores_at(1), ks, np.full(len(ks), -1))
        ]  # (n, E reached, value, candidate, E before)
        for n in range(
            2, min(num_n, s_i + 1) + 1
        ):  # A chain of n - 1 needs n - 1 earlier starts
            prior = best[
                :, n - 1
            ]  # (P,): Chains with an earlier start only (this start's are offered after)
            if not np.isfinite(prior).any():
                break  # No chain of n - 1 yet, so none of n or more
            scores_n = scores_at(n)
            pre_max, pre_arg = _first_running_max(prior)
            a_val, a_from = np.full(len(ks), pre_max[l]), np.full(
                len(ks), pre_arg[l]
            )  # E <= l
            inner = np.where(
                np.arange(1, J + 1)[None, :] <= lens[:, None],
                prior[l + 1 : l + 1 + J][None, :] - cost[:, 1 : J + 1],
                -np.inf,
            )  # (K_l, J): l < E <= t
            b_arg = inner.argmax(axis=1)
            b_val, b_from = inner[np.arange(len(ks)), b_arg], b_arg + l + 1
            pick = b_val > a_val  # Ties: no overlap first
            val_t, from_t = np.where(pick, b_val, a_val), np.where(pick, b_from, a_from)
            ok = np.isfinite(val_t)
            offers.append(
                (
                    np.full(int(ok.sum()), n),
                    t[ok],
                    (val_t + scores_n)[ok],
                    ks[ok],
                    from_t[ok],
                )
            )
            E_win = Es[
                l + 1 : l + J_all
            ]  # The E an earlier chain can reach past l (elsewhere prior is -inf)
            cov = np.where(
                E_win[None, :] > t[:, None],
                prior[None, E_win] - cost_full[:, None] + scores_n[:, None],
                -np.inf,
            )  # (K_l, len(E_win))
            k_best = cov.argmax(
                axis=0
            )  # The best candidate covered by a chain reaching each E
            v_best = cov[k_best, np.arange(len(E_win))]
            okE = np.isfinite(v_best)
            offers.append(
                (
                    np.full(int(okE.sum()), n),
                    E_win[okE],
                    v_best[okE],
                    ks[k_best[okE]],
                    E_win[okE],
                )
            )
        n_o, e_o, v_o, k_o, from_o = (np.concatenate(x) for x in zip(*offers))
        better = np.flatnonzero(
            v_o > best[e_o, n_o]
        )  # Than the chains of earlier starts
        if len(better) == 0:
            continue
        key = e_o[better] * (num_n + 1) + n_o[better]
        o = np.lexsort(
            (better, -v_o[better], key)
        )  # By state, the best first, then as offered
        first = np.ones(len(o), dtype=bool)
        first[1:] = key[o][1:] != key[o][:-1]
        win = better[o[first]]  # The first best offer of each state
        before = np.where(
            n_o[win] > 1,
            best_record[np.maximum(from_o[win], 0), np.maximum(n_o[win] - 1, 0)],
            -1,
        )
        best[e_o[win], n_o[win]] = v_o[win]
        best_record[e_o[win], n_o[win]] = num_records + np.arange(len(win))
        record_k.append(k_o[win])
        record_before.append(before)
        num_records += len(win)
    record_k = np.concatenate(record_k) if record_k else np.zeros(0, dtype=int)
    record_before = (
        np.concatenate(record_before) if record_before else np.zeros(0, dtype=int)
    )

    mbf_profile = np.full(num_n + 1, -np.inf)
    mbf_profile[0] = 0.0
    found = [None] * (num_n + 1)
    for n in range(1, num_n + 1):
        if np.isfinite(best[:, n]).any():
            e = int(best[:, n].argmax())
            found[n], mbf_profile[n] = int(best_record[e, n]), best[e, n]

    def trace(n):
        chain, r = [], found[n] if n > 0 else None
        while n > 0:
            k = int(record_k[r])
            chain.append((int(pairs_c[k]), int(pairs_l[k])))
            r, n = int(record_before[r]), n - 1
        return chain[::-1]

    return mbf_profile, trace


def _chain_composite_groups(
    match_scores,
    matchable,
    cand_len,
    overlap_costs,
    cand_group,
    num_groups,
    cost_rows=None,
):
    """
    Best chain of candidates with exactly N matches, each of a different group, for every N up to num_groups, exactly
    (subunit_groups; as _chain_composite_union(), whose chain DP it runs): for every order of the groups, the best
    chain whose n-th match, by start, is of the order's n-th group (layers). A chain of N different groups follows the
    first N groups of some order, so the best over the orders is the best chain (ties: the first order, as
    itertools.permutations() gives them). With num_groups matches: one subunit of each group.

    Arguments:
        match_scores, matchable, cand_len, overlap_costs, cost_rows: As _chain_composite_union()
        cand_group: Group of each candidate, 0 to num_groups - 1 - np.array (C,) of int
        num_groups: Number of groups, G - int
    Returns:
        mbf_profile: Best score with exactly N matches of N different groups, by N up to num_groups (0: the empty
            alignment; -inf: impossible) - np.array (num_groups + 1,)
        trace: As _chain_composite_union() - function
    """
    mbf_profile = np.full(num_groups + 1, -np.inf)
    mbf_profile[0] = 0.0
    traces = [None] * (num_groups + 1)
    for order in itertools.permutations(range(num_groups)):
        profile, trace = _chain_composite_union(
            match_scores,
            matchable,
            cand_len,
            overlap_costs,
            num_groups,
            cost_rows=cost_rows,
            layers=(cand_group, order),
        )
        for n in range(1, len(profile)):
            if profile[n] > mbf_profile[n]:
                mbf_profile[n], traces[n] = profile[n], trace
    return mbf_profile, lambda n: traces[n](n) if n > 0 else []


def _best_disjoint_pair(m, starts, ends, groups=None):
    """
    Best pair of placements that do not overlap (the first ends at or before the second starts), by
    m_i + m_j, exactly: a running maximum of m over ends (groups: for each placement, the best of
    every other group's running maximum, the first group on ties).

    Arguments:
        m: Energy of each placement - np.array (K,)
        starts, ends: Window [start, end) of each placement - np.array (K,) of int
        groups: Group (0, 1, ...) of each placement: pairs of two different groups only (None: any
            pair) - np.array (K,) of int, or None
    Returns:
        value: m_i + m_j (-inf: no pair) - float
        pair: The two placements, by start (None: no pair) - list of int
    """
    K = len(m)
    P = int(ends.max()) + 1
    if groups is None:
        run, arg = _running_best(m, ends, P)
        before, before_arg = (
            run[starts],
            arg[starts],
        )  # (K,): The best partner ending before each start
    else:  # The partner from another group: the best of the other groups' (ties: the first group)
        before, before_arg = np.full(K, -np.inf), np.full(K, -1)
        for g in range(max(2, int(groups.max()) + 1)):
            run_g, arg_g = _running_best(np.where(groups == g, m, -np.inf), ends, P)
            take = (groups != g) & (run_g[starts] > before)
            before, before_arg = np.where(take, run_g[starts], before), np.where(
                take, arg_g[starts], before_arg
            )
    totals = np.where(np.isfinite(before), before + m, -np.inf)  # (K,)
    j = int(np.argmax(totals))
    if not np.isfinite(totals[j]):
        return -np.inf, None
    return float(totals[j]), [int(before_arg[j]), j]


def _running_best(m_g, ends, P):
    """
    The best placement ending at or before each position, by m_g (ties: the first placement): its m_g and the
    placement, by position - np.array (P,), np.array (P,) of int.
    """
    K = len(m_g)
    o = np.lexsort(
        (np.arange(K), -m_g, ends)
    )  # By end, the best first (ties: the first placement)
    first = np.ones(K, dtype=bool)
    first[1:] = ends[o][1:] != ends[o][:-1]
    by_end, arg_end = np.full(P, -np.inf), np.full(P, -1)
    by_end[ends[o][first]], arg_end[ends[o][first]] = m_g[o][first], o[first]
    run, run_arg = _first_running_max(by_end)  # (P,), (P,)
    return run, arg_end[run_arg]


def _best_disjoint_group_set(m, starts, ends, groups, num_groups):
    """
    Best set of one placement of each group, none overlapping another (each ends at or before the next starts), by
    the sum of m, exactly (the lower bound of the set search with subunit_groups, as the chain DP with overlaps
    forbidden is without groups): for every order of the groups along the motif, the best chain of one placement of
    each group in that order, by running maxima over ends (as _best_disjoint_pair()), group after group.

    Arguments:
        m: Energy of each placement - np.array (K,)
        starts, ends: Window [start, end) of each placement - np.array (K,) of int
        groups: Group of each placement, 0 to num_groups - 1 - np.array (K,) of int
        num_groups: Number of groups - int
    Returns:
        value: The sum of m (-inf: no set) - float
        chosen: Its placements, by start ([]: no set) - list of int
    """
    P = int(ends.max()) + 1
    value, chosen = -np.inf, []
    for order in itertools.permutations(range(num_groups)):
        chain = np.where(
            groups == order[0], m, -np.inf
        )  # (K,): The best chain of the order so far ending with each
        before = []  # By group after the first: the chain each placement extends
        for g in order[1:]:
            run, arg = _running_best(chain, ends, P)
            chain = np.where(
                (groups == g) & np.isfinite(run[starts]), run[starts] + m, -np.inf
            )
            before.append(arg[starts])
        j = int(np.argmax(chain))
        if chain[j] > value:
            value, chosen = float(chain[j]), [j]
            for back in before[::-1]:
                chosen.append(int(back[chosen[-1]]))
            chosen = chosen[::-1]
    return value, chosen


def _masked_pair_cost(cost_rows, cost_cols, l_rows, l_cols, hi):
    """
    Overlap cost of each pair of a block, from a cost table (the masked penalty, match_pos_penalty):
    the cost of the later-starting placement at the number of its positions the other covers,
    cost[k, hi - l_k] (0 where they do not overlap).

    Arguments:
        cost_rows, cost_cols: Cost of an overlap of the first j positions, of the block's rows and
            of its columns - cp.array (R, J+1), (C, J+1)
        l_rows, l_cols: Starts - cp.array (R, 1), (1, C)
        hi: End of the overlap, the earlier end - cp.array (R, C)
    Returns:
        cost - cp.array (R, C)
    """
    J = cost_rows.shape[1] - 1
    from_rows = cp.take_along_axis(
        cost_rows, cp.clip(hi - l_rows, 0, J), axis=1
    )  # (R, C)
    from_cols = cp.take_along_axis(
        cost_cols, cp.clip(hi - l_cols, 0, J).T, axis=1
    ).T  # (R, C)
    return cp.where(l_rows > l_cols, from_rows, from_cols)


def _best_max_pair(
    proj,
    starts,
    ends,
    cands,
    unit,
    target,
    position_energy,
    row_block=256,
    col_block=8192,
    pair_block=4096,
    overlap_cost_prefix=None,
    groups=None,
):
    """
    Best pair of placements with strictly increasing starts, by the energy their collapsed
    alignment explains once L2-normalized, with the larger of the two where they overlap,
    r = max(v_i, v_j) entry by entry (v = b u), exactly:

        <t, r>^2 / |r|^2 - the overlap cost (overlap_cost_prefix)

    A pair that does not overlap scores B = b_i^2 + b_j^2: the best exactly. An overlapping pair is
    bounded, as t and v are nonnegative and (v_i + v_j) / 2 <= max(v_i, v_j) = r <= v_i + v_j:
        on the overlap O, y = <t, r_O> <= min(A, |t_O| z), with z = |r_O| between
            z_lo = sqrt(max(Q_i, Q_j, (Q_i + Q_j + 2X) / 4)) and z_hi = sqrt(Q_i + Q_j + 2X)
        and outside it r = v_i + v_j, so cos(t, r) <= max over z of (B - A + min(A, |t_O| z)) / sqrt(B - Q_i - Q_j + z^2)
    with A, Q_k the sums of <t, v_i + v_j> and |v_k|^2 over O and X = <v_i, v_j>. The maximum over z
    is at an end, at the kink z = A / |t_O|, or at z = |t_O| (B - Q_i - Q_j) / (B - A). With
    b_i >= b_j it is at most B / b_i = b_i + b_j^2 / b_i: placements are taken by decreasing b, as
    the first of a pair while 2 b_i beats the best so far, and paired with those with b_j^2 above
    b_i (best - b_i). Pairs whose bound beats the best so far are scored exactly, by bound first.

    Arguments:
        proj, starts, ends, cands, unit: As _best_collapsed_pair()
        target: The L2-normalized target, in the similarity space - np.array (S, D')
        position_energy: Motif energy of each position (E(overlap) bounds <t, r> on the overlap) - np.array (S,)
        row_block, col_block, pair_block: Block sizes of the search - int
        overlap_cost_prefix: As _best_collapsed_pair()
        groups: As _best_collapsed_pair()
    Returns:
        value: Best squared score (-inf: no pair) - float
        pair: The two placements, by start (None: no pair) - list of int
        scale: Least-squares weight of the pair's collapsed alignment, <t, r> / |r|^2 - float
    """
    m = proj * proj  # (K,): Energy each placement explains alone
    value, pair = _best_disjoint_pair(m, starts, ends, groups)
    scale = 1.0
    order = np.argsort(-m, kind="stable")
    b_sorted, m_sorted = proj[order], m[order]
    best = lambda: (
        np.sqrt(value) if np.isfinite(value) else -np.inf
    )  # The best cosine so far

    ## Placements that can be in a pair that beats the best so far
    S = best()
    n_cand = (
        len(order)
        if not np.isfinite(S)
        else int(
            np.searchsorted(-m_sorted, -(b_sorted[0] * (S - b_sorted[0])), side="left")
        )
    )
    if n_cand < 2:
        return value, pair, scale
    I = order[:n_cand]  # (n_cand,)
    P = int(ends.max()) + 1
    U = _placed_units(I, starts, ends, cands, unit, P).reshape(
        n_cand, P, -1
    )  # Each placed candidate
    t = np.zeros(U.shape[1:])
    t[: min(P, len(target))] = target[:P]
    U = cp.asarray(U)
    Ct = cp.concatenate(
        [
            cp.zeros((n_cand, 1)),
            cp.cumsum((U * cp.asarray(t)[None]).sum(axis=2), axis=1),
        ],
        axis=1,
    )
    Cu = cp.concatenate(
        [cp.zeros((n_cand, 1)), cp.cumsum((U * U).sum(axis=2), axis=1)], axis=1
    )
    U, t = U.reshape(n_cand, -1), cp.asarray(t.reshape(-1))
    W = cp.asarray(
        np.concatenate([[0.0], np.cumsum(position_energy)])
    )  # W[x]: Energy of positions before x
    bI, mI, lI, eI = (cp.asarray(x[I]) for x in (proj, m, starts, ends))
    CI = (
        None if overlap_cost_prefix is None else cp.asarray(overlap_cost_prefix[I])
    )  # (n_cand, J+1)
    gI = None if groups is None else cp.asarray(groups[I])  # (n_cand,)
    c_p = 0.25  # |r_O|^2 >= |v_i + v_j|^2 / 4 on O

    def cos_bound(z, base_t, base_q, A, tau):
        return (base_t + cp.minimum(A, tau * z)) / cp.sqrt(
            cp.maximum(base_q + z * z, 1e-300)
        )

    for s in range(0, n_cand, row_block):
        S = best()
        if np.isfinite(S) and 2 * b_sorted[s] <= S:  # No pair left can beat the best
            break
        rows = slice(s, min(n_cand, s + row_block))
        n_col = (
            n_cand
            if not np.isfinite(S)
            else int(
                np.searchsorted(
                    -m_sorted[:n_cand], -(b_sorted[s] * (S - b_sorted[s])), side="left"
                )
            )
        )
        if n_col <= s + 1:
            break
        ri = cp.arange(rows.start, rows.stop)[:, None]
        row_ok = (
            (2 * bI[rows] > S)[:, None]
            if np.isfinite(S)
            else cp.ones((rows.stop - rows.start, 1), dtype=bool)
        )
        for c0 in range(s + 1, n_col, col_block):
            cols = slice(c0, min(n_col, c0 + col_block))
            ci = cp.arange(cols.start, cols.stop)[None, :]
            lo = cp.maximum(lI[rows, None], lI[None, cols])
            hi = cp.minimum(eI[rows, None], eI[None, cols])
            ok = (
                row_ok & (ci > ri) & (lo < hi) & (lI[rows, None] != lI[None, cols])
            )  # Overlapping, distinct starts
            if gI is not None:  # One of each group
                ok &= gI[rows, None] != gI[None, cols]
            lo, hi = cp.where(ok, lo, 0), cp.where(ok, hi, 0)
            A = bI[rows, None] * (Ct[ri, hi] - Ct[ri, lo]) + bI[None, cols] * (
                Ct[ci, hi] - Ct[ci, lo]
            )
            Qi = mI[rows, None] * (Cu[ri, hi] - Cu[ri, lo])
            Qj = mI[None, cols] * (Cu[ci, hi] - Cu[ci, lo])
            X = (U[rows] @ U[cols].T) * bI[rows, None] * bI[None, cols]
            B = mI[rows, None] + mI[None, cols]
            E = W[hi] - W[lo]
            base_t, base_q, tau = B - A, B - Qi - Qj, cp.sqrt(cp.maximum(E, 0.0))
            z_hi = cp.sqrt(cp.maximum(Qi + Qj + 2 * X, 0.0))
            z_lo = cp.minimum(
                cp.sqrt(cp.maximum(cp.maximum(Qi, Qj), c_p * (Qi + Qj + 2 * X))), z_hi
            )
            z_star = cp.where(
                base_t > 0, tau * base_q / cp.where(base_t > 0, base_t, 1.0), z_hi
            )
            z_kink = cp.where(tau > 0, A / cp.where(tau > 0, tau, 1.0), z_hi)
            bound = cp.maximum(
                cos_bound(z_lo, base_t, base_q, A, tau),
                cos_bound(z_hi, base_t, base_q, A, tau),
            )
            for z in (z_star, z_kink):
                bound = cp.maximum(
                    bound, cos_bound(cp.clip(z, z_lo, z_hi), base_t, base_q, A, tau)
                )
            bound = cp.minimum(bound, 1.0)
            pen = (
                0.0
                if CI is None
                else _masked_pair_cost(
                    CI[rows], CI[cols], lI[rows, None], lI[None, cols], hi
                )
            )
            bound = cp.where(ok, bound * bound - pen, -cp.inf)
            a, c = cp.nonzero(bound > value)
            if len(a) == 0:
                continue
            by_bound = cp.argsort(-bound[a, c])
            a, c = a[by_bound], c[by_bound]
            bounds = bound[a, c]
            for q0 in range(0, len(a), pair_block):  # Exactly, by bound first
                if float(bounds[q0]) <= value:
                    break
                qa, qc = a[q0 : q0 + pair_block], c[q0 : q0 + pair_block]
                i, j = rows.start + qa, cols.start + qc
                r = cp.maximum(U[i] * bI[i, None], U[j] * bI[j, None])
                y, z2 = r @ t, (r * r).sum(axis=1)
                val = cp.where(y > 0, y * y / cp.maximum(z2, 1e-300), -cp.inf) - (
                    pen[qa, qc] if CI is not None else 0.0
                )
                k = int(cp.argmax(val))
                if float(val[k]) > value:
                    value = float(val[k])
                    pair = sorted(
                        [int(I[int(i[k])]), int(I[int(j[k])])], key=lambda x: starts[x]
                    )
                    scale = float(y[k] / z2[k])
    return value, pair, scale


def _best_collapsed_pair(
    proj,
    starts,
    ends,
    cands,
    unit,
    row_block=512,
    col_block=16384,
    score="sum_norm",
    overlap_cost_prefix=None,
    groups=None,
):
    """
    Best pair of placements with strictly increasing starts, by the energy their collapsed
    alignment (the sum of the two) explains once L2-normalized (its squared cosine to the motif),
    exactly:

        "sum_norm": B^2 / (B + 2X) - the overlap cost,    B = b_i^2 + b_j^2,    X = b_i b_j g
        "lsq_norm": with the two scales x_i, x_j refit by non-negative least squares, the energy of
            that fit (its squared cosine, as it is at its least-squares scale): x_i b_i + x_j b_j =
            (B - 2 g b_i b_j) / (1 - g^2) if both x are non-negative, else the larger b^2 alone

    with g = <u_i, u_j> >= 0 and the overlap cost (overlap_cost_prefix) that of the later-starting
    placement, >= 0, for the positions the other covers.
    A pair that does not overlap scores B: the best is a running maximum of b^2 over ends. Overlap
    only lowers either score below B, so an overlapping pair can win only if its B beats the best
    so far: those pairs are searched in decreasing b^2 (on the GPU, in blocks), and the search
    stops once none left can.

    Arguments:
        proj: Projection b of each placement - np.array (K,)
        starts, ends: Window [start, end) of each placement - np.array (K,) of int
        cands: Candidate of each placement - np.array (K,) of int
        unit: Each candidate, unit norm, in the similarity space - list of np.array (M_c, D')
        row_block, col_block: Block sizes of the search - int
        score: "sum_norm" or "lsq_norm" - str
        overlap_cost_prefix: The overlap penalty as a cost table (the masked penalty, match_pos_penalty):
            the cost of an overlap of the first j positions of each placement, charged to the
            later-starting one of a pair (None: no penalty) - np.array (K, J+1)
        groups: Group (0, 1, ...) of each placement: pairs of two different groups only (None: any
            pair) - np.array (K,) of int, or None
    Returns:
        value: Best squared score (-inf: no pair) - float
        pair: The two placements, by start (None: no pair) - list of int
        scale: Scaling of the pair's subunits, times b: "sum_norm", the least-squares weight of
            the collapsed alignment, B / (B + 2X); "lsq_norm", each refit scale over its b, by start
            - float, or list of float ("lsq_norm")
    """
    K = len(proj)
    m = proj * proj  # (K,): Energy each placement explains alone
    P = int(ends.max()) + 1

    ## Pairs that do not overlap: Exactly
    value, pair = _best_disjoint_pair(m, starts, ends, groups)
    scale = 1.0

    ## Pairs that overlap: Both among the placements with m > value - max(m), by decreasing m
    order = np.argsort(-m, kind="stable")
    m_max = m[order[0]]
    n_cand = (
        K
        if not np.isfinite(value)
        else int(np.searchsorted(-m[order], -(value - m_max), side="left"))
    )
    if n_cand < 2:
        return value, pair, scale
    I = order[:n_cand]  # (n_cand,)
    U = cp.asarray(
        _placed_units(I, starts, ends, cands, unit, P)
    )  # Each placed candidate, flattened
    mI, bI, lI, eI = (cp.asarray(x[I]) for x in (m, proj, starts, ends))
    CI = (
        None if overlap_cost_prefix is None else cp.asarray(overlap_cost_prefix[I])
    )  # (n_cand, J+1)
    gI = None if groups is None else cp.asarray(groups[I])  # (n_cand,)
    m_sorted = m[I]  # Decreasing
    for s in range(0, n_cand, row_block):
        if m_sorted[s] + m_max <= value:  # No pair left can beat value
            break
        rows = slice(s, min(n_cand, s + row_block))
        n_col = (
            n_cand
            if not np.isfinite(value)
            else int(np.searchsorted(-m_sorted, -(value - m_sorted[s]), side="left"))
        )
        for c0 in range(0, n_col, col_block):
            cols = slice(c0, min(n_col, c0 + col_block))
            X = (U[rows] @ U[cols].T) * bI[rows, None] * bI[None, cols]  # (R, C)
            lo = cp.maximum(lI[rows, None], lI[None, cols])
            hi = cp.minimum(eI[rows, None], eI[None, cols])
            B = mI[rows, None] + mI[None, cols]
            ok = (
                (lo < hi) & (lI[rows, None] != lI[None, cols]) & (B > value)
            )  # Overlapping, distinct starts
            if gI is not None:  # One of each group
                ok &= gI[rows, None] != gI[None, cols]
            pen = (
                0.0
                if CI is None
                else _masked_pair_cost(
                    CI[rows], CI[cols], lI[rows, None], lI[None, cols], hi
                )
            )
            if (
                score == "lsq_norm"
            ):  # The refit scales x_i, x_j of the two (non-negative), or the better one alone
                b_i, b_j = bI[rows, None], bI[None, cols]
                g = cp.where(
                    b_i * b_j > 0, X / cp.where(b_i * b_j > 0, b_i * b_j, 1.0), 0.0
                )
                det = 1 - g * g
                x_i = (b_i - g * b_j) / cp.where(det > 1e-12, det, 1.0)
                x_j = (b_j - g * b_i) / cp.where(det > 1e-12, det, 1.0)
                both = (x_i >= 0) & (x_j >= 0) & (det > 1e-12)
                val = cp.where(
                    both,
                    x_i * b_i + x_j * b_j,
                    B - cp.minimum(mI[rows, None], mI[None, cols]),
                )
                val = val - pen
            else:
                val = B * B / cp.maximum(B + 2 * X, 1e-300) - pen
            val = cp.where(ok, val, -cp.inf)
            flat = int(cp.argmax(val))
            a, c = divmod(flat, val.shape[1])
            if float(val[a, c]) > value:
                i, jj = int(I[s + a]), int(I[c0 + c])
                value = float(val[a, c])
                pair = sorted([i, jj], key=lambda k: starts[k])
                if score == "lsq_norm":
                    if bool(both[a, c]):
                        ratio = lambda x, b: float(x / b) if float(b) > 0 else 0.0
                        by_row = {
                            i: ratio(x_i[a, c], b_i[a, 0]),
                            jj: ratio(x_j[a, c], b_j[0, c]),
                        }
                    else:  # The better one alone
                        by_row = {
                            i: float(mI[s + a] >= mI[c0 + c]),
                            jj: float(mI[s + a] < mI[c0 + c]),
                        }
                    scale = [by_row[k] for k in pair]
                else:
                    scale = float(B[a, c] / (B[a, c] + 2 * X[a, c]))
    return value, pair, scale


def _placed_units(rows, starts, ends, cands, unit, P):
    """Each placement of rows as its unit candidate placed at its start, flattened - np.array (len(rows), P * D')."""
    D = unit[0].shape[1]
    U = np.zeros((len(rows), P, D))
    for r, k in enumerate(rows):
        U[r, starts[k] : ends[k]] = unit[cands[k]]
    return U.reshape(len(rows), P * D)


def _set_overlap(members, proj, U):
    """X of a set: the sum over its pairs of b_i b_j <u_i, u_j> (U: its placed units, flattened, as members)."""
    return float(
        sum(
            proj[a] * proj[c] * float(U[x] @ U[y])
            for x, a in enumerate(members)
            for y, c in enumerate(members)
            if x < y
        )
    )


def _set_penalty(pre, js, starts, ends, member_cost):
    """
    Overlap penalty of each set pre + [j], j in js (placements): each member after the first, by
    start, charged by member_cost for the positions the earlier members cover (up to their furthest end).
    """
    sets = np.concatenate(
        [np.repeat(np.asarray(pre)[None, :], len(js), axis=0), np.asarray(js)[:, None]],
        axis=1,
    )
    return _sets_penalty(sets, starts, ends, member_cost)


def _sets_penalty(sets, starts, ends, member_cost):
    """Overlap penalty of each set of placements, a row of sets (as _set_penalty()) - np.array (S,)."""
    sets = np.take_along_axis(
        sets, np.argsort(starts[sets], axis=1, kind="stable"), axis=1
    )  # (S, N), by start
    reach = np.maximum.accumulate(ends[sets], axis=1)  # Furthest end up to each member
    return sum(
        member_cost(reach[:, x - 1], sets[:, x]) for x in range(1, sets.shape[1])
    )


def _best_collapsed_set(
    proj,
    starts,
    ends,
    cands,
    unit,
    n,
    value,
    chosen,
    seed=None,
    member_cost=None,
    floor=-np.inf,
    groups=None,
):
    """
    Best set of n >= 3 placements with distinct starts, by the energy their collapsed alignment, the
    sum (sum_norm), explains once L2-normalized (its squared cosine to the motif), exactly:

        B^2 / (B + 2X) - the overlap penalty,    B = sum_k b_k^2,    X = sum_{i<j} b_i b_j g_ij

    with g_ij = <u_i, u_j> >= 0 (nonzero only where the windows overlap) and the overlap penalty
    member_cost of each placement after the first, by start, for what the earlier ones cover. By branch and bound: X only grows as
    placements are added, and B^2 / (B + 2X) grows with B, so a set beginning with some placements
    scores at most B'^2 / (B' + 2X), X theirs and B' their B plus the largest b^2 still allowed (at
    most B'). Placements are taken by decreasing b^2, the last one for all candidates at once, from
    the best feasible set given (the best without overlaps, from the chain DP), and from the seed
    (the best set of n - 1) with its best extra placement, which is often close to the best. Each
    step first bounds all its candidates at once (their overlaps with the set's placements gathered
    from the placements covering each position), skipping those that cannot beat the best: the
    exact checks then visit the same sets in the same order, so the set found is the same.

    With groups (subunit_groups), the sets of one placement of each of the n groups: the seed (of n - 1 groups) gets
    a placement of the group it misses; a placement is searched only if its b^2 and the largest b^2 of each other
    group beat the best; and a set beginning with some placements is bounded with B' their B plus, for each group
    still missing, its largest b^2 left (each step's candidates at once).

    Arguments:
        proj, starts, ends, cands, unit: As _best_collapsed_pair()
        n: Number of placements - int >= 3
        value, chosen: Best squared score so far and its placements - float (-inf: none), list of int
        seed: The best set of n - 1 placements (None: none) - list of int
        member_cost: Overlap penalty of placements b, the earlier members of the set reaching E_before
            at the furthest, vectorized (None: no penalty) - function (E_before, b) -> np.array
        floor: Search only for sets scoring above it (-inf: every set): the best is then exact if it
            scores above floor, and otherwise the best feasible set found (value and chosen, the
            seed's extension) - float
        groups: Group of each placement, 0 to n - 1: sets of one placement of each group only (value and
            chosen, if given, must be one; None: any set) - np.array (K,) of int, or None
    Returns:
        value: Best squared score (-inf: no set) - float
        chosen: Its placements, by start - list of int
        scale: Least-squares weight of its collapsed alignment, B / (B + 2X) - float
    """
    K = len(proj)
    m = proj * proj
    P = int(ends.max()) + 1
    order = np.argsort(-m, kind="stable")
    ms = m[order]
    top = np.concatenate([[0.0], np.cumsum(ms)])  # top[k]: The k largest b^2, summed
    best = [value, list(chosen)]
    h = lambda B, X: B * B / np.maximum(B + 2 * X, 1e-300)

    def score(
        pre, js, U_pre, U_js, B, X
    ):  # Squared score of each set pre + [j], j in js
        Xn = (
            X + proj[js] * (proj[pre] @ (U_pre @ U_js.T))
            if len(pre)
            else np.zeros(len(js))
        )
        val = h(B + m[js], Xn)
        if member_cost is not None:
            val = val - _set_penalty(pre, js, starts, ends, member_cost)
        return val

    # The seed with its best extra placement (among the top ones by b^2, with a start of its own; groups: of the group
    # the seed misses)
    if (
        seed is not None
        and len(seed) == n - 1
        and (groups is None or len(set(groups[seed].tolist())) == n - 1)
    ):
        if groups is None:
            js = order[: min(K, 4096)]
            js = js[~np.isin(starts[js], starts[seed])]
            if (
                len(js) == 0
            ):  # The top ones all start where the seed does: the top ones that do not (a set, if one exists)
                js = order[~np.isin(starts[order], starts[seed])][:4096]
        else:
            js = order[
                ~np.isin(starts[order], starts[seed])
                & ~np.isin(groups[order], groups[seed])
            ][:4096]
        if len(js):
            U_seed = _placed_units(seed, starts, ends, cands, unit, P)
            Xs = _set_overlap(seed, proj, U_seed)
            val = score(
                np.asarray(seed),
                js,
                U_seed,
                _placed_units(js, starts, ends, cands, unit, P),
                m[seed].sum(),
                Xs,
            )
            a = int(np.argmax(val))
            if val[a] > best[0]:
                best[0], best[1] = float(val[a]), list(seed) + [int(js[a])]

    # Branch and bound over the placements that can be in a set beating the best and floor (b^2 + the n - 1 largest others);
    # none if the floor is 1 or more (a squared cosine is at most 1)
    bar = lambda: max(best[0], floor)
    if groups is not None:
        _best_group_set(
            proj,
            starts,
            ends,
            cands,
            unit,
            n,
            groups,
            order,
            best,
            bar,
            floor,
            member_cost,
            h,
        )
    n_cand = (
        0
        if groups is not None or floor >= 1.0
        else (
            K
            if not np.isfinite(bar())
            else int(np.searchsorted(-ms, -(bar() - top[n - 1]), side="left"))
        )
    )
    if n_cand >= n:
        I = order[:n_cand]
        U = _placed_units(I, starts, ends, cands, unit, P)
        mI, lI = ms[:n_cand], starts[I]
        cs = top[: n_cand + 1]
        # Bounds of every candidate of a step at once, to skip those that cannot beat the bar: the overlaps <u_p, u_k>
        # of the set's placements p with the candidates k (overlaps(): from the placements covering each position of
        # p's window), summed with their b_p (G), up to rounding (a margin keeps every candidate the exact checks below
        # could keep); the search, its order and every score are those of the exact checks, so the set found and its
        # score are unchanged
        bI, U_pos = proj[I], U.reshape(n_cand, P, -1)
        lengths = ends[I] - lI
        cover_k = np.repeat(
            np.arange(n_cand), lengths
        )  # Each (placement, position of its window), by position
        cover_x = (
            lI[cover_k]
            + np.arange(len(cover_k))
            - np.repeat(np.cumsum(lengths) - lengths, lengths)
        )
        by_xk = np.lexsort((cover_k, cover_x))
        cover_k, cover_x = cover_k[by_xk], cover_x[by_xk]
        cover_key = cover_x * n_cand + cover_k  # Increasing
        cover_u = U_pos[
            cover_k, cover_x
        ]  # (sum of lengths, D'): The placement's unit vector there
        margin = 1e-9

        def overlaps(
            p, lo, hi
        ):  # <u_p, u_k> of placement p with each placement k in [lo, hi), approximately
            xs = np.arange(lI[p], ends[I[p]]) * n_cand
            a, b = np.searchsorted(cover_key, xs + lo), np.searchsorted(
                cover_key, xs + hi
            )
            count = b - a
            e = np.repeat(a - np.cumsum(count) + count, count) + np.arange(
                int(count.sum())
            )
            dots = (cover_u[e] * U_pos[p][cover_x[e]]).sum(axis=1)
            return np.bincount(cover_k[e] - lo, weights=dots, minlength=hi - lo)

        def rec(
            pre, B, X, begin, G, last_member=None
        ):  # G: sum over pre of b_p <u_p, u_k>, by k (but last_member's)
            r = n - len(pre)
            if r == 1:  # The last placement: Every candidate left, at once
                J = (
                    n_cand
                    if not np.isfinite(bar())
                    else int(np.searchsorted(-mI, -(bar() - B), side="left"))
                )
                if J <= begin:
                    return
                js = np.arange(begin, J)
                free = np.ones(len(js), dtype=bool)
                for p in pre:
                    free &= lI[js] != lI[p]
                js = js[free]  # A start of its own
                if len(js) == 0:
                    return
                if np.isfinite(
                    bar()
                ):  # None beats the bar (the bound of each, up to rounding): skip them
                    if h(B + mI[js], X + bI[js] * G[js]).max() <= bar() - margin:
                        return  # Even without the last member's overlaps
                    if (
                        last_member is not None
                        and h(
                            B + mI[js],
                            X
                            + bI[js]
                            * (
                                G[js]
                                + bI[last_member]
                                * overlaps(last_member, begin, J)[js - begin]
                            ),
                        ).max()
                        <= bar() - margin
                    ):
                        return
                val = score(I[pre], I[js], U[pre], U[js], B, X)
                a = int(np.argmax(val))
                if val[a] > bar():
                    best[0], best[1] = float(val[a]), [int(I[x]) for x in pre] + [
                        int(I[js[a]])
                    ]
                return
            if (
                last_member is not None
            ):  # Its overlaps, with the placements this step and the next can take
                hi = n_cand  # Those with b^2 above bar - B - the r - 1 largest b^2 after begin (the bar only rises)
                if np.isfinite(bar()) and begin < n_cand:
                    reach = B + cs[min(begin + r - 1, n_cand)] - cs[begin]
                    hi = max(
                        begin,
                        int(
                            np.searchsorted(-mI, -(bar() - reach - margin), side="left")
                        ),
                    )
                G = G.copy()
                G[begin:hi] += bI[last_member] * overlaps(last_member, begin, hi)
            taken = set(lI[pre].tolist())
            idx = np.arange(begin, n_cand - r + 1)
            B_all = B + cs[idx + r] - cs[idx]  # As B_max below, for every candidate
            keep = idx
            if np.isfinite(
                bar()
            ):  # Those the loop below can recurse into, by the bar now (it only rises)
                stop = B_all <= bar()
                keep = idx[: int(np.argmax(stop)) if stop.any() else len(idx)]
                keep = keep[
                    h(B_all[keep - begin], X + bI[keep] * G[keep]) > bar() - margin
                ]
            last = (
                begin - 1
            )  # The loop below, as over every candidate: each one skipped would continue, or break here
            for i in keep.tolist():
                if (
                    np.isfinite(bar())
                    and (B_all[last + 1 - begin : i - begin] <= bar()).any()
                ):
                    break  # Placements further on only have smaller b^2
                last = i
                B_max = B + cs[i + r] - cs[i]  # This and the r - 1 largest after it
                if np.isfinite(bar()) and B_max <= bar():
                    break  # Placements further on only have smaller b^2
                if int(lI[i]) in taken:
                    continue
                X_i = X + (
                    proj[I[i]] * float(proj[I[pre]] @ (U[pre] @ U[i])) if pre else 0.0
                )
                if np.isfinite(bar()) and h(B_max, X_i) <= bar():
                    continue
                rec(pre + [i], B + mI[i], X_i, i + 1, G, i)

        rec([], 0.0, 0.0, 0, np.zeros(n_cand))

    value, chosen = best
    if not chosen:
        return value, [], 1.0
    chosen = sorted(chosen, key=lambda k: starts[k])
    U_c = _placed_units(chosen, starts, ends, cands, unit, P)
    B = float(m[chosen].sum())
    X = _set_overlap(chosen, proj, U_c)
    return value, chosen, B / (B + 2 * X) if B + 2 * X > 0 else 1.0


def _best_group_set(
    proj, starts, ends, cands, unit, n, groups, order, best, bar, floor, member_cost, h
):
    """
    The branch and bound of _best_collapsed_set() over the sets of one placement of each of the n groups (groups):
    updates best ([value, placements]) in place, from its bar (the best so far, or floor). Placements are taken by
    decreasing b^2 (order), each step's candidates at once: a placement of a group the set misses, with a start of its
    own, whose bound beats the bar, B'^2 / (B' + 2X) with X the set's with it and B' their B, its b^2 and, for each
    other group still missing, the largest b^2 after it; the last two placements for chunks of the second last at
    once. Only placements whose b^2 and the largest b^2 of each other group beat the bar are searched. The overlap <u_i, u_j> of two placements is gathered from their candidates'
    cross-correlation at the lag start_j - start_i, computed for each candidate as needed (against every other).
    """
    m = proj * proj
    finite = lambda: np.isfinite(bar())
    top_g = np.array(
        [m[groups == g].max() if (groups == g).any() else -np.inf for g in range(n)]
    )  # (n,)
    if floor >= 1.0 or not np.isfinite(top_g).all():
        return  # No set above floor (a squared cosine is at most 1), or a group without placements: no set
    others = (
        top_g.sum() - top_g[groups[order]]
    )  # The largest b^2 of each other group, summed, by placement (order)
    I = (
        order[m[order] + others > bar()] if finite() else order
    )  # (n_cand,): By decreasing b^2
    if len(I) < n:
        return
    mI, bI, lI, gI = m[I], proj[I], starts[I], groups[I]
    left = np.full(
        (n, len(I) + 1), -np.inf
    )  # left[g, i]: The largest b^2 of group g at i or after (-inf: none)
    for g in range(n):
        at = np.flatnonzero(gI == g)
        nxt = np.searchsorted(at, np.arange(len(I) + 1))
        left[g, nxt < len(at)] = mI[at[nxt[nxt < len(at)]]]

    # The overlap of two placements, <u_a at 0, u_b at d> for their candidates (a, b) and lag d = start_b - start_a
    # (-J < d < J), = sum_y u_b[y] u_a[y + d]: for each candidate a as needed, against every candidate b at every lag
    used = np.unique(cands[I])
    row = np.full(int(cands.max()) + 1, -1)
    row[used] = np.arange(len(used))
    rI = row[cands[I]]  # (n_cand,): Each placement's candidate, as a row of padded
    J = max(len(unit[c]) for c in used)
    padded = np.zeros((len(used), J, unit[used[0]].shape[1]))  # (C', J, D')
    for r, c in enumerate(used):
        padded[r, : len(unit[c])] = unit[c]
    flat = padded.reshape(len(used), -1)
    lag_rows = {}

    def lag_rows_of(
        rs,
    ):  # (len(rs), C', 2J - 1): <u_r at 0, u_b at d> for each r of rs, every candidate b, by d + J - 1
        new = [r for r in dict.fromkeys(np.asarray(rs).tolist()) if r not in lag_rows]
        if new:  # At once: (C', J D') @ (J D', len(new) (2J - 1))
            shifted = np.pad(
                padded[new], ((0, 0), (J - 1, J - 1), (0, 0))
            )  # u_r[y + d] at y + d + J - 1
            windows = np.lib.stride_tricks.sliding_window_view(
                shifted, J, axis=1
            )  # (len(new), 2J - 1, D', J)
            out = (
                flat @ windows.transpose(3, 2, 0, 1).reshape(flat.shape[1], -1)
            ).reshape(len(used), len(new), -1)
            for x, r in enumerate(new):
                lag_rows[r] = out[:, x]
        return np.stack([lag_rows[r] for r in np.asarray(rs).tolist()])

    lag_row = lambda r: lag_rows_of([r])[0]  # (C', 2J - 1)

    def overlap_X(
        pre, js
    ):  # sum over p in pre of b_p b_j <u_p, u_j>, for each j in js (indices into I)
        X = np.zeros(len(js))
        for p in pre:
            d = lI[js] - lI[p]
            X += bI[p] * np.where(
                np.abs(d) < J,
                lag_row(rI[p])[rI[js], np.clip(d + J - 1, 0, 2 * J - 2)],
                0.0,
            )
        return bI[js] * X

    def fresh(
        pre, js
    ):  # Placements js of a group and a start of their own (none of pre's)
        ok = np.ones(len(js), dtype=bool)
        for p in pre:
            ok &= (gI[js] != gI[p]) & (lI[js] != lI[p])
        return ok

    by_group = [
        np.flatnonzero(gI == g) for g in range(n)
    ]  # The placements of each group, by decreasing b^2
    m_by_group = [mI[at] for at in by_group]

    def last_two(
        pre, B, i, B_max, X_i, missing
    ):  # The last two placements: i and every k after it, by chunks of i
        for c0 in range(0, len(i), 64):
            js, Xj = i[c0 : c0 + 64], X_i[c0 : c0 + 64]
            if finite():  # The bar may have risen since
                keep = h(B_max[c0 : c0 + 64], Xj) > bar()
                js, Xj = js[keep], Xj[keep]
            if len(js) == 0:
                continue
            Bj = B + mI[js]
            # k: of the other group missing, after j, with h(B_j + b_k^2, X_j) > bar: B_j + b_k^2 above the root of
            # s^2 - bar s - 2 bar X_j (X only grows; a little below, for rounding)
            if finite() and bar() > 0:
                low = (bar() + np.sqrt(bar() * bar() + 8 * bar() * Xj)) / 2 - Bj - 1e-12
            else:
                low = np.full(len(js), -np.inf)
            rep, ks = [], []
            for g in missing:
                sel = np.flatnonzero(gI[js] != g)  # The j whose last group is g
                if len(sel) == 0:
                    continue
                at, m_at = by_group[g], m_by_group[g]
                lo = np.searchsorted(at, js[sel], side="right")  # After j
                hi = np.searchsorted(-m_at, -low[sel], side="left")  # b^2 above low
                count = np.maximum(hi - lo, 0)
                if count.sum() == 0:
                    continue
                rep.append(np.repeat(sel, count))
                ks.append(
                    at[
                        np.repeat(lo, count)
                        + np.arange(int(count.sum()))
                        - np.repeat(np.cumsum(count) - count, count)
                    ]
                )
            if not rep:
                continue
            rep, ks = np.concatenate(rep), np.concatenate(
                ks
            )  # (Q,): Each (j, k), j as an index into js
            keep = fresh(pre, ks) & (lI[ks] != lI[js[rep]])
            rep, ks = rep[keep], ks[keep]
            if len(ks) == 0:
                continue
            rows, inv = np.unique(rI[js], return_inverse=True)
            lags = lag_rows_of(rows)  # (R, C', 2J - 1): Each j's candidate
            d = lI[ks] - lI[js[rep]]
            g_jk = np.where(
                np.abs(d) < J,
                lags[inv[rep], rI[ks], np.clip(d + J - 1, 0, 2 * J - 2)],
                0.0,
            )
            val = h(
                Bj[rep] + mI[ks],
                Xj[rep] + overlap_X(pre, ks) + bI[js[rep]] * bI[ks] * g_jk,
            )
            if member_cost is not None:
                sets = np.concatenate(
                    [
                        np.repeat(I[pre][None, :], len(ks), axis=0),
                        I[js[rep]][:, None],
                        I[ks][:, None],
                    ],
                    axis=1,
                )
                val = val - _sets_penalty(sets, starts, ends, member_cost)
            a = int(np.argmax(val))
            if val[a] > bar():
                best[0], best[1] = float(val[a]), [int(I[x]) for x in pre] + [
                    int(I[js[rep[a]]]),
                    int(I[ks[a]]),
                ]

    def rec(pre, B, X, begin):
        r = n - len(pre)
        missing = [g for g in range(n) if g not in set(gI[pre].tolist())]
        i = np.arange(begin, len(I) - r + 1)
        i = i[fresh(pre, i)]
        B_max = (
            B + mI[i] + sum(np.where(gI[i] == g, 0.0, left[g, i + 1]) for g in missing)
        )  # -inf: a group none left
        keep = np.isfinite(B_max) & (
            (B_max > bar()) if finite() else True
        )  # h(B_max, X) <= B_max
        i, B_max = i[keep], B_max[keep]
        X_i = X + overlap_X(pre, i)
        if finite():
            keep = h(B_max, X_i) > bar()
            i, B_max, X_i = i[keep], B_max[keep], X_i[keep]
        if r == 2:
            last_two(pre, B, i, B_max, X_i, missing)
            return
        for x in range(len(i)):
            if finite() and h(B_max[x], X_i[x]) <= bar():
                continue  # The bar rose since
            rec(pre + [int(i[x])], B + mI[i[x]], float(X_i[x]), int(i[x]) + 1)

    rec([], 0.0, 0.0, 0)


# ZNF B1H alignment (run_modified_bellman_ford_alignment()): the mbf_score above which a ZNF's motif is called its
# direct motif, the best F1 on the ZNF B1H benchmark (znfs/smith-waterman, 2026-11-13) with the default penalties.
# The pipelines (pipeline/bpnet, pipeline/encode/encode_4: BellmanFordArgs.min_mbf_score) use 0.7.
ZNF_MIN_MBF_SCORE = 0.65


def run_modified_bellman_ford_alignment(
    target_motif,
    reference_motif,
    sim_threshold=0.0,
    overlap_penalty_f1=0.5,
    overlap_penalty_f2=0.5,
    skip_penalty_f1=0.1,
    skip_penalty_f2=0.1,
    skip_penalty_l1=0.1,
    skip_penalty_l2=0.1,
    global_exact=True,
    match_count_penalty=0.0,
    match_count_fraction=1.0,
    match_count_max=None,
    return_match_profile=False,
    return_matrices=False,
    label_unsigned=True,
    finger_length=3,
    ic_scale=False,
):
    """
    Aligns a chain of fixed-length finger motifs against a CWM, in the order and orientation
    given: unlike run_modified_bellman_ford_composite(), fingers keep their length and are not
    reordered, reverse complemented individually, or repeated. Each alignment pass matches every
    finger in one orientation (mbf_orient): "rev" aligns the whole chain reverse complemented,
    whose finger f is finger F-1-f reverse complemented; the finger indices of the results
    (actions, alignment tracks, aligned_motif_fs, mbf_scale_f) are then those of that chain.

    Every finger length, including 3 bp B1H zinc fingers, uses the generalized recurrence
    (calculate_modified_bellman_ford).

    A finger may overhang either end of the CWM, overlapping it by as little as 1 bp. Every CWM
    position in the results (actions, alignment tracks, columns of aligned_motif_fs) is padded
    by M-1: CWM position t is position t + M - 1.

    The score is a sum over the matched fingers of their window's energy (its share of the
    L2-normalized CWM's sum of squares) times their similarity to it, and the penalties are
    subtracted from it, in those units: a fraction of the CWM's energy. Overlapping fingers count
    the positions they share twice, so the default overlap penalties (0.5, more than nearly any
    window's energy) rule overlaps out, and the default gap penalty keeps fingers adjacent: on the
    ZNF B1H benchmark (znfs/smith-waterman, 2026-11-13: profile CWMs of 238 ZNFs with a direct
    motif), the best of a sweep of the six penalties (AUPR 0.36 -> 0.51 and best F1 0.55 -> 0.61
    from the former 0.02, 0.1, 0.1, 0.1, 0.02, 0.1). Calling a motif direct: ZNF_MIN_MBF_SCORE.

    Arguments:
        target_motif: CWM motif matrix (as CWM) - np.array of shape (L, D)
        reference_motif: Finger motif matrix (as IC-scaled PPM) - np.array of shape (F*M, D)
        sim_threshold: Minimum similarity to consider a match - float
        overlap_penalty_f1: Penalty for the first overlapping bp of two fingers - float >= 0
        overlap_penalty_f2: Penalty for each additional overlapping bp - float >= 0
        skip_penalty_f1: Penalty for skipping 1 finger - float >= 0
        skip_penalty_f2: Penalty for each additional finger skipped in a row - float >= 0
        skip_penalty_l1: Penalty for the first CWM position of a gap between two fingers
            - float >= 0
        skip_penalty_l2: Penalty for each additional CWM position of a gap - float >= 0
            (Every penalty is subtracted from the score.)
        global_exact: Find the best alignment exactly, keeping the best alignment of every state
            (CWM positions and fingers skipped since the last match, fingers matched) in each DP
            cell; otherwise keep one per cell, which is faster but, with a penalty, can miss the
            best alignment (default: True) - bool
        match_count_penalty: Penalty per finger matched: keeps the alignment with the N that
            maximizes its best score with N matches - match_count_penalty * N, and subtracts
            match_count_penalty * N from mbf_score (see calculate_modified_bellman_ford())
            - float >= 0
        match_count_fraction: Keep the fewest matches whose penalized best score reaches this
            fraction of the maximum; 1 keeps the maximum (default: 1) - float in (0, 1]
        match_count_max: Most fingers matched, whatever the penalty and fraction (None: no
            limit) (default: None) - int >= 1, or None. Only the local alignment is chosen (and
            limited): the remaining alignment still adds the fingers left after it (see
            _run_modified_bellman_ford()).
        return_match_profile: Also return mbf_profile - bool
        return_matrices: Also return the full DP matrices. They are large and no known caller
            reads them, so they default to None - bool
        label_unsigned: Compare the absolute values of the motifs (unsigned); if False, compare the
            signed motifs on 8 channels, so that a negative region only matches a negative finger
            (see run_modified_bellman_ford_composite()) (default: True) - bool
        finger_length: Length of each finger motif - int (M)
        ic_scale: IC-scale the CWM and the fingers (once, before any calculation), so that
            every similarity, match score and scaling uses the IC-scaled motifs; pass motifs
            that are not IC-scaled already (the B1H PPM fingers usually are). The global
            IC-scale setting is ignored (default: False) - bool

    Returns:
        mbf_score: Modified Bellman-Ford score of optimal alignment - float

        sim_score: MotifCompendium similarity score of optimal alignment - float

        aligned_motif_fs: Aligned finger motifs (IC-scaled, if ic_scale) - np.array of shape
        (F, L+2M-2, D)

        mbf_orient: Optimal orientation ("for" or "rev") - str

        mbf_align_f: Finger alignment indices - list of int

        mbf_align_l: CWM alignment indices (padded) - list of int

        mbf_scale_f: Finger scaling projection - np.array of shape (F,)

        mbf_actions: Optimal alignment arrangement - list of str

        H_final: Best score of an alignment ending at each DP cell - np.array of shape
        (F+1, L+3M-2), None unless requested

        state_final: H, the best score, by DP cell and state, and the state axes ("H", "axes"; see
        calculate_modified_bellman_ford()) - dict, None unless requested

        mbf_profile: Best score of an alignment with exactly N matches, by N (0: empty; -inf:
        impossible) - np.array, only if return_match_profile
    """
    subunit_motif_stack = reference_motif.reshape(
        -1, finger_length, reference_motif.shape[-1]
    )  # (F, M, D)
    return _run_modified_bellman_ford(
        target_motif=target_motif,
        subunit_motif_stack=subunit_motif_stack,
        sim_threshold=sim_threshold,
        overlap_penalty_f1=overlap_penalty_f1,
        overlap_penalty_f2=overlap_penalty_f2,
        skip_penalty_f1=skip_penalty_f1,
        skip_penalty_f2=skip_penalty_f2,
        skip_penalty_l1=skip_penalty_l1,
        skip_penalty_l2=skip_penalty_l2,
        return_matrices=return_matrices,
        label_unsigned=label_unsigned,
        global_exact=global_exact,
        match_count_penalty=match_count_penalty,
        match_count_fraction=match_count_fraction,
        match_count_max=match_count_max,
        return_match_profile=return_match_profile,
        ic_scale=ic_scale,
    )


def _run_modified_bellman_ford(
    target_motif,
    subunit_motif_stack,
    sim_threshold,
    overlap_penalty_f1,
    overlap_penalty_f2,
    skip_penalty_f1,
    skip_penalty_f2,
    skip_penalty_l1,
    skip_penalty_l2,
    return_matrices,
    label_unsigned,
    global_exact=True,
    match_count_penalty=0.0,
    match_count_fraction=1.0,
    match_count_max=None,
    return_match_profile=False,
    ic_scale=False,
):
    """
    Aligns a chain of fixed-length finger motifs against a motif, for any finger length M > 1.
    The fingers are matched in both orientations (mbf_orient), placed as given, and, after the
    local alignment, the fingers left after it are aligned to the rest of the motif (globally),
    so that every finger is accounted for: their matches are added to the alignment, but not to
    mbf_score.

    The target is padded with M-1 zeros on either side, so that a finger may overhang either
    end, overlapping the target by as little as 1 bp. Every motif position in the results is in
    these padded coordinates: target position t is position t + M - 1.

    Arguments:
        target_motif: Target motif - np.array of shape (L, D)
        subunit_motif_stack: Stack of subunit motifs - np.array of shape (F, M, D)
        sim_threshold: Minimum similarity to consider a match - float
        overlap_penalty_f1: Penalty for the first overlapping bp of two fingers - float >= 0
        overlap_penalty_f2: Penalty for each additional overlapping bp - float >= 0
        skip_penalty_f1: Penalty for skipping 1 finger - float >= 0
        skip_penalty_f2: Penalty for each additional finger skipped in a row - float >= 0
        skip_penalty_l1: Penalty for the first motif position of a gap - float >= 0
        skip_penalty_l2: Penalty for each additional motif position of a gap - float >= 0
        return_matrices: Also return the full DP matrices. They are large and no known caller
            reads them, so they default to None - bool
        label_unsigned: Compare absolute values (unsigned); if False, signed motifs on 8 channels
            - bool
        global_exact: Keep the best alignment of every state in each DP cell (exact), rather
            than one alignment per cell - bool
        match_count_penalty, match_count_fraction, match_count_max: Choose (and limit) the number
            of matches of the local alignment (see calculate_modified_bellman_ford()) - float
            >= 0, float in (0, 1], int >= 1 or None
        return_match_profile: Also return mbf_profile - bool
        ic_scale: IC-scale the target and the fingers, once, before any calculation (the
            global IC-scale setting is ignored) - bool

    Returns:
        mbf_score: Modified Bellman-Ford score of optimal alignment - float
        sim_score: MotifCompendium similarity score of optimal alignment - float
        aligned_motif_fs: Aligned finger motifs - np.array of shape (F, L+2M-2, D)
        mbf_orient: Optimal orientation ("for" or "rev") - str
        mbf_align_f: Finger alignment indices, one per column ('-': none; see _alignment_tracks()) - list
        mbf_align_l: Motif alignment indices, one per column ('-': none) - list
        mbf_scale_f: Finger scaling projection - np.array of shape (F,)
        mbf_actions: Optimal alignment arrangement - list of str
        H_final: Best score of an alignment ending at each DP cell - np.array of shape
            (F+1, L+3M-2), None unless requested
        state_final: H, the best score, by DP cell and state, and the state axes ("H", "axes"; see
            calculate_modified_bellman_ford()) - dict, None unless requested
        mbf_profile: Best score of a local alignment with exactly N matches, by N - np.array,
            only if return_match_profile
    """
    ## Preprocess motifs
    F, M, D = subunit_motif_stack.shape  # (F, M, D)

    # IC-scale: Only once, here
    if ic_scale:
        target_motif = utils_motif.ic_scale(target_motif)
        subunit_motif_stack = utils_motif.ic_scale(subunit_motif_stack)

    # Unsigned: Absolute value
    if label_unsigned:
        target_motif = np.abs(target_motif)  # Absolute value (L, D)
        subunit_motif_stack = np.abs(subunit_motif_stack)  # Absolute value (F, M, D)

    # Target motif: Pad M-1 zeros on either side, so that every window overlaps it by 1 bp or more
    target_motif = np.pad(target_motif, ((M - 1, M - 1), (0, 0)))  # (L+2M-2, D)

    ## Dimensions: Padded
    L, D = target_motif.shape  # (L, D)
    L_M_1 = L - M + 1  # (L-M+1)

    # Normalize
    target_motif_norm = target_motif / np.linalg.norm(
        target_motif, axis=(0, 1), keepdims=True
    )  # L2 normalize, per motif
    subunit_motif_norms = np.linalg.norm(
        subunit_motif_stack, axis=(1, 2), keepdims=True
    )
    subunit_motif_stack_norm = subunit_motif_stack / np.where(
        subunit_motif_norms == 0, 1, subunit_motif_norms
    )  # L2 normalize, per motif (all-zero subunits stay zero)

    # Target motif: Unroll
    target_motif_norm_unroll = _unroll_motif(
        target_motif_norm, M, np
    )  # (L-M+1, finger_length M, D)
    target_motif_norm_unroll_cp = _unroll_motif(
        cp.asarray(target_motif_norm), M, cp
    )  # (L-M+1, finger_length M, D)
    target_motif_norm_unroll_importance = (
        target_motif_norm_unroll * target_motif_norm_unroll
    ).sum(
        axis=(1, 2)
    )  # (L - M + 1) (L2 norm, of each M-mer)

    # Subunit motifs
    subunit_motif_stack_norm_cp = cp.asarray(subunit_motif_stack_norm)  # (F, M, D)

    ## Calculate similarities: On 8 channels (the positive and negative part of each base apart), as
    # MotifCompendium's similarity, so that a signed window only matches a subunit of the same sign.
    # Unsigned motifs have no negative part, so 4 channels give the same similarities. The 8
    # channels are laid out so that [::-1, ::-1] still reverse complements
    if label_unsigned:
        sim_stack_cp, sim_windows_cp = (
            subunit_motif_stack_norm_cp,
            target_motif_norm_unroll_cp,
        )
    else:
        sim_stack_cp = cp.asarray(
            utils_similarity._motif_4_to_8(subunit_motif_stack_norm)
        )  # (F, M, 8)
        sim_windows_cp = cp.asarray(
            utils_similarity._motif_4_to_8(target_motif_norm_unroll)
        )  # (L-M+1, M, 8)
    sims_ff = compute_aligned_similarity(sim_stack_cp, sim_windows_cp)  # (F, L-M+1)
    # Reverse: The whole chain reverse complemented (finger f: finger F-1-f, reverse complemented)
    sims_fr = compute_aligned_similarity(
        sim_stack_cp[::-1, ::-1, ::-1], sim_windows_cp
    )  # (F, L-M+1)

    ## Run Modified Bellman-Ford: Local
    (
        mbf_score,
        mbf_orient,
        mbf_actions,
        mbf_state,
        H_final,
        state_final,
        mbf_profile,
    ) = calculate_modified_bellman_ford(
        matrix_l=target_motif_norm,
        matrix_f=subunit_motif_stack_norm,
        sim_for=sims_ff,
        sim_rev=sims_fr,
        scale_factor=target_motif_norm_unroll_importance,
        sim_threshold=sim_threshold,
        overlap_penalty_f1=overlap_penalty_f1,
        overlap_penalty_f2=overlap_penalty_f2,
        skip_penalty_f1=skip_penalty_f1,
        skip_penalty_f2=skip_penalty_f2,
        skip_penalty_l1=skip_penalty_l1,
        skip_penalty_l2=skip_penalty_l2,
        global_exact=global_exact,
        match_count_penalty=match_count_penalty,
        match_count_fraction=match_count_fraction,
        match_count_max=match_count_max,
        return_match_profile=return_match_profile,
        alignment_type="local",
        return_matrices=return_matrices,
    )

    ## Add remaining global alignment
    remain_f, remain_l = _next_unused_indices(
        mbf_actions, M
    )  # First unused finger / motif index
    if mbf_orient == "rev":
        remain_sim = sims_fr
    else:
        remain_sim = sims_ff

    if len(mbf_actions) > 0 and remain_f < F and remain_l < L_M_1:
        (_, _, remain_actions, _, H_remain, state_remain, _) = (
            calculate_modified_bellman_ford(
                matrix_l=target_motif_norm[remain_l:],
                matrix_f=subunit_motif_stack_norm[remain_f:],
                sim_for=remain_sim[remain_f:, remain_l:],
                sim_rev=remain_sim[remain_f:, remain_l:],
                scale_factor=target_motif_norm_unroll_importance[remain_l:],
                sim_threshold=sim_threshold,
                overlap_penalty_f1=overlap_penalty_f1,
                overlap_penalty_f2=overlap_penalty_f2,
                skip_penalty_f1=skip_penalty_f1,
                skip_penalty_f2=skip_penalty_f2,
                skip_penalty_l1=skip_penalty_l1,
                skip_penalty_l2=skip_penalty_l2,
                global_exact=global_exact,
                alignment_type="global",
                initial_state=mbf_state,  # Continues the local alignment
                initial_f_idx=remain_f,
                initial_l_idx=remain_l,
                orientations=(mbf_orient,),
                return_matrices=return_matrices,
            )
        )

        # Update final alignments
        mbf_actions = mbf_actions + remain_actions
        if return_matrices:
            H_final[remain_f + 1 :, remain_l + M :] = H_remain[
                1:, M:
            ]  # With local shifts
            state_final["remain"] = state_remain

    ## Retrieve alignments
    if len(mbf_actions) == 0:  # No alignment found: Return empty alignment
        aligned_motif_fs = np.zeros((F, L, D))
        mbf_scale_f = np.zeros(F)
        mbf_align_f, mbf_align_l = _alignment_tracks([], F, M, L)
        sim_score = 0.0
    else:
        (aligned_motif_fs, mbf_scale_f, mbf_align_f, mbf_align_l) = (
            get_alignment_modified_bellman_ford(
                matrix_l=target_motif_norm,
                matrix_f=(
                    subunit_motif_stack_norm
                    if mbf_orient == "for"
                    else subunit_motif_stack_norm[::-1, ::-1, ::-1]
                ),
                scale_factor=target_motif_norm_unroll_importance,
                mbf_actions=mbf_actions,
            )
        )

        ## Calculate similarity score
        aligned_motif_fs_collapse = aligned_motif_fs.sum(axis=0)
        max_len = max(L, aligned_motif_fs_collapse.shape[0])
        with _ic_scale_off():
            sim_score, _, _ = utils_similarity.compute_similarities(
                [
                    utils_motif.pad_motif(
                        aligned_motif_fs_collapse[np.newaxis, :, :], max_len
                    ),
                    utils_motif.pad_motif(target_motif[np.newaxis, :, :], max_len),
                ],
                [(0, 1)],
            )[0]
        sim_score = float(
            np.asarray(sim_score).reshape(-1)[0]
        )  # A float, not a (1, 1) array

    outputs = (
        mbf_score,
        sim_score,
        aligned_motif_fs,
        mbf_orient,
        mbf_align_f,
        mbf_align_l,
        mbf_scale_f,
        mbf_actions,
        H_final,
        state_final,
    )
    return outputs + (mbf_profile,) if return_match_profile else outputs


def _next_unused_indices(mbf_actions, finger_length):
    """
    First unused finger index and first unused motif position, after an alignment.

    A matched finger occupies finger_length positions, so the motif index advances past the
    whole footprint of the last match (the final action itself may be an F-overlap or a skip).

    Arguments:
        mbf_actions: Alignment arrangement - list of str
        finger_length: Length of each finger motif - int (M)
    Returns:
        remain_f: First unused finger index - int
        remain_l: First unused motif position - int
    """
    if len(mbf_actions) == 0:
        return 0, 0

    last_action = mbf_actions[-1]
    remain_f = int(last_action.split("@")[0][1:]) + 1  # Last used finger index
    remain_l = int(last_action.split("@")[-1][1:]) + 1  # Last used motif index

    # Match: The finger occupies finger_length positions
    for action in reversed(mbf_actions):
        if action.split("@")[1] == "match":
            remain_l = max(remain_l, int(action.split("@")[-1][1:]) + finger_length)
            break

    return remain_f, remain_l


#############
# UNROLLING #
#############
def _unroll_motif(motif, M, xp):
    """
    Unravels (L, K) --> (L-M+1, M, K), by gathering each window directly.
    Arguments:
        motif: np.array of shape (L, K)
        M: Window size - int
        xp: np or cp
    """
    L, K = motif.shape
    assert L >= M
    windows = xp.arange(M)[:, None] + xp.arange(L - M + 1)[None, :]  # (M, L-M+1)
    unrolled_motif = motif[windows].transpose((1, 0, 2))  # (L-M+1, M, K)
    assert unrolled_motif.shape == (L - M + 1, M, K)
    return unrolled_motif


##############
# SIMILARITY #
##############
def compute_aligned_similarity(x, y):
    """Computes the cosine similarity of a (N, L, K) tensor with a (M, L, K) tensor, for any number of
    channels K (4, or 8 for signed motifs) (0 for an all-zero motif)."""
    x = cp.asarray(x)
    y = cp.asarray(y)
    N, L, K = x.shape
    M = y.shape[0]
    x_norms = cp.linalg.norm(x, axis=(1, 2), keepdims=True)
    y_norms = cp.linalg.norm(y, axis=(1, 2), keepdims=True)
    x_normalized = x / cp.where(x_norms == 0, 1, x_norms)
    y_normalized = y / cp.where(y_norms == 0, 1, y_norms)
    x_2d = x_normalized.reshape(N, L * K)
    y_2d = y_normalized.reshape(M, L * K)
    result = _to_numpy(x_2d @ y_2d.T)  # (N, M) numpy array
    assert result.shape == (N, M), f"Expected ({N}, {M}), got {result.shape}"
    return result


###################
# BELLMAN-FORD  #
###################
def _previous_state(H, A, idx_f, idx_l, initial_score):
    """
    Score and arrangement of a previous DP cell (frozen 3 bp recurrence only).

    Out-of-range cells (reachable in global alignment, where the matrices are not padded)
    are unvisited, not wrap-around neighbours.
    """
    if idx_f < 0 or idx_l < 0:
        return initial_score, []
    return H[idx_f, idx_l], A[idx_f][idx_l]


def _check_penalty(penalty, name):
    """
    A penalty: a number >= 0, which is subtracted from the score. (Penalties used to be given
    as numbers <= 0, and added; the string 'l2_norm' was removed.)
    """
    if isinstance(penalty, str):
        raise ValueError(
            f"{name} must be a number >= 0, got {penalty!r} ('l2_norm' was removed)"
        )
    if not penalty >= 0:
        raise ValueError(
            f"{name} must be >= 0 (penalties are subtracted from the score), got {penalty}"
        )
    return penalty


def _num_overlap(l, l_j, finger_length):
    """Positions shared by fingers at l and l_j, truncated at the start of the matrix."""
    return min(finger_length - (l - l_j), l)


def _calculate_overlap_penalties(
    l, l_j, finger_length, overlap_penalty_f1, overlap_penalty_f2
):
    """
    Penalty for placing a finger at motif position l, when the nearest previously placed
    finger sits at motif position l_j (frozen 3 bp recurrence only).

    The leftmost overlapping position is charged overlap_penalty_f1 and the rest
    overlap_penalty_f2, over the overlap truncated at the start of the matrix.

    Returns:
        penalties: Penalty for each overlapping position, left to right - list of float
    """
    num_overlap = max(0, _num_overlap(l, l_j, finger_length))
    if num_overlap == 0:
        return []
    return [overlap_penalty_f1] + [overlap_penalty_f2] * (num_overlap - 1)


def _overlap_actions(f, l, num_overlap, initial_f_idx, initial_l_idx):
    """Gap positions inserted into the motif, for an overlap of num_overlap positions."""
    return [
        f"F{f + initial_f_idx}@F-overlap@L{l - num_overlap + i + initial_l_idx}"
        for i in range(num_overlap)
    ]


def _diagonal_actions(
    f, l, k, num_overlap, initial_f_idx, initial_l_idx, guard_negative
):
    """
    Arrangement added by diagonal k: the overlap gaps, the match, and the k-1 skipped
    motif positions the diagonal steps over.

    guard_negative drops skipped positions that fall before the start of the matrix. The
    frozen 3 bp recurrence emits them unguarded, so it passes False to stay bit-identical.
    """
    actions = _overlap_actions(f, l, num_overlap, initial_f_idx, initial_l_idx) + [
        f"F{f + initial_f_idx}@match@L{l + initial_l_idx}"
    ]
    for i in range(1, k):
        if guard_negative and l - i < 0:
            continue
        actions.append(f"F{f + initial_f_idx}@L-skip@L{l - i + initial_l_idx}")
    return actions


def _calculate_finger_skip_penalty(prev_actions, skip_penalty_f1, skip_penalty_f2):
    """
    Penalty for leaving a finger unused (frozen 3 bp recurrence only). A run of g
    consecutively skipped fingers costs skip_penalty_f1 + (g-1) * skip_penalty_f2.

    Consecutive finger skips all sit at the same motif position, so the run is detected from
    the most recent action of the previous cell rather than from a position distance.
    """
    if skip_penalty_f1 == skip_penalty_f2:
        return skip_penalty_f1
    if len(prev_actions) > 0 and prev_actions[0].split("@")[1] == "F-skip":
        return skip_penalty_f2  # Repeated: Extra penalty
    return skip_penalty_f1


def _extract_best_alignment(H, A, alignment_type, F, L_M_1, shift_idx_f, shift_idx_l):
    """
    Best score and arrangement of a filled DP matrix (frozen 3 bp recurrence only).

    Only rows 0..F-1 and columns 0..L_M_1-1 (plus the shifts) are ever visited, so the global
    alignment reads its final row and column from there rather than from the matrix edges.
    """
    if alignment_type == "local":
        best_idx = H.argmax()
        best_i, best_j = np.unravel_index(best_idx, H.shape)
        best_score = float(H.flatten()[best_idx])
        best_actions = A[best_i][best_j]
    elif alignment_type == "global":
        last_f = F - 1 + shift_idx_f
        last_l = L_M_1 - 1 + shift_idx_l
        last_H = np.concatenate([H[last_f, : last_l + 1], H[: last_f + 1, last_l]])
        last_A = [A[last_f][j] for j in range(last_l + 1)] + [
            A[i][last_l] for i in range(last_f + 1)
        ]
        best_idx = last_H.argmax()
        best_score = float(last_H.flatten()[best_idx])
        best_actions = last_A[best_idx]
    return best_score, best_actions


#############
# DP STATES #
#############
_EMPTY_STATE = {
    "H_match": 0.0,
    "H_penalty_overlap_f": 0.0,
    "H_penalty_skip_f": 0.0,
    "H_penalty_skip_l": 0.0,
    "F_total": 0,
}


def _state_space(
    finger_length,
    overlap_penalty_f1,
    overlap_penalty_f2,
    skip_penalty_f1,
    skip_penalty_f2,
    skip_penalty_l1,
    skip_penalty_l2,
    num_f_total,
):
    """
    The states of a DP cell: everything that decides how an alignment can continue from it.

    Keeping only the best alignment of a cell would lose a better one whenever the next
    penalty depends on how the cell was reached, so a cell can keep the best alignment of every
    state (a triple of indices):
        L_skip: Motif positions since the last match: -1 (no match yet), 0 .. M, or M+1 (M+1
            or more). The next finger's overlap and gap penalties depend on it. Past M+1, the
            gap before any later finger is 2 bp or more, so each further position adds exactly
            skip_penalty_l2 to its penalty: that is charged as the position is passed.
        F_skip: Fingers skipped since the last match: 0, or 1 (1 or more). The next finger skip
            costs skip_penalty_f1 or skip_penalty_f2.
        F_total: Matches so far (0 .. num_f_total-1), to choose and limit the number of matches.
    An axis has a single value when no penalty depends on it, so zero penalties cost nothing.

    Of an alignment, a cell keeps only its score H (H_match minus its penalties), in a last axis
    of length 1 ("parts"). (The three penalty sums of the alignment found are recovered from its
    moves: see _path_state().)

    Penalties are given as numbers >= 0, and the tables hold what each move adds to the score:
    minus the penalty. A gap of G bp costs skip_penalty_l1 + (G - 1) * skip_penalty_l2, as an
    overlap of o bp costs overlap_penalty_f1 + (o - 1) * overlap_penalty_f2.

    Both engines use the same states. The exact engine (_row_candidates()) indexes its matrices
    by them; one state per cell (_one_state_row_candidates()) stores the state of its alignment
    with it, as a flat index, and moves it with the tables by state (diag_to, down_to, ...).

    Arguments:
        finger_length: Length of each finger motif - int (M)
        overlap_penalty_f1, overlap_penalty_f2, skip_penalty_f1, skip_penalty_f2,
            skip_penalty_l1, skip_penalty_l2: Penalties - float >= 0
        num_f_total: Values of F_total (1: not tracked) - int
    Returns:
        space - SimpleNamespace:
            M, shape (of the states), states (flat index of each state), d0 (index of L_skip = 0)
            overlap_f, skip_l: Overlap and gap charges (minus the penalties) of diagonal k, by
                L_skip index - np.array (M+1, nD), and as lists (overlap_list, skip_list)
            right_from, right_to: The right move's source and target L_skip indices
            skip_f1, skip_f2, skip_l2: Charges (minus the penalties)
            By state (flat index), as lists: d_of (L_skip index), count (F_total), diag_to (the
                state after a match; None past the last F_total), down_to and down_pen (after a
                finger skip, and its charge), right_state and right_pen (after a motif skip, and
                its charge; None: none); and start_state
    """
    M = finger_length
    track_l = not (
        overlap_penalty_f1 == 0
        and overlap_penalty_f2 == 0
        and skip_penalty_l1 == 0
        and skip_penalty_l2 == 0
    )
    track_f = skip_penalty_f1 != skip_penalty_f2
    nD = M + 3 if track_l else 1  # L_skip: -1, 0, ..., M+1
    nF = 2 if track_f else 1
    nN = num_f_total
    shape = (nD, nF, nN)
    states = np.arange(nD * nF * nN).reshape(shape)
    d0 = 1 if track_l else 0

    # Diagonal k, from L_skip: The distance to the previous match is d = L_skip + k
    overlap_f = np.zeros((M + 1, nD))
    skip_l = np.zeros((M + 1, nD))
    if track_l:
        for k in range(1, M + 1):
            for L_skip in range(M + 2):
                d = L_skip + k
                if d < M:  # Overlap: (M - d) bp
                    overlap_f[k, L_skip + 1] = -(
                        overlap_penalty_f1 + (M - d - 1) * overlap_penalty_f2
                    )
                elif d > M:  # Gap: (d - M) bp
                    skip_l[k, L_skip + 1] = -(
                        skip_penalty_l1 + (d - M - 1) * skip_penalty_l2
                    )

    # The moves, by state
    d_of, count, diag_to, down_to, down_pen, right_state, right_pen = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for d, f_skip, n in np.ndindex(*shape):
        d_of.append(d)
        count.append(n)
        diag_to.append(
            int(states[d0, 0, n + 1])
            if n + 1 < nN
            else (int(states[d0, 0, 0]) if nN == 1 else None)
        )
        down_to.append(int(states[d, nF - 1, n]))
        down_pen.append(-skip_penalty_f2 if f_skip == 1 else -skip_penalty_f1)
        if nD == 1 or d == 0:  # Untracked, or no match yet: Stays
            right_state.append(int(states[d, f_skip, n]))
            right_pen.append(None)
        elif d < M + 2:  # L_skip + 1
            right_state.append(int(states[d + 1, f_skip, n]))
            right_pen.append(None)
        else:  # M+1 or more: The next gap grows by 1 bp
            right_state.append(int(states[d, f_skip, n]))
            right_pen.append(-skip_penalty_l2)

    return SimpleNamespace(
        M=M,
        shape=shape,
        states=states,
        d0=d0,
        overlap_f=overlap_f,
        skip_l=skip_l,
        overlap_list=overlap_f.tolist(),
        skip_list=skip_l.tolist(),
        right_from=np.array(
            [0] + list(range(1, M + 2))
        ),  # L_skip -1 stays -1; D -> D + 1
        right_to=np.array([0] + list(range(2, M + 3))),
        skip_f1=-skip_penalty_f1,
        skip_f2=-skip_penalty_f2,
        skip_l2=-skip_penalty_l2,
        d_of=d_of,
        count=count,
        diag_to=diag_to,
        down_to=down_to,
        down_pen=down_pen,
        right_state=right_state,
        right_pen=right_pen,
        start_state=int(states[d0, 0, 1 if nN > 1 else 0]),
    )


def _state_value(parts):
    """Value of states, from their parts (last axis): their score H, as a new array."""
    return parts[..., 0].copy()


def _initial_parts(space, initial_state):
    """Parts (see _state_space()) of the alignment that a DP starts from."""
    H_match = initial_state["H_match"]
    return [
        H_match
        - (
            initial_state["H_penalty_overlap_f"]
            + initial_state["H_penalty_skip_f"]
            + initial_state["H_penalty_skip_l"]
        )
    ]


def _offer(best, target, candidate, candidate_move, candidate_source):
    """Takes a candidate for the target states where it is strictly better (earlier candidates win ties)."""
    value, parts, move, source = best
    candidate_value = _state_value(candidate)
    current = value[target]
    better = candidate_value > current
    if not better.any():
        return
    value[target] = np.where(better, candidate_value, current)
    parts[target] = np.where(better[..., None], candidate, parts[target])
    move[target] = np.where(better, candidate_move, move[target])
    source[target] = np.where(better, candidate_source, source[target])


def _row_candidates(space, parts, i, j0, j1, match_scores, matchable):
    """
    The diagonal and down candidates (see _cell_candidates()) of DP cells (i, j0 .. j1-1), at
    once: they only depend on row i-1.

    Returns:
        best: value, parts, move and source of the best candidate of each state, by cell -
            list of np.array (j1-j0, *space.shape), parts with a last axis of 1 (H)
    """
    M = space.M
    nD, nF, nN = space.shape
    n = j1 - j0
    parts_best = np.zeros((n,) + space.shape + (1,))
    parts_best[..., 0] = -np.inf  # Unreachable
    best = [
        np.full((n,) + space.shape, -np.inf),
        parts_best,
        np.full((n,) + space.shape, -1),
        np.zeros((n,) + space.shape, dtype=int),
    ]
    cells = (slice(None),)

    # Diagonal k: Match, to L_skip = 0, F_skip = 0 and F_total + 1, from the best source state
    if matchable.any():
        n_from, n_to = (
            (slice(0, 1), slice(0, 1)) if nN == 1 else (slice(0, nN - 1), slice(1, nN))
        )
        # Without L_skip states, the right move is free and keeps the state, so row i-1 never
        # decreases along j: diagonal 1 is never beaten (and wins ties), so it is the only one tried
        for k in range(1, M + 1 if nD > 1 else 2):
            candidate = parts[i - 1, j0 - k : j1 - k].copy()
            candidate[..., 0] += match_scores[:, None, None, None]
            candidate[..., 0] += space.overlap_f[k][None, :, None, None]
            candidate[..., 0] += space.skip_l[k][None, :, None, None]
            candidate[~matchable, ..., 0] = -np.inf
            candidate = candidate.reshape(n, nD * nF, nN, 1)
            if nD * nF == 1:  # One source state per F_total: Nothing to choose
                picked = candidate[:, 0]
                picked_source = np.broadcast_to(space.states.reshape(1, nN), (n, nN))
            else:
                first = _state_value(candidate).argmax(axis=1)  # By cell and F_total
                picked = np.take_along_axis(candidate, first[:, None, :, None], axis=1)[
                    :, 0
                ]
                picked_source = space.states.reshape(nD * nF, nN)[first, np.arange(nN)]
            _offer(
                best,
                cells + (space.d0, 0, n_to),
                picked[:, n_from],
                k - 1,
                picked_source[:, n_from],
            )

    # Down: Skip the finger, to F_skip = 1 or more
    below = parts[i - 1, j0:j1]
    if nF == 1:
        candidate = below.copy()
        candidate[..., 0] += space.skip_f1
        _offer(best, cells, candidate, M, space.states)
    else:
        for f_skip, skip_penalty in ((0, space.skip_f1), (1, space.skip_f2)):
            candidate = below[:, :, f_skip].copy()
            candidate[..., 0] += skip_penalty
            _offer(
                best, cells + (slice(None), 1), candidate, M, space.states[:, f_skip]
            )
    return best


def _cell_candidates(space, parts, i, j, match_score, matchable, allow_start, best):
    """
    Best alignment of every state of DP cell (i, j), from its source cells.

    The fill and the traceback both call this (after _row_candidates()): the traceback finds
    each move by recomputing it from the same stored inputs, with the same operations, rather
    than from a stored matrix of moves.

    Candidates, in tie-break order (the first maximum wins, as np.argmax), and their move:
        0 .. M-1: Diagonal k = 1..M: Match, from (i-1, j-k)
        M: Down: Skip the finger, from (i-1, j)
        M+1: Right: Skip a motif position, from (i, j-1)
        M+2: Start: A new alignment, with this match first (local alignment only)
    Within a move, source states are taken in index order.

    Arguments:
        space: DP states - see _state_space()
        parts: DP matrices: The parts of the best alignment of each state (see _state_space())
            - np.array (rows, cols, *space.shape, 1)
        i, j: DP cell - int
        match_score: scale_factor * similarity at the cell - float
        matchable: Similarity above sim_threshold - bool
        allow_start: Local alignment - bool
        best: The cell's diagonal and down candidates (see _row_candidates()), completed in place
            - list of np.array (space.shape)
    Returns:
        best: value, parts, move (-1: unreachable) and source (the state of the source cell, as
            a flat index) of each state - list of np.array (space.shape)
    """
    M = space.M
    nD, nF, nN = space.shape

    # Right: Skip a motif position, to L_skip + 1 (no match yet: stays -1)
    left = parts[i, j - 1]
    if nD == 1:
        _offer(best, (slice(None),), left, M + 1, space.states)
    else:
        _offer(
            best,
            (space.right_to,),
            left[space.right_from],
            M + 1,
            space.states[space.right_from],
        )
        # L_skip M+1 or more: The next gap grows by 1 bp, which costs skip_penalty_l2
        capped = left[M + 2].copy()
        capped[..., 0] += space.skip_l2
        _offer(best, (M + 2,), capped, M + 1, space.states[M + 2])

    # Start: A new local alignment, at this match
    if matchable and allow_start:
        n_1 = 1 if nN > 1 else 0
        candidate = np.zeros((1, 1))
        candidate[0, 0] = match_score
        _offer(
            best,
            (space.d0, 0, slice(n_1, n_1 + 1)),
            candidate,
            M + 2,
            np.zeros(1, dtype=int),
        )
    return best


def _fill_modified_bellman_ford(
    space, match_scores, matchable, initial_state, allow_start, num_cols
):
    """
    Fills the DP matrices of one orientation.

    Row 0 and the first M columns stand for the cells before the matrix: they hold the
    initial state (an empty alignment, or the alignment that a global alignment continues).

    Arguments:
        match_scores: scale_factor * similarity - np.array (F, L-M+1)
        matchable: Similarity above sim_threshold - np.array of bool (F, L-M+1)
    Returns:
        parts: The parts of the best alignment of each cell and state (see _state_space()) -
            np.array (F+1, num_cols, *space.shape, 1)
    """
    F, L_M_1 = match_scores.shape
    M = space.M
    parts = np.zeros((F + 1, num_cols) + space.shape + (1,))
    parts[..., 0] = -np.inf  # Unreachable
    init_val = _initial_parts(space, initial_state)[0]
    n_init = initial_state["F_total"] if space.shape[2] > 1 else 0
    continuing = (not allow_start) and (initial_state["F_total"] > 0)
    if continuing:
        d_cont = M if space.shape[0] > 1 else 0
        parts[0, M - 1, d_cont, 0, n_init, 0] = init_val
        if space.shape[0] == 1:
            parts[0, M:num_cols, 0, 0, n_init, 0] = init_val
        else:
            if M < num_cols:
                parts[0, M, M + 1, 0, n_init, 0] = init_val
            if M + 1 < num_cols:
                parts[0, M + 1, M + 2, 0, n_init, 0] = init_val
            if M + 2 < num_cols:
                t = np.arange(1, num_cols - (M + 1))
                parts[0, M + 2 : num_cols, M + 2, 0, n_init, 0] = (
                    init_val + t * space.skip_l2
                )
        f_skip_col = 1 if space.shape[1] > 1 else 0
        parts[1:, M - 1, d_cont, f_skip_col, n_init, 0] = (
            init_val + space.skip_f1 + np.arange(F) * space.skip_f2
        )
    else:
        initial = (
            slice(None),
            slice(None),
            0,
            0,
            n_init,
        )
        parts[initial] = [init_val]

    # A row that cannot match, under a free finger skip, is the row above: its cells take the
    # cell above (down, first) or the cell to the left, which the row above already took
    free_down = space.shape[1] == 1 and space.skip_f1 == 0
    for f in range(F):
        if free_down and not matchable[f].any():
            parts[f + 1] = parts[f]
            continue
        value = _row_candidates(
            space, parts, f + 1, M, M + L_M_1, match_scores[f], matchable[f]
        )[0]
        parts[f + 1, M : M + L_M_1, ..., 0] = _complete_row(
            space,
            value,
            parts[f + 1, M - 1, ..., 0],
            match_scores[f],
            matchable[f],
            allow_start,
        )
    return parts


def _complete_row(space, value, left, match_scores, matchable, allow_start):
    """
    The score H of every state of the DP cells of a row (columns M .. M+L-M), from their diagonal
    and down candidates (value: see _row_candidates()) and the cell left of the row (left): with
    the right moves and the starts of _cell_candidates(), for the whole row at once. A cell's H is
    the maximum over its candidates, so the order they are taken in (the tie-break of moves, which
    the traceback recomputes with _cell_candidates()) does not change it, and each H is computed
    with the same operations as cell by cell: the right move is a running maximum (L_skip -1, or
    untracked), a shift by one cell (L_skip + 1), and, for L_skip M+1 or more, skip_l2 added per
    position, cell by cell.

    Arguments:
        space: DP states - see _state_space()
        value: Best diagonal or down candidate of each state, by cell - np.array (L-M+1, *space.shape)
        left: H of the cell left of the row (the initial state) - np.array (space.shape)
        match_scores, matchable: Of the row's cells - np.array (L-M+1,)
        allow_start: Local alignment - bool
    Returns:
        H - np.array (L-M+1, *space.shape)
    """
    M = space.M
    H = value.copy()
    if allow_start:  # Start: A new local alignment at a match
        n_1 = 1 if space.shape[2] > 1 else 0
        H[:, space.d0, 0, n_1] = np.maximum(
            H[:, space.d0, 0, n_1], np.where(matchable, match_scores, -np.inf)
        )
    if space.shape[0] == 1:  # L_skip untracked: The right move keeps the state
        return np.maximum.accumulate(np.concatenate([left[None], H]), axis=0)[1:]
    H[:, 0] = np.maximum.accumulate(np.concatenate([left[None, 0], H[:, 0]]), axis=0)[
        1:
    ]  # No match yet: stays
    for d in range(2, M + 2):  # L_skip + 1, from the cell to the left (complete)
        H[:, d] = np.maximum(
            H[:, d], np.concatenate([left[None, d - 1], H[:-1, d - 1]])
        )
    entering = np.maximum(
        H[:, M + 2], np.concatenate([left[None, M + 1], H[:-1, M + 1]])
    )  # L_skip M+1 or more
    current = left[M + 2]
    for j in range(
        len(H)
    ):  # Staying: The next gap grows by 1 bp (skip_l2), position by position
        current = np.maximum(entering[j], current + space.skip_l2)
        H[j, M + 2] = current
    return H


def _best_cell(score, local, finger_length, F, L_M_1):
    """
    Best (cell, state) of filled matrices: the first maximum anywhere for a local alignment
    (as np.argmax), else in the last row or column (as _extract_best_alignment()).

    Returns:
        best_score: Its score - float
        best_cell: (i, j, L_skip, F_skip, F_total indices) - tuple of int
    """
    if local:
        best = int(score.argmax())
        return float(score.flat[best]), tuple(
            int(x) for x in np.unravel_index(best, score.shape)
        )

    M = finger_length
    last_i, last_j = F, M + L_M_1 - 1
    cells = [(last_i, j) for j in range(M, last_j + 1)] + [
        (i, last_j) for i in range(1, last_i + 1)
    ]
    candidates = np.stack([score[cell].reshape(-1) for cell in cells])
    best = int(candidates.argmax())
    c, s = divmod(best, candidates.shape[1])
    return (
        float(candidates.flat[best]),
        cells[c] + tuple(int(x) for x in np.unravel_index(s, score.shape[2:])),
    )


def _traceback_step(option, f, l, i, j, finger_length):
    """
    A move of the traceback (see _cell_candidates()), from DP cell (i, j) of finger f and motif
    position l back to its source cell.

    Returns:
        step: (action, finger, motif position, diagonal k: 0 for a start or a skip) - tuple
        i, j: Source cell - int
        started: The move starts the alignment - bool
    """
    M = finger_length
    if option < M:  # Diagonal k: Match
        return ("match", f, l, option + 1), i - 1, j - (option + 1), False
    if option == M:  # Down: Skip finger
        return ("F-skip", f, l, 0), i - 1, j, False
    if option == M + 1:  # Right: Skip motif position
        return ("L-skip", f, l, 0), i, j - 1, False
    return ("match", f, l, 0), i, j, True  # Start: The first match


def _traceback(moves_at, i, j, row, finger_length, F, L_M_1, continuing=False):
    """
    Moves of the best alignment ending at row (a state, or one alignment) of DP cell (i, j),
    back to the first cell of the matrix it leaves, or to its start. Either engine gives each
    move by recomputing it (moves_at(i, j): the move and source row of every row of the cell).

    Returns:
        steps: (action, finger, motif position, diagonal k: 0 for a start or a skip), in
            alignment order - list of tuple
    """
    M = finger_length
    steps = []
    started = False
    while (
        1 <= i <= F and M <= j < M + L_M_1
    ):  # Visited cells: The rest hold the initial state
        move, source = moves_at(i, j)
        option = int(move[row])
        assert option >= 0, f"Unreachable row {row} at cell {(i, j)}"
        row = int(source[row])
        step, i, j, started = _traceback_step(option, i - 1, j - M, i, j, M)
        steps.append(step)
        if started:
            break
    if continuing and not started:
        if i == 0 and j >= M:
            for l in range(j - M, -1, -1):
                steps.append(("L-skip", -1, l, 0))
        elif j == M - 1 and i >= 1:
            for f in range(i - 1, -1, -1):
                steps.append(("F-skip", f, -1, 0))
    return steps[::-1]


def _path_state(steps, space, match_scores, initial_state, continuing=False):
    """
    H_match, the three penalty sums and F_total of an alignment, and its score, from its moves:
    each move is charged as the DP charges it (see _cell_candidates()), in order, from
    initial_state.

    Returns:
        state: H_match, H_penalty_overlap_f, H_penalty_skip_f, H_penalty_skip_l (each >= 0) and
            F_total - dict
        score: H_match - the three penalty sums - float
    """
    M = space.M
    track_l = space.shape[0] > 1
    state = dict(initial_state)
    d, f_skip = (
        M if (track_l and continuing) else 0,
        0,
    )  # L_skip index (0: no match yet; M: L_skip=M-1 when continuing), fingers skipped since the last match
    # The tables hold charges (minus the penalties): Penalty sums subtract them
    for action, f, l, k in steps:
        if action == "match":
            if k == 0:  # Start: A new alignment
                state, d, k = dict(_EMPTY_STATE), 0, 1
            state["H_match"] += match_scores[f, l]
            state["H_penalty_overlap_f"] -= space.overlap_list[k][d]
            state["H_penalty_skip_l"] -= space.skip_list[k][d]
            state["F_total"] += 1
            d, f_skip = space.d0, 0
        elif action == "F-skip":
            state["H_penalty_skip_f"] -= (
                space.skip_f2 if f_skip > 0 and space.shape[1] > 1 else space.skip_f1
            )
            f_skip += 1
        elif track_l and d == M + 2:  # L-skip, past M+1: The next gap grows by 1 bp
            state["H_penalty_skip_l"] -= space.skip_l2
        elif track_l and d > 0:  # L-skip
            d += 1
    score = (
        state["H_match"]
        - state["H_penalty_overlap_f"]
        - state["H_penalty_skip_f"]
        - state["H_penalty_skip_l"]
    )
    return state, score


def _path_actions(steps, finger_length, initial_f_idx, initial_l_idx):
    """
    Arrangement of an alignment's moves, in alignment order: each match brings the gaps of its
    overlap with the previous match, and the motif positions its diagonal steps over (see
    _diagonal_actions()).
    """
    actions = []
    last_l = None  # Motif position of the previous match
    for action, f, l, k in steps:
        if action != "match":
            actions.append(f"F{f + initial_f_idx}@{action}@L{l + initial_l_idx}")
            continue
        num_overlap = 0
        if last_l is not None and l - last_l < finger_length:
            num_overlap = max(0, _num_overlap(l, last_l, finger_length))
        actions.extend(
            reversed(
                _diagonal_actions(
                    f,
                    l,
                    max(k, 1),
                    num_overlap,
                    initial_f_idx,
                    initial_l_idx,
                    guard_negative=True,
                )
            )
        )
        last_l = l
    return actions


def _state_matrices(space, parts, score):
    """
    DP matrices of an exact fill, with only the state axes that a penalty depends on.

    Returns:
        H_final: Best score of an alignment ending at each cell - np.array (rows, cols)
        state_final: H, the score of the best alignment of each cell and state, and the value of each state axis (L_skip M+1 is "M+1 or more"; F_skip 1 is
            "1 or more") - dict
    """
    names = ("L_skip", "F_skip", "F_total")
    values = (np.arange(-1, space.M + 2), np.arange(2), np.arange(space.shape[2]))
    keep = [n > 1 for n in space.shape]
    shape = score.shape[:2] + tuple(n for n, k in zip(space.shape, keep) if k)
    state_final = {"H": parts[..., 0].reshape(shape)}
    state_final["axes"] = {
        name: value for name, value, k in zip(names, values, keep) if k
    }
    H_final = score.reshape(score.shape[:2] + (-1,)).max(axis=-1)
    return H_final, state_final


def _trace_all_states(
    space,
    parts,
    score,
    match_scores,
    matchable,
    allow_start,
    cell,
    return_matrices,
    continuing=False,
):
    """
    The best alignment ending at a (cell, state) of an exact fill.

    Returns:
        steps: Its moves (see _traceback()) - list of tuple
        matrices: H_final and state_final (see _state_matrices()), None unless return_matrices - tuple
    """
    F, L_M_1 = match_scores.shape
    M = space.M

    def moves_at(i, j):
        f, l = i - 1, j - M
        row = _row_candidates(
            space,
            parts,
            i,
            j,
            j + 1,
            match_scores[f, l : l + 1],
            matchable[f, l : l + 1],
        )
        _, _, move, source = _cell_candidates(
            space,
            parts,
            i,
            j,
            match_scores[f, l],
            matchable[f, l],
            allow_start,
            [x[0] for x in row],
        )
        return move.reshape(-1), source.reshape(-1)

    row = int(np.ravel_multi_index(cell[2:], space.shape))
    steps = _traceback(
        moves_at, cell[0], cell[1], row, M, F, L_M_1, continuing=continuing
    )
    return steps, _state_matrices(space, parts, score) if return_matrices else None


def _best_by_count(score):
    """
    Best (cell, state) of a local alignment for each F_total (the last axis of score): the first
    maximum, as np.argmax.

    Returns:
        best_score: Best score by F_total - np.array (num_n,)
        best_cell: Its (cell, state), by F_total - list of tuple of int
    """
    num_n = score.shape[-1]
    by_row = score.reshape(
        score.shape[0], -1, num_n
    )  # DP row by DP row: argmax(axis=0) is strided
    best = np.full(num_n, -np.inf)
    rows = np.zeros(num_n, dtype=np.int64)
    for i in range(by_row.shape[0]):
        block = by_row[i]
        row_max = block.max(axis=0)
        better = np.flatnonzero(
            row_max > best
        )  # Strictly: The first maximum wins, as np.argmax
        if better.size:
            best[better] = row_max[better]
            rows[better] = i * block.shape[0] + block[:, better].argmax(axis=0)
    best_cell = [
        tuple(int(x) for x in np.unravel_index(r * num_n + n, score.shape))
        for n, r in enumerate(rows)
    ]
    return best, best_cell


def _select_match_count(mbf_profile, match_count_penalty, match_count_fraction):
    """
    Number of matches N to align with, from the best score with exactly N matches (mbf_profile):
    the smallest N whose penalized score, mbf_profile[N] - match_count_penalty * N, reaches
    match_count_fraction of its maximum. With a fraction of 1, that is the N that maximizes it
    (the fewest matches, on ties). N = 0 (the empty alignment, score 0) is always a candidate.
    """
    penalized = mbf_profile - match_count_penalty * np.arange(len(mbf_profile))
    return int(np.flatnonzero(penalized >= match_count_fraction * penalized.max())[0])


def _max_matches(F, L_M_1, max_count):
    """
    Most matches an alignment can have: one per finger and per motif position, and at most
    max_count (None: no limit). The F_total axis stops there, so no alignment with more is kept.
    """
    return min(F, L_M_1) if max_count is None else min(F, L_M_1, max_count)


def _align_all_states(
    finger_length,
    penalties,
    match_scores,
    matchable,
    initial_state,
    allow_start,
    num_cols,
    return_matrices,
    profile=False,
    max_count=None,
):
    """
    Best alignment of one orientation, exactly: each DP cell keeps the best alignment of every
    state (see _state_space()).

    With profile (local alignment only), F_total is a state, so that the best alignment with
    exactly N matches is known for every N (at most max_count: see _max_matches()).

    Returns:
        Without profile:
            best_score: Score of the best alignment - float
            best_steps: Its moves (see _traceback()) - list of tuple
            best_matrices: H_final and state_final (see _state_matrices()), None unless
                return_matrices - tuple
        With profile:
            mbf_profile: Best score with exactly N matches, by N (-inf: impossible) - np.array
            trace: The steps and matrices of the best alignment with N matches, for N - function
    """
    M = finger_length
    F, L_M_1 = match_scores.shape
    num_f_total = initial_state["F_total"] + _max_matches(F, L_M_1, max_count) + 1
    space = _state_space(M, *penalties, num_f_total if profile else 1)
    parts = _fill_modified_bellman_ford(
        space, match_scores, matchable, initial_state, allow_start, num_cols
    )
    score = _state_value(parts)  # Score of the alignment ending at each cell and state

    continuing = (not allow_start) and (initial_state["F_total"] > 0)
    if not profile:
        best_score, cell = _best_cell(score, allow_start, M, F, L_M_1)
        best_steps, best_matrices = _trace_all_states(
            space,
            parts,
            score,
            match_scores,
            matchable,
            allow_start,
            cell,
            return_matrices,
            continuing=continuing,
        )
        return best_score, best_steps, best_matrices

    mbf_profile, best_cells = _best_by_count(score)

    def trace(n):
        return _trace_all_states(
            space,
            parts,
            score,
            match_scores,
            matchable,
            allow_start,
            best_cells[n],
            return_matrices,
        )

    return mbf_profile, trace


##########################
# DP: ONE STATE PER CELL #
##########################
def _one_state_row_candidates(
    space, parts, states, i, j0, j1, match_scores, matchable, by_count
):
    """
    The diagonal and down candidates of DP cells (i, j0 .. j1-1), as _row_candidates(), when
    each cell keeps one alignment rather than the best of every state: one row or, by_count,
    one row per F_total. A row holds the alignment's parts (as the exact engine's, see
    _state_space()) and, rather than being indexed by its state, its state (a flat index into
    space.shape, which covers only the states a penalty depends on). A row's value is its H.

    Arguments:
        space: DP states - see _state_space()
        parts, states: Rows of each DP cell: parts (tuple, or None: no alignment) and state -
            list of list of list
        i, j0, j1: DP cells - int
        match_scores, matchable: Of cells j0 .. j1-1 - list of float, list of bool
        by_count: One row per F_total - bool
    Returns:
        best: By cell, and by row: [value, parts, state, move, source row] - list of list of list
    """
    M = space.M
    overlap_f, skip_l = space.overlap_list, space.skip_list
    d_of, diag_to, down_to, down_pen = (
        space.d_of,
        space.diag_to,
        space.down_to,
        space.down_pen,
    )
    num_rows = len(parts[i - 1][j0])
    best = []
    for j, match_score, ok in zip(range(j0, j1), match_scores, matchable):
        cell_best = []
        for row in range(num_rows):
            row_best = [-math.inf, None, 0, -1, row]

            # Diagonal k: Match, from the row with one match less (by_count) or the row
            source = row - 1 if by_count else row
            if ok and source >= 0:
                for k in range(1, M + 1):
                    p = parts[i - 1][j - k][source]
                    if p is None:
                        continue
                    s = states[i - 1][j - k][source]
                    s_to = diag_to[s]
                    if s_to is None:
                        continue
                    d = d_of[s]
                    candidate = (p[0] + match_score + overlap_f[k][d] + skip_l[k][d],)
                    value = candidate[0]
                    if value > row_best[0]:  # Strictly: Earlier candidates win ties
                        row_best = [value, candidate, s_to, k - 1, source]

            # Down: Skip the finger
            p = parts[i - 1][j][row]
            if p is not None:
                s = states[i - 1][j][row]
                s_to = down_to[s]
                candidate = (p[0] + down_pen[s],)
                value = candidate[0]
                if value > row_best[0]:
                    row_best = [value, candidate, s_to, M, row]
            cell_best.append(row_best)
        best.append(cell_best)
    return best


def _one_state_cell_candidates(
    space, parts, states, i, j, match_score, matchable, allow_start, by_count, best
):
    """
    The right and start candidates of DP cell (i, j), as _cell_candidates(), when each cell
    keeps one alignment (see _one_state_row_candidates()).

    Arguments:
        best: The cell's diagonal and down candidates, by row (see _one_state_row_candidates()),
            completed in place - list of list
    Returns:
        best: By row: [value, parts, state, move, source row] - list of list
    """
    M = space.M
    right_state, right_pen = space.right_state, space.right_pen

    # Right: Skip a motif position (past M+1: the next gap grows by 1 bp, which costs skip_penalty_l2)
    for row, row_best in enumerate(best):
        p = parts[i][j - 1][row]
        if p is None:
            continue
        s = states[i][j - 1][row]
        s_to, charge = right_state[s], right_pen[s]
        if charge is not None:
            p = (p[0] + charge,)
        value = p[0]
        if value > row_best[0]:
            row_best[:] = [value, p, s_to, M + 1, row]

    # Start: A new local alignment, at this match
    row = 1 if by_count else 0
    if matchable and allow_start and row < len(best):
        s_to = space.start_state
        candidate = (match_score,)
        value = candidate[0]
        if value > best[row][0]:
            best[row][:] = [value, candidate, s_to, M + 2, row]
    return best


def _fill_one_state(
    space, match_scores, matchable, initial_state, allow_start, num_cols, by_count
):
    """
    Fills the DP matrices of one orientation, keeping one alignment per cell or, by_count, per
    cell and F_total (see _one_state_row_candidates()), as _fill_modified_bellman_ford().

    Returns:
        parts, states: Rows of each DP cell (see _one_state_row_candidates()) - list of list of
            list (F+1, num_cols, rows)
        score: Value of each row - np.array (F+1, num_cols, rows)
    """
    F, L_M_1 = match_scores.shape
    M = space.M
    num_rows = space.shape[2] if by_count else 1
    initial_row = initial_state["F_total"] if by_count else 0
    initial_parts = tuple(_initial_parts(space, initial_state))
    n_init = initial_state["F_total"] if space.shape[2] > 1 else 0
    initial_value = initial_parts[0]
    continuing = (not allow_start) and (initial_state["F_total"] > 0)
    if continuing:
        unreachable_parts = [None] * num_rows
        unreachable_states = [0] * num_rows
        unreachable_values = [-math.inf] * num_rows
        parts = [[unreachable_parts] * num_cols for _ in range(F + 1)]
        states = [[unreachable_states] * num_cols for _ in range(F + 1)]
        score = [[unreachable_values] * num_cols for _ in range(F + 1)]

        def _seed_cell(i_c, j_c, d_c, f_skip_c, val_c):
            p_c = list(unreachable_parts)
            s_c = list(unreachable_states)
            v_c = list(unreachable_values)
            p_c[initial_row] = (val_c,)
            s_c[initial_row] = int(space.states[d_c, f_skip_c, n_init])
            v_c[initial_row] = val_c
            parts[i_c][j_c] = p_c
            states[i_c][j_c] = s_c
            score[i_c][j_c] = v_c

        d_cont = M if space.shape[0] > 1 else 0
        _seed_cell(0, M - 1, d_cont, 0, initial_value)
        for j_c in range(M, num_cols):
            if space.shape[0] == 1:
                _seed_cell(0, j_c, 0, 0, initial_value)
            elif j_c == M:
                _seed_cell(0, j_c, M + 1, 0, initial_value)
            elif j_c == M + 1:
                _seed_cell(0, j_c, M + 2, 0, initial_value)
            else:
                _seed_cell(
                    0,
                    j_c,
                    M + 2,
                    0,
                    initial_value + (j_c - (M + 1)) * space.skip_l2,
                )
        f_skip_col = 1 if space.shape[1] > 1 else 0
        for i_c in range(1, F + 1):
            _seed_cell(
                i_c,
                M - 1,
                d_cont,
                f_skip_col,
                initial_value + space.skip_f1 + (i_c - 1) * space.skip_f2,
            )
    else:
        initial_index = int(space.states[0, 0, n_init])
        empty_parts, empty_states, empty_values = (
            [None] * num_rows,
            [0] * num_rows,
            [-math.inf] * num_rows,
        )
        empty_parts[initial_row], empty_states[initial_row], empty_values[initial_row] = (
            initial_parts,
            initial_index,
            initial_value,
        )
        parts = [[empty_parts] * num_cols for _ in range(F + 1)]
        states = [[empty_states] * num_cols for _ in range(F + 1)]
        score = [[empty_values] * num_cols for _ in range(F + 1)]

    match_scores, matchable = match_scores.tolist(), matchable.tolist()
    for f in range(F):
        row = _one_state_row_candidates(
            space,
            parts,
            states,
            f + 1,
            M,
            M + L_M_1,
            match_scores[f],
            matchable[f],
            by_count,
        )
        for l in range(L_M_1):
            best = _one_state_cell_candidates(
                space,
                parts,
                states,
                f + 1,
                l + M,
                match_scores[f][l],
                matchable[f][l],
                allow_start,
                by_count,
                row[l],
            )
            score[f + 1][l + M] = [b[0] for b in best]
            parts[f + 1][l + M] = [b[1] for b in best]
            states[f + 1][l + M] = [b[2] for b in best]
    return parts, states, np.array(score)


def _one_state_matrices(space, parts, states, score):
    """
    DP matrices of a one-state fill, as _state_matrices().

    Returns:
        H_final: Score of the best alignment kept at each cell - np.array (rows, cols)
        state_final: H, the score of the alignment kept at each cell (or
            by_count, at each cell and F_total: "axes"), and its state, by the fields a penalty
            depends on (L_skip M+1 is "M+1 or more"; F_skip 1 is "1 or more") - dict
    """
    num_rows = score.shape[-1]
    unreachable = (-np.inf,)
    values = np.array(
        [
            [[p if p is not None else unreachable for p in cell] for cell in row]
            for row in parts
        ],
        dtype=float,
    )  # (rows, cols, rows of a cell, parts)
    fields = np.unravel_index(
        np.array(states), space.shape
    )  # L_skip index, F_skip, F_total
    if num_rows == 1:
        values, fields = values[:, :, 0], tuple(field[:, :, 0] for field in fields)
    state_final = {"H": values[..., 0]}
    for name, field, size, offset in zip(
        ("L_skip", "F_skip", "F_total"), fields, space.shape, (-1, 0, 0)
    ):
        if size > 1:
            state_final[name] = field + offset
    state_final["axes"] = {} if num_rows == 1 else {"F_total": np.arange(num_rows)}
    return score.max(axis=-1), state_final


def _align_one_state(
    finger_length,
    penalties,
    match_scores,
    matchable,
    initial_state,
    allow_start,
    num_cols,
    return_matrices,
    profile=False,
    max_count=None,
):
    """
    Best alignment of one orientation, keeping one alignment per DP cell (see
    _one_state_row_candidates()).

    Faster than _align_all_states(), and the same without penalties. With them, the alignment a
    cell keeps is not always the one that continues best, so the best alignment can be missed.

    With profile (local alignment only), a cell keeps one alignment per F_total, so that an
    alignment with exactly N matches is known for every N. When no penalty depends on L_skip or
    F_skip, that is exact, and done by _align_all_states(), which is faster.

    Returns: as _align_all_states(), with matrices from _one_state_matrices()
    """
    M = finger_length
    F, L_M_1 = match_scores.shape
    if profile and _state_space(M, *penalties, 1).shape[:2] == (1, 1):
        return _align_all_states(
            M,
            penalties,
            match_scores,
            matchable,
            initial_state,
            allow_start,
            num_cols,
            return_matrices,
            profile=True,
            max_count=max_count,
        )

    num_f_total = initial_state["F_total"] + _max_matches(F, L_M_1, max_count) + 1
    space = _state_space(M, *penalties, num_f_total if profile else 1)
    parts, states, score = _fill_one_state(
        space,
        match_scores,
        matchable,
        initial_state,
        allow_start,
        num_cols,
        by_count=profile,
    )
    scores_list, matchable_list = match_scores.tolist(), matchable.tolist()

    def moves_at(i, j):
        f, l = i - 1, j - M
        row = _one_state_row_candidates(
            space,
            parts,
            states,
            i,
            j,
            j + 1,
            [scores_list[f][l]],
            [matchable_list[f][l]],
            profile,
        )
        best = _one_state_cell_candidates(
            space,
            parts,
            states,
            i,
            j,
            scores_list[f][l],
            matchable_list[f][l],
            allow_start,
            profile,
            row[0],
        )
        return [b[3] for b in best], [b[4] for b in best]

    continuing = (not allow_start) and (initial_state["F_total"] > 0)

    def trace(i, j, row):
        steps = _traceback(
            moves_at, i, j, row, M, F, L_M_1, continuing=continuing
        )
        return steps, (
            _one_state_matrices(space, parts, states, score)
            if return_matrices
            else None
        )

    if profile:
        mbf_profile, best_cells = _best_by_count(score)
        return mbf_profile, lambda n: trace(*best_cells[n])

    best_score, cell = _best_cell(score[:, :, None, None, :], allow_start, M, F, L_M_1)
    best_steps, best_matrices = trace(cell[0], cell[1], 0)
    return best_score, best_steps, best_matrices


def calculate_modified_bellman_ford(
    matrix_l,
    matrix_f,
    sim_for,
    sim_rev,
    scale_factor,
    sim_threshold,
    overlap_penalty_f1,
    overlap_penalty_f2,
    skip_penalty_f1,
    skip_penalty_f2,
    skip_penalty_l1,
    skip_penalty_l2,
    global_exact=True,
    match_count_penalty=0.0,
    match_count_fraction=1.0,
    match_count_max=None,
    return_match_profile=False,
    alignment_type="local",
    initial_state=None,
    initial_f_idx=0,
    initial_l_idx=0,
    orientations=("for", "rev"),
    return_matrices=False,
):
    """
    Modified Bellman-Ford, for any finger length M > 1.

    Each finger covers M motif positions, so a finger placed at motif position l can be
    reached from M diagonals: diagonal k comes from the cell k positions earlier. Given the
    distance d = l - l_j to the previously placed finger::

        d <  M: the fingers overlap over o = M - d positions, which costs
                overlap_penalty_f1 + (o - 1) * overlap_penalty_f2
        d == M: the fingers are adjacent
        d >  M: the fingers are separated by a gap of G = d - M positions, which costs
                skip_penalty_l1 + (G - 1) * skip_penalty_l2

    A run of g fingers skipped between two matches costs skip_penalty_f1 + (g-1) * skip_penalty_f2.
    Every penalty is affine (a first unit, then each further one), given as a number >= 0, and
    subtracted. In local alignment, nothing before the first match or after the last one is charged;
    when continuing an alignment globally (alignment_type="global" with initial_state["F_total"] > 0),
    gaps and skipped fingers from the end of that alignment are charged.

    The score of an alignment is ::

        H = H_match - H_penalty_overlap_f - H_penalty_skip_f - H_penalty_skip_l,

    with H_match the sum of scale_factor * similarity over its matches, and the three penalty
    sums.

    With global_exact, the alignment found is the best one: each cell keeps the best alignment
    of every state that decides how it can continue (see _state_space(), _align_all_states()).
    Without it, each cell keeps only its best alignment, with its state (see _align_one_state()):
    faster, and the same without penalties, but with them the best alignment can be missed.
    Either way, the alignment is traced back by recomputing each move (see _cell_candidates()),
    so no matrix of moves is kept.

    The number of matches can be chosen, rather than left to the best score (local alignment
    only). mbf_profile[N] is the best score of an alignment with exactly N matches (0 for the
    empty alignment, -inf where impossible); it is exact with global_exact, and without it, by
    keeping one alignment per cell and F_total. The alignment kept has the smallest N whose
    penalized score, mbf_profile[N] - match_count_penalty * N, reaches match_count_fraction of
    its maximum: with the default fraction, 1, the N that maximizes it (the fewest matches, on
    ties). mbf_score is that penalized score (mbf_profile itself is not). Without global_exact, keeping one alignment
    per cell and F_total can find a better alignment than one per cell, so for a sweep of
    match_count_penalty, set return_match_profile at 0 too. Match scores are normalized (the matches
    of a tiling of the motif sum to about 1), so match_count_penalty = 0.02 keeps a match only if
    it raises the score by more than 0.02. With global_exact, this is a per-match penalty in the
    score. match_count_max limits N whatever the penalty and fraction: the DP keeps
    no alignment with more matches, so mbf_profile stops at it, and the alignment found is the
    best (exactly, with global_exact) of at most match_count_max matches.

    Arguments:
        matrix_l: Motif matrix - np.array of shape (L, D)
        matrix_f: Finger motif matrices - np.array of shape (F, M, D)
        sim_for: Similarity scores (forward) - np.array of shape (F, L-M+1)
        sim_rev: Similarity scores (reverse) - np.array of shape (F, L-M+1)
        scale_factor: Scaling factors for each motif position - np.array of shape (L-M+1,)
        sim_threshold: Minimum similarity to consider a match - float
        overlap_penalty_f1: Penalty for the first overlapping bp of two fingers - float >= 0
        overlap_penalty_f2: Penalty for each additional overlapping bp - float >= 0
        skip_penalty_f1: Penalty for skipping 1 finger - float >= 0
        skip_penalty_f2: Penalty for each additional finger skipped in a row - float >= 0
        skip_penalty_l1: Penalty for the first motif position of a gap - float >= 0
        skip_penalty_l2: Penalty for each additional motif position of a gap - float >= 0
        global_exact: Keep the best alignment of every state in each cell (exact), rather than
            one alignment per cell - bool
        match_count_penalty: Penalty per match, for choosing the number of matches, subtracted
            from mbf_score - float >= 0
        match_count_fraction: Choose the fewest matches whose penalized score reaches this
            fraction of the best (1: the best) - float in (0, 1]
        match_count_max: Most matches, whatever the penalty and fraction (None: no limit)
            - int >= 1, or None
        return_match_profile: Compute mbf_profile even without a match count penalty, a
            fraction below 1 or a match_count_max - bool
        alignment_type: Type of alignment ("local" or "global") - str
        initial_state: State of the alignment that a global alignment continues: H_match, the
            three penalty sums and F_total (as mbf_state); None for an empty alignment - dict
        initial_f_idx: Initial finger index - int
        initial_l_idx: Initial motif position index - int
        orientations: Which orientation(s) to evaluate - tuple of "for"/"rev"
        return_matrices: Also return H_final/state_final; None unless requested - bool
    Returns:
        mbf_score: Optimal alignment score, minus match_count_penalty * N when the number of
        matches N is chosen - float

        mbf_orient: Optimal orientation ("for" or "rev") - str

        mbf_actions: Optimal alignment arrangement - list of str

        mbf_state: H_match, the three penalty sums (each >= 0) and F_total of the optimal
        alignment, before match_count_penalty - dict

        H_final: Best score of an alignment ending at each DP cell - np.array (F+1, L+M), None
        unless requested

        state_final: H, the best score (see _state_space()), by DP cell and state (see _state_matrices()), or without
        global_exact, by DP cell with the state fields a penalty depends on (see
        _one_state_matrices()), None unless requested - dict

        mbf_profile: Best score with exactly N matches, by N - np.array (min(F, L-M+1,
        match_count_max) + 1,), None unless a match count penalty, fraction, maximum or
        return_match_profile
    """
    assert matrix_f.shape[-1] == matrix_l.shape[-1]
    assert sim_for.shape == sim_rev.shape
    assert sim_for.shape[0] == matrix_f.shape[0]
    assert sim_threshold < 1
    penalties = tuple(
        _check_penalty(penalty, name)
        for penalty, name in (
            (overlap_penalty_f1, "overlap_penalty_f1"),
            (overlap_penalty_f2, "overlap_penalty_f2"),
            (skip_penalty_f1, "skip_penalty_f1"),
            (skip_penalty_f2, "skip_penalty_f2"),
            (skip_penalty_l1, "skip_penalty_l1"),
            (skip_penalty_l2, "skip_penalty_l2"),
        )
    )
    match_count_penalty = _check_penalty(match_count_penalty, "match_count_penalty")
    assert alignment_type in ["local", "global"]

    F, L_M_1 = sim_for.shape  # (F, L-M+1)
    L, D = matrix_l.shape  # (L, D)
    M = matrix_f.shape[1]  # Finger length
    assert M > 1
    assert L_M_1 == L - M + 1
    local = alignment_type == "local"
    initial_state = {key: (initial_state or _EMPTY_STATE)[key] for key in _EMPTY_STATE}
    align = _align_all_states if global_exact else _align_one_state
    assert (
        match_count_fraction is not None and 0 < match_count_fraction <= 1
    ), f"match_count_fraction must be in (0, 1], got {match_count_fraction}"
    _check_match_count_max(match_count_max)
    profile = (
        return_match_profile
        or match_count_penalty != 0
        or match_count_fraction < 1
        or match_count_max is not None
    )
    assert (
        local or not profile
    ), "The number of matches is chosen for local alignment only"

    ## Align: Each orientation
    orient_sims = {"for": sim_for, "rev": sim_rev}
    results = []
    for orient in orientations:
        sim = orient_sims[orient]
        match_scores = scale_factor[None, :] * sim  # (F, L-M+1)
        matchable = sim > sim_threshold  # (F, L-M+1)
        results.append(
            (
                orient,
                match_scores,
                align(
                    M,
                    penalties,
                    match_scores,
                    matchable,
                    initial_state,
                    local,
                    L + M,
                    return_matrices,
                    profile=profile,
                    max_count=match_count_max,
                ),
            )
        )

    ## Record final optimal
    mbf_profile = None
    if profile:
        # The best alignment with N matches, for every N (ties: the later orientation); then N
        mbf_profile = np.full(len(results[0][2][0]), -np.inf)
        owners = [None] * len(mbf_profile)
        for orient, orient_scores, (orient_profile, trace) in results:
            for n, score_n in enumerate(orient_profile):
                if score_n > -np.inf and score_n >= mbf_profile[n]:
                    mbf_profile[n], owners[n] = score_n, (orient, orient_scores, trace)
        n = _select_match_count(mbf_profile, match_count_penalty, match_count_fraction)
        mbf_orient, best_scores, trace = owners[n]
        best_steps, best_matrices = trace(n)
    else:
        best_score = -np.inf
        for orient, orient_scores, (orient_score, steps, matrices) in results:
            if orient_score >= best_score:
                best_score, mbf_orient, best_scores = (
                    orient_score,
                    orient,
                    orient_scores,
                )  # Orientation
                best_steps, best_matrices = steps, matrices

    # The alignment's parts and score, from its moves (the DP keeps only what its choices need)
    rules = _state_space(M, *penalties, 1)
    continuing = (not local) and (initial_state["F_total"] > 0)
    mbf_state, mbf_score = _path_state(
        best_steps, rules, best_scores, initial_state, continuing=continuing
    )
    if profile:  # The number of matches was chosen: Its penalty is part of the score
        mbf_score -= match_count_penalty * n
    mbf_score = float(mbf_score)  # Final score
    mbf_actions = _path_actions(
        best_steps, M, initial_f_idx, initial_l_idx
    )  # Start to end
    H_final, state_final = best_matrices if return_matrices else (None, None)

    return (
        mbf_score,
        mbf_orient,
        mbf_actions,
        mbf_state,
        H_final,
        state_final,
        mbf_profile,
    )


def calculate_modified_smith_waterman_znf(
    matrix_l,
    matrix_f,
    sim_for,
    sim_rev,
    scale_factor,
    sim_threshold,
    overlap_penalty_f1,
    overlap_penalty_f2,
    skip_penalty_f1,
    skip_penalty_f2,
    skip_penalty_l1,
    skip_penalty_l2,
    alignment_type="local",
    initial_score=0.0,
    initial_f_idx=0,
    initial_l_idx=0,
    orientations=("for", "rev"),
    return_matrices=False,
):
    """
    Legacy (the modified Smith-Waterman, now Bellman-Ford, core), for the 3 bp zinc-finger case only: the
    original three-diagonal recurrence, kept frozen only to reproduce old results. Only the tests call it;
    use calculate_modified_bellman_ford(), which is correct for any finger length (3 bp included).

    Bug 1: On diagonals 2 and 3, a finger adjacent to the previous one (no gap) is charged
    skip_penalty_l1 / skip_penalty_l2 for its distance to the finger before that.
    Bug 2: Diagonal 1 also never charges a gap penalty, but has not been seen to
    change a result.
    It keeps one arrangement per cell (A), which calculate_modified_bellman_ford() replaced by
    exact states and a recomputed traceback.

    Penalties are numbers >= 0, subtracted, as in calculate_modified_bellman_ford(), but the
    gap rule is the old one: skip_penalty_l1 for a 1 bp gap, else (G - 1) * skip_penalty_l2.

    Arguments: as calculate_modified_bellman_ford(), with initial_score (the score the alignment starts
    from) in place of initial_state, and no global_exact or match_count_* arguments.
    Returns: (msw_score, msw_orient, msw_actions, H_final, A_final), A_final the arrangement kept per cell.
    """
    assert matrix_f.shape[-1] == matrix_l.shape[-1]
    assert sim_for.shape == sim_rev.shape
    assert sim_for.shape[0] == matrix_f.shape[0]
    assert sim_threshold < 1
    # Penalties are given as numbers >= 0; the frozen recurrence adds them, so negate them once
    (
        overlap_penalty_f1,
        overlap_penalty_f2,
        skip_penalty_f1,
        skip_penalty_f2,
        skip_penalty_l1,
        skip_penalty_l2,
    ) = (
        -_check_penalty(penalty, name)
        for penalty, name in (
            (overlap_penalty_f1, "overlap_penalty_f1"),
            (overlap_penalty_f2, "overlap_penalty_f2"),
            (skip_penalty_f1, "skip_penalty_f1"),
            (skip_penalty_f2, "skip_penalty_f2"),
            (skip_penalty_l1, "skip_penalty_l1"),
            (skip_penalty_l2, "skip_penalty_l2"),
        )
    )
    assert alignment_type in ["local", "global"]

    F, L_M_1 = sim_for.shape  # (F, L-M+1)
    L, D = matrix_l.shape  # (L, D)
    M = matrix_f.shape[1]  # Finger length
    assert (
        M == 3
    ), f"calculate_modified_smith_waterman_znf() requires a 3 bp finger, got {M}"
    assert L_M_1 == L - M + 1

    # Zero penalties: Skip their logic entirely. Overlaps are still detected, because the
    # F-overlap actions (gaps in the motif alignment) depend on them, not on the penalty.
    use_overlap = not (overlap_penalty_f1 == 0 and overlap_penalty_f2 == 0)
    use_skip_l = not (skip_penalty_l1 == 0 and skip_penalty_l2 == 0)
    use_skip_f = not (skip_penalty_f1 == 0 and skip_penalty_f2 == 0)

    # Shift: Global, local
    if alignment_type == "local":
        shift_idx_f = 1
        shift_idx_l = 3
    elif alignment_type == "global":
        shift_idx_f = 0
        shift_idx_l = 0

    # Record final
    H_final = (
        None  # Optimal score (float) (F + shift_idx_f, L + shift_idx_l), if requested
    )
    A_final = None  # Optimal arrangement (str) (F + shift_idx_f, L + shift_idx_l), if requested

    msw_score = -np.inf
    msw_actions = []
    msw_orient = None

    orient_sims = {"for": sim_for, "rev": sim_rev}
    for orient in orientations:
        sim = orient_sims[orient]
        # Initialize matrices
        H = (
            np.zeros((F + shift_idx_f, L + shift_idx_l)) + initial_score
        )  # Local optimal score (float) (F + shift_idx_f, L + shift_idx_l)
        A = [
            [[] for _ in range(L + shift_idx_l)] for _ in range(F + shift_idx_f)
        ]  # Local optimal arrangement (str) (F + shift_idx_f, L + shift_idx_l)
        best_score = -np.inf
        best_actions = []  # Add in reverse order

        # F: Fingers
        for f in range(F):
            # L: Motif Lengths
            for l in range(L_M_1):
                idx_f = f + shift_idx_f  # f index for matrices (shifted by shift_idx_f)
                idx_l = l + shift_idx_l  # l index for matrices (shifted by shift_idx_l)

                # Diagonal 1,2,3 -----------------------------------------------------------------------
                sim_score = sim[f, l]
                match_score = scale_factor[l] * sim_score
                diag1_score, diag2_score, diag3_score = -np.inf, -np.inf, -np.inf
                diag_overlaps = [0, 0, 0]

                if sim_score > sim_threshold:
                    ## Diagonal 1: [-1, -1] ----------
                    diag1_prev_score, diag1_prev_actions = _previous_state(
                        H, A, idx_f - 1, idx_l - 1, initial_score
                    )  # Previous states

                    # F: Overlap: 2,1 bp; L: Skip penalty
                    diag1_penalty = match_score
                    for action in diag1_prev_actions:
                        parts = action.split("@")
                        l_j = int(parts[-1][1:]) - initial_l_idx
                        if parts[1] == "match":
                            # Overlap: 2,1 bp (from previous finger)
                            if l - l_j < 3:
                                if use_overlap:
                                    overlap_penalties = _calculate_overlap_penalties(
                                        l,
                                        l_j,
                                        3,
                                        overlap_penalty_f1,
                                        overlap_penalty_f2,
                                    )
                                    num_overlap = max(0, _num_overlap(l, l_j, 3))
                                else:
                                    overlap_penalties = ()
                                    num_overlap = max(0, _num_overlap(l, l_j, 3))
                                if num_overlap > 0:
                                    for overlap_penalty in overlap_penalties:
                                        diag1_penalty = diag1_penalty + overlap_penalty
                                    diag_overlaps[0] = num_overlap
                                    break
                            elif l - l_j > 2:
                                break

                    diag1_score = diag1_prev_score + diag1_penalty

                    ## Diagonal 2: [-1, -2] ----------
                    diag2_prev_score, diag2_prev_actions = _previous_state(
                        H, A, idx_f - 1, idx_l - 2, initial_score
                    )

                    # Check for overlap (1bp)
                    diag2_penalty = match_score
                    for action in diag2_prev_actions:
                        parts = action.split("@")
                        l_j = int(parts[-1][1:]) - initial_l_idx
                        # F: Overlap: 1 bp; L: Skip penalty
                        if parts[1] == "match":
                            if l - l_j == 2:
                                if use_overlap:
                                    overlap_penalties = _calculate_overlap_penalties(
                                        l,
                                        l_j,
                                        3,
                                        overlap_penalty_f1,
                                        overlap_penalty_f2,
                                    )
                                    num_overlap = max(0, _num_overlap(l, l_j, 3))
                                else:
                                    overlap_penalties = ()
                                    num_overlap = max(0, _num_overlap(l, l_j, 3))
                                if num_overlap > 0:
                                    for overlap_penalty in overlap_penalties:
                                        diag2_penalty = diag2_penalty + overlap_penalty
                                    diag_overlaps[1] = num_overlap
                                    break
                            elif l - l_j == 3:
                                continue
                            elif l - l_j == 4:
                                if use_skip_l:
                                    diag2_penalty = diag2_penalty + skip_penalty_l1
                                break
                            elif l - l_j > 4:
                                if use_skip_l:
                                    diag2_penalty = diag2_penalty + skip_penalty_l2
                                break

                    diag2_score = diag2_prev_score + diag2_penalty

                    ## Diagonal 3: [-1, -3] ----------
                    diag3_prev_score, diag3_prev_actions = _previous_state(
                        H, A, idx_f - 1, idx_l - 3, initial_score
                    )

                    diag3_penalty = match_score
                    for action in (
                        diag3_prev_actions if use_skip_l else ()
                    ):  # Gap penalties only
                        parts = action.split("@")
                        l_j = int(parts[-1][1:]) - initial_l_idx
                        # F: No overlap; L: Skip penalty
                        if parts[1] == "match":
                            if l - l_j == 4:
                                diag3_penalty = diag3_penalty + skip_penalty_l1
                                break
                            elif l - l_j > 4:
                                diag3_penalty = diag3_penalty + skip_penalty_l2
                                break

                    diag3_score = diag3_prev_score + diag3_penalty

                ## Down: Skip finger -----------------------------------------------------------
                down_prev_score, down_prev_actions = _previous_state(
                    H, A, idx_f - 1, idx_l, initial_score
                )  # Previous states

                # Skip type: Single, repeated
                down_penalty = (
                    _calculate_finger_skip_penalty(
                        down_prev_actions, skip_penalty_f1, skip_penalty_f2
                    )
                    if use_skip_f
                    else 0.0
                )
                down_action = [f"F{f + initial_f_idx}@F-skip@L{l + initial_l_idx}"]

                down_score = down_prev_score + down_penalty

                ## Right: Skip motif position -----------------------------------------------------------
                right_prev_score, right_prev_actions = _previous_state(
                    H, A, idx_f, idx_l - 1, initial_score
                )  # Previous states

                # Skip type: Inside finger, single, repeated
                right_action = [f"F{f + initial_f_idx}@L-skip@L{l + initial_l_idx}"]
                right_penalty = skip_penalty_l1 if use_skip_l else 0.0
                for action in right_prev_actions if use_skip_l else ():
                    parts = action.split("@")
                    action_type = parts[1]
                    l_j = int(parts[-1][1:]) - initial_l_idx
                    if action_type == "match":
                        if l - l_j < 3:
                            right_penalty = 0  # Inside match: No penalty
                            break
                    elif action_type == "L-skip":
                        if l - l_j > 1:
                            right_penalty = skip_penalty_l2  # Repeated: Extra penalty
                            break

                right_score = right_prev_score + right_penalty

                # Consider all options
                options_score = [
                    diag1_score,  # Option 1-1: Bind finger f @ l (from state: [-1, -1])
                    diag2_score,  # Option 1-2: Bind finger f @ l (from state: [-1, -2])
                    diag3_score,  # Option 1-3: Bind finger f @ l (from state: [-1, -3])
                    down_score,  # Option 2: Keep finger f unused
                    right_score,  # Option 3: Bind finger f previous to l
                ]

                # Select best option (first maximum, as np.argmax)
                bestoption_idx = max(range(5), key=options_score.__getitem__)
                bestoption_score = options_score[bestoption_idx]
                if alignment_type == "local":
                    bestoption_score = max(
                        bestoption_score, initial_score
                    )  # Local alignment: No negative scores

                # Build the arrangement: Only for the best option
                if bestoption_idx < 3:
                    k = bestoption_idx + 1
                    _, diag_prev_actions = _previous_state(
                        H, A, idx_f - 1, idx_l - k, initial_score
                    )
                    diag_action = _diagonal_actions(
                        f,
                        l,
                        k,
                        diag_overlaps[k - 1],
                        initial_f_idx,
                        initial_l_idx,
                        guard_negative=False,
                    )
                    bestoption_actions = diag_action + diag_prev_actions
                elif bestoption_idx == 3:
                    bestoption_actions = down_action + down_prev_actions
                else:
                    bestoption_actions = right_action + right_prev_actions

                # Record
                H[idx_f, idx_l] = bestoption_score
                A[idx_f][idx_l] = bestoption_actions

                # Local alignment: Record best score, so far
                if bestoption_score > best_score:
                    best_score = bestoption_score
                    best_actions = bestoption_actions

        # Global alignment: Take final cell
        best_score, best_actions = _extract_best_alignment(
            H, A, alignment_type, F, L_M_1, shift_idx_f, shift_idx_l
        )

        # Record final optimal
        if best_score >= msw_score:
            if (
                return_matrices
            ):  # Otherwise never read: skip, and let the matrices be freed
                H_final = H  # Full matrix: Scores
                A_final = A  # Full matrix: Actions
            msw_score = float(best_score)  # Final score
            msw_actions = best_actions[::-1]  # Reorder: Start to end
            msw_orient = orient  # Orientation

    return (msw_score, msw_orient, msw_actions, H_final, A_final)


def get_alignment_modified_bellman_ford(
    matrix_l,
    matrix_f,
    scale_factor,
    mbf_actions,
):
    """
    Arguments:
        matrix_l: Motif matrix - np.array of shape (L, D)
        matrix_f: Finger motif matrices - np.array of shape (F, M, D)
        scale_factor: Scaling factors for each motif position - np.array of shape (L-M+1,)
        mbf_actions: Optimal alignment arrangement - list of str

    Returns:
        aligned_motif_fs: Aligned finger motifs - np.array of shape (F, L, D)
        mbf_scale_f: Scaling of finger motifs - np.array of shape (F)
        mbf_align_f: Finger alignment track - list of int and '-'
        mbf_align_l: Motif alignment track - list of int and '-'
    """
    F, M, _ = matrix_f.shape
    L, D = matrix_l.shape

    ## Place scaled fingers
    aligned_motif_fs = np.zeros((F, L, D))  # (F, L, D)
    mbf_scale_f = np.zeros(F)
    for action in mbf_actions:
        parts = action.split("@")
        if parts[1] == "match":
            f_i = int(parts[0][1:])
            l_j = int(parts[-1][1:])
            scale_ij = scale_factor[l_j]
            aligned_motif_fs[f_i, l_j : l_j + M, :] = matrix_f[f_i] * scale_ij
            mbf_scale_f[f_i] = scale_ij

    ## Alignment tracks
    mbf_align_f, mbf_align_l = _alignment_tracks(mbf_actions, F, M, L)

    return aligned_motif_fs, mbf_scale_f, mbf_align_f, mbf_align_l


def _alignment_tracks(mbf_actions, F, M, L):
    """
    The alignment as two equal-length tracks, one entry per column: mbf_align_f holds
    finger columns (column k of finger f is f*M + k) and mbf_align_l motif positions,
    with '-' where a track has nothing in that column.

    Built from where each finger was placed, so a matched finger's columns sit over exactly
    the motif positions it covers. Every finger column and every motif position appears
    once, in order. Where fingers overlap, the shared motif position is shown under the
    earlier finger, and the later finger's overlapping columns face '-'. An unmatched finger
    faces '-' where it was skipped, or beside the nearest matched finger if the alignment
    never reached it. Motif positions under no finger face '-'.

    Arguments:
        mbf_actions: Optimal alignment arrangement - list of str
        F: Number of fingers - int
        M: Finger length - int
        L: Motif length - int
    Returns:
        mbf_align_f: Finger alignment track - list of int and '-'
        mbf_align_l: Motif alignment track - list of int and '-'
    """
    placed = {}  # Finger -> motif position of its match
    skipped = {}  # Finger -> motif position where it was skipped
    for action in mbf_actions:
        parts = action.split("@")
        if parts[1] == "match":
            placed[int(parts[0][1:])] = int(parts[-1][1:])
        elif parts[1] == "F-skip":
            skipped.setdefault(int(parts[0][1:]), int(parts[-1][1:]))

    mbf_align_f, mbf_align_l = [], []
    next_l = 0  # Next motif position to show

    def show_motif_until(l):
        nonlocal next_l
        while next_l < l:  # Motif positions under no finger
            mbf_align_f.append("-")
            mbf_align_l.append(next_l)
            next_l += 1

    for f in range(F):
        if f in placed:
            l = placed[f]
            show_motif_until(l)
            num_overlap = min(next_l - l, M)  # Already shown under earlier fingers
            for k in range(M):
                mbf_align_f.append(f * M + k)
                if k < num_overlap:
                    mbf_align_l.append("-")
                else:
                    mbf_align_l.append(next_l)  # == l + k
                    next_l += 1
        else:
            if f in skipped:
                show_motif_until(skipped[f])
            elif placed and f < min(
                placed
            ):  # Before the alignment: Beside the first match
                show_motif_until(placed[min(placed)])
            for k in range(M):
                mbf_align_f.append(f * M + k)
                mbf_align_l.append("-")
    show_motif_until(L)

    return mbf_align_f, mbf_align_l


##############
# VISUALIZE  #
##############
def visualize_motif(motif, save_path):
    """
    motif: np.array of shape (L, 4)
    Draws the motif logo and saves to save_path.
    """
    L, D = motif.shape
    assert D == 4

    fig, ax = plt.subplots(1, 1, figsize=(10, 2), squeeze=False)

    ax = ax[0, 0]

    df = pd.DataFrame(motif, columns=["A", "C", "G", "T"])
    logomaker.Logo(df, ax=ax)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")

    ymin, ymax = ax.get_ylim()
    if ymin == ymax:
        ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=100)
    plt.close(fig)


def visualize_motifs_n(motifs, save_path):
    """
    motifs: np.array of shape (N, L, 4)
    Draws all motifs vertically stacked, and adds
    vertical alignment lines where each motif's non-zero
    region begins and ends (computed per motif, drawn on all axes).
    """

    N, L, D = motifs.shape
    assert D == 4

    # --------- Compute alignment boundaries ----------
    starts = []
    ends = []

    for motif in motifs:
        col_sum = motif.sum(axis=1)
        nz = np.nonzero(col_sum)[0]
        if len(nz) == 0:
            starts.append(None)
            ends.append(None)
        else:
            starts.append(int(nz[0]))
            ends.append(int(nz[-1]))

    # --------- Compute global max height ----------
    if len(motifs) > 1:
        max_height = max(motif.sum(axis=1).max() for motif in motifs[1:])
    else:
        max_height = motifs[0].sum(axis=1).max()

    # --------- Create figure ----------
    fig, axes = plt.subplots(N, 1, figsize=(10, 2 * N), squeeze=False)

    for i, motif in enumerate(motifs):
        ax = axes[i, 0]

        # Background for first motif
        if i == 0:
            ax.set_facecolor("lightgreen")

        # Draw motif logo
        col_sum = motif.sum(axis=1)
        if np.all(col_sum == 0):
            ax.set_ylim(0, 1)
        else:
            df = pd.DataFrame(motif, columns=["A", "C", "G", "T"])
            logomaker.Logo(df, ax=ax)

        # Keep y-axis scale (motifs after the first: max_height is over them)
        if i >= 1:
            ax.set_ylim(0, max_height)

        # Draw vertical lines for *all* motif boundaries
        for s, e in zip(starts, ends):
            if s is not None:
                ax.axvline(s, color="red", linestyle="--", linewidth=1)
            if e is not None:
                ax.axvline(e, color="blue", linestyle="--", linewidth=1)

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel(f"Motif {i+1}")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=100)
    plt.close(fig)
