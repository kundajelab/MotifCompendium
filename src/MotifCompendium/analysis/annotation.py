from typing import Literal
import warnings

import numpy as np

from MotifCompendium import MotifCompendium as MotifCompendiumClass
import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.loader as utils_loader
import MotifCompendium.utils.motif as utils_motif
import MotifCompendium.utils.plotting as utils_plotting
import MotifCompendium.utils.similarity as utils_similarity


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
    # Extract reference motifs and reference labels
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
            raise ValueError("method='per_round' saves one match per round: multi_match must be 1")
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
    print(f"--- ANNOTATE SINGLE ---")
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
    print(f"--- ANNOTATE HOMOCOMPOSITE ---")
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
    print(f"--- ANNOTATE HETEROCOMPOSITE ---")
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
        monomers_i = seeds_i[good_seed]  # Homocomposite: the monomer each composite repeats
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
                _, alignment_rc_i_j, alignment_h_i_j = utils_similarity.compute_similarities(
                    [residual, monomers_i], [(0, 1)], unsigned=label_unsigned
                )[0]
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
            final_similarity[good_seed] = utils_similarity.compute_similarity_prealigned(
                motifs[good_seed].copy(),
                reconstruction[good_seed].copy(),
                unsigned=label_unsigned,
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
    print("--- ANNOTATE ALL ---")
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
    print(f"--- ANNOTATE HETEROCOMPOSITE DIRECT ---")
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
    print(f"--- ANNOTATE ALL DIRECT ---")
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
    reference_length = reference_motifs.shape[1]
    # Length dimensions: Resize motifs to match length
    max_length = max(my_motifs.shape[1], reference_motifs.shape[1])
    # Saved alignments are in the motif's frame: undo the shift that reverse complementing
    # the right-padded reference adds (the padded-frame alignments are kept for plotting)
    reference_offset = max_length - reference_length
    if my_motifs.shape[1] < max_length:
        my_pad = max_length - my_motifs.shape[1]
        my_motifs = np.pad(my_motifs, ((0, 0), (0, my_pad), (0, 0)))
    if reference_motifs.shape[1] < max_length:
        reference_pad = max_length - reference_motifs.shape[1]
        reference_motifs = np.pad(
            reference_motifs, ((0, 0), (0, reference_pad), (0, 0))
        )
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
        utils_config.set_ic_scaled_similarity(False)  # Turn off IC scale for rest of function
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
                match_label = [None] * my_motifs.shape[0]  # list of length (N,) of lists of length (K_n,) of labels
                match_alignment_h = [np.array([]) for _ in range(my_motifs.shape[0])]  # list of length (N,) of arrays of shape (K_n,) alignments
                match_alignment_rc = [np.array([]) for _ in range(my_motifs.shape[0])]  # list of length (N,) of arrays of shape (K_n,) alignments
            else:
                match_score = np.zeros((my_motifs.shape[0],), dtype=float)  # (N,)
                match_idx = -np.ones((my_motifs.shape[0],), dtype=int)  # (N,)
                match_motif = np.zeros((my_motifs.shape[0], max_length, my_motifs.shape[2]), dtype=float)  # (N, L, 4)
                match_label = [None] * my_motifs.shape[0]  # (N,)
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
                sim[active], alignment_rc[active], alignment_h[active] = sim_a, rc_a, h_a
            else:  # Nothing to compare: no match this round
                sim = np.zeros((my_motifs.shape[0], reference_motifs.shape[0]))
                alignment_rc = np.zeros(sim.shape, dtype=bool)
                alignment_h = np.zeros(sim.shape, dtype=int)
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
                top_match_label = [reference_labels[idx] if idx >= 0 else "" for idx in top_match_idx]  # (N,)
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
                    match_idx = top_match_idx      # (N,)
                    match_score = top_match_score  # (N,)
                    match_motif = top_match_motif  # (N, L, 4)
                    match_label = top_match_label  # (N,)
                    match_alignment_h = top_alignment_h  # (N,)
                    match_alignment_rc = top_alignment_rc  # (N,)

                # Subtract best match component (always using single best match)
                my_motifs = utils_motif.remove_motif_component(
                    my_motifs,
                    top_match_motif,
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
        mc.delete_columns([c for c in (f"{save_col_prefix}_{x}{i}" for x in ("score", "name", "alignment_h", "alignment_rc")) if c in mc.columns()])
        if f"{save_col_prefix}_logo{i}" in mc.images():
            mc.delete_images(f"{save_col_prefix}_logo{i}")
        i += 1
    # Save match information to metadata and images (one set per round kept)
    for i in range(len(match_scores)):
        mc[f"{save_col_prefix}_score{i}"] = match_scores[i]  # Save score
        mc[f"{save_col_prefix}_name{i}"] = match_labels[i]  # Save label
        if save_all_matches:
            alignment_h_saved = [h + rc * reference_offset for h, rc in zip(match_alignment_hs[i], match_alignment_rcs[i])]
        else:
            alignment_h_saved = match_alignment_hs[i] + match_alignment_rcs[i] * reference_offset
        mc[f"{save_col_prefix}_alignment_h{i}"] = alignment_h_saved  # Save alignment
        mc[f"{save_col_prefix}_alignment_rc{i}"] = match_alignment_rcs[i]  # Save reverse complement status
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
                        image_key = "logo (rev)" if match_alignment_rcs[i][n] else "logo (fwd)"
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
                mc.add_logos(
                    match_motifs[i], image_name, logo_plotting_kws=logo_plotting_kws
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
    old_motif_importance = np.sum(np.square(utils_motif.ic_scale(old_motif)), axis=2)  # (N, L)
    new_motif_importance = np.sum(np.square(utils_motif.ic_scale(new_motif)), axis=2)  # (N, L)
    match_importance = np.sum(np.square(utils_motif.ic_scale(match)), axis=2)  # (N, L)
    old_times_match = np.sum(old_motif_importance * match_importance, axis=1)  # (N,)
    new_times_match = np.sum(new_motif_importance * match_importance, axis=1)  # (N,)
    return np.divide(
        old_times_match - new_times_match,
        old_times_match,
        out=np.zeros_like(old_times_match),
        where=old_times_match > 0,
    )


def _pretty_print_motif(motif):
    for i in range(motif.shape[0]):
        print(
            f"pos {i}: A={motif[i, 0]:.2f}, C={motif[i, 1]:.2f}, G={motif[i, 2]:.2f}, T={motif[i, 3]:.2f}"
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
    # The removed component, and what is left of the motif (not clipped, unlike
    # utils_motif.remove_motif_component(): the composite's match score reads both)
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
    new_reconstruction = np.where(good_monomer[:, None, None], potential_reconstruction, 0)
    return new_residual, new_reconstruction, good_monomer
