import functools
import re

import numpy as np
import pandas as pd
import pooch

from .MotifCompendium import build as build_MotifCompendium
from .MotifCompendium import load as load_MotifCompendium
from .MotifCompendium import MotifCompendium as MotifCompendiumClass

__all__ = [
    "load_tutorial_data",
    "HDMA_compendium",
    "load_ENCODE_data",
    "ENCODE_compendium",
]


def silent_pooch_fetching(func):
    """Decorator to silence pooch fetching messages."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = pooch.get_logger()
        was_disabled = logger.disabled
        logger.disabled = True
        try:
            return func(*args, **kwargs)
        finally:
            logger.disabled = was_disabled

    return wrapper


##################
# ZENODO RECORDS #
##################
def _zenodo_record(doi: str, name: str, version: str) -> pooch.Pooch:
    """A Pooch for the files of one Zenodo record.

    Args:
        doi: The DOI of the record, as "doi:<DOI>".
        name: The name of the record's cache directory.
        version: The cache subdirectory of name.

    Returns:
        A Pooch whose files are cached in the MotifCompendium cache directory, under
          data/<name>/<version> (on Linux, under ~/.cache/MotifCompendium). Its
          registry is empty until _fetch() loads it from the DOI, so creating it needs
          no network access.
    """
    return pooch.create(
        path=pooch.os_cache(f"MotifCompendium/data/{name}"),
        base_url=doi,
        version=version,
        registry=None,
    )


def _fetch(record: pooch.Pooch, files: dict[str, str], what: str) -> dict[str, str]:
    """Fetch files of a Zenodo record, downloading those that are not cached yet.

    Args:
        record: The Pooch of the record (see _zenodo_record()).
        files: A dictionary from key to file name on the record.
        what: What the files are, for the error message.

    Returns:
        A dictionary from key to the local path of the file.

    Raises:
        FileNotFoundError: If any of the files is not on the record. Nothing is
          downloaded then.
    """
    if not record.registry:
        record.load_registry_from_doi()
    missing = [file for file in files.values() if file not in record.registry]
    if missing:
        raise FileNotFoundError(
            f"{what} needs files that are not on Zenodo record"
            f" {record.base_url.rstrip('/')}: {', '.join(missing)}. The record has:"
            f" {', '.join(sorted(record.registry))}."
        )
    return {key: record.fetch(file) for key, file in files.items()}


#################
# TUTORIAL DATA #
#################
tutorial_doi = "doi:10.5281/zenodo.17353762"
tutorial_data = _zenodo_record(tutorial_doi, name="tutorial_data", version="0")
_TUTORIAL_FILES = {
    "v0": {
        "cardiomyocyte_modisco": "cardiomyocyte_modisco.h5",
        "endothelial_modisco": "endothelial_modisco.h5",
        "JASPAR_pfms": "JASPAR2024_CORE_non-redundant_pfms_meme.txt",
        "HOCOMOCO_pfms": "H14CORE_pfms.txt",
    },
    "v1": {
        "cardiomyocyte_modisco": "cardiomyocyte_modisco.h5",
        "endothelial_modisco": "endothelial_modisco.h5",
        "reference_mc": "reference_compendium.mc",
        "reference_pfms": "h13_motifs.pfm",
        "tutorial_mc": "tutorial_compendium.mc",
    },
}


@silent_pooch_fetching
def load_tutorial_data(version: str = "v0") -> dict[str, str]:
    """Load tutorial data.

    The files are on the Zenodo record of the tutorial data (DOI
    10.5281/zenodo.17353762, its latest version).

    Args:
        version: Which set of tutorial files to load. "v0" (the default, which the
          tutorials use): the MoDISco results of cardiomyocytes and endothelial cells
          and the JASPAR 2024 and HOCOMOCO v14 PFMs, under the keys
          "cardiomyocyte_modisco", "endothelial_modisco", "JASPAR_pfms" and
          "HOCOMOCO_pfms". "v1": the MoDISco results, a reference MotifCompendium,
          reference PFMs and a tutorial MotifCompendium, under the keys
          "cardiomyocyte_modisco", "endothelial_modisco", "reference_mc",
          "reference_pfms" and "tutorial_mc".

    Returns:
        A dictionary from key (see version) to the local path of the file.

    Raises:
        ValueError: If version is not "v0" or "v1".
        FileNotFoundError: If any file of the version is not on the record (the message
          names them). Nothing is downloaded then.

    Note:
        The files are downloaded to the local cache directory on first use and read
        from there afterwards: MotifCompendium/data/tutorial_data/0 in the user cache
        directory (~/.cache on Linux).
    """
    if version not in _TUTORIAL_FILES:
        raise ValueError(
            f"version must be one of {', '.join(map(repr, _TUTORIAL_FILES))}, not"
            f" {version!r}."
        )
    return _fetch(
        tutorial_data, _TUTORIAL_FILES[version], what=f"Tutorial data {version!r}"
    )


########
# HDMA #
########
@silent_pooch_fetching
def HDMA_compendium() -> MotifCompendiumClass:
    """Load HDMA MotifCompendium.

    The file (HDMA.mc) is on the Zenodo record of the tutorial data (DOI
    10.5281/zenodo.17353762, its latest version).

    Returns:
        A MotifCompendium containing motifs from the HDMA paper.

    Raises:
        FileNotFoundError: If HDMA.mc is not on the record. Nothing is downloaded then.

    Note:
        Paper link: https://www.biorxiv.org/content/10.1101/2025.04.30.651381.

        The file is downloaded to the local cache directory on first use and read from
        there afterwards: MotifCompendium/data/tutorial_data/0 in the user cache
        directory (~/.cache on Linux).
    """
    hdma_file = _fetch(tutorial_data, {"HDMA": "HDMA.mc"}, what="HDMA_compendium()")
    return load_MotifCompendium(hdma_file["HDMA"])


##########
# ENCODE #
##########
# The ENCODE MotifCompendium record (concept DOI 10.5281/zenodo.17123347), pinned to its
#   version V5 (2026-08-07): a later version may rename or change the files.
encode_doi = "doi:10.5281/zenodo.21843080"
encode_data = _zenodo_record(encode_doi, name="ENCODE", version="21843080")
_ENCODE_FILES = {
    "motifs_meme": "ENCODE-MotifCompendium_Stage4_Motifs.meme.txt",
    "metadata": "ENCODE-MotifCompendium_Stage4_metadata.tsv",
    "models": "ENCODE-MotifCompendium_All-models.tsv",
    "README": "ENCODE-MotifCompendium_Others_Portal_README.md",
}
_ENCODE_LARGE_FILES = {
    "motifs_index": "ENCODE-MotifCompendium_Stage0-4_Motifs-index.tsv",
    "report_html": "ENCODE-MotifCompendium_Stage4_Report-table.html",
}


@silent_pooch_fetching
def load_ENCODE_data(*, large_files: bool = False) -> dict[str, str]:
    """Load the files of the ENCODE MotifCompendium.

    The files are on the Zenodo record of the ENCODE MotifCompendium, at its version V5
    (DOI 10.5281/zenodo.21843080). The version is pinned, as a later one may rename or
    change the files; the record's concept DOI, 10.5281/zenodo.17123347, resolves to its
    latest version. Stage 4 is the last clustering layer of the compendium
    ("Clustering #4": the BPNet and ChromBPNet clusters combined), Stages 1 to 3 are the
    layers before it and Stage 0 the individual TF-MoDISco motifs.

    Args:
        large_files: Whether to also load the two large files of the record (about 500
          MB together).

    Returns:
        A dictionary from key to the local path of the file:

        - "motifs_meme": the motifs of Stage 4 that filtering kept (3,384), in MEME
          format (ENCODE-MotifCompendium_Stage4_Motifs.meme.txt). Their values are
          signed CWMs, not letter probabilities; see ENCODE_compendium().
        - "metadata": the metadata of these motifs, a TSV file with one row per motif
          (ENCODE-MotifCompendium_Stage4_metadata.tsv).
        - "models": the ENCODE models (BPNet and ChromBPNet) the motifs come from, a
          TSV file with one row per model (ENCODE-MotifCompendium_All-models.tsv).
        - "README": where the other files of the compendium are on the ENCODE Portal
          (ENCODE-MotifCompendium_Others_Portal_README.md).
        - With large_files, also "motifs_index": the index of the motifs of Stages 0 to
          4, which maps each TF-MoDISco motif to its cluster in every layer
          (ENCODE-MotifCompendium_Stage0-4_Motifs-index.tsv, 87 MB), and "report_html":
          the report table of Stage 4 (ENCODE-MotifCompendium_Stage4_Report-table.html,
          418 MB).

    Raises:
        FileNotFoundError: If any of the files is not on the record (the message names
          them). Nothing is downloaded then.

    Note:
        The record also has a technical report (a PDF), which is not loaded. It has no
        MotifCompendium file: the MotifCompendium of Stage 4
        (combined/motifcompendium.cluster_4.combined.mc) is in ENCFF372VWB, a 77 GB
        .tar.gz file of the ENCODE Portal annotation ENCSR091GRD
        (https://www.encodeproject.org/annotations/ENCSR091GRD/).

        The files are downloaded to the local cache directory on first use and read
        from there afterwards: MotifCompendium/data/ENCODE/21843080 in the user cache
        directory (~/.cache on Linux).
    """
    files = dict(_ENCODE_FILES)
    if large_files:
        files.update(_ENCODE_LARGE_FILES)
    return _fetch(encode_data, files, what="load_ENCODE_data()")


@silent_pooch_fetching
def ENCODE_compendium() -> MotifCompendiumClass:
    """Build the MotifCompendium of the ENCODE final clustering layer, filtered.

    The motifs of Stage 4, the last clustering layer of the ENCODE MotifCompendium
    ("Clustering #4": the BPNet and ChromBPNet clusters combined), that filtering kept:
    3,384 motifs, none with flag_remove. They are read from two files of the record's
    version V5 on Zenodo (DOI 10.5281/zenodo.21843080, pinned; see load_ENCODE_data()):
    the motifs from ENCODE-MotifCompendium_Stage4_Motifs.meme.txt and their metadata
    from ENCODE-MotifCompendium_Stage4_metadata.tsv. The MotifCompendium is built from
    them with build(), which computes the similarity.

    Returns:
        A MotifCompendium of the 3,384 motifs, in the order of the metadata file's rows
        (that of the original object).

    Raises:
        FileNotFoundError: If either file is not on the record. Nothing is downloaded
          then.
        ValueError: If the motifs of the MEME file and the rows of the metadata file do
          not match one to one by name.

    Note:
        Each motif is matched to its metadata row (by "name") by its full name in the
        MEME file, the whole text after "MOTIF ": one name,
        "PBX + MEIS composite_pos_high_0", has spaces.

        The motif values are kept as the MEME file has them: signed CWMs (not letter
        probabilities: not normalized), to six decimals, trimmed of their all-zero
        flanks. Each motif is padded with zeros at the end to the length of the longest
        (110 positions, as in the original object). The original object has 76% of the
        motifs at these positions; the others start further right in it, at offsets
        that the MEME file does not keep. Their similarities do not depend on that, but
        their alignments (alignment_h) are relative to the new positions.

        The metadata is the metadata file as pandas reads it: its empty cells are NaN
        (the original object has NaN, None or empty strings there).

        The similarity is computed with the current compute options (see
        set_compute_options(); the original object's was computed with
        ic_scaled_similarity=True, the default). Without a GPU this takes a few minutes
        (about 3 minutes on one CPU thread, 1 minute on 16). It matches the original
        object's similarity to within 0.01 (the MEME file has six decimals).

        The MotifCompendium of this layer as the ENCODE pipeline saved it (with logos)
        is not on Zenodo: it is combined/motifcompendium.cluster_4.combined.mc in
        ENCFF372VWB, a 77 GB .tar.gz file of the ENCODE Portal annotation ENCSR091GRD
        (https://www.encodeproject.org/annotations/ENCSR091GRD/). load() reads it (an
        earlier version of MotifCompendium saved it; see load_old()).

        The files are downloaded to the local cache directory on first use and read
        from there afterwards: MotifCompendium/data/ENCODE/21843080 in the user cache
        directory (~/.cache on Linux).
    """
    files = _fetch(
        encode_data,
        {key: _ENCODE_FILES[key] for key in ("motifs_meme", "metadata")},
        what="ENCODE_compendium()",
    )
    meme_motifs = _read_meme_motifs(files["motifs_meme"])
    metadata = pd.read_csv(files["metadata"], sep="\t")
    names = metadata["name"].tolist()
    if not metadata["name"].is_unique:
        duplicated = metadata["name"][metadata["name"].duplicated()].unique()
        raise ValueError(
            "Motif names occur more than once in the metadata:"
            f" {', '.join(map(str, duplicated))}."
        )
    not_in_meme = [name for name in names if name not in meme_motifs]
    not_in_metadata = sorted(set(meme_motifs) - set(names))
    if not_in_meme or not_in_metadata:
        raise ValueError(
            "The motifs of the MEME file and the rows of the metadata do not match by"
            f" name. Not in the MEME file: {', '.join(map(str, not_in_meme)) or '-'}."
            f" Not in the metadata: {', '.join(not_in_metadata) or '-'}."
        )
    # In the order of the metadata, padded with zeros at the end to the longest motif
    length = max(meme_motifs[name].shape[0] for name in names)
    motifs = np.zeros((len(names), length, 4))
    for i, name in enumerate(names):
        motifs[i, : meme_motifs[name].shape[0]] = meme_motifs[name]
    return build_MotifCompendium(motifs, metadata)


def _read_meme_motifs(meme_file: str) -> dict[str, np.ndarray]:
    """The motifs of a MEME file, by name, with their values as the file has them.

    Unlike utils_loader.load_pfm(), a motif's name is the whole text after "MOTIF " (a
    name with spaces stays whole), and each motif keeps its own length.

    Args:
        meme_file: The path to the MEME file.

    Returns:
        A dictionary from motif name to its (w, 4) matrix, in the order of the file. A
        MOTIF without a letter-probability matrix is skipped.

    Raises:
        ValueError: If a name occurs twice, or a matrix does not have w rows of 4
          values.
    """
    motifs = {}
    name = None
    with open(meme_file, "r") as f:
        for line in f:
            if line.startswith("MOTIF"):
                name = line[len("MOTIF") :].strip()
            elif line.startswith("letter-probability matrix") and name is not None:
                width = re.search(r"\bw=\s*(\d+)", line)
                if width is None:
                    raise ValueError(f"No width (w=) for motif {name} in {meme_file}.")
                num_rows = int(width.group(1))
                rows = []
                while len(rows) < num_rows:
                    row = next(f, None)
                    if row is None:  # End of file
                        break
                    if row.strip():
                        rows.append(row.split())
                if len(rows) < num_rows or any(len(row) != 4 for row in rows):
                    raise ValueError(
                        f"Motif {name} in {meme_file} does not have {num_rows} rows of"
                        " 4 values."
                    )
                if name in motifs:
                    raise ValueError(f"Motif {name} occurs twice in {meme_file}.")
                motifs[name] = np.array(rows, dtype=float)
                name = None
    return motifs
