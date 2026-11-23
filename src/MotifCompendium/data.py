import functools

import pooch

from .MotifCompendium import load as load_MotifCompendium
from .MotifCompendium import MotifCompendium as MotifCompendiumClass

__all__ = ["load_tutorial_data", "HDMA_compendium"]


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
