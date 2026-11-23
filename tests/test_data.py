"""MotifCompendium.data, offline: the registries are stubbed (hash None) and downloads raise.

With a hash of None, pooch's fetch() returns a file that is already in the cache without
checking or downloading it. Loading a registry from a DOI and downloading a file are replaced by
functions that fail the test, so these tests never use the network.

The ENCODE tests use small MEME and TSV files written here. The last one checks the
record's own files if the pooch cache has them (ENCODE_compendium() and
load_ENCODE_data() download them there) and is skipped otherwise.
"""

import os
import re
import warnings

import numpy as np
import pandas as pd
import pooch
import pytest

import MotifCompendium
import MotifCompendium.data as mc_data
import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.loader as utils_loader

V0 = {
    "cardiomyocyte_modisco": "cardiomyocyte_modisco.h5",
    "endothelial_modisco": "endothelial_modisco.h5",
    "JASPAR_pfms": "JASPAR2024_CORE_non-redundant_pfms_meme.txt",
    "HOCOMOCO_pfms": "H14CORE_pfms.txt",
}
V1 = {
    "cardiomyocyte_modisco": "cardiomyocyte_modisco.h5",
    "endothelial_modisco": "endothelial_modisco.h5",
    "reference_mc": "reference_compendium.mc",
    "reference_pfms": "h13_motifs.pfm",
    "tutorial_mc": "tutorial_compendium.mc",
}
# The files of the tutorial record (doi:10.5281/zenodo.17353762, latest version 17765474),
# 2026-11-23
RECORD_FILES = list(V0.values()) + ["HDMA.mc"]


@pytest.fixture
def offline(monkeypatch):
    """No registry from a DOI and no download; returns the list of fetched file names."""

    def no_network(*args, **kwargs):
        raise AssertionError("MotifCompendium.data tried to use the network")

    monkeypatch.setattr(pooch.Pooch, "load_registry_from_doi", no_network)
    monkeypatch.setattr(pooch.core, "stream_download", no_network)
    monkeypatch.setattr(pooch.core, "choose_downloader", no_network)
    fetched = []
    fetch = pooch.Pooch.fetch

    def recording_fetch(self, fname, *args, **kwargs):
        fetched.append(fname)
        return fetch(self, fname, *args, **kwargs)

    monkeypatch.setattr(pooch.Pooch, "fetch", recording_fetch)
    return fetched


def _stub_registry(monkeypatch, files, path=None, record=None):
    record = mc_data.tutorial_data if record is None else record
    monkeypatch.setattr(record, "registry", {f: None for f in files})
    if path is not None:
        monkeypatch.setattr(record, "path", path)


def test_tutorial_record():
    assert mc_data.tutorial_data.base_url == "doi:10.5281/zenodo.17353762/"
    expected = os.path.join(pooch.os_cache("MotifCompendium/data/tutorial_data"), "0")
    assert str(mc_data.tutorial_data.abspath) == os.path.abspath(expected)
    assert mc_data.__all__ == [
        "load_tutorial_data",
        "HDMA_compendium",
        "load_ENCODE_data",
        "ENCODE_compendium",
    ]


def test_load_tutorial_data_v0_cached(monkeypatch, offline):
    cache = mc_data.tutorial_data.abspath
    if not all((cache / f).is_file() for f in V0.values()):
        pytest.skip(f"tutorial data not cached in {cache}")
    _stub_registry(monkeypatch, RECORD_FILES)
    expected = {key: str(cache / f) for key, f in V0.items()}
    assert mc_data.load_tutorial_data() == expected
    assert mc_data.load_tutorial_data("v0") == expected
    assert mc_data.load_tutorial_data(version="v0") == expected
    assert offline == list(V0.values()) * 3


def test_load_tutorial_data_v1(monkeypatch, offline, tmp_path):
    for f in V1.values():
        (tmp_path / f).write_text(f)
    _stub_registry(monkeypatch, RECORD_FILES + list(V1.values())[2:], path=tmp_path)
    files = mc_data.load_tutorial_data(version="v1")
    assert files == {key: str(tmp_path / f) for key, f in V1.items()}


def test_load_tutorial_data_v1_not_on_record(monkeypatch, offline):
    _stub_registry(monkeypatch, RECORD_FILES)
    with pytest.raises(FileNotFoundError) as error:
        mc_data.load_tutorial_data(version="v1")
    message = str(error.value)
    missing = message.split("The record has")[0]
    for f in ["reference_compendium.mc", "h13_motifs.pfm", "tutorial_compendium.mc"]:
        assert f in missing
    for f in ["cardiomyocyte_modisco.h5", "endothelial_modisco.h5"]:
        assert f not in missing
    assert "record doi:10.5281/zenodo.17353762:" in message and "'v1'" in message
    assert offline == []  # Nothing is fetched when a file is missing
    assert not pooch.get_logger().disabled  # The pooch logger is restored after an error


def test_load_tutorial_data_bad_version(monkeypatch, offline):
    monkeypatch.setattr(mc_data.tutorial_data, "registry", {})
    with pytest.raises(ValueError, match="'v0', 'v1'"):
        mc_data.load_tutorial_data("v2")  # Checked before the registry is loaded


def test_registry_loaded_from_doi_on_first_use(monkeypatch, offline, tmp_path):
    (tmp_path / "HDMA.mc").write_text("")
    monkeypatch.setattr(mc_data.tutorial_data, "registry", {})
    monkeypatch.setattr(mc_data.tutorial_data, "path", tmp_path)
    loads = []

    def load_registry_from_doi(self):
        loads.append(self.base_url)
        self.registry.update({f: None for f in RECORD_FILES})

    monkeypatch.setattr(pooch.Pooch, "load_registry_from_doi", load_registry_from_doi)
    monkeypatch.setattr(mc_data, "load_MotifCompendium", lambda path: path)
    assert mc_data.HDMA_compendium() == str(tmp_path / "HDMA.mc")
    assert mc_data.HDMA_compendium() == str(tmp_path / "HDMA.mc")
    assert loads == ["doi:10.5281/zenodo.17353762/"]  # Once, on first use


def test_HDMA_compendium(monkeypatch, offline, tmp_path):
    rg = np.random.default_rng(0)
    metadata = pd.DataFrame({"name": [f"m{i}" for i in range(4)]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mc = MotifCompendium.build(rg.random((4, 10, 4)), metadata, safe=False)
    mc.save(str(tmp_path / "HDMA.mc"))
    _stub_registry(monkeypatch, RECORD_FILES, path=tmp_path)
    loaded = mc_data.HDMA_compendium()
    assert isinstance(loaded, MotifCompendium.MotifCompendium)
    assert loaded == mc
    assert offline == ["HDMA.mc"]
    _stub_registry(monkeypatch, V0.values(), path=tmp_path)
    with pytest.raises(FileNotFoundError, match="HDMA.mc"):
        mc_data.HDMA_compendium()


##########
# ENCODE #
##########
ENCODE_V5 = {
    "motifs_meme": "ENCODE-MotifCompendium_Stage4_Motifs.meme.txt",
    "metadata": "ENCODE-MotifCompendium_Stage4_metadata.tsv",
    "models": "ENCODE-MotifCompendium_All-models.tsv",
    "README": "ENCODE-MotifCompendium_Others_Portal_README.md",
}
ENCODE_V5_LARGE = {
    "motifs_index": "ENCODE-MotifCompendium_Stage0-4_Motifs-index.tsv",
    "report_html": "ENCODE-MotifCompendium_Stage4_Report-table.html",
}
# The files of the ENCODE record's version V5 (doi:10.5281/zenodo.21843080), 2026-11-23
ENCODE_RECORD_FILES = (
    list(ENCODE_V5.values())
    + list(ENCODE_V5_LARGE.values())
    + ["ENCODE-MotifCompendium_Technical-report_20260807.pdf"]
)
SPACED_NAME = "PBX + MEIS composite_pos_high_0"
A_MOTIF = np.array(
    [
        [0.5, -0.1, 0.0, 0.2],
        [0.0, 0.3, -0.2, 0.0],
        [0.1, 0.0, 0.0, 0.6],
        [-0.05, 0.4, 0.1, 0.0],
    ]
)
SYNTHETIC_MOTIFS = {  # In the MEME file's order, which is not the metadata's
    "b_motif": np.array(
        [[0.0, 0.0, 0.7, -0.1], [0.2, 0.2, 0.0, 0.0], [0.0, 0.9, 0.0, 0.1]]
    ),
    SPACED_NAME: np.array(
        [
            [0.0, 0.0, 0.0, -0.000001],
            [0.25, 0.0, -0.3, 0.0],
            [0.0, 0.0, 0.0, 0.8],
            [0.123456, 0.0, 0.0, 0.0],
            [0.0, -0.4, 0.0, 0.2],
        ]
    ),
    "a_rc": A_MOTIF[::-1, ::-1],  # The reverse complement of a_motif
    "a_motif": A_MOTIF,
}
SYNTHETIC_ORDER = ["a_motif", SPACED_NAME, "b_motif", "a_rc"]  # The metadata's order


def _write_meme(path, motifs, extra=""):
    lines = ["MEME version 4", "", "ALPHABET= ACGT", "", "strands: + -", ""]
    lines += ["Background letter frequencies:", "A 0.25 C 0.25 G 0.25 T 0.25", ""]
    for name, motif in motifs.items():
        lines.append(f"MOTIF {name}")
        lines.append(f"letter-probability matrix: alength= 4 w= {len(motif)} nsites= 9")
        lines += [" ".join(f"{v:.6f}" for v in row) for row in motif]
        lines.append("")
    path.write_text("\n".join(lines) + extra)


def _write_metadata(path, names):
    metadata = pd.DataFrame(
        {
            "MCID": [f"MCID.test.{i:03d}" for i in range(len(names))],
            "name": names,
            "num_seqlets": np.arange(len(names)) * 10 + 1,
            "score": np.resize([0.5, np.nan, 0.25, 1.0], len(names)),
            "label": (["A", "", None, "D"] * 2)[: len(names)],
            "flag_remove": False,
        }
    )
    metadata.to_csv(path, sep="\t", index=False)


def _synthetic_record(monkeypatch, tmp_path, motifs=None, names=None):
    _write_meme(tmp_path / ENCODE_V5["motifs_meme"], motifs or SYNTHETIC_MOTIFS)
    _write_metadata(tmp_path / ENCODE_V5["metadata"], names or SYNTHETIC_ORDER)
    _stub_registry(
        monkeypatch, ENCODE_RECORD_FILES, path=tmp_path, record=mc_data.encode_data
    )


def test_ENCODE_record():
    assert mc_data.encode_doi == "doi:10.5281/zenodo.21843080"  # V5, pinned
    assert mc_data.encode_data.base_url == "doi:10.5281/zenodo.21843080/"
    expected = os.path.join(pooch.os_cache("MotifCompendium/data/ENCODE"), "21843080")
    assert str(mc_data.encode_data.abspath) == os.path.abspath(expected)


def test_load_ENCODE_data(monkeypatch, offline, tmp_path):
    for f in ENCODE_RECORD_FILES:
        (tmp_path / f).write_text(f)
    _stub_registry(
        monkeypatch, ENCODE_RECORD_FILES, path=tmp_path, record=mc_data.encode_data
    )
    files = mc_data.load_ENCODE_data()
    assert files == {key: str(tmp_path / f) for key, f in ENCODE_V5.items()}
    assert offline == list(ENCODE_V5.values())  # The large files are not fetched
    offline.clear()
    files = mc_data.load_ENCODE_data(large_files=True)
    expected = {**ENCODE_V5, **ENCODE_V5_LARGE}
    assert files == {key: str(tmp_path / f) for key, f in expected.items()}
    assert offline == list(expected.values())
    with pytest.raises(TypeError):
        mc_data.load_ENCODE_data(True)  # large_files is keyword-only


def test_load_ENCODE_data_not_on_record(monkeypatch, offline):
    on_record = [f for f in ENCODE_RECORD_FILES if f != ENCODE_V5["README"]]
    _stub_registry(monkeypatch, on_record, record=mc_data.encode_data)
    with pytest.raises(FileNotFoundError) as error:
        mc_data.load_ENCODE_data()
    message = str(error.value)
    assert ENCODE_V5["README"] in message.split("The record has")[0]
    assert "record doi:10.5281/zenodo.21843080:" in message
    assert "load_ENCODE_data()" in message
    assert offline == []  # Nothing is fetched when a file is missing
    _stub_registry(monkeypatch, ENCODE_V5_LARGE.values(), record=mc_data.encode_data)
    with pytest.raises(FileNotFoundError, match=re.escape("ENCODE_compendium()")):
        mc_data.ENCODE_compendium()
    assert offline == []
    assert not pooch.get_logger().disabled


def test_ENCODE_compendium(monkeypatch, offline, tmp_path):
    _synthetic_record(monkeypatch, tmp_path)
    monkeypatch.setattr(utils_config, "_IC_SCALED_SIMILARITY", True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mc = mc_data.ENCODE_compendium()
    assert isinstance(mc, MotifCompendium.MotifCompendium)
    assert offline == [ENCODE_V5["motifs_meme"], ENCODE_V5["metadata"]]
    # The metadata as pandas reads the TSV, in its order (empty cells NaN)
    expected = pd.read_csv(tmp_path / ENCODE_V5["metadata"], sep="\t")
    pd.testing.assert_frame_equal(mc.metadata, expected)
    assert mc["name"].tolist() == SYNTHETIC_ORDER
    assert mc["label"].isna().tolist() == [False, True, True, False]
    # The values as written (signs kept, not normalized), padded at the end
    assert mc.motifs.shape == (4, 5, 4)
    for i, name in enumerate(SYNTHETIC_ORDER):
        width = len(SYNTHETIC_MOTIFS[name])
        np.testing.assert_array_equal(mc.motifs[i, :width], SYNTHETIC_MOTIFS[name])
        assert not mc.motifs[i, width:].any()
    # Similarity computed at build: a motif and its reverse complement are identical
    a, a_rc = SYNTHETIC_ORDER.index("a_motif"), SYNTHETIC_ORDER.index("a_rc")
    assert mc.similarity[a, a_rc] == pytest.approx(1, abs=1e-6)
    assert mc.alignment_rc[a, a_rc]
    np.testing.assert_array_equal(np.diag(mc.similarity), 1)
    assert mc.similarity[a, SYNTHETIC_ORDER.index("b_motif")] < 0.9


def test_ENCODE_compendium_names_must_match(monkeypatch, offline, tmp_path):
    names = SYNTHETIC_ORDER[:-1] + ["PBX"]  # "PBX": a first-token reading of the name
    _synthetic_record(monkeypatch, tmp_path, names=names)
    with pytest.raises(ValueError) as error:
        mc_data.ENCODE_compendium()
    message = str(error.value)
    assert "Not in the MEME file: PBX." in message
    assert "Not in the metadata: a_rc." in message
    _synthetic_record(monkeypatch, tmp_path, names=SYNTHETIC_ORDER + ["b_motif"])
    with pytest.raises(ValueError, match="more than once in the metadata: b_motif"):
        mc_data.ENCODE_compendium()


def test_read_meme_motifs(tmp_path):
    path = tmp_path / "motifs.meme.txt"
    # A MOTIF without a matrix is skipped; blank lines within a matrix are allowed
    _write_meme(path, SYNTHETIC_MOTIFS, extra="\nMOTIF no_matrix\n")
    row = "0.200000 0.200000 0.000000 0.000000\n"  # The second of b_motif's three rows
    path.write_text(path.read_text().replace(row, row + "\n"))
    motifs = mc_data._read_meme_motifs(str(path))
    assert list(motifs) == list(SYNTHETIC_MOTIFS)
    for name, motif in SYNTHETIC_MOTIFS.items():
        np.testing.assert_array_equal(motifs[name], motif)
    # The package's MEME reader gives the same values (padded), but not the full name
    pfm_motifs, pfm_metadata = utils_loader.load_pfm(str(path))
    for i, motif in enumerate(SYNTHETIC_MOTIFS.values()):
        np.testing.assert_array_equal(pfm_motifs[i, : len(motif)], motif)
    assert SPACED_NAME not in pfm_metadata["name"].tolist()
    # Errors
    _write_meme(path, {"x": A_MOTIF, "y": A_MOTIF, "x ": A_MOTIF})
    with pytest.raises(ValueError, match="Motif x occurs twice"):
        mc_data._read_meme_motifs(str(path))
    _write_meme(path, {"x": A_MOTIF})
    path.write_text(path.read_text().replace("w= 4", "w= 5"))
    with pytest.raises(ValueError, match="does not have 5 rows of 4 values"):
        mc_data._read_meme_motifs(str(path))


def test_ENCODE_compendium_cached(monkeypatch, offline):
    """The record's files, if cached: 3,384 motifs, with their metadata and values."""
    cache = mc_data.encode_data.abspath
    meme, tsv = cache / ENCODE_V5["motifs_meme"], cache / ENCODE_V5["metadata"]
    if not (meme.is_file() and tsv.is_file()):
        pytest.skip(f"ENCODE MEME and metadata files not cached in {cache}")
    _stub_registry(monkeypatch, ENCODE_RECORD_FILES, record=mc_data.encode_data)
    built = {}

    def build_without_similarity(motifs, metadata):  # build() takes minutes on a CPU
        built.update(motifs=motifs, metadata=metadata)
        return "built"

    monkeypatch.setattr(mc_data, "build_MotifCompendium", build_without_similarity)
    assert mc_data.ENCODE_compendium() == "built"
    assert offline == [ENCODE_V5["motifs_meme"], ENCODE_V5["metadata"]]
    motifs, metadata = built["motifs"], built["metadata"]
    assert motifs.shape == (3384, 110, 4)
    pd.testing.assert_frame_equal(metadata, pd.read_csv(tsv, sep="\t"))
    assert metadata.shape == (3384, 108)
    assert not metadata["flag_remove"].any()  # The filtered motifs
    assert metadata["name"].is_unique and SPACED_NAME in set(metadata["name"])
    # The MEME file lists the motifs in the metadata's order (V5): the package's MEME
    #   reader gives the same values, and the same names except the one with spaces
    pfm_motifs, pfm_metadata = utils_loader.load_pfm(str(meme))
    np.testing.assert_array_equal(motifs, pfm_motifs)
    different = metadata["name"] != pfm_metadata["name"]
    assert metadata["name"][different].tolist() == [SPACED_NAME]
    assert (motifs < 0).any(axis=(1, 2)).sum() > 3000  # Signed CWMs
    # Similarities of a few pairs, as in the ENCODE Portal's object (ENCFF372VWB)
    monkeypatch.setattr(utils_config, "_IC_SCALED_SIMILARITY", True)
    pairs = {
        ("CTCF_pos_high_0", "CTCF_pos_high_1"): 0.8194,
        ("CTCF_pos_high_0", "FOS-JUN_pos_high_0"): 0.2997,
        ("FOS-JUN_pos_high_0", "FOS-JUN_pos_low_0"): 0.8392,
        (SPACED_NAME, "MEIS-PBX_pos_high_0"): 0.8210,
    }
    names = sorted({name for pair in pairs for name in pair})
    rows = [metadata.index[metadata["name"] == name][0] for name in names]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        subset = MotifCompendium.build(motifs[rows], metadata.loc[rows])
    for (x, y), similarity in pairs.items():
        assert subset.similarity[names.index(x), names.index(y)] == pytest.approx(
            similarity, abs=0.005
        )
