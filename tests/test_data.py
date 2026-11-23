"""MotifCompendium.data, offline: the registries are stubbed (hash None) and downloads raise.

With a hash of None, pooch's fetch() returns a file that is already in the cache without
checking or downloading it. Loading a registry from a DOI and downloading a file are replaced by
functions that fail the test, so these tests never use the network.
"""

import os
import warnings

import numpy as np
import pandas as pd
import pooch
import pytest

import MotifCompendium
import MotifCompendium.data as mc_data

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


def _stub_registry(monkeypatch, files, path=None):
    monkeypatch.setattr(mc_data.tutorial_data, "registry", {f: None for f in files})
    if path is not None:
        monkeypatch.setattr(mc_data.tutorial_data, "path", path)


def test_tutorial_record():
    assert mc_data.tutorial_data.base_url == "doi:10.5281/zenodo.17353762/"
    expected = os.path.join(pooch.os_cache("MotifCompendium/data/tutorial_data"), "0")
    assert str(mc_data.tutorial_data.abspath) == os.path.abspath(expected)
    assert mc_data.__all__ == ["load_tutorial_data", "HDMA_compendium"]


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
