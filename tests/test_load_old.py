"""load_old(): MotifCompendium files of every earlier layout."""
import warnings

import h5py
import numpy as np
import pandas as pd
import pytest

import MotifCompendium
import MotifCompendium.utils.similarity as utils_similarity


def _motifs(n=12, length=20, seed=0):
    rng = np.random.default_rng(seed)
    motifs = rng.normal(size=(n, length, 4)) * (rng.random((n, length, 1)) < 0.5)
    motifs[::3] = np.abs(motifs[::3])  # Some all-positive (PFM-like) motifs
    return motifs


def _metadata(n):
    return pd.DataFrame({"name": [f"m{i}" for i in range(n)], "score": np.arange(n, dtype=float)})


def _write(path, datasets, metadata, images=None, attrs=None):
    with h5py.File(path, "w") as f:
        for key, value in datasets.items():
            f.create_dataset(key, data=value)
        for key, value in (attrs or {}).items():
            f.attrs[key] = value
    metadata.to_hdf(path, key="metadata")
    if images is not None:
        images.to_hdf(path, key="__images")
    return str(path)


def _pre_1_0(path, motifs):
    """Before V1.0: no image group (images as LOGOIMAGEDATA__ metadata columns), "alignment_fr"."""
    n = len(motifs)
    metadata = _metadata(n)
    metadata["LOGOIMAGEDATA__logo"] = [f"img{i}" for i in range(n)]
    rng = np.random.default_rng(1)
    datasets = {"motifs": motifs, "similarity": rng.random((n, n)).astype(np.float32),
                "alignment_fr": rng.random((n, n)) < 0.5, "alignment_h": np.zeros((n, n), dtype=np.int16)}
    return _write(path, datasets, metadata)


def _v1_0(path, mc, channels):
    """V1.0.0-V1.0.8 (8 channels) or V1.0.9-next_version (4 channels): "__images", no objectspec."""
    images = pd.DataFrame({"logo": [f"img{i}" for i in range(len(mc))]})
    motifs = utils_similarity._motif_4_to_8(mc.motifs) if channels == 8 else mc.motifs
    datasets = {"motifs": motifs, "similarity": mc.similarity,
                "alignment_rc": mc.alignment_rc, "alignment_h": mc.alignment_h}
    return _write(path, datasets, mc.metadata.copy(), images)


def _load(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [w for w in caught if issubclass(w.category, FutureWarning)]


def _same_arrays(a, b):
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("motifs", "similarity", "alignment_rc", "alignment_h"))


def test_current_layout_unchanged(tmp_path):
    mc = MotifCompendium.build(_motifs(), _metadata(12))
    path = str(tmp_path / "current.mc")
    mc.save(path)
    loaded, caught = _load(MotifCompendium.load, path)
    assert not caught and loaded == mc
    assert MotifCompendium.load_old(path) == mc


@pytest.mark.parametrize("channels", [8, 4])
def test_v1_0_files(tmp_path, channels):
    motifs = _motifs()
    mc = MotifCompendium.build(motifs, _metadata(12))
    path = _v1_0(tmp_path / f"v1_0_{channels}.mc", mc, channels)
    old = MotifCompendium.load_old(path)
    assert old.motifs.shape[2] == 4 and np.allclose(old.motifs, motifs)
    assert np.array_equal(old.similarity, mc.similarity) and np.array_equal(old.alignment_h, mc.alignment_h)
    assert list(old.get_images("logo")) == [f"img{i}" for i in range(12)]
    loaded, caught = _load(MotifCompendium.load, path)  # load() hands it to load_old()
    assert caught and _same_arrays(loaded, old)
    recomputed = MotifCompendium.load_old(path, recompute_similarity=True)
    assert np.array_equal(recomputed.similarity, MotifCompendium.build(old.motifs).similarity)


@pytest.mark.parametrize("channels", [4, 8])
def test_pre_1_0_images_from_metadata_and_similarity_recomputed(tmp_path, channels):
    motifs = _motifs(seed=channels)
    stored = motifs if channels == 4 else utils_similarity._motif_4_to_8(motifs)
    path = _pre_1_0(tmp_path / f"pre_1_0_{channels}.mc", stored)
    old = MotifCompendium.load_old(path)
    assert np.allclose(old.motifs, motifs)
    assert list(old.metadata.columns) == ["name", "score"]
    assert list(old.get_images("logo")) == [f"img{i}" for i in range(12)]
    rebuilt = MotifCompendium.build(old.motifs)
    assert np.array_equal(old.similarity, rebuilt.similarity) and np.array_equal(old.alignment_h, rebuilt.alignment_h)
    loaded, caught = _load(MotifCompendium.load, path)
    assert caught and _same_arrays(loaded, old)
    assert _same_arrays(MotifCompendium.load_old_compendium(path), old)


def test_round_trip_writes_the_current_layout(tmp_path):
    path = _pre_1_0(tmp_path / "round_trip.mc", utils_similarity._motif_4_to_8(_motifs()))
    old = MotifCompendium.load_old(path)
    new_path = str(tmp_path / "round_trip_saved.mc")
    old.save(new_path)
    with h5py.File(new_path, "r") as f:
        assert f.attrs["objectspec"] == "1"
    loaded, caught = _load(MotifCompendium.load, new_path)
    assert not caught and loaded == old


def test_inspect_every_layout(tmp_path):
    mc = MotifCompendium.build(_motifs(), _metadata(12))
    paths = [_pre_1_0(tmp_path / "pre.mc", _motifs()), _v1_0(tmp_path / "v8.mc", mc, 8),
             _v1_0(tmp_path / "v4.mc", mc, 4)]
    mc.save(str(tmp_path / "current.mc"))
    paths.append(str(tmp_path / "current.mc"))
    for path in paths:
        assert list(MotifCompendium.inspect(path).columns) == ["name", "score"], path


def test_newer_file_is_refused(tmp_path):
    path = _write(tmp_path / "newer.mc", {"motifs": _motifs()}, _metadata(12), attrs={"objectspec": "2"})
    for fn in (MotifCompendium.load, MotifCompendium.load_old):
        with pytest.raises(ValueError, match="newer"):
            fn(path)
