"""load_old(): MotifCompendium files of every earlier layout (python tests/test_load_old.py, or pytest)."""
import os
import sys
import tempfile
import warnings

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import MotifCompendium  # noqa: E402
import MotifCompendium.utils.motif as utils_motif  # noqa: E402

_TMP = tempfile.mkdtemp(prefix="test_load_old_")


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
    return path


def _pre_1_0(name, motifs):
    """Before V1.0: no "__images" (images as LOGOIMAGEDATA__ metadata columns), "alignment_fr"."""
    n = len(motifs)
    metadata = _metadata(n)
    metadata["LOGOIMAGEDATA__logo"] = [f"img{i}" for i in range(n)]
    rng = np.random.default_rng(1)
    datasets = {"motifs": motifs, "similarity": rng.random((n, n)).astype(np.float32),
                "alignment_fr": rng.random((n, n)) < 0.5, "alignment_h": np.zeros((n, n), dtype=np.int16)}
    return _write(os.path.join(_TMP, name), datasets, metadata)


def _v1_0_8(name, mc):
    """V1.0.0-V1.0.8: 8-channel motifs, "__images"."""
    images = pd.DataFrame({"logo": [f"img{i}" for i in range(len(mc))]})
    datasets = {"motifs": utils_motif.motif_4_to_8(mc.motifs), "similarity": mc.similarity,
                "alignment_rc": mc.alignment_rc, "alignment_h": mc.alignment_h}
    return _write(os.path.join(_TMP, name), datasets, mc.metadata.copy(), images)


def _load(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [w for w in caught if issubclass(w.category, FutureWarning)]


def _same_arrays(a, b):
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("motifs", "similarity", "alignment_rc", "alignment_h"))


def test_current_layout_unchanged():
    mc = MotifCompendium.build(_motifs(), _metadata(12))
    path = os.path.join(_TMP, "current.mc")
    mc.save(path)
    loaded, caught = _load(MotifCompendium.load, path)
    assert not caught and loaded == mc
    assert MotifCompendium.load_old(path) == mc


def test_v1_0_8_channels_converted_and_saved_similarity_kept():
    motifs = _motifs()
    mc = MotifCompendium.build(motifs, _metadata(12))
    path = _v1_0_8("v1_0_8.mc", mc)
    old = MotifCompendium.load_old(path)
    assert old.motifs.shape[2] == 4 and np.allclose(old.motifs, motifs)
    assert np.array_equal(old.similarity, mc.similarity) and np.array_equal(old.alignment_h, mc.alignment_h)
    assert old.get_images("logo") == [f"img{i}" for i in range(12)]
    loaded, caught = _load(MotifCompendium.load, path)  # load() hands it to load_old()
    assert caught and _same_arrays(loaded, old)
    recomputed = MotifCompendium.load_old(path, recompute_similarity=True)
    assert np.array_equal(recomputed.similarity, MotifCompendium.build(old.motifs).similarity)


def test_pre_1_0_images_from_metadata_and_similarity_recomputed():
    for channels in (4, 8):
        motifs = _motifs(seed=channels)
        stored = motifs if channels == 4 else utils_motif.motif_4_to_8(motifs)
        path = _pre_1_0(f"pre_1_0_{channels}.mc", stored)
        old = MotifCompendium.load_old(path)
        assert np.allclose(old.motifs, motifs)
        assert "LOGOIMAGEDATA__logo" not in old.metadata.columns and list(old.metadata.columns) == ["name", "score"]
        assert old.get_images("logo") == [f"img{i}" for i in range(12)]
        rebuilt = MotifCompendium.build(old.motifs)
        assert np.array_equal(old.similarity, rebuilt.similarity) and np.array_equal(old.alignment_h, rebuilt.alignment_h)
        loaded, caught = _load(MotifCompendium.load, path)
        assert caught and _same_arrays(loaded, old)
        assert _same_arrays(MotifCompendium.load_old_compendium(path), old)


def test_round_trip_writes_the_current_layout():
    path = _pre_1_0("round_trip.mc", utils_motif.motif_4_to_8(_motifs()))
    old = MotifCompendium.load_old(path)
    new_path = os.path.join(_TMP, "round_trip_saved.mc")
    old.save(new_path)
    loaded, caught = _load(MotifCompendium.load, new_path)
    assert not caught and loaded == old


def test_inspect_every_layout():
    mc = MotifCompendium.build(_motifs(), _metadata(12))
    paths = [_pre_1_0("inspect_pre.mc", _motifs()), _v1_0_8("inspect_8.mc", mc)]
    mc.save(os.path.join(_TMP, "inspect_current.mc"))
    paths.append(os.path.join(_TMP, "inspect_current.mc"))
    for path in paths:
        metadata = MotifCompendium.inspect(path)
        assert list(metadata.columns) == ["name", "score"], path


def test_newer_file_is_refused():
    path = _write(os.path.join(_TMP, "newer.mc"), {"motifs": _motifs()}, _metadata(12), attrs={"objectspec": "1"})
    for fn in (MotifCompendium.load, MotifCompendium.load_old):
        try:
            fn(path)
        except ValueError as e:
            assert "newer" in str(e)
        else:
            raise AssertionError(f"{fn.__name__} loaded a file from a newer MotifCompendium")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
