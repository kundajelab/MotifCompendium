"""utils.motif: ic_scale(invert=), the L1 normalizations and remove_motif_component().

ic_scale(invert=True) follows next_version (MotifCompendium/utils/motif.py:818 at 8abd245): each
test compares it with next_version's definition, copied below, and, when next_version's source is
available (NEXT_VERSION_MOTIF, or the default path below), with next_version's own function.

remove_motif_component() returns (main_motifs_updated, scaled_removed_motifs) and takes clip=: with
clip=True, main_motifs_updated is bit for bit what it returned before (v1point1 5e2b2aa, next_version's
clipped residual), from its definition below and, when available, next_version's own function.
"""

import importlib.util
import os

import numpy as np
import pytest

import MotifCompendium.utils.motif as utils_motif

_NV_MOTIF = os.environ.get(
    "NEXT_VERSION_MOTIF",
    "/oak/stanford/groups/akundaje/cmyun/software/motifcompendium/MotifCompendium/utils/motif.py",
)
_TUTORIAL_CACHE = os.path.expanduser("~/.cache/MotifCompendium/data/tutorial_data/0")


# next_version's definitions (minusxlogx, normalized_last_axis_entropy, ic_scale)
def _nv_minusxlogx(x, base):
    return (x * np.log2(x, where=(x > 0), out=np.zeros_like(x, dtype=x.dtype))) / -np.log2(base)


def _nv_normalized_last_axis_entropy(x):
    if x.shape[-1] <= 1:
        return np.zeros(x.shape[:-1] + (1,), dtype=np.result_type(x.dtype, np.float64))
    x_sum = np.sum(x, axis=-1, keepdims=True)
    x_normalized = np.divide(x, x_sum, out=np.zeros_like(x, dtype=x.dtype), where=(x_sum != 0))
    return np.sum(_nv_minusxlogx(x_normalized, base=x.shape[-1]), axis=-1, keepdims=True)


def _nv_ic_scale(x, invert=False):
    single = x.ndim == 2
    if single:
        x = x[np.newaxis]
    ic = 1 - _nv_normalized_last_axis_entropy(np.abs(x))
    if invert:
        scaled = np.divide(x, ic, out=np.zeros_like(x, dtype=x.dtype), where=(ic != 0))
    else:
        scaled = x * ic
    return scaled[0] if single else scaled


def _random_motifs(dtype=np.float64, seed=0):
    """Non-negative and signed motifs with all-zero, uniform (IC 0) and two-base positions."""
    rg = np.random.default_rng(seed)
    m = rg.random((60, 20, 4)) * (rg.random((60, 20, 1)) > 0.3)  # all-zero positions
    m[:, 3] = 0.25  # uniform: IC 0
    m[:, 4] = [0.5, 0.5, 0, 0]  # IC 1/2
    m[:, 5] = [0, 0, 0.7, 0]  # IC 1
    m[:10] *= -1
    m[10:20] = rg.normal(size=(10, 20, 4))
    m[20] = 0  # all-zero motif
    return m.astype(dtype)


def _recovered(recovered, motifs):
    """Positions of motifs that recovered equals (to the precision of their dtype)."""
    rtol, atol = (1e-5, 1e-8) if motifs.dtype == np.float32 else (1e-9, 1e-12)
    return np.all(np.isclose(recovered, motifs, rtol=rtol, atol=atol), axis=-1)


def _check_against(reference, motifs):
    """ic_scale(motifs) and both inverses are reference's, bit for bit, and so is recovery."""
    scaled = utils_motif.ic_scale(motifs)
    for x in (motifs, scaled):
        expected = reference(x, invert=True)
        result = utils_motif.ic_scale(x, invert=True)
        assert result.dtype == expected.dtype
        assert np.array_equal(result, expected)
    assert np.array_equal(scaled, reference(motifs))
    recovered = _recovered(utils_motif.ic_scale(scaled, invert=True), motifs)
    assert np.array_equal(recovered, _recovered(reference(reference(motifs), invert=True), motifs))
    return recovered


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ic_scale_invert_next_version(dtype):
    motifs = _random_motifs(dtype)
    recovered = _check_against(_nv_ic_scale, motifs)
    if dtype == np.float64:  # Recovered everywhere except where ic_scale() zeroed a position
        zeroed = np.all(utils_motif.ic_scale(motifs) == 0, axis=-1) & np.any(motifs != 0, axis=-1)
        assert np.array_equal(~recovered, zeroed)
        kept = np.r_[0:10, 21:60]  # The motifs whose positions 3-5 were set
        assert zeroed[kept, 3].all() and not zeroed[kept][:, [4, 5]].any()
    # A single motif is the stack's first motif
    single = utils_motif.ic_scale(motifs[0], invert=True)
    assert np.array_equal(single, utils_motif.ic_scale(motifs, invert=True)[0])


def test_ic_scale_unchanged_without_invert():
    motifs = _random_motifs()
    ic = 1 - utils_motif.normalized_last_axis_entropy(np.abs(motifs))
    for result in (utils_motif.ic_scale(motifs), utils_motif.ic_scale(motifs, invert=False)):
        assert np.array_equal(result, motifs * ic)


def test_ic_scale_invert_edge_cases():
    motif = np.zeros((6, 4))
    motif[1] = [0.25, 0.25, 0.25, 0.25]  # IC 0: set to 0
    motif[2] = [0, 0, 2, 0]  # IC 1: unchanged
    motif[3] = [1, 1, 0, 0]  # IC 1/2: doubled
    motif[4] = [0, -3, 0, 0]  # negative, IC 1
    inverted = utils_motif.ic_scale(motif, invert=True)
    assert np.array_equal(inverted[[0, 5]], np.zeros((2, 4)))  # all-zero positions stay zero
    assert np.array_equal(inverted[1], np.zeros(4))
    assert np.array_equal(inverted[[2, 4]], motif[[2, 4]])
    assert np.allclose(inverted[3], [2, 2, 0, 0])
    assert not np.isnan(inverted).any()
    zeros = np.zeros((3, 5, 4))
    assert np.array_equal(utils_motif.ic_scale(zeros, invert=True), zeros)
    with pytest.raises(TypeError):
        utils_motif.ic_scale(motif, True)  # invert is keyword-only
    with pytest.raises(ValueError):
        utils_motif.ic_scale(np.zeros((5, 3)), invert=True)


def _next_version_motif_module():
    if not os.path.isfile(_NV_MOTIF):
        pytest.skip(f"next_version's motif.py not found ({_NV_MOTIF}; set NEXT_VERSION_MOTIF)")
    spec = importlib.util.spec_from_file_location("next_version_motif", _NV_MOTIF)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ic_scale_invert_next_version_function():
    nv = _next_version_motif_module()
    for dtype in (np.float64, np.float32):
        motifs = _random_motifs(dtype, seed=1)
        _check_against(nv.ic_scale, motifs)
        single = utils_motif.ic_scale(motifs[1], invert=True)
        assert np.array_equal(single, nv.ic_scale(motifs[1], invert=True))


def test_ic_scale_invert_tutorial_motifs():
    import MotifCompendium.utils.loader as utils_loader

    files = {
        "cardiomyocyte_modisco.h5": utils_loader.load_modisco,
        "endothelial_modisco.h5": utils_loader.load_modisco,
        "JASPAR2024_CORE_non-redundant_pfms_meme.txt": utils_loader.load_pfm,
        "H14CORE_pfms.txt": utils_loader.load_pfm,
    }
    if not all(os.path.isfile(os.path.join(_TUTORIAL_CACHE, f)) for f in files):
        pytest.skip(f"tutorial data not cached in {_TUTORIAL_CACHE}")
    references = [_nv_ic_scale]
    if os.path.isfile(_NV_MOTIF):
        references.append(_next_version_motif_module().ic_scale)
    for f, loader in files.items():
        motifs, _ = loader(os.path.join(_TUTORIAL_CACHE, f))
        for reference in references:
            recovered = _check_against(reference, motifs)
        zeroed = np.all(utils_motif.ic_scale(motifs) == 0, axis=-1) & np.any(motifs != 0, axis=-1)
        assert np.array_equal(~recovered, zeroed)  # Recovered everywhere else


def test_l1_norms():
    motifs = _random_motifs()
    norm = np.abs(motifs).sum(axis=(1, 2), keepdims=True)
    expected = np.divide(motifs, norm, out=np.zeros_like(motifs), where=(norm != 0))
    assert np.array_equal(utils_motif.l1_norm_motif(motifs), expected)
    assert np.array_equal(utils_motif.l1_norm_motif(motifs[0]), expected[0])
    totals = motifs.sum(axis=-1, keepdims=True)
    expected = np.divide(motifs, totals, out=np.zeros_like(motifs), where=(totals != 0))
    assert np.array_equal(utils_motif.l1_norm_position(motifs), expected)
    assert np.array_equal(utils_motif.l1_norm_position(motifs[0]), expected[0])


# remove_motif_component() before it returned a tuple (v1point1 5e2b2aa), from its definition
def _old_remove_motif_component(main, remove, alignment_rc, alignment_h):
    """remove[i] reverse complemented by alignment_rc[i], shifted alignment_h[i] positions right
    and cropped to main[i]'s positions, scaled by the scalar projection of main[i] onto it and
    subtracted from main[i]; the residual's values of the opposite sign to main[i] (by its sum)
    set to 0. The same arithmetic as align_motifs(), compute_motif_scalar_projection() and the
    clip."""
    N, L, K = main.shape
    rc = np.expand_dims(alignment_rc, axis=(1, 2))
    complemented = remove * (1 - rc) + remove[:, ::-1, ::-1] * rc
    aligned = np.zeros((N, L, K))
    for i, h in enumerate(alignment_h):
        lo, hi = max(0, h), min(L, L + h)
        aligned[i, lo:hi] = complemented[i, lo - h : hi - h]
    uTv = np.sum(main * aligned, axis=(1, 2), keepdims=True)
    vTv = np.sum(aligned**2, axis=(1, 2), keepdims=True)
    projection = np.divide(uTv, vTv, where=(vTv != 0), out=np.zeros_like(uTv))
    residual = main - projection * aligned
    sign = np.where(np.sum(main, axis=(1, 2), keepdims=True) < 0, -1, 1)
    return np.clip(residual * sign, a_min=0, a_max=None) * sign


def _same_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _random_removal_cases():
    """(main, remove, alignment_rc, alignment_h): signed, positive, negative and all-zero motifs."""
    cases = []
    for seed in range(4):
        rg = np.random.default_rng(seed)
        main = rg.normal(size=(40, 24, 4))
        main[:8] = np.abs(main[:8])
        main[8:16] = -np.abs(main[8:16])
        main[16] = 0  # all zero
        remove = rg.normal(size=(40, 24, 4))
        remove[17] = 0  # nothing to remove
        remove[18] = main[18]  # removes all of main[18] (with h = 0, no rc)
        rc = rg.integers(0, 2, size=40)
        h = rg.integers(-23, 24, size=40)  # From no overlap but one position to full overlap
        rc[18], h[18] = 0, 0
        cases.append((main, remove, rc.astype(bool) if seed % 2 else rc, h))
    return cases


def _tutorial_removal_cases():
    import MotifCompendium.utils.loader as utils_loader

    files = {
        "cardiomyocyte_modisco.h5": utils_loader.load_modisco,
        "endothelial_modisco.h5": utils_loader.load_modisco,
        "JASPAR2024_CORE_non-redundant_pfms_meme.txt": utils_loader.load_pfm,
    }
    if not all(os.path.isfile(os.path.join(_TUTORIAL_CACHE, f)) for f in files):
        pytest.skip(f"tutorial data not cached in {_TUTORIAL_CACHE}")
    rg = np.random.default_rng(7)
    cases = []
    for f, loader in files.items():
        motifs, _ = loader(os.path.join(_TUTORIAL_CACHE, f))
        n, L = motifs.shape[0], motifs.shape[1]
        i, j = rg.integers(0, n, size=(2, min(n, 300)))
        rc = rg.integers(0, 2, size=len(i)).astype(bool)
        h = rg.integers(-(L - 1), L, size=len(i))
        cases.append((motifs[i], motifs[j], rc, h))
        cases.append((motifs[i], motifs[j], np.zeros(len(i), int), np.zeros(len(i), int)))
    return cases


def _check_removal(main, remove, rc, h):
    component = utils_motif.motif_component(main, remove, rc, h)
    updated, removed = utils_motif.remove_motif_component(main, remove, rc, h)
    assert _same_bits(updated, _old_remove_motif_component(main, remove, rc, h))
    assert _same_bits(removed, component)
    clipped, removed_clipped = utils_motif.remove_motif_component(main, remove, rc, h, clip=True)
    assert _same_bits(clipped, updated) and _same_bits(removed_clipped, component)
    residual, removed_unclipped = utils_motif.remove_motif_component(
        main, remove, rc, h, clip=False
    )
    assert _same_bits(residual, main - component)
    assert _same_bits(removed_unclipped, component)
    # The clip only zeroes values of the opposite sign to the motif
    positive = np.sum(main, axis=(1, 2)) >= 0
    assert np.all(updated[positive] >= 0) and np.all(updated[~positive] <= 0)
    kept = updated != 0
    assert np.array_equal(updated[kept], residual[kept])
    return updated, residual


def test_remove_motif_component_random_motifs():
    for main, remove, rc, h in _random_removal_cases():
        updated, residual = _check_removal(main, remove, rc, h)
        assert np.array_equal(updated[16], np.zeros((24, 4)))  # all zero stays zero
        assert np.array_equal(residual[17], main[17])  # Nothing removed (only clipped)
        assert np.allclose(residual[18], 0)  # main[18] is all its own component
        assert not np.array_equal(updated, residual)  # Clipping changed something


def test_remove_motif_component_tutorial_motifs():
    for main, remove, rc, h in _tutorial_removal_cases():
        _check_removal(main, remove, rc, h)


def test_remove_motif_component_next_version_function():
    nv = _next_version_motif_module()
    for main, remove, rc, h in _random_removal_cases():
        updated, _ = utils_motif.remove_motif_component(main, remove, rc, h)
        assert np.array_equal(updated, nv.remove_motif_component(main, remove, rc, h))


def test_remove_motif_component_arguments():
    main, remove, rc, h = _random_removal_cases()[0]
    assert isinstance(utils_motif.remove_motif_component(main, remove, rc, h), tuple)
    updated, removed = utils_motif.remove_motif_component(main, remove, rc, h)
    assert all(isinstance(r, np.ndarray) and r.shape == main.shape for r in (updated, removed))
    residual, removed = utils_motif.remove_motif_component(main, remove, rc, h, clip=False)
    assert np.allclose(residual + removed, main)  # The docstring's example
    with pytest.raises(TypeError):
        utils_motif.remove_motif_component(main, remove, rc, h, False)  # clip is keyword-only
    with pytest.raises(ValueError):
        utils_motif.remove_motif_component(main, remove[:, :10], rc, h)
