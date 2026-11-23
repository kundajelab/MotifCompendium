import numpy as np
import pandas as pd
import pytest

import MotifCompendium
import MotifCompendium.analysis.filtering as analysis_filtering
import MotifCompendium.utils.motif as utils_motif


def test_basic_filtering():
    mc = dummy_random_compendium()
    mc["posneg"] = np.random.choice(["pos", "neg"], size=len(mc))
    # analysis_filtering.calculate_filters(mc)


# The 13 metric functions, decorated with _calculate_metrics (single or many motifs, trim_importance)
METRIC_FUNCTIONS = [
    "calculate_full_motif_entropy", "calculate_weighted_base_entropy",
    "calculate_weighted_position_entropy", "calculate_position_versus_base_entropy",
    "calculate_copair_entropy", "calculate_copair_composition", "calculate_dinucleotide_entropy",
    "calculate_dinucleotide_alternating_composition", "calculate_dinucleotide_score",
    "calculate_truncated", "calculate_possum_vs_negsum", "calculate_posmax_vs_negmax",
    "calculate_max_vs_mean",
]


def _metric_motifs():
    """Signed and non-negative motifs with zero and low flanks, and a uniform one (nothing passes 0.3)."""
    rg = np.random.default_rng(5)
    motifs = rg.random((30, 20, 4))
    motifs[:10, :3] = 0
    motifs[10:20, -4:] *= 0.01
    motifs[20:25] = rg.normal(size=(5, 20, 4))
    motifs[25] = 0.25
    return motifs


def _trimmed_each(func, motifs, trim_importance):
    """func on each motif trimmed as trim_motif() trims it (untrimmed if nothing is left), L1 normalized."""
    values = []
    for motif in motifs:
        trimmed = utils_motif.trim_motif(motif, trim_importance)
        trimmed = motif if trimmed is None else trimmed
        values.append(func(utils_motif.l1_norm_motif(trimmed)))
    return np.array(values)


@pytest.mark.parametrize("name", METRIC_FUNCTIONS)
def test_metric_functions_trim_importance(name):
    func = getattr(analysis_filtering, name)
    motifs = _metric_motifs()
    untrimmed = func(motifs)
    assert untrimmed.shape == (motifs.shape[0],)
    assert np.array_equal(func(motifs, trim_importance=None), untrimmed)
    assert np.allclose(func(motifs[3]), untrimmed[3], rtol=1e-12, atol=0)  # A single motif
    for trim_importance in (0, 0.1, 0.3):
        values = func(motifs, trim_importance=trim_importance)
        assert values.dtype == untrimmed.dtype and values.shape == untrimmed.shape
        expected = _trimmed_each(func, motifs, trim_importance)
        if values.dtype == bool:
            assert np.array_equal(values, expected)
        else:
            assert np.allclose(values, expected, rtol=1e-12, atol=0, equal_nan=True)
        single = func(motifs[3], trim_importance=trim_importance)
        assert np.allclose(single, values[3], rtol=1e-12, atol=0)


def test_metric_functions_trim_errors():
    motifs = _metric_motifs()
    for bad in (-0.1, 1.5, "0.1"):
        with pytest.raises(ValueError):
            analysis_filtering.calculate_full_motif_entropy(motifs, trim_importance=bad)
    with pytest.raises(ValueError):
        analysis_filtering.calculate_max_vs_mean(np.zeros((0, 10, 4)), trim_importance=0.1)
    with pytest.raises(ValueError):
        analysis_filtering.calculate_copair_entropy(np.zeros((10, 3)), trim_importance=0.1)
    # The decorator is filtering's own (it was utils.motif.calculate_metrics)
    assert not hasattr(utils_motif, "calculate_metrics")
    assert analysis_filtering.calculate_truncated.__name__ == "calculate_truncated"
    # calculate_truncated's threshold passes through it, positionally or by name
    motif = np.zeros((10, 4))
    motif[1] = 1  # Peak at position 1: truncated with threshold 0.2, not with 0.1
    assert not analysis_filtering.calculate_truncated(motif)
    assert analysis_filtering.calculate_truncated(motif, 0.2)
    assert analysis_filtering.calculate_truncated(motif, threshold=0.2, trim_importance=None)


############################
# Testing helper functions #
############################
def dummy_random_motifs():
    return np.random.rand(10, 30, 4)


def dummy_random_compendium():
    return MotifCompendium.build(dummy_random_motifs())
