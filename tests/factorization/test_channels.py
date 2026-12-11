import numpy as np
import pytest

from MotifCompendium.analysis.factorization.channels import (
    BASES_4,
    CHANNELS_8,
    motif_4_to_8,
    motif_8_to_4_signed,
    motif_8_to_4_unsigned,
    shap_4_to_8,
    shap_8_to_4_signed,
    shap_8_to_4_unsigned,
)


def test_channel_names():
    assert BASES_4 == ("A", "C", "G", "T")
    assert CHANNELS_8 == ("A+", "A-", "C+", "C-", "G-", "G+", "T-", "T+")


def test_exact_channel_placement():
    """A+/A- -> 0/1, C+/C- -> 2/3, G-/G+ -> 4/5, T-/T+ -> 6/7."""
    x = np.array([[[1.0, 0.0, 0.0, 0.0]]])          # (1, L=1, 4): +A
    np.testing.assert_allclose(motif_4_to_8(x)[0, 0], [1, 0, 0, 0, 0, 0, 0, 0])
    for base, (pos_idx, neg_idx) in zip(range(4), [(0, 1), (2, 3), (5, 4), (7, 6)]):
        v = np.zeros((1, 1, 4))
        v[0, 0, base] = 2.0
        out = motif_4_to_8(v)[0, 0]
        assert out[pos_idx] == 2.0 and out.sum() == 2.0
        v[0, 0, base] = -3.0
        out = motif_4_to_8(v)[0, 0]
        assert out[neg_idx] == 3.0 and out.sum() == 3.0


def test_encoding_is_non_negative_and_lossless(rng):
    x = rng.standard_normal((5, 11, 4))
    x8 = motif_4_to_8(x)
    assert x8.shape == (5, 11, 8)
    assert (x8 >= 0).all()
    np.testing.assert_allclose(motif_8_to_4_signed(x8), x, atol=1e-12)
    np.testing.assert_allclose(motif_8_to_4_unsigned(x8), np.abs(x), atol=1e-12)


def test_encoding_preserves_the_l2_norm(rng):
    """Each value lands in exactly one channel, so row norms are unchanged --
    which is why row scaling means the same thing in either encoding."""
    x = rng.standard_normal((7, 9, 4))
    x8 = motif_4_to_8(x)
    np.testing.assert_allclose(
        np.linalg.norm(x8.reshape(7, -1), axis=1),
        np.linalg.norm(x.reshape(7, -1), axis=1),
        rtol=1e-12,
    )


def test_positive_and_negative_parts_never_share_a_position(rng):
    x = rng.standard_normal((4, 6, 4))
    x8 = motif_4_to_8(x)
    for base, (pos_idx, neg_idx) in enumerate([(0, 1), (2, 3), (5, 4), (7, 6)]):
        assert np.all(x8[..., pos_idx] * x8[..., neg_idx] == 0.0)


def test_wrong_channel_counts_are_rejected(rng):
    with pytest.raises(ValueError, match="4 channels"):
        motif_4_to_8(rng.standard_normal((2, 5, 8)))
    with pytest.raises(ValueError, match="8 channels"):
        motif_8_to_4_signed(rng.standard_normal((2, 5, 4)))
    with pytest.raises(ValueError, match="8 channels"):
        motif_8_to_4_unsigned(rng.standard_normal((2, 5, 4)))


# --------------------------------------------------------------------------- #
# channel-first wrappers used by the pipeline
# --------------------------------------------------------------------------- #
def test_shap_wrappers_round_trip_channel_first(rng):
    x = rng.standard_normal((6, 4, 13))                # (N, 4, L)
    x8 = shap_4_to_8(x)
    assert x8.shape == (6, 8, 13)
    assert (x8 >= 0).all()
    np.testing.assert_allclose(shap_8_to_4_signed(x8), x, atol=1e-12)
    np.testing.assert_allclose(shap_8_to_4_unsigned(x8), np.abs(x), atol=1e-12)


def test_shap_wrappers_match_the_motif_functions(rng):
    x = rng.standard_normal((3, 4, 5))
    expect = np.transpose(motif_4_to_8(np.transpose(x, (0, 2, 1))), (0, 2, 1))
    np.testing.assert_allclose(shap_4_to_8(x), expect, atol=1e-12)


def test_shap_wrappers_reject_bad_rank(rng):
    with pytest.raises(ValueError, match="N, channels, L"):
        shap_4_to_8(rng.standard_normal((4, 10)))
