"""Conversion between the signed 4-channel and the split 8-channel encoding.

    4 CHANNEL = (A, C, G, T)
    8 CHANNEL = (A+, A-, C+, C-, G-, G+, T-, T+)

The 8-channel form splits every signed attribution into a non-negative positive
part and a non-negative negative part, so a value that was ``-0.3`` on ``G``
becomes ``0.3`` on the ``G-`` channel and ``0`` on ``G+``.  Note the ordering
quirk carried by the mapping matrices below: ``A`` and ``C`` list ``+`` before
``-`` while ``G`` and ``T`` list ``-`` before ``+``.

Two properties matter downstream and are covered by tests:

* it is **lossless** -- ``motif_8_to_4_signed(motif_4_to_8(x)) == x``;
* it is **L2-preserving** -- each entry lands in exactly one of its two
  channels and the other is zero, so ``||x_8|| == ||x_4||`` row by row.  Row
  scaling therefore behaves identically in either encoding.

The ``motif_*`` functions take the motif convention ``(n_motifs, L, channels)``.
This codebase stores attributions channel-first as ``(N, channels, L)``, so the
``shap_*`` wrappers transpose around them rather than duplicating the logic.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "BASES_4",
    "CHANNELS_8",
    "motif_4_to_8",
    "motif_8_to_4_signed",
    "motif_8_to_4_unsigned",
    "shap_4_to_8",
    "shap_8_to_4_signed",
    "shap_8_to_4_unsigned",
]

BASES_4 = ("A", "C", "G", "T")
CHANNELS_8 = ("A+", "A-", "C+", "C-", "G-", "G+", "T-", "T+")

_MOTIF_4_TO_8_POS = np.zeros((4, 8))
_MOTIF_4_TO_8_POS[0, 0] = 1
_MOTIF_4_TO_8_POS[1, 2] = 1
_MOTIF_4_TO_8_POS[2, 5] = 1
_MOTIF_4_TO_8_POS[3, 7] = 1


_MOTIF_4_TO_8_NEG = np.zeros((4, 8))
_MOTIF_4_TO_8_NEG[0, 1] = 1
_MOTIF_4_TO_8_NEG[1, 3] = 1
_MOTIF_4_TO_8_NEG[2, 4] = 1
_MOTIF_4_TO_8_NEG[3, 6] = 1


def motif_4_to_8(x: np.ndarray) -> np.ndarray:
    """Converts a 4 channel motif(s) into an 8 channel motif(s)."""
    if not x.shape[2] == 4:
        raise ValueError("Input motif(s) must have 4 channels.")
    x_pos = np.maximum(x, 0)
    x_neg = np.maximum(-x, 0)
    x_pos_8 = x_pos @ _MOTIF_4_TO_8_POS
    x_neg_8 = x_neg @ _MOTIF_4_TO_8_NEG
    x_8 = x_pos_8 + x_neg_8
    return x_8


def motif_8_to_4_signed(x: np.ndarray) -> np.ndarray:
    """Converts an 8 channel motif(s) into a signed 4 channel motif(s)."""
    if not x.shape[2] == 8:
        raise ValueError("Input motif(s) must have 8 channels.")
    x_pos_4 = x @ _MOTIF_4_TO_8_POS.T
    x_neg_4 = x @ _MOTIF_4_TO_8_NEG.T
    x_4 = x_pos_4 - x_neg_4
    return x_4


def motif_8_to_4_unsigned(x: np.ndarray) -> np.ndarray:
    """Converts an 8 channel motif(s) into an unsigned 4 channel motif(s)."""
    if not x.shape[2] == 8:
        raise ValueError("Input motif(s) must have 8 channels.")
    x_pos_4 = x @ _MOTIF_4_TO_8_POS.T
    x_neg_4 = x @ _MOTIF_4_TO_8_NEG.T
    x_4 = x_pos_4 + x_neg_4
    return x_4


# --------------------------------------------------------------------------- #
# channel-first wrappers for this codebase's (N, channels, L) attributions
# --------------------------------------------------------------------------- #
def _apply_channel_first(fn, x: np.ndarray, n_out: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"expected (N, channels, L), got shape {x.shape}")
    out = fn(np.transpose(x, (0, 2, 1)))          # -> (N, L, channels)
    return np.ascontiguousarray(np.transpose(out, (0, 2, 1)))


def shap_4_to_8(x: np.ndarray) -> np.ndarray:
    """``(N, 4, L)`` signed attributions -> ``(N, 8, L)`` sign-split, all >= 0."""
    return _apply_channel_first(motif_4_to_8, x, 8)


def shap_8_to_4_signed(x: np.ndarray) -> np.ndarray:
    """``(N, 8, L)`` -> ``(N, 4, L)``: positive part minus negative part."""
    return _apply_channel_first(motif_8_to_4_signed, x, 4)


def shap_8_to_4_unsigned(x: np.ndarray) -> np.ndarray:
    """``(N, 8, L)`` -> ``(N, 4, L)``: positive part plus negative part."""
    return _apply_channel_first(motif_8_to_4_unsigned, x, 4)
