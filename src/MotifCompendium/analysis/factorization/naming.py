"""Display names for basis vectors and memberships.

Without annotation the names are the canonical ids used everywhere in the
outputs: basis vectors ``B0, B1, ...`` and memberships ``B0``, ``B0+B2``, ...
(see :func:`MotifCompendium.analysis.factorization.simplex.subset_labels`).

With basis labels from :mod:`MotifCompendium.analysis.factorization.annotation` the figures use

    basis        B0 (CTCF)
    membership   C3 (CTCF+GATA) = B0 (CTCF) + B1 (GATA)

where ``C3`` is the membership's index in the reference set -- the
``reference_index`` column of ``clusters.csv`` -- so it is the same in both
membership spaces and in every output file.  A basis vector with no match keeps
its bare id (``B2``), and stands in for its own label inside a membership
(``C5 (CTCF+B2) = B0 (CTCF) + B2``), so anything in parentheses is a motif
label and anything bare was left unlabelled.

The canonical ids are never replaced: CSV and HDF5 outputs keep them and add
the display names alongside.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = [
    "basis_name",
    "basis_names",
    "reference_subsets",
    "membership_name",
    "membership_names",
    "display_map",
    "wrap_membership_name",
]


def _label(labels: Sequence[str] | None, k: int) -> str:
    if labels is None or k >= len(labels):
        return ""
    lab = labels[k]
    return "" if lab is None else str(lab).strip()


def basis_name(k: int, labels: Sequence[str] | None = None) -> str:
    """``B{k}``, or ``B{k} (label)`` when basis vector ``k`` has a label."""
    lab = _label(labels, k)
    return f"B{k} ({lab})" if lab else f"B{k}"


def basis_names(M: int, labels: Sequence[str] | None = None) -> list[str]:
    return [basis_name(k, labels) for k in range(M)]


def reference_subsets(references: np.ndarray) -> list[tuple[int, ...]]:
    """The basis vectors each reference mixes (its non-zero weights)."""
    refs = np.asarray(references)
    return [tuple(int(k) for k in np.flatnonzero(r > 0)) for r in refs]


def membership_name(
    ref_index: int,
    subset: Sequence[int],
    labels: Sequence[str] | None = None,
    style: str = "full",
) -> str:
    """Display name of one membership.

    ``labels=None`` gives the canonical ``B0+B2``.  With labels, ``style``
    picks ``"full"`` (``C3 (CTCF+GATA) = B0 (CTCF) + B1 (GATA)``) or
    ``"short"`` (``C3 (CTCF+GATA)``).
    """
    subset = [int(k) for k in subset]
    if labels is None:
        return "+".join(f"B{k}" for k in subset)
    if style not in ("full", "short"):
        raise ValueError(f"style must be 'full' or 'short', got {style!r}")
    short = "+".join(_label(labels, k) or f"B{k}" for k in subset)
    head = f"C{int(ref_index)} ({short})"
    if style == "short":
        return head
    return f"{head} = " + " + ".join(basis_name(k, labels) for k in subset)


def membership_names(
    references: np.ndarray,
    labels: Sequence[str] | None = None,
    style: str = "full",
) -> list[str]:
    """Display names aligned with the rows of a reference set."""
    return [
        membership_name(i, s, labels, style)
        for i, s in enumerate(reference_subsets(references))
    ]


def display_map(
    reference_names: Sequence[str],
    references: np.ndarray,
    labels: Sequence[str] | None = None,
    style: str = "full",
) -> dict[str, str]:
    """Canonical membership id (``B0+B2``) -> display name."""
    shown = membership_names(references, labels, style)
    return {str(c): d for c, d in zip(reference_names, shown)}


def wrap_membership_name(label: str) -> str:
    """Put an annotated membership's decomposition on its own line.

    ``C3 (CTCF+GATA) = B0 (CTCF) + B1 (GATA)`` becomes ``C3 (CTCF+GATA)`` over
    ``= B0 (CTCF) + B1 (GATA)``, for figure columns that would otherwise be
    clipped.  Names without `` = `` (unannotated ones) pass through unchanged.
    """
    head, sep, tail = str(label).partition(" = ")
    return f"{head}\n= {tail}" if sep else str(label)
