"""DynSeq tracks for the input SHAP scores, coloured by cluster membership.

A *dynseq* track (Nair et al. 2022) draws the reference sequence as letters
whose height is that base's model attribution, so the sequence and its
importance are read in one glyph.  This module stacks one such track per
experiment for a single cCRE and colours each track by the membership its
weight vector was assigned to, so "which experiments behave alike" is visible
directly on the attributions.

Because the letters are the *reference* bases, a reference genome FASTA is a
required input; the region comes from the ``chrom`` / ``core_start`` /
``core_end`` attributes of the source HDF5 (0-based, half-open -- verified
against the data: the reference base carries the largest ``|SHAP|`` well above
chance only at zero offset).

Colour
------
* ``--color-by membership`` (default) -- one hue per membership, assigned in a
  fixed validated order and never cycled; memberships past the eighth fold into
  a neutral "other".  Every track is also labelled with its membership in text
  and the memberships are listed in a legend, so colour is never the only
  carrier of identity.
* ``--color-by base`` -- the classic A/C/G/T colouring, re-stepped onto
  in-band palette steps.  Its red/green pair sits in the CVD warn band, which
  is acceptable here precisely because the mark *is* the letter: identity is
  carried by the glyph shape, not the hue.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

from .channels import shap_8_to_4_signed
from .genome import BASES, IndexedFasta, region_from_attrs, sequence_to_indices
from .io import ModelBundle, read_model_h5, read_shap
from .naming import basis_names as _basis_names
from .naming import display_map, wrap_membership_name
from .plots import GRID, INK, INK_2, INK_MUTED, NEUTRAL_MID, _save, _style

__all__ = [
    "VALUE_MODES",
    "pearson_r2",
    "projection_scale",
    "COLOR_BY",
    "MEMBERSHIP_COLORS",
    "BASE_COLORS",
    "dynseq_values",
    "region_from_attrs",
    "select_tracks",
    "plot_dynseq_tracks",
    "dynseq_from_model",
]

VALUE_MODES = ("projected", "mean_centered", "sum")
COLOR_BY = ("membership", "base")

# fixed categorical order (validated: adjacent CVD dE 9.1 / normal-vision 19.6)
MEMBERSHIP_COLORS = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
)
OTHER_COLOR = "#8a8983"
# A/C/G/T on in-band steps of the same ramps (green / blue / yellow / red)
BASE_COLORS = {"A": "#008300", "C": "#2a78d6", "G": "#eda100", "T": "#e34948"}

_LETTER_CACHE: dict[str, Any] = {}
_MAX_LETTER_POSITIONS = 400  # beyond this, letters are unreadable -> bars
#: one size for every per-row annotation (track id, membership, r^2, gain)
_LABEL_SIZE = 7.5
#: subtle band behind the raw observed tracks, to separate them from the
#: reconstruction rows drawn beneath them
_RAW_BG = NEUTRAL_MID


# --------------------------------------------------------------------------- #
# values
# --------------------------------------------------------------------------- #
def dynseq_values(X: np.ndarray, seq: str, mode: str = "projected") -> np.ndarray:
    """Collapse ``(N, 4, L)`` attributions to the ``(N, L)`` height of each letter.

    =================  ========================================================
    ``mode``           height
    =================  ========================================================
    ``projected``      the reference base's own score (the dynseq convention)
    ``mean_centered``  reference-base score minus the mean over the four bases
                       (the usual hypothetical -> actual correction)
    ``sum``            sum over all four channels; ignores the sequence
    =================  ========================================================
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"X must be (N, 4, L), got {X.shape}")
    L = X.shape[2]
    if mode == "sum":
        return X.sum(axis=1)
    if len(seq) != L:
        raise ValueError(f"sequence length {len(seq)} != L {L}")
    idx = sequence_to_indices(seq)
    safe = np.where(idx >= 0, idx, 0)
    proj = X[:, safe, np.arange(L)]
    proj = np.where(idx[None, :] >= 0, proj, 0.0)  # N/ambiguous -> no letter
    if mode == "projected":
        return proj
    if mode == "mean_centered":
        return proj - X.mean(axis=1)
    raise ValueError(f"mode must be one of {VALUE_MODES}, got {mode!r}")


def projection_scale(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Per-row scalar that best matches ``predicted`` to ``observed``.

    The factorization is fitted on row-normalised data, so its reconstruction
    ``A B`` carries the normalised magnitude.  To draw it against a *raw*
    attribution track it has to be scaled back up, and the honest choice is the
    least-squares one -- the closest point on the ray spanned by the
    reconstruction:

        s = argmin_s ||x - s*r||^2 = <x, r> / <r, r>

    which beats multiplying by the stored row norm (that only matches the
    overall scale, not the best fit to this particular track).  Rows with a
    degenerate reconstruction get ``s = 0``.
    """
    a = np.asarray(observed, dtype=np.float64).reshape(len(observed), -1)
    b = np.asarray(predicted, dtype=np.float64).reshape(len(predicted), -1)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    denom = np.einsum("ij,ij->i", b, b)
    num = np.einsum("ij,ij->i", a, b)
    return np.where(denom > 0, num / np.maximum(denom, 1e-300), 0.0)


def pearson_r2(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Row-wise squared Pearson correlation between two stacks of tracks.

    Used to label each track with how well the factorization reproduces that
    experiment.  Pearson is invariant to a positive rescaling of either side, so
    it reads the same whether the raw or the row-normalised attributions are
    drawn.  Rows with no variance give 0.
    """
    a = np.asarray(observed, dtype=np.float64).reshape(len(observed), -1)
    b = np.asarray(predicted, dtype=np.float64).reshape(len(predicted), -1)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    num = np.einsum("ij,ij->i", a, b)
    den = np.sqrt(np.einsum("ij,ij->i", a, a) * np.einsum("ij,ij->i", b, b))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
    return r**2


# --------------------------------------------------------------------------- #
# glyphs
# --------------------------------------------------------------------------- #
def _letter_path(base: str):
    """Unit-box path for one nucleotide letter (cached)."""
    base = base.upper()
    if base not in BASES:
        return None
    if base not in _LETTER_CACHE:
        fp = FontProperties(family="DejaVu Sans", weight="bold")
        tp = TextPath((0.0, 0.0), base, size=1.0, prop=fp)
        bb = tp.get_extents()
        norm = (
            Affine2D()
            .translate(-bb.x0, -bb.y0)
            .scale(1.0 / max(bb.width, 1e-9), 1.0 / max(bb.height, 1e-9))
        )
        _LETTER_CACHE[base] = norm.transform_path(tp)
    return _LETTER_CACHE[base]


def _glyph_collection(
    seq: str,
    values: np.ndarray,
    x0: float,
    width: float = 0.92,
    flip_negative: bool = True,
    colors: Sequence[str] | str = "#2a78d6",
) -> PathCollection | None:
    """One :class:`PathCollection` holding every letter of a single track."""
    paths, face = [], []
    single = isinstance(colors, str)
    for i, (ch, v) in enumerate(zip(seq, values)):
        if v == 0 or not np.isfinite(v):
            continue
        base = _letter_path(ch)
        if base is None:
            continue
        if flip_negative or v > 0:
            tr = Affine2D().scale(width, v).translate(x0 + i - width / 2.0, 0.0)
        else:  # upright but hanging below the baseline
            tr = (
                Affine2D()
                .translate(0.0, -1.0)
                .scale(width, abs(v))
                .translate(x0 + i - width / 2.0, 0.0)
            )
        paths.append(tr.transform_path(base))
        if not single:
            face.append(colors[i])
    if not paths:
        return None
    return PathCollection(
        paths,
        facecolors=colors if single else face,
        edgecolors="none",
        linewidths=0.0,
        antialiased=True,
    )


# --------------------------------------------------------------------------- #
# track selection
# --------------------------------------------------------------------------- #
@dataclass
class TrackSelection:
    """Which rows to draw, in which order, with which labels."""

    rows: np.ndarray  # indices into the (N, 4, L) input
    labels: np.ndarray  # membership name per drawn track
    names: np.ndarray  # row label (experiment id, or "cluster (n=..)")
    n_total: int
    aggregated: bool = False
    counts: np.ndarray | None = None


def select_tracks(
    label_names: Sequence[str],
    experiments: Sequence[str],
    *,
    distances: np.ndarray | None = None,
    per_cluster: int | None = 2,
    max_tracks: int = 24,
    only_experiments: Sequence[str] | None = None,
) -> TrackSelection:
    """Pick a readable subset of tracks, grouped by membership.

    By default takes the ``per_cluster`` most representative experiments (the
    ones closest to their reference, when distances are available) from each
    membership, largest membership first, up to ``max_tracks``.  Naming
    experiments explicitly overrides the subsetting.
    """
    labels = np.asarray([str(x) for x in label_names], dtype=object)
    exps = np.asarray([str(x) for x in experiments], dtype=object)
    n_total = labels.size

    if only_experiments:
        wanted = list(only_experiments)
        missing = [e for e in wanted if e not in set(exps.tolist())]
        if missing:
            raise KeyError(f"experiments not in this cCRE: {missing}")
        rows = np.asarray([int(np.flatnonzero(exps == e)[0]) for e in wanted])
        order = np.argsort([labels[r] for r in rows], kind="stable")
        rows = rows[order]
        return TrackSelection(
            rows=rows, labels=labels[rows], names=exps[rows], n_total=n_total
        )

    uniq, counts = np.unique(labels, return_counts=True)
    big_first = uniq[np.argsort(-counts, kind="stable")]
    chosen: list[int] = []
    for name in big_first:
        idx = np.flatnonzero(labels == name)
        if distances is not None:
            idx = idx[np.argsort(distances[idx], kind="stable")]
        take = len(idx) if per_cluster is None else min(per_cluster, len(idx))
        chosen.extend(int(i) for i in idx[:take])
        if len(chosen) >= max_tracks:
            break
    rows = np.asarray(chosen[:max_tracks], dtype=int)
    return TrackSelection(
        rows=rows, labels=labels[rows], names=exps[rows], n_total=n_total
    )


def aggregate_tracks(
    X: np.ndarray,
    label_names: Sequence[str],
    max_tracks: int = 24,
    short_names: dict[str, str] | None = None,
) -> tuple[np.ndarray, TrackSelection]:
    """Collapse to one mean track per membership (largest membership first).

    ``short_names`` maps a membership to the (shorter) row label used for its
    mean track, e.g. ``C3 (CTCF+GATA)`` for an annotated membership whose full
    name is shown in the right-hand column.
    """
    labels = np.asarray([str(x) for x in label_names], dtype=object)
    uniq, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts, kind="stable")[:max_tracks]
    uniq, counts = uniq[order], counts[order]
    means = np.stack([X[labels == u].mean(axis=0) for u in uniq], axis=0)
    short = short_names or {}
    names = np.asarray(
        [f"{short.get(str(u), u)}  (n={c})" for u, c in zip(uniq, counts)], dtype=object
    )
    sel = TrackSelection(
        rows=np.arange(uniq.size),
        labels=uniq.astype(object),
        names=names,
        n_total=labels.size,
        aggregated=True,
        counts=counts,
    )
    return means, sel


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def _membership_palette(labels: Sequence[str]) -> tuple[dict[str, str], list[str]]:
    """Fixed-order hue per membership; anything past the eighth folds to 'other'."""
    seen: list[str] = []
    for lab in labels:
        if lab not in seen:
            seen.append(str(lab))
    mapping = {}
    for i, lab in enumerate(seen):
        mapping[lab] = (
            MEMBERSHIP_COLORS[i] if i < len(MEMBERSHIP_COLORS) else OTHER_COLOR
        )
    return mapping, seen


def _fmt_tick(v: float) -> str:
    """Compact y-tick label: plain for readable magnitudes, else scientific."""
    if v == 0:
        return "0"
    return f"{v:.3g}" if abs(v) >= 0.01 else f"{v:.1e}".replace("e-0", "e-")


def _format_locus(chrom: str, start: int, end: int) -> str:
    return f"{chrom}:{start:,}-{end:,}"


def plot_dynseq_tracks(
    X: np.ndarray,
    seq: str,
    *,
    out_path: str,
    names: Sequence[str],
    memberships: Sequence[str],
    chrom: str,
    start: int,
    title: str = "",
    subtitle: str = "",
    reconstruction: np.ndarray | None = None,
    r2: Sequence[float] | None = None,
    recon_gain: Sequence[float] | None = None,
    basis: np.ndarray | None = None,
    basis_weights: Sequence[float] | None = None,
    basis_names: Sequence[str] | None = None,
    legend_labels: dict[str, str] | None = None,
    value_mode: str = "projected",
    color_by: str = "membership",
    shared_scale: bool = False,
    glyph: str = "auto",
    flip_negative: bool = True,
    xlim: tuple[int, int] | None = None,
    track_height: float = 0.46,
    width: float = 12.0,
    ylim_quantile: float = 1.0,
) -> str:
    """Draw one dynseq track per row of ``X`` and write a PNG.

    Parameters
    ----------
    X : ndarray, shape (n_tracks, 4, L)
        Attributions to draw (already subset/ordered).
    seq : str
        Reference sequence of the window, length ``L``.
    names, memberships :
        Per-track left label (experiment) and membership label.
    chrom, start :
        Genomic locus of position 0, for the x axis.
    reconstruction : ndarray, optional
        Same shape as ``X``.  When given, every observed track is followed by
        its reconstruction on a shared y-scale, so the pair can be compared
        directly (this is the ``.dynseq.reconstruct.png`` variant).
    r2 : sequence of float, optional
        Per-track Pearson r^2, printed under the membership label.
    recon_gain : sequence of float, optional
        Factor each reconstruction was scaled by, shown on its row label.
    basis : ndarray, shape (M, 4, L), optional
        The learned basis vectors, appended as their own tracks at the bottom
        below a separator.  They live in the model's row-normalised units, not
        the raw units of the tracks above, so they always keep their own
        y-scale even under ``shared_scale``.
    basis_weights : sequence of float, optional
        Mean weight carried by each basis vector, shown beside its track.
    basis_names : sequence of str, optional
        Row label of each basis track (default ``B0, B1, ...``), e.g. the
        annotated ``B0 (CTCF)``.
    legend_labels : dict, optional
        Membership -> text shown in the colour legend (default: the membership
        itself); used to keep the legend short when memberships carry long
        annotated names.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[1] != len(BASES):
        raise ValueError(f"X must be (n_tracks, 4, L), got {X.shape}")
    if color_by not in COLOR_BY:
        raise ValueError(f"color_by must be one of {COLOR_BY}, got {color_by!r}")
    values = dynseq_values(X, seq, value_mode)
    n_tracks, L = values.shape
    if n_tracks == 0:
        raise ValueError("nothing to plot: no tracks selected")
    recon_values = None
    if reconstruction is not None:
        reconstruction = np.asarray(reconstruction, dtype=np.float64)
        if reconstruction.shape != X.shape:
            raise ValueError(f"reconstruction {reconstruction.shape} != X {X.shape}")
        recon_values = dynseq_values(reconstruction, seq, value_mode)
    basis_values = None
    if basis is not None:
        basis = np.asarray(basis, dtype=np.float64)
        if basis.ndim != 3 or basis.shape[1] != len(BASES):
            raise ValueError(f"basis must be (M, 4, L), got {basis.shape}")
        if basis.shape[2] != X.shape[2]:
            raise ValueError(
                f"basis length {basis.shape[2]} != track length {X.shape[2]}"
            )
        basis_values = dynseq_values(basis, seq, value_mode)

    i0, i1 = (0, L) if xlim is None else (max(0, int(xlim[0])), min(L, int(xlim[1])))
    if i1 <= i0:
        raise ValueError(f"empty xlim {xlim}")
    values = values[:, i0:i1]
    if recon_values is not None:
        recon_values = recon_values[:, i0:i1]
    if basis_values is not None:
        basis_values = basis_values[:, i0:i1]
    sub_seq = seq[i0:i1]
    span = i1 - i0

    use_letters = glyph == "letters" or (
        glyph == "auto" and span <= _MAX_LETTER_POSITIONS
    )
    if glyph not in ("auto", "letters", "bars"):
        raise ValueError("glyph must be 'auto', 'letters' or 'bars'")

    palette, order = _membership_palette(memberships)
    if color_by == "base":
        per_pos_colors = [BASE_COLORS.get(c.upper(), INK_MUTED) for c in sub_seq]

    # One entry per drawn row.  With a reconstruction each experiment becomes a
    # pair (observed, then reconstructed) sharing one y-scale, so the two are
    # directly comparable; only the observed row carries the right-hand labels.
    rows: list[dict[str, Any]] = []
    for k in range(n_tracks):
        pair_lim = float(np.abs(values[k]).max())
        if recon_values is not None:
            pair_lim = max(pair_lim, float(np.abs(recon_values[k]).max()))
        pair_lim = pair_lim or 1.0
        pair_color = palette[str(memberships[k])] if color_by == "membership" else None
        track_r2 = None if r2 is None else float(r2[k])
        rows.append(
            {
                "values": values[k],
                "name": str(names[k]),
                "membership": str(memberships[k]),
                # r^2 describes the reconstruction, so it is annotated on that
                # row when one is drawn, and here only when one is not
                "r2": None if recon_values is not None else track_r2,
                "pair_lim": pair_lim,
                "color": pair_color,
                "is_recon": False,
                "is_basis": False,
            }
        )
        if recon_values is not None:
            rows.append(
                {
                    "values": recon_values[k],
                    "name": "reconstruction"
                    + ("" if recon_gain is None else f"  ×{recon_gain[k]:.3g}"),
                    "membership": None,
                    "r2": track_r2,
                    "pair_lim": pair_lim,
                    "color": pair_color,
                    "is_recon": True,
                    "is_basis": False,
                }
            )

    n_track_rows = len(rows)
    if basis_values is not None:
        for k, bv in enumerate(basis_values):
            rows.append(
                {
                    "values": bv,
                    "name": f"B{k}" if basis_names is None else str(basis_names[k]),
                    "membership": (
                        None
                        if basis_weights is None
                        else f"mean w {float(basis_weights[k]):.2f}"
                    ),
                    "r2": None,
                    "pair_lim": float(np.abs(bv).max()) or 1.0,
                    "color": INK if color_by == "membership" else None,
                    "is_recon": False,
                    "is_basis": True,
                }
            )

    if shared_scale:
        # basis rows are in model units, so they never join the shared scale
        all_values = np.concatenate(
            [values] + ([recon_values] if recon_values is not None else [])
        )
        lim = float(np.quantile(np.abs(all_values), ylim_quantile)) or 1.0

    n_rows = len(rows)
    fig_h = max(2.4, track_height * 1.15 * n_rows + 2.1)
    # margins sized to the longest label so nothing is clipped or overlapped
    max_name = max(len(r["name"]) for r in rows)
    max_mem = max(
        len(line) for m in memberships for line in wrap_membership_name(m).split("\n")
    )
    left = min(0.32, max(0.09, (1.05 + 0.062 * max_name) / width))  # + y tick labels
    right = 1.0 - min(0.30, max(0.06, (0.55 + 0.058 * max_mem) / width))
    with _style():
        fig, axes = plt.subplots(
            n_rows,
            1,
            figsize=(width, fig_h),
            sharex=True,
            gridspec_kw={"hspace": 0.26},
        )
        axes = np.atleast_1d(axes)
        for spec, ax in zip(rows, axes):
            v = spec["values"]
            track_lim = (
                spec["pair_lim"] if (spec["is_basis"] or not shared_scale) else lim
            )
            color = spec["color"]

            if use_letters:
                col = _glyph_collection(
                    sub_seq,
                    v,
                    x0=i0,
                    flip_negative=flip_negative,
                    colors=color if color_by == "membership" else per_pos_colors,
                )
                if col is not None:
                    col.set_transform(ax.transData)
                    ax.add_collection(col)
            else:
                xs = np.arange(i0, i1)
                ax.bar(
                    xs,
                    v,
                    width=1.0,
                    linewidth=0,
                    color=color if color_by == "membership" else per_pos_colors,
                )

            if not spec["is_recon"] and not spec["is_basis"]:
                ax.set_facecolor(_RAW_BG)
            ax.axhline(0.0, color=GRID, lw=0.8, zorder=0)
            ax.set_xlim(i0 - 0.5, i1 - 0.5)
            ax.set_ylim(-track_lim * 1.08, track_lim * 1.08)
            # y axis: three ticks (-max, 0, +max) on a visible left spine
            ax.set_yticks([-track_lim, 0.0, track_lim])
            ax.set_yticklabels(
                [_fmt_tick(-track_lim), "0", _fmt_tick(track_lim)],
                fontsize=5.5,
                color=INK_MUTED,
            )
            ax.tick_params(axis="y", length=2, width=0.6, color=GRID, pad=1.5)
            ax.spines["left"].set_visible(True)
            ax.spines["left"].set_color(GRID)
            ax.spines["left"].set_bounds(-track_lim, track_lim)
            for side in ("top", "right", "bottom"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="x", length=0)

            label_color = INK_MUTED if spec["is_recon"] else INK
            ax.set_ylabel(
                spec["name"],
                rotation=0,
                ha="right",
                va="center",
                fontsize=_LABEL_SIZE,
                color=label_color,
                labelpad=6,
            )
            if spec["membership"] is not None:
                text = (
                    spec["membership"]
                    if spec["is_basis"]
                    else wrap_membership_name(spec["membership"])
                )
                two_lines = "\n" in text
                ax.text(
                    1.006,
                    (0.74 if two_lines else 0.66) if spec["r2"] is not None else 0.5,
                    text,
                    transform=ax.transAxes,
                    linespacing=1.15,
                    ha="left",
                    va="center",
                    fontsize=_LABEL_SIZE,
                    color=INK_2,
                )
            if spec["r2"] is not None:
                # on the reconstruction row when there is one, since r^2 is a
                # property of the reconstruction
                ax.text(
                    1.006,
                    (
                        (
                            0.12
                            if "\n" in str(spec["membership"] or "")
                            or " = " in str(spec["membership"] or "")
                            else 0.26
                        )
                        if spec["membership"] is not None
                        else 0.5
                    ),
                    f"({spec['r2']:.2f})",
                    transform=ax.transAxes,
                    ha="left",
                    va="center",
                    fontsize=_LABEL_SIZE,
                    color=INK_MUTED,
                )

        # x axis in genomic coordinates on the bottom track only
        bottom = axes[-1]
        ticks = np.linspace(i0, i1 - 1, min(6, span)).round().astype(int)
        bottom.set_xticks(ticks)
        bottom.set_xticklabels([f"{start + int(t):,}" for t in ticks], fontsize=7.5)
        bottom.tick_params(axis="x", length=3, color=GRID)
        bottom.set_xlabel(
            f"{_format_locus(chrom, start + i0, start + i1)}   (hg38, 0-based)",
            fontsize=8,
        )

        scale_txt = (
            f"shared y-scale ±{lim:.3g}"
            if shared_scale
            else (
                "pair-shared y-scale"
                if recon_values is not None
                else "per-track y-scale"
            )
        )
        fig.suptitle(
            title or "DynSeq tracks",
            x=0.008,
            ha="left",
            fontsize=11,
            fontweight="bold",
            color=INK,
        )
        parts = [p for p in (subtitle, f"height = {value_mode} SHAP", scale_txt) if p]
        budget = max(60, int(width * 13))  # chars that fit at fontsize 8
        lines, cur = [], ""
        for part in " · ".join(parts).split(" · "):
            candidate = part if not cur else f"{cur}   ·   {part}"
            if len(candidate) > budget and cur:
                lines.append(cur)
                cur = part
            else:
                cur = candidate
        if cur:
            lines.append(cur)
        for j, line in enumerate(lines):
            fig.text(
                0.008,
                1.0 - (0.42 + 0.16 * j) / fig_h,
                line,
                ha="left",
                va="top",
                fontsize=8,
                color=INK_2,
            )

        if color_by == "membership" and len(order) >= 2:
            handles = [
                Line2D(
                    [0],
                    [0],
                    marker="s",
                    linestyle="none",
                    markersize=7,
                    markerfacecolor=palette[lab],
                    markeredgecolor="none",
                    label=(legend_labels or {}).get(lab, lab),
                )
                for lab in order
            ]
            longest = max(len(h.get_label()) for h in handles)
            # columns that fit in roughly half the figure width at 7.5 pt
            fit = max(1, int(width * 0.5 / (0.065 * longest + 0.35)))
            fig.legend(
                handles=handles,
                loc="upper right",
                bbox_to_anchor=(0.995, 0.999),
                ncols=min(len(order), 5, fit),
                fontsize=7.5,
            )

        top = 1.0 - 1.35 / fig_h
        fig.subplots_adjust(
            left=left,
            right=right,
            top=top,
            bottom=0.62 / fig_h,
            hspace=0.26,
        )
        # header for the right-hand column
        fig.text(
            right + 0.006,
            top + 0.30 / fig_h,
            "membership",
            ha="left",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=INK,
        )
        if r2 is not None:
            fig.text(
                right + 0.006,
                top + 0.10 / fig_h,
                "(Pearson r²)",
                ha="left",
                va="bottom",
                fontsize=_LABEL_SIZE,
                color=INK_MUTED,
            )

        # separator + caption above the basis block
        if basis_values is not None and n_track_rows < len(rows):
            y_above = axes[n_track_rows - 1].get_position().y0
            y_below = axes[n_track_rows].get_position().y1
            y_mid = 0.5 * (y_above + y_below)
            fig.add_artist(
                Line2D(
                    [left, right],
                    [y_mid, y_mid],
                    color=GRID,
                    lw=0.9,
                    transform=fig.transFigure,
                )
            )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# high level entry point
# --------------------------------------------------------------------------- #
def dynseq_from_model(
    model_path: str,
    fasta: str,
    *,
    out_path: str | None = None,
    input_h5: str | None = None,
    membership_space: str | None = None,
    value_mode: str = "projected",
    color_by: str = "membership",
    per_cluster: int | None = 2,
    max_tracks: int = 24,
    experiments: Sequence[str] | None = None,
    aggregate: bool = False,
    reconstruct: bool = True,
    show_basis: bool = True,
    mask_tracks: bool = False,
    scaled: bool = False,
    shared_scale: bool = False,
    glyph: str = "auto",
    flip_negative: bool = True,
    xlim: tuple[int, int] | None = None,
    width: float = 12.0,
    track_height: float = 0.46,
) -> str:
    """Load a fitted bundle + its input SHAP + the reference, and draw the tracks.

    ``aggregate`` draws one mean track per membership instead of individual
    experiments.  All tracks -- individual or averaged -- are drawn in **raw
    input SHAP units** unless ``scaled`` is set, in which case the
    row-normalised values the clustering actually saw are drawn instead.  (A raw
    cluster mean is dominated by its highest-norm experiment; use ``scaled`` for
    a shape-level average.)  ``reconstruct`` adds the model's reconstruction
    ``A B`` of each track directly beneath it, on a shared y-scale, and writes
    to ``<ccre>.dynseq.reconstruct.png``.

    Every track is labelled with the Pearson r^2 between its attributions and
    its reconstruction, under the membership name.
    """
    bundle: ModelBundle = read_model_h5(model_path)
    src = bundle.resolve_source_h5(input_h5)
    data = read_shap(src, bundle.head, index=bundle.source_index)

    # The locus lives in the source file's root attributes (chrom / core_start /
    # core_end); those are authoritative.  The model bundle carries a copy under
    # `input/...`, used only as a fallback and cross-checked here.
    chrom, start, end = region_from_attrs(data.attrs)
    try:
        copied = bundle.region()
    except KeyError:
        copied = None
    if copied is not None and copied != (chrom, start, end):
        raise ValueError(
            f"locus mismatch: {src} says {chrom}:{start}-{end} but "
            f"{os.path.basename(model_path)} was fitted on "
            f"{copied[0]}:{copied[1]}-{copied[2]}"
        )

    # The fit may have dropped experiments (min_peak_score), so line the source
    # file up with the experiments the bundle actually holds, by name.
    wanted = [str(e) for e in bundle.experiments]
    index = {str(e): i for i, e in enumerate(data.experiments)}
    missing = [n for n in wanted if n not in index]
    if missing:
        raise ValueError(
            f"{src} is missing {len(missing)} experiment(s) the model was fitted "
            f"on, e.g. {missing[:3]}"
        )
    rows = np.asarray([index[n] for n in wanted], dtype=int)
    experiment_names = np.asarray(wanted, dtype=object)
    if end - start != data.length:
        raise ValueError(
            f"core_end - core_start = {end - start} bp but the attributions are "
            f"{data.length} long ({src})"
        )

    with IndexedFasta(fasta) as fa:
        seq = fa.fetch(chrom, start, end)

    if membership_space is None:
        # the run's own primary membership; older bundles have no "subsets"
        # and called "uniform" "reconstruction"
        membership_space = str(bundle.attrs.get("config/membership_space", "uniform"))
        membership_space = {"reconstruction": "uniform"}.get(
            membership_space, membership_space
        )
        if membership_space not in bundle.memberships:
            membership_space = "uniform"
    mem = bundle.membership(membership_space)
    label_names = mem["label_names"]
    # with basis annotation, memberships are drawn by their annotated names:
    # "C3 (CTCF+GATA) = B0 (CTCF) + B1 (GATA)" beside each track, the short
    # "C3 (CTCF+GATA)" in the legend and on mean-track row labels
    annotated = bundle.basis_labels is not None
    legend_labels = short_names = None
    if annotated:
        full = display_map(
            mem["reference_names"], mem["references"], bundle.basis_labels
        )
        short = display_map(
            mem["reference_names"],
            mem["references"],
            bundle.basis_labels,
            style="short",
        )
        label_names = np.asarray([full[str(x)] for x in label_names], dtype=object)
        legend_labels = {full[c]: short[c] for c in full}
        short_names = legend_labels

    # Tracks are drawn as signed 4-channel attributions -- one letter per
    # position -- while the model works on the 8-channel sign-split encoding,
    # so the reconstruction and the basis are folded back with
    # `shap_8_to_4_signed`.  (The encoding is L2-preserving, so `row_scales`
    # means the same thing in either one.)
    # Observed tracks are the raw, unmasked, unnormalised file contents by
    # default -- what the assay actually produced.  `mask_tracks` instead draws
    # the `min_score`-masked values the fit was given (masking |x| < min_score
    # in signed 4-channel form is equivalent to masking the non-negative
    # 8-channel values).  The r^2 and the reconstruction gain are always
    # measured against whichever track is drawn, so the annotations describe
    # the row above them.
    X = data.X.astype(np.float64)[rows]
    min_score = float(bundle.attrs.get("min_score", 0.0) or 0.0)
    if mask_tracks and min_score > 0:
        X = np.where(np.abs(X) < min_score, 0.0, X)
    X_scaled = X / bundle.row_scales[:, None, None]

    # The model's reconstruction A B lives in the row-normalised space it was
    # fitted in.  Tracks are drawn in raw input units by default, so the
    # reconstruction is scaled back up per track by its least-squares
    # projection onto the observed track (see `projection_scale`) rather than
    # by the stored row norm.
    length = data.length
    recon_scaled = bundle.weights @ bundle.basis.reshape(bundle.n_components, -1)
    recon_scaled = recon_scaled.reshape(bundle.n_examples, -1, length)
    if recon_scaled.shape[1] != data.n_channels:
        recon_scaled = shap_8_to_4_signed(recon_scaled)

    source = X_scaled if scaled else X
    recon_source = (
        recon_scaled if scaled else recon_scaled * bundle.row_scales[:, None, None]
    )
    if aggregate:
        tracks, sel = aggregate_tracks(
            source, label_names, max_tracks=max_tracks, short_names=short_names
        )
        recon_tracks, _ = aggregate_tracks(
            recon_source, label_names, max_tracks=max_tracks
        )
    else:
        sel = select_tracks(
            label_names,
            experiment_names,
            distances=mem["distance_to_assigned"],
            per_cluster=per_cluster,
            max_tracks=max_tracks,
            only_experiments=experiments,
        )
        tracks = source[sel.rows]
        recon_tracks = recon_scaled[sel.rows]
    units = "row-normalised" if scaled else "raw input SHAP"
    if min_score > 0:
        units += f" (|x| < {min_score:g} masked)" if mask_tracks else " (unmasked)"

    recon_gain = projection_scale(tracks, recon_tracks)
    recon_tracks = recon_tracks * recon_gain[:, None, None]

    # Pearson r^2 of each drawn track against its reconstruction (scale free,
    # so unaffected by the projection scaling above)
    track_r2 = pearson_r2(tracks, recon_tracks)

    if out_path is None:
        from .io import split_address

        file_path, group = split_address(model_path)
        if group:  # a bundle inside a combined results.h5
            stem = os.path.join(
                os.path.dirname(os.path.abspath(file_path)), bundle.head, bundle.ccre_id
            )
        else:
            stem = os.path.splitext(os.path.splitext(os.path.abspath(model_path))[0])[0]
        out_path = f"{stem}{'.dynseq_mean' if aggregate else '.dynseq'}.png"

    shown = (
        f"{sel.rows.size} membership means of {sel.n_total} experiments"
        if aggregate
        else f"{sel.rows.size} of {sel.n_total} experiments"
    )
    n_dropped = int(data.n_examples - len(wanted))
    if n_dropped:
        shown += f" ({n_dropped} excluded by min_peak_score)"
    subtitle = (
        f"{shown}   ·   {len(set(map(str, label_names)))} memberships "
        f"(M = {bundle.n_components}, {membership_space} space)   ·   {units}"
    )
    if reconstruct:
        subtitle += "   ·   obs + recon A·B (LS-rescaled)"
    if show_basis:
        subtitle += (
            f"   ·   + {bundle.n_components} basis tracks "
            "(model units, signed 4-channel view)"
        )
    if annotated:
        ann_attrs = (bundle.annotation or {}).get("attrs", {})
        n_lab = sum(bool(x) for x in bundle.basis_labels)
        subtitle += (
            f"   ·   basis labels: {os.path.basename(str(ann_attrs.get('reference', '?')))}"
            f" (min score {float(ann_attrs.get('min_score', 0)):g}; "
            f"{n_lab}/{bundle.n_components} matched)"
        )
    return plot_dynseq_tracks(
        tracks,
        seq,
        out_path=out_path,
        names=sel.names,
        memberships=sel.labels,
        reconstruction=recon_tracks if reconstruct else None,
        r2=track_r2,
        recon_gain=recon_gain if reconstruct else None,
        basis=(
            (
                bundle.basis
                if (not show_basis or bundle.basis.shape[1] == data.n_channels)
                else shap_8_to_4_signed(bundle.basis)
            )
            if show_basis
            else None
        ),
        basis_weights=bundle.weights.mean(axis=0) if show_basis else None,
        basis_names=_basis_names(bundle.n_components, bundle.basis_labels),
        legend_labels=legend_labels,
        chrom=chrom,
        start=start,
        title=f"DynSeq — {bundle.ccre_id} · {bundle.head}",
        subtitle=subtitle,
        value_mode=value_mode,
        color_by=color_by,
        shared_scale=shared_scale,
        glyph=glyph,
        flip_negative=flip_negative,
        xlim=xlim,
        width=width,
        track_height=track_height,
    )
