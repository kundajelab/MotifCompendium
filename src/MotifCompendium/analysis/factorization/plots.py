"""Diagnostic figures for a pipeline run (matplotlib, PNG).

Colour choices follow one rule per job: identity -> a fixed two-slot categorical
order (blue, orange; never cycled), magnitude -> a single-hue blue ramp, polarity
(signed attributions) -> a blue<->red diverging ramp with a neutral grey midpoint.
Every palette used here was checked with the data-viz palette validator (all
checks pass on the light surface for the adjacent and all-pairs lists).  No chart
uses two y-scales; related measures on different scales become separate panels.
"""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .channels import CHANNELS_8, shap_8_to_4_signed  # noqa: E402
from .naming import wrap_membership_name  # noqa: E402
from matplotlib.colors import (
    LinearSegmentedColormap,
    Normalize,
    TwoSlopeNorm,
)  # noqa: E402

__all__ = [
    "plot_selection",
    "plot_memberships",
    "plot_weights",
    "plot_basis",
    "plot_basis_heatmap",
    "plot_run",
    "plot_summary",
]

# --- palette (light mode; validated) --------------------------------------- #
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8983"
GRID = "#e6e5e1"
SERIES = ("#2a78d6", "#eb6834")  # categorical slots 1-2, fixed order
BLUE_RAMP = [
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
]
NEUTRAL_MID = "#f0efec"
RED_POLE = "#d03b3b"
BASES = ("A", "C", "G", "T")

SEQ_CMAP = LinearSegmentedColormap.from_list("plei_seq", BLUE_RAMP)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "plei_div",
    [
        "#0d366b",
        "#184f95",
        "#2a78d6",
        "#86b6ef",
        "#cde2fb",
        NEUTRAL_MID,
        "#f2c9c9",
        "#e58a8a",
        RED_POLE,
        "#a52a2a",
        "#7a1c1c",
    ],
)

_RC = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "font.size": 9,
}


def _style():
    return plt.rc_context(_RC)


def _save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def _tag(out) -> str:
    return f"{out.data.ccre_id} · {out.data.head}"


def _basis_names(out) -> list[str]:
    """``B0 (CTCF)`` when the run was annotated, else ``B0``."""
    names = getattr(out, "basis_names", None)
    return (
        names() if callable(names) else [f"B{k}" for k in range(out.weights.shape[1])]
    )


def _membership_names(out, space: str | None = None) -> dict[str, str]:
    """Canonical membership id -> figure label (identity without annotation)."""
    if getattr(out, "annotation", None) is None:
        return {}
    return out.membership_display(space)


def _annotation_note(out) -> str:
    ann = getattr(out, "annotation", None)
    if ann is None:
        return ""
    return (
        f"basis labels: {os.path.basename(ann.reference)} "
        f"(min score {ann.min_score:g}; {ann.n_labeled}/{ann.n_components} matched)"
    )


def _titles(ax, title: str, subtitle: str | None = None, size: int = 11) -> None:
    """Left-aligned title with an optional recessive subtitle below it."""
    n_lines = subtitle.count("\n") + 1 if subtitle else 0
    ax.set_title(
        title,
        loc="left",
        fontsize=size,
        pad=(22 + 11 * (n_lines - 1)) if subtitle else 8,
    )
    if subtitle:
        ax.text(
            0.0,
            1.012,
            subtitle,
            transform=ax.transAxes,
            color=INK_2,
            fontsize=8,
            va="bottom",
            ha="left",
        )


# --------------------------------------------------------------------------- #
def plot_selection(out, path: str) -> str:
    """Model-selection curves: penalised objective / error, and R^2, vs M.

    Two panels rather than two y-scales: the top panel is in squared-error units
    (objective and error share it), the bottom is the unitless R^2.
    """
    sel = out.selection
    Ms = np.asarray([e.n_components for e in sel.entries])
    err = np.asarray([e.error for e in sel.entries])
    obj = np.asarray([e.penalized(sel.alpha_abs) for e in sel.entries])
    r2 = np.asarray([e.r2 for e in sel.entries])
    m_sel = sel.n_components

    with _style():
        fig, (ax1, ax2) = plt.subplots(
            2,
            1,
            figsize=(6.4, 5.4),
            sharex=True,
            gridspec_kw={"height_ratios": [1.25, 1]},
        )
        ax1.grid(axis="y", alpha=0.9)
        ax1.set_axisbelow(True)
        ax1.plot(
            Ms, obj, color=SERIES[0], marker="o", label="objective  ‖X−AB‖² + α‖X‖²M"
        )
        ax1.plot(
            Ms, err, color=SERIES[1], marker="o", label="reconstruction error  ‖X−AB‖²"
        )
        ax1.axvline(m_sel, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
        j_sel = obj[Ms == m_sel][0]
        ax1.scatter(
            [m_sel],
            [j_sel],
            s=110,
            facecolor=SERIES[0],
            edgecolor=SURFACE,
            linewidth=2,
            zorder=5,
        )
        at_edge = m_sel >= Ms.max()
        ax1.annotate(
            f"selected M = {m_sel}",
            (m_sel, j_sel),
            textcoords="offset points",
            xytext=(-10, 12) if at_edge else (8, 10),
            ha="right" if at_edge else "left",
            color=INK,
            fontsize=9,
            fontweight="bold",
        )
        ax1.set_ylabel("squared error (fitted units)")
        subtitle = (
            f"α = {sel.alpha:g}·‖X‖² = {sel.alpha_abs:.4g}"
            f"   ·   N = {out.data.n_examples}, D = 4×{out.data.length}"
        )
        if out.metrics.get("cap_binding"):
            subtitle += "   ·   cap binding: raise --max-components"
        _titles(ax1, f"Number of basis vectors — {_tag(out)}", subtitle)
        ax1.legend(loc="upper right")

        ax2.grid(axis="y", alpha=0.9)
        ax2.set_axisbelow(True)
        ax2.plot(Ms, r2, color=SERIES[0], marker="o")
        ax2.axvline(m_sel, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
        r2_sel = r2[Ms == m_sel][0]
        ax2.annotate(
            f"R² = {r2_sel:.3f}",
            (m_sel, r2_sel),
            textcoords="offset points",
            xytext=(-10, -16) if at_edge else (8, -12),
            ha="right" if at_edge else "left",
            color=INK,
            fontsize=9,
            fontweight="bold",
        )
        ax2.set_ylim(min(0.0, r2.min() - 0.02), 1.02)
        ax2.set_xlabel("M  (number of basis vectors)")
        ax2.set_ylabel("R²  (fraction of ‖X‖² explained)")
        _titles(ax2, "Variance explained", size=10)
        ax2.set_xticks(Ms)
        fig.tight_layout()
    return _save(fig, path)


def plot_memberships(out, path: str, space: str | None = None) -> str:
    """Cluster sizes: one bar per occupied reference mixture, largest first."""
    space = space or out.config.membership_space
    mem = out.memberships[space]
    rows = mem.cluster_table()
    shown = _membership_names(out, space)
    names = [shown.get(r["membership"], r["membership"]) for r in rows][::-1]
    counts = np.asarray([r["n_members"] for r in rows][::-1])
    n_total = counts.sum()

    height = max(2.2, 0.32 * len(names) + 1.4)
    with _style():
        fig, ax = plt.subplots(figsize=(6.4, height))
        y = np.arange(len(names))
        ax.barh(y, counts, height=0.62, color=SERIES[0])
        for yi, c in zip(y, counts):
            ax.text(
                c + n_total * 0.012,
                yi,
                f"{c}  ({c / n_total:.0%})",
                va="center",
                ha="left",
                color=INK_2,
                fontsize=8,
            )
        ax.set_yticks(y)
        ax.set_yticklabels(names, color=INK, fontsize=8)
        ax.set_xlim(0, counts.max() * 1.22)
        ax.set_xlabel("experiments assigned")
        ax.grid(axis="x", alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        _titles(
            ax,
            (
                f"Membership by basis vectors that each explain > α — {_tag(out)}"
                if space == "subsets"
                else f"Membership by nearest simplex reference — {_tag(out)}"
            ),
            f"{mem.n_clusters} of {mem.references.shape[0]} memberships occupied "
            f"(2^M−1 with M = {out.weights.shape[1]})   ·   "
            + (
                "distance to the face of the basis simplex"
                if space == "subsets"
                else f"distance in {'reconstruction' if space == 'uniform' else 'weight'} space "
                f"({mem.metric})"
            )
            + (f"\n{_annotation_note(out)}" if _annotation_note(out) else ""),
        )
        fig.tight_layout()
    return _save(fig, path)


def plot_weights(out, path: str, max_labels: int = 45) -> str:
    """Heatmap of the fitted simplex weights, rows grouped by membership."""
    A = out.weights
    N, M = A.shape
    mem = out.memberships[out.config.membership_space]
    order = np.lexsort((-A.max(axis=1), mem.labels))
    A_ord = A[order]
    shown = _membership_names(out)
    labels_ord = np.asarray(
        [shown.get(str(x), str(x)) for x in mem.label_names], dtype=object
    )[order]
    exps = np.asarray([str(e) for e in out.experiments])[order]

    height = max(2.6, min(0.17 * N + 1.6, 14.0))
    with _style():
        fig, ax = plt.subplots(figsize=(6.4, height))
        im = ax.imshow(
            A_ord,
            aspect="auto",
            cmap=SEQ_CMAP,
            norm=Normalize(0.0, 1.0),
            interpolation="nearest",
        )
        ax.set_xticks(np.arange(M))
        bnames = _basis_names(out)
        long_names = max(len(n) for n in bnames) > 4
        ax.set_xticklabels(
            bnames,
            color=INK,
            rotation=30 if long_names else 0,
            ha="right" if long_names else "center",
        )
        ax.set_xlabel("basis vector")
        if N <= max_labels:
            ax.set_yticks(np.arange(N))
            ax.set_yticklabels(exps, fontsize=6.5)
        else:
            ax.set_yticks([])
        ax.set_ylabel(f"experiment  (n = {N}, grouped by membership)")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        # boundaries between membership heads
        change = np.flatnonzero(labels_ord[1:] != labels_ord[:-1]) + 0.5
        for c in change:
            ax.axhline(c, color=SURFACE, lw=2.0)
        # label each head on a right-hand axis (never under the colorbar)
        starts = np.r_[0, (np.flatnonzero(labels_ord[1:] != labels_ord[:-1]) + 1)]
        centers = [(s0 + e0 - 1) / 2 for s0, e0 in zip(starts, np.r_[starts[1:], N])]
        axr = ax.secondary_yaxis("right")
        axr.set_yticks(centers)
        axr.set_yticklabels(
            [wrap_membership_name(labels_ord[s0]) for s0 in starts],
            fontsize=7.5,
            color=INK_2,
            linespacing=1.1,
        )
        axr.tick_params(length=0)
        axr.spines["right"].set_visible(False)
        _titles(
            ax,
            f"Simplex weights — {_tag(out)}",
            f"rows grouped by membership ({out.config.membership_space}); "
            f"M = {M}, N = {N}"
            + (f"\n{_annotation_note(out)}" if _annotation_note(out) else ""),
        )
        fig.tight_layout()
        # the colorbar goes right of the membership labels, wherever they end
        # (annotated names are much longer than "B0+B2")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        x1 = max(
            [t.get_window_extent(renderer).x1 for t in axr.get_yticklabels()]
            + [ax.get_window_extent(renderer).x1]
        )
        pos = ax.get_position()
        cax = fig.add_axes(
            [
                x1 / fig.bbox.width + 0.03,
                pos.y0 + 0.2 * pos.height,
                0.022,
                0.6 * pos.height,
            ]
        )
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("weight (rows sum to 1)", color=INK_2, fontsize=8)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7, length=0, colors=INK_2)
    return _save(fig, path)


def plot_basis(out, path: str) -> str:
    """Per-position net attribution of each learned basis vector.

    Signed magnitude is a polarity job: bars are blue above zero and red below,
    on a shared y-scale so basis vectors are directly comparable.
    """
    M = out.weights.shape[1]
    B = out.components.reshape(M, -1, out.data.length)
    # the model is fitted on sign-split channels; the net contribution is the
    # signed 4-channel view summed over bases
    net = shap_8_to_4_signed(B).sum(axis=1) if B.shape[1] == 8 else B.sum(axis=1)
    M, L = net.shape
    mass = out.weights.sum(axis=0) / max(out.weights.shape[0], 1)
    lim = float(np.abs(net).max()) * 1.15 or 1.0
    bnames = _basis_names(out)
    ann = getattr(out, "annotation", None)

    with _style():
        fig, axes = plt.subplots(
            M, 1, figsize=(7.0, 1.25 * M + 1.1), sharex=True, sharey=True
        )
        axes = np.atleast_1d(axes)
        for k, ax in enumerate(axes):
            pos = np.arange(L)
            v = net[k]
            ax.bar(pos[v >= 0], v[v >= 0], width=1.0, color=SERIES[0], linewidth=0)
            ax.bar(pos[v < 0], v[v < 0], width=1.0, color=RED_POLE, linewidth=0)
            ax.axhline(0.0, color=INK_MUTED, lw=0.8)
            ax.set_ylim(-lim, lim)
            ax.set_xlim(-0.5, L - 0.5)
            ax.grid(axis="y", alpha=0.9)
            ax.set_axisbelow(True)
            ax.set_ylabel(
                bnames[k],
                rotation=0,
                ha="right",
                va="center",
                color=INK,
                fontweight="bold",
            )
            note = f"mean weight {mass[k]:.2f}"
            if ann is not None:
                scores = [f"{sc:.2f}" for sc in ann.match_scores[k] if sc > 0]
                note += (
                    f"   ·   match score {' & '.join(scores)}"
                    if scores
                    else "   ·   no match"
                )
            ax.text(
                0.995,
                0.9,
                note,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
                color=INK_2,
            )
        axes[-1].set_xlabel(f"position in conserved core (L = {L})")
        _titles(
            axes[0],
            f"Learned basis vectors — net attribution per position — {_tag(out)}",
            _annotation_note(out) or None,
        )
        fig.text(
            0.005,
            0.5,
            "sum over A/C/G/T  (blue > 0, red < 0)",
            rotation=90,
            va="center",
            color=INK_2,
            fontsize=8,
        )
        fig.tight_layout()
    return _save(fig, path)


def plot_basis_heatmap(out, path: str) -> str:
    """Base-resolution view of each basis vector: a 4 x L diverging heatmap."""
    M = out.weights.shape[1]
    B = out.components.reshape(M, -1, out.data.length)
    channel_labels = CHANNELS_8 if B.shape[1] == len(CHANNELS_8) else BASES
    bnames = _basis_names(out)
    # robust symmetric limits: a handful of extreme positions would otherwise
    # wash out the rest of the track (the colorbar is marked as clipped)
    lim = float(np.percentile(np.abs(B), 99.5)) or float(np.abs(B).max()) or 1.0
    clipped = float(np.abs(B).max()) > lim * 1.001
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)

    with _style():
        fig, axes = plt.subplots(
            M, 1, figsize=(7.0, 0.95 * M * (B.shape[1] / 4.0) + 1.3), sharex=True
        )
        axes = np.atleast_1d(axes)
        im = None
        for k, ax in enumerate(axes):
            im = ax.imshow(
                B[k], aspect="auto", cmap=DIV_CMAP, norm=norm, interpolation="nearest"
            )
            ax.set_yticks(range(B.shape[1]))
            ax.set_yticklabels(channel_labels[: B.shape[1]], fontsize=6.5, color=INK)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_ylabel(
                bnames[k],
                rotation=0,
                ha="right",
                va="center",
                color=INK,
                fontweight="bold",
                labelpad=16,
            )
        axes[-1].set_xlabel(f"position in conserved core (L = {out.data.length})")
        _titles(
            axes[0],
            f"Basis vectors, per-channel attribution — {_tag(out)}",
            _annotation_note(out) or None,
        )
        cb = fig.colorbar(
            im,
            ax=list(axes),
            pad=0.02,
            fraction=0.02,
            extend="both" if clipped else "neither",
        )
        cb.set_label(
            "attribution (blue < 0 · grey 0 · red > 0)"
            + (" — colour clipped at the 99.5th pct of |B|" if clipped else ""),
            color=INK_2,
            fontsize=8,
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7, length=0, colors=INK_2)
    return _save(fig, path)


def plot_run(out, outdir: str) -> dict[str, str]:
    """Write all per-run diagnostics into ``outdir``."""
    stem = os.path.join(outdir, out.data.ccre_id)
    return {
        "selection": plot_selection(out, f"{stem}.selection.png"),
        "membership": plot_memberships(out, f"{stem}.membership.png"),
        "weights": plot_weights(out, f"{stem}.weights.png"),
        "basis": plot_basis(out, f"{stem}.basis.png"),
        "basis_heatmap": plot_basis_heatmap(out, f"{stem}.basis_heatmap.png"),
    }


def plot_summary(rows: Sequence[dict[str, Any]], outdir: str) -> str:
    """Across-cCRE comparison of the two heads: M, R^2 and cluster count.

    Takes the summary rows (``pipeline.summarize`` / ``summary.csv``) rather than
    the full run outputs, so nothing large has to be kept alive to draw it.
    Three panels (small multiples) instead of mixing unlike scales on one axis;
    the two heads are the only categorical dimension, in fixed slot order.
    """
    heads = sorted({r["head"] for r in rows})
    ccres = sorted({r["ccre_id"] for r in rows})
    by = {(r["ccre_id"], r["head"]): r for r in rows}

    panels = [
        ("selected M", "n_components", None),
        ("R²", "r2", (0, 1.02)),
        ("occupied clusters", "n_clusters", None),
    ]
    x = np.arange(len(ccres))
    width = 0.38 if len(heads) > 1 else 0.6

    with _style():
        fig, axes = plt.subplots(
            len(panels),
            1,
            figsize=(max(6.4, 0.5 * len(ccres) + 2.2), 2.1 * len(panels) + 0.9),
            sharex=True,
        )
        axes = np.atleast_1d(axes)
        for ax, (title, key, ylim) in zip(axes, panels):
            for gi, g in enumerate(heads):
                vals = [by.get((c, g), {}).get(key, np.nan) for c in ccres]
                off = (gi - (len(heads) - 1) / 2) * width
                ax.bar(
                    x + off,
                    vals,
                    width=width * 0.92,
                    color=SERIES[gi % len(SERIES)],
                    label=g.replace("_raw_shap", ""),
                    linewidth=0,
                )
            ax.grid(axis="y", alpha=0.9)
            ax.set_axisbelow(True)
            ax.set_title(title, loc="left", fontsize=10, pad=8)
            if ylim:
                ax.set_ylim(*ylim)
        axes[-1].set_xticks(x)
        axes[-1].set_xticklabels(ccres, rotation=60, ha="right", fontsize=7)
        # figure-level title/legend so the per-panel titles survive
        fig.suptitle(
            f"Per-cCRE model summary  ({len(ccres)} cCREs × {len(heads)} heads)",
            x=0.01,
            ha="left",
            fontsize=11,
            fontweight="bold",
            color=INK,
        )
        fig.text(
            0.01,
            0.955,
            "selected M, variance explained and occupied clusters, per head",
            ha="left",
            va="top",
            fontsize=8,
            color=INK_2,
        )
        if len(heads) > 1:
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(
                handles[: len(heads)],
                labels[: len(heads)],
                loc="upper right",
                bbox_to_anchor=(0.99, 0.995),
                ncols=len(heads),
            )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    return _save(fig, os.path.join(outdir, "summary.png"))
