#!/usr/bin/env python3
"""A B1H ZNF's finger alignment to a final motif of an ENCODE run: as the v27 pipeline aligns it, and strand-flipped.

The pipeline (pipeline/bpnet: run_modified_smith_waterman_alignment on the motif without its zero flanks, the B1H
fingers IC-scaled, SmithWatermanArgs) chains the fingers in their order along the motif, in two orientations: "for",
each finger matched to its window; "rev", each finger matched to the reverse complement of its window, the fingers
still in order along the motif. On the reverse strand the fingers are in reverse order as well, so "rev" is not the
reverse strand. Strand-flipped: the same alignment on the motif's reverse complement, drawn on the motif (on it, the
fingers in reverse order, each reverse complemented); the same as next_version's "rev" since acede55 (the whole
chain reverse complemented), which the v27 run predates.

Per alignment: the motif (MotifCompendium's logo, trimmed at 2 / L and widened to the fingers), its best label
reference (aligned by cosine, either strand), the matched fingers (IC-scaled, in bits, so that a finger placed
where the motif is flat shows; every finger row from 0 to the tallest finger position; "rc": drawn reverse
complemented; on the right, its cosine with the window, unsigned,
as the alignment's), dashed lines at the fingers' edges (logo red: start, logo blue: end). Both alignments on the
same positions.

Outputs (--output-dir, by default <run-dir>/analysis/znf_alignment):
  <motif>_<isoform>.{svg,png}
  <motif>_<isoform>.tsv: per alignment and matched finger: orientation, score, finger, start, end (motif positions,
                         0-based, inclusive; the motif without its zero flanks), drawn reverse complemented, cosine

  python znf_alignment.py --run-dir <run> --ref-direct <reference> --b1h <b1h.mc> --motif CTCF_pos_high_0 \\
      --isoform CTCF-201
"""
import argparse
import logging
import os
import re

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import MotifCompendium.utils.composite as utils_composite  # noqa: E402
import MotifCompendium.utils.motif as utils_motif  # noqa: E402

from examples import (DEFAULT_FONT, INK, LOGO_COLORS, MUTED, SMALL_SIZE, TEXT_SIZE, TRIM, draw_logo,  # noqa: E402
                      read_metadata, read_motifs, ref_label, set_plot_style, span, text_cell, window_cosines)

# The v27 pipeline's alignment (pipeline/bpnet/configs.py: SmithWatermanArgs)
ALIGNMENT_ARGS = dict(sim_threshold=0.0, overlap_penalty_f1=0.02, overlap_penalty_f2=0.1, skip_penalty_f1=0.1,
                      skip_penalty_f2=0.1, skip_penalty_l1=0.02, skip_penalty_l2=0.1, finger_length=3)
M = 3  # finger length
LABEL_W, COS_W, POS_W = 1.7, 0.45, 0.11  # inches: label column, cosine column, per motif position
TITLE_H, MOTIF_H, REF_H, FINGER_H, GAP_H = 0.3, 0.55, 0.45, 0.3, 0.25


def align(motif: np.ndarray, fingers: np.ndarray, flipped: bool) -> dict:
    """The alignment of the fingers (F, M, 4) to the motif (L, 4), or to its reverse complement (flipped), as the
    pipeline runs it; each matched finger as drawn on the motif: start, reverse complemented."""
    target = motif[::-1, ::-1] if flipped else motif
    out = utils_composite.run_modified_smith_waterman_alignment(target_motif=target,
                                                                reference_motif=fingers.reshape(-1, 4),
                                                                **ALIGNMENT_ARGS)
    score, orient, actions = float(out[0]), out[3], out[7]
    L = len(motif)
    placed = []
    for action in actions:
        match = re.fullmatch(r"F(\d+)@match@L(-?\d+)", action)
        if not match:
            continue
        f, l = int(match.group(1)), int(match.group(2))
        start = l - (M - 1)  # the target padded by M - 1 on either side
        rc = orient == "rev"  # "rev": the finger matched to its window's reverse complement
        if rc:
            f = len(fingers) - 1 - f
        if flipped:  # back on the motif: positions mirrored, the strand flipped
            start, rc = L - M - start, not rc
        placed.append({"finger": f, "start": start, "rc": rc})
    return {"score": score, "orient": orient, "flipped": flipped, "fingers": placed, "actions": actions}


def finger_logo(finger: np.ndarray, rc: bool, motif: np.ndarray, start: int) -> tuple:
    """The finger as drawn (IC-scaled; reverse complemented if rc), and its unsigned cosine with the motif window it
    matched."""
    drawn = finger[::-1, ::-1] if rc else finger
    padded = np.pad(motif, ((M, M), (0, 0)))
    window = padded[start + M:start + 2 * M]
    norm = np.linalg.norm(drawn) * np.linalg.norm(window)
    cosine = float((np.abs(drawn) * np.abs(window)).sum() / norm) if norm else 0.0
    return drawn, cosine


def best_placement(motif: np.ndarray, ref: np.ndarray) -> tuple:
    """(start, revcomp, cosine) of the reference's best placement on the motif (unsigned)."""
    forward, reverse = window_cosines(motif, ref), window_cosines(motif, ref[::-1, ::-1])
    s_f, s_r = max(forward, key=forward.get), max(reverse, key=reverse.get)
    return (s_r, True, reverse[s_r]) if reverse[s_r] > forward[s_f] else (s_f, False, forward[s_f])


def plot(motif_name: str, readable: str, motif: np.ndarray, stored_L: int, ref: dict | None, isoform: str,
         fingers: np.ndarray, alignments: list, path_stem: str) -> None:
    s, e = span(motif, TRIM / stored_L)
    starts = [p["start"] for a in alignments for p in a["fingers"]]
    xmin = min([s] + starts + ([ref["start"]] if ref else []))
    xmax = max([e] + [x + M for x in starts] + ([ref["start"] + len(ref["motif"])] if ref else [])) - 1
    heights = []
    for k, a in enumerate(alignments):
        heights += [TITLE_H, MOTIF_H] + ([REF_H] if ref else []) + [FINGER_H] * len(a["fingers"])
        heights += [GAP_H] if k < len(alignments) - 1 else []
    widths = [LABEL_W, POS_W * (xmax - xmin + 1), COS_W]
    fmax = max(float(fingers.sum(axis=2).max()), 1e-6)  # the tallest finger position (bits)
    fig = plt.figure(figsize=(sum(widths), sum(heights)))
    grid = fig.add_gridspec(len(heights), 3, width_ratios=widths, height_ratios=heights, left=0, right=1, bottom=0,
                            top=1, wspace=0.03, hspace=0)
    r = 0
    for a in alignments:
        how = ("Strand-flipped (the motif's reverse complement; next_version's \"rev\" since acede55)"
               if a["flipped"] else "As the v27 pipeline aligns it")
        title = fig.add_subplot(grid[r, :])
        title.set_axis_off()
        title.text(0, 0.35, f"{how}: {a['orient']}, score {a['score']:.3f}, {len(a['fingers'])} of {len(fingers)} "
                            f"fingers matched", ha="left", va="center", fontsize=TEXT_SIZE, color=INK,
                   fontweight="bold", transform=title.transAxes)
        r += 1
        axes = []
        text_cell(fig.add_subplot(grid[r, 0]), readable, motif_name)
        ax = fig.add_subplot(grid[r, 1])
        draw_logo(ax, motif, 0, xmin, xmax)
        axes.append(ax)
        r += 1
        if ref:
            text_cell(fig.add_subplot(grid[r, 0]), ref["label"], f"best label reference; cosine {ref['cosine']:.2f}")
            ax = fig.add_subplot(grid[r, 1])
            draw_logo(ax, ref["motif"], ref["start"], xmin, xmax, revcomp=ref["revcomp"])
            axes.append(ax)
            r += 1
        drawn = [finger_logo(fingers[p["finger"]], p["rc"], motif, p["start"]) for p in a["fingers"]]
        ylim = (0.0, fmax * 1.05)  # bits, every finger row alike
        if a["fingers"]:
            text_cell(fig.add_subplot(grid[r:r + len(a["fingers"]), 0]), "B1H",
                      f"{isoform}\nfinger rows: 0 - {fmax:.2f} bits")
        for j, (p, (logo, cosine)) in enumerate(zip(a["fingers"], drawn)):
            ax = fig.add_subplot(grid[r + j, 1])
            draw_logo(ax, logo, p["start"], xmin, xmax, ylim=ylim)
            ax.text(xmin - 0.5, sum(ylim) / 2, f"F{p['finger'] + 1}{', rc' if p['rc'] else ''} ", ha="right",
                    va="center", fontsize=SMALL_SIZE, color=MUTED)
            axes.append(ax)
            cos_ax = fig.add_subplot(grid[r + j, 2])
            cos_ax.set_axis_off()
            cos_ax.text(0.05, 0.5, f"{cosine:.2f}", ha="left", va="center", fontsize=SMALL_SIZE, color=INK,
                        transform=cos_ax.transAxes)
        for ax in axes:
            for p in a["fingers"]:
                ax.axvline(p["start"] - 0.5, color=LOGO_COLORS["T"], linestyle="--", linewidth=0.4, alpha=0.7)
                ax.axvline(p["start"] + M - 0.5, color=LOGO_COLORS["C"], linestyle="--", linewidth=0.4, alpha=0.7)
        r += len(a["fingers"]) + 1
    for fmt in ("svg", "png"):
        fig.savefig(f"{path_stem}.{fmt}", format=fmt, dpi=300, bbox_inches="tight", transparent=True)
        logging.info(f"Saved {path_stem}.{fmt}")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="The ENCODE MotifCompendium run")
    parser.add_argument("--ref-direct", required=True, help="The reference motifs of the best labels (PFMs)")
    parser.add_argument("--b1h", required=True, help="The B1H ZNF motifs (one row per isoform, 3-bp fingers; PPMs)")
    parser.add_argument("--motif", default="CTCF_pos_high_0", help="A final motif's name (default: CTCF_pos_high_0)")
    parser.add_argument("--isoform", default="CTCF-201", help="A B1H isoform (default: CTCF-201)")
    parser.add_argument("--output-dir", help="Default: <run-dir>/analysis/znf_alignment")
    parser.add_argument("--font-path", default=DEFAULT_FONT)
    return parser.parse_args()


def encode_mc_path(run_dir):
    """The run's C6 compendium: motifcompendium_encodecluster_filtered.mc (since the level rename, 2026-11-19), else
    motifcompendium_encode_filtered.mc (runs with the C6 filter, 2026-11-09 on: v29, v30), else motifcompendium_encode.mc
    (earlier runs)."""
    for name in ("motifcompendium_encodecluster_filtered.mc", "motifcompendium_encode_filtered.mc", "motifcompendium_encode.mc"):
        path = os.path.join(run_dir, "encode", "mc", name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"no C6 compendium in {run_dir}/encode/mc")


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output_dir = args.output_dir or os.path.join(args.run_dir, "analysis", "znf_alignment")
    os.makedirs(output_dir, exist_ok=True)
    encode_path = encode_mc_path(args.run_dir)
    encode = read_metadata(encode_path)
    position = int(np.flatnonzero(encode["name"].to_numpy() == args.motif)[0])
    row = encode.iloc[position]
    stored = read_motifs(encode_path, [position])[0]
    motif = utils_motif.trim_motif(stored, 0)

    # The fingers: IC-scaled (as the pipeline: mc_b1h.motifs = ic_scale(...)), without zero flanks, (F, M, 4)
    b1h = read_metadata(args.b1h)
    protein = read_motifs(args.b1h, [int(np.flatnonzero(b1h["name"].to_numpy() == args.isoform)[0])])[0]
    fingers = utils_motif.trim_motif(utils_motif.ic_scale(protein[np.newaxis])[0], 0).reshape(-1, M, 4)

    # The best label reference, placed by cosine
    ref = None
    ref_meta = read_metadata(args.ref_direct)
    name = row["best_label_reference_name0"]
    if isinstance(name, str) and name in set(ref_meta["name"]):
        ref_motif = read_motifs(args.ref_direct, [int(np.flatnonzero(ref_meta["name"].to_numpy() == name)[0])])
        ref_motif = utils_motif.trim_motif(utils_motif.ic_scale(ref_motif)[0], 1 / ref_motif.shape[1])
        start, revcomp, cosine = best_placement(motif, ref_motif)
        ref = {"name": name, "label": ref_label(name, dict(zip(ref_meta["name"], ref_meta["TF"]))),
               "motif": ref_motif, "start": start, "revcomp": revcomp, "cosine": cosine}

    # The pipeline's alignment, and strand-flipped
    alignments = [align(motif, fingers, flipped=False), align(motif, fingers, flipped=True)]
    rows = []
    for a in alignments:
        logging.info(f"{'strand-flipped' if a['flipped'] else 'pipeline'}: {a['orient']} {a['score']:.4f}, "
                     + ", ".join(f"F{p['finger'] + 1}@{p['start']}{'rc' if p['rc'] else ''}" for p in a["fingers"]))
        for p in a["fingers"]:
            _, cosine = finger_logo(fingers[p["finger"]], p["rc"], motif, p["start"])
            rows.append({"alignment": "strand-flipped" if a["flipped"] else "pipeline", "orientation": a["orient"],
                         "score": a["score"], "finger": p["finger"] + 1, "start": p["start"],
                         "end": p["start"] + M - 1, "reverse_complemented": p["rc"], "cosine": cosine})
    set_plot_style(args.font_path)
    stem = os.path.join(output_dir, f"{args.motif.replace('::', '-')}_{args.isoform}")
    plot(args.motif, row["label_readable"], motif, stored.shape[0], ref, args.isoform, fingers, alignments, stem)
    pd.DataFrame(rows).to_csv(f"{stem}.tsv", sep="\t", index=False)
    logging.info(f"Saved {stem}.tsv")


if __name__ == "__main__":
    main()
