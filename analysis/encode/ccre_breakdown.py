#!/usr/bin/env python3
"""
The cCRE breakdown of the pleiotropy analysis as a vertical stack of horizontal 100% bars, one per panel:
  (i)   ENCODE cCRE class: every SCREEN v4 cCRE by class, each class described in the legend
  (ii)  ENCODE cCREs with candidate pleiotropy: pleiotropic in both platforms, ChromBPNet only, ProCapNet only, or not
        pleiotropic (counts and profile heads as a union: pleiotropic on a platform if either head is shared core,
        partially shared or distinct; same structure is not pleiotropic; cCREs unvalidated in every head excluded)
  (iii) ChromBPNet and (iv) ProCapNet: each cCRE's sharing category, counts and profile as a union taking the highest
        category of the two (distinct > partially shared > shared core > same structure > unvalidated)
The sharing categories: distinct (not shared), partially shared, shared core (pleiotropic); same structure (a single
architecture: not pleiotropic); unvalidated (no admitted cluster).

Input (--table): the cCRE breakdown table of pleiotropy_tables.py (columns section_order, section, row_order, label,
count, platform, head, category, support, denominator, note): (i) from its section encode_ccre_category, (ii) from
candidate_pleiotropy, (iii)/(iv) from chrombpnet_category_union / procapnet_category_union. A table without the last
three (Pooja's manuscript table, sections 1-12; e.g. pleiotropy/data/ccre_breakdown/ccre_breakdown.tsv) gives panel
(i) only, with a warning. Her category names in a table are read as the current ones.

Outputs (--output-dir):
  ccre_breakdown.{svg,png}  the panels (segment percentages inside the bar, n on its right, a legend per panel)
  ccre_breakdown.tsv        per panel and segment: panel, segment, label, count, total, fraction

  python ccre_breakdown.py --table <pleiotropy_tables output>/ccre_breakdown.tsv --output-dir <dir>

The bar drawing (setup_font, draw_panels) is also used by stage_breakdown.py.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

DEFAULT_FONT = "/oak/stanford/groups/akundaje/cmyun/visualization/font/arial.ttf"
INK, MUTED = "#1f1f1f", "#6b6b6b"
GAP = "white"  # the surface gap between segments
MIN_LABEL = 0.04  # segments at least this fraction get their percentage inside; the others in their legend entry

# SCREEN v4 cCRE classes: SCREEN's order, colors and definitions (the ENCODE registry of cCREs; accessible = high
# DNase signal; the CA classes have low H3K27ac, CA-CTCF / CA-TF / CA also low H3K4me3, CA-TF / CA low CTCF)
SCREEN_CLASSES = [
    ("PLS", "#FF0000", "promoter-like: accessible + H3K4me3, \u2264200 bp from a TSS"),
    ("pELS", "#FFA700", "proximal enhancer-like: accessible + H3K27ac, \u22642 kb from a TSS"),
    ("dELS", "#FFCD00", "distal enhancer-like: accessible + H3K27ac, >2 kb from a TSS"),
    ("CA-H3K4me3", "#FFAAAA", "accessible + H3K4me3, away from TSSs"),
    ("CA-CTCF", "#00B0F0", "accessible + CTCF"),
    ("CA-TF", "#BE28E5", "accessible + TF binding"),
    ("CA", "#06DA93", "accessible only"),
    ("TF", "#D876EC", "TF binding, low accessibility"),
]
# Candidate pleiotropy (ii): platform colors as model_counts.py (ChromBPNet orange, ProCapNet green); not pleiotropic
# = same structure's blue
PLEIOTROPY = [
    ("both", "#C2185B", "Both"),
    ("chrombpnet_only", "#E69F00", "ChromBPNet only"),
    ("procapnet_only", "#009E73", "ProCapNet only"),
    ("not_pleiotropic", "#257de0", "Not pleiotropic"),
]
# Sharing categories (iii, iv), highest first: the pleiotropic ones a violet ramp (dark = least shared), same structure
# blue, unvalidated grey
CATEGORIES = [
    ("distinct", "#3D2785", "Distinct (not shared)"),
    ("partially_shared", "#6a4ce2", "Partially shared"),
    ("shared_core", "#A897F0", "Shared core"),
    ("same_structure", "#257de0", "Same structure (not pleiotropic)"),
    ("unvalidated", "#CFCFCF", "Unvalidated"),
]
LEGACY_CATEGORIES = {"same_architecture": "same_structure", "core_component": "shared_core",
                     "multi_cluster": "partially_shared", "low_power": "unvalidated"}
UNION_NOTE = "Counts and profile heads as a union"


#### DRAWING (shared with stage_breakdown.py) --------------------------------------------------------------------------
def setup_font(path: str) -> None:
    """The figure's font (Arial when present); SVG text stays text."""
    if path and os.path.exists(path):
        fm.fontManager.addfont(path)
        name = fm.FontProperties(fname=path).get_name()
        plt.rcParams["font.family"] = name
        plt.rcParams["font.sans-serif"] = [name]
    plt.rcParams["svg.fonttype"] = "none"


def ink(color: str) -> str:
    """Text color on a fill: white on dark fills, ink on light ones."""
    r, g, b = to_rgb(color)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else INK


def text_width(text: str, size: float) -> float:
    """The rendered width of text (its widest line) in inches, in the current font."""
    prop = FontProperties(family=plt.rcParams["font.family"])
    return max((TextPath((0, 0), line, size=size, prop=prop).get_extents().width for line in text.split("\n")
                if line), default=0.0) / 72


def wrap_width(text: str, width: float, size: float) -> str:
    """text word-wrapped to lines no wider than width inches (a longer single word keeps its own line)."""
    lines = []
    for word in text.split():
        if lines and text_width(f"{lines[-1]} {word}", size) <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return "\n".join(lines)


def percent(frac: float) -> str:
    return f"{100 * frac:.0f}%" if frac >= 0.095 else f"{100 * frac:.1f}%"


def legend_text(text: str, count: int, total: int) -> str:
    """A legend entry with its percentage when the segment is too thin to carry it ("PLS (2.0%): ...")."""
    frac = count / total if total else 0.0
    if frac >= MIN_LABEL:
        return text
    pct = "0%" if count == 0 else percent(frac)
    key, sep, rest = text.partition(": ")
    return f"{key} ({pct}){sep}{rest}"


def draw_panels(panels: list, out_stem: str, xlabel: str = "Fraction", min_label: float = MIN_LABEL) -> None:
    """A vertical stack of panels of horizontal bars, saved as <out_stem>.{svg,png}.
    panel: {title, bars: [bar], legend: [(color, text)], legend_ncol (optional; default one row when it fits),
    note (optional)}; bar: {label (left of the bar), segments: [(color, count)], total, align (full: the segments
    fill 0-1 as fractions of total; left / center / right: one bar of sum(segments) / total, placed so; its n then
    reads "n = <its count> of <total>"), segment_labels (optional: words before each segment's percentage)}.
    Each panel: its title, its bars (percentages inside segments >= min_label, n on the right), its legend under the
    bars, then its note; one fraction axis under the last panel."""
    fs = 6.5  # points
    width, left_in, bar_in = 7.6, 1.35, 5.4  # inches
    bar_h, title_h, pad = 0.25, 0.24, 0.14
    line_h = fs * 1.25 / 72

    def legend_layout(p):
        """(ncol, entry texts, height in inches) of a panel's legend under its bars: the most columns that fit
        unwrapped from the bars' left edge to the figure's right edge (or legend_ncol), wrapped only if needed."""
        entries = p["legend"]
        if not entries:
            return 0, [], 0.0
        avail = width - left_in - 0.1
        em = fs / 72
        extra, spacing = 1.6 * em, 1.2 * em  # handle + its pad; between columns

        def columns(texts, ncol):  # matplotlib's split: the first len % ncol columns one entry longer
            nrows, large = divmod(len(texts), ncol)
            sizes = [nrows + 1] * large + [nrows] * (ncol - large)
            starts = [sum(sizes[:i]) for i in range(ncol)]
            return [texts[a:a + n] for a, n in zip(starts, sizes) if n]

        def span(texts, ncol):
            cols = columns(texts, ncol)
            return sum(max(text_width(t, fs) for t in col) + extra for col in cols) + spacing * (len(cols) - 1)

        texts = [t for _, t in entries]
        ncol = p.get("legend_ncol") or next((k for k in range(len(texts), 0, -1) if span(texts, k) <= avail), 1)
        if span(texts, ncol) > avail:
            col_w = (avail - spacing * (ncol - 1)) / ncol - extra
            texts = [wrap_width(t, col_w, fs) for t in texts]
        height = max(sum(t.count("\n") + 1 for t in col) * line_h + (len(col) - 1) * line_h * 0.35
                     for col in columns(texts, ncol))
        return ncol, texts, height + 0.08

    layouts, heights = [], []
    for p in panels:
        ncol, texts, legend_h = legend_layout(p)
        note = wrap_width(p["note"], bar_in + 0.6, fs - 0.5).split("\n") if p.get("note") else []
        layouts.append((ncol, texts, legend_h, note))
        heights.append(title_h + len(p["bars"]) * bar_h + legend_h + len(note) * line_h * 0.95 + pad)
    axis_h = 0.45
    total_h = sum(heights) + axis_h
    fig = plt.figure(figsize=(width, total_h))
    y_top = total_h
    for p, h, (ncol, texts, legend_h, note) in zip(panels, heights, layouts):
        n = len(p["bars"])
        block = n * bar_h
        y_bars = y_top - title_h - block
        ax = fig.add_axes([left_in / width, y_bars / total_h, bar_in / width, block / total_h])
        for j, b in enumerate(p["bars"]):
            y = n - 1 - j
            used = sum(c for _, c in b["segments"])
            span = used / b["total"] if b["total"] else 0.0
            align = b.get("align", "full")
            x = {"full": 0.0, "left": 0.0, "center": (1 - span) / 2, "right": 1 - span}[align]
            names = b.get("segment_labels") or [None] * len(b["segments"])
            for (color, count), name in zip(b["segments"], names):
                frac = count / b["total"] if b["total"] else 0.0
                ax.barh(y, frac, left=x, height=0.70, color=color, edgecolor=GAP, linewidth=1.2)
                if frac >= min_label:
                    text = percent(frac) if name is None else f"{name} {percent(frac)}"
                    ax.text(x + frac / 2, y, text, ha="center", va="center", fontsize=fs, color=ink(color))
                x += frac
            n_text = f"n = {b['total']:,}" if align == "full" else f"n = {used:,} of {b['total']:,}"
            ax.text(1.012, y, n_text, ha="left", va="center", fontsize=fs, color=MUTED)
            ax.text(-0.012, y, b.get("label", ""), ha="right", va="center", fontsize=fs + 0.5, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, n - 0.5)
        ax.set_yticks([])
        ax.set_xticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        fig.text(left_in / width, (y_top - 0.04) / total_h, p["title"], ha="left", va="top", fontsize=fs + 1.5,
                 color=INK)
        if texts:
            handles = [Patch(facecolor=c, edgecolor=GAP, label=t) for (c, _), t in zip(p["legend"], texts)]
            fig.legend(handles=handles, loc="upper left", frameon=False, fontsize=fs, handlelength=1.1,
                       handleheight=0.9, handletextpad=0.4, borderaxespad=0, labelspacing=0.35, columnspacing=1.2,
                       ncol=ncol, bbox_to_anchor=(left_in / width, (y_bars - 0.04) / total_h))
        if note:
            fig.text(left_in / width, (y_bars - legend_h - 0.02) / total_h, "\n".join(note), ha="left", va="top",
                     fontsize=fs - 0.5, color=MUTED, linespacing=1.15)
        y_top -= h
    # one shared fraction axis under the last panel
    ax = fig.add_axes([left_in / width, (axis_h - 0.08) / total_h, bar_in / width, 0.001])
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=fs, color=MUTED)
    ax.tick_params(axis="x", length=2.5, color=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.set_xlabel(xlabel, fontsize=fs + 0.5, color=INK, labelpad=2)
    for ext in ("svg", "png"):
        fig.savefig(f"{out_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


#### PANELS --------------------------------------------------------------------------------------------------------
def section(table: pd.DataFrame, name: str, key: str) -> dict:
    """{key value: count} of a table section (key: the column telling its rows apart), or {} if absent."""
    rows = table[table["section"] == name]
    return {str(v): int(c) for v, c in zip(rows[key], rows["count"])}


def ordered(counts: dict, spec: list, what: str) -> list:
    """[(key, color, legend text, count)] in spec's order; a key outside spec is an error."""
    unknown = set(counts) - {k for k, *_ in spec}
    if unknown:
        raise ValueError(f"{what}: unexpected rows {sorted(unknown)}")
    return [(k, color, text, counts.get(k, 0)) for k, color, text in spec]


def build_panels(table: pd.DataFrame) -> list:
    """The panels (i)-(iv) present in the table: [(name, panel, [(key, text, count)])]."""
    table = table.copy()
    for col in ("label", "category", "support"):
        table[col] = table[col].map(lambda v: LEGACY_CATEGORIES.get(v, v))
    out = []
    classes = section(table, "encode_ccre_category", "category")
    if not classes:
        raise ValueError("the table has no encode_ccre_category section")
    spec = [(k, c, f"{k}: {d}") for k, c, d in SCREEN_CLASSES]
    out.append(("encode_ccre_class", "ENCODE cCRE class", "All SCREEN v4 cCREs", "full",
                ordered(classes, spec, "encode_ccre_category"), None))
    missing = []
    pleio = section(table, "candidate_pleiotropy", "support")
    if pleio:
        out.append(("candidate_pleiotropy", "ENCODE cCREs with candidate pleiotropy", "cCREs", "full",
                    ordered(pleio, PLEIOTROPY, "candidate_pleiotropy"),
                    f"{UNION_NOTE}: pleiotropic on a platform if either head is shared core, partially shared or "
                    "distinct; same structure is not pleiotropic; cCREs unvalidated in every head excluded"))
    else:
        missing.append("candidate_pleiotropy (ii)")
    for platform, sec in (("ChromBPNet", "chrombpnet_category_union"), ("ProCapNet", "procapnet_category_union")):
        counts = section(table, sec, "category")
        if counts:
            out.append((sec, platform, f"{platform} cCREs", "full", ordered(counts, CATEGORIES, sec),
                        f"{UNION_NOTE}: the highest category of the two (distinct > partially shared > shared core > "
                        "same structure > unvalidated)"))
        else:
            missing.append(f"{sec} ({'iii' if platform == 'ChromBPNet' else 'iv'})")
    if missing:
        print(f"Warning: the table has no {', '.join(missing)}: those panels are left out (they come from "
              "pleiotropy_tables.py on the per-cCRE labels)", file=sys.stderr)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", required=True, help="The cCRE breakdown table (pleiotropy_tables.py output)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--font-path", default=DEFAULT_FONT, help="The figure's font (Arial)")
    args = parser.parse_args()
    setup_font(args.font_path)
    table = pd.read_csv(args.table, sep="\t", keep_default_na=False)
    table["count"] = pd.to_numeric(table["count"])
    built = build_panels(table)
    os.makedirs(args.output_dir, exist_ok=True)
    rows, panels = [], []
    for name, title, bar_label, align, segments, note in built:
        total = sum(c for *_, c in segments)
        rows += [{"panel": name, "segment": k, "label": text, "count": c, "total": total,
                  "fraction": c / total if total else float("nan")} for k, _, text, c in segments]
        panels.append({"title": title, "note": note,
                       "legend": [(color, legend_text(text, c, total)) for _, color, text, c in segments],
                       "legend_ncol": 2 if name == "encode_ccre_class" else None,
                       "bars": [{"label": bar_label, "total": total, "align": align,
                                 "segments": [(color, c) for _, color, _, c in segments]}]})
    pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, "ccre_breakdown.tsv"), sep="\t", index=False)
    draw_panels(panels, os.path.join(args.output_dir, "ccre_breakdown"), xlabel="Fraction of cCREs")
    print(f"{len(panels)} panels -> {args.output_dir}/ccre_breakdown.{{svg,png,tsv}}")


if __name__ == "__main__":
    main()
