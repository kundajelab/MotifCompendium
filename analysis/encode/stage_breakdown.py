#!/usr/bin/env python3
"""
The ENCODE compendium's motifs at two stages of the hierarchy as a vertical stack of horizontal bars:
  Stage 6 (encodecluster, C6: the final compendium)
    Models: every motif (one full bar), then the fraction with BPNet, ChromBPNet and ProCapNet constituents (bars of
            their own length, left-aligned; motifs shared by models are in several)
    Composite, single; then composite and single each by constituents: BPNet (Direct) = a direct BPNet constituent
            (direct type A, B-NZ, B-Z or C); BPNet (Indirect) = BPNet constituents, none direct (type X);
            Others = ChromBPNet / ProCapNet constituents only
  Stage 4 (modelcluster, C4: each model's own clusters in the final compendium), ChromBPNet and ProCapNet
    Composite, single
    Composite / single x organ systems: universal (all organ systems of the model's clusters), shared (2 or more,
            not all), organ-specific (1)
Composite / single: the final C6 classification (MetadataCols.composite_col), at stage 4 that of the C4 cluster's
encodecluster (encodecluster_composite; --stage4-composite modelcluster: the C4 cluster's own), as motif_counts.yaml.
Organ systems of a C4 cluster: the union of its constituent experiments' (ID column) system_slims in
--biosample-annotations (every experiment annotated; encode/src/pipeline/annotate_biosamples.py); without it, the
cluster's own system_slims (from the run's raw tables, which leave some biosamples without one: a grey segment).

Inputs:
  --encodecluster-metadata  <run>/encode/metadata/motifcompendium_encodecluster_filtered_metadata.tsv (name,
                            composite, atlas: TF / Chrom / ProCap constituents, direct_type: the constituents' types)
  --chrombpnet-metadata, --procapnet-metadata
                            <run>/<chrombpnet|procapnet>/all-heads/metadata/motifcompendium_modelcluster_filtered_metadata.tsv
                            (ID, system_slims, encodecluster_composite, composite)
  --biosample-annotations   encode/raw/biosample_metadata/biosample_annotations.tsv (ID, system_slims)
  --motif-counts            optional <run>/encode/metadata/motif_counts.yaml: the counts are checked against it (stage 6
                            motifs and single / composite; stage 4 per model and, with the encodecluster classification,
                            single / composite); a mismatch is an error

Outputs (--output-dir):
  stage_breakdown.{svg,png}  the panels (percentages inside the bars, n on their right, a legend per panel)
  stage_breakdown.tsv        per panel, bar and segment: count, total, fraction

  python stage_breakdown.py --encodecluster-metadata <...> --chrombpnet-metadata <...> --procapnet-metadata <...> \\
      [--biosample-annotations <...>] [--motif-counts <run>/encode/metadata/motif_counts.yaml] --output-dir <dir>
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ccre_breakdown as bars  # noqa: E402  (the bar drawing: setup_font, draw_panels, legend_text)

MODELS = [("TF", "BPNet", "#0072B2"), ("Chrom", "ChromBPNet", "#E69F00"), ("ProCap", "ProCapNet", "#009E73")]
DIRECT_TYPES = {"A", "B-NZ", "B-Z", "C"}
ALL_COLOR = "#8C8C8C"
COMPOSITE, SINGLE = "#ec4647", "#338ced"
KINDS = ("composite", "single")
# Composite red ramp, single blue ramp (dark = universal / direct); no annotation grey
RAMPS = {"composite": ("#A8262A", "#ec4647", "#F59B9B"), "single": ("#1757ac", "#338ced", "#84b9f3")}
BREADTH = [("universal", "Universal"), ("shared", "Shared"), ("organ_specific", "Organ-specific")]
CLASSES = [("bpnet_direct", "BPNet (Direct)"), ("bpnet_indirect", "BPNet (Indirect)"),
           ("others", "Others (ChromBPNet, ProCapNet)")]
NO_SYSTEM = ("no_system", "#CFCFCF")


def as_bool(series: pd.Series) -> pd.Series:
    return series.map(lambda v: (not pd.isna(v)) and str(v).strip().lower() in ("true", "1", "1.0"))


def tokens(value) -> set:
    return set() if pd.isna(value) else {t.strip() for t in str(value).split(",") if t.strip()}


def read(path: str, columns: list) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", usecols=lambda c: c in columns, keep_default_na=False, na_values=[""],
                     low_memory=False)
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return df


#### COUNTS --------------------------------------------------------------------------------------------------------
def stage6(c6: pd.DataFrame) -> dict:
    """Stage 6 counts: n, per model, composite / single, and each by constituent class."""
    atlases = c6["atlas"].map(tokens)
    composite = as_bool(c6["composite"])
    direct = c6["direct_type"].map(lambda v: bool(tokens(v) & DIRECT_TYPES))
    has_tf = atlases.map(lambda s: "TF" in s)
    classes = {"bpnet_direct": has_tf & direct, "bpnet_indirect": has_tf & ~direct, "others": ~has_tf}
    return {
        "n": len(c6),
        "models": {atlas: int(atlases.map(lambda s, a=atlas: a in s).sum()) for atlas, _, _ in MODELS},
        "composite": int(composite.sum()), "single": int((~composite).sum()),
        "by_class": {(kind, k): int((mask & classes[k]).sum())
                     for kind, mask in zip(KINDS, (composite, ~composite)) for k, _ in CLASSES},
    }


def cluster_systems(c4: pd.DataFrame, annotations: dict, model: str) -> pd.Series:
    """Each C4 cluster's organ systems: the union of its constituent experiments' (ID column) system_slims."""
    ids = c4["ID"].map(tokens)
    missing = sorted(set().union(*ids) - set(annotations))
    if missing:
        raise ValueError(f"{model}: {len(missing)} constituent experiments are not in the biosample annotations "
                         f"(e.g. {missing[:5]})")
    return ids.map(lambda s: set().union(*(annotations[i] for i in s)) if s else set())


def stage4(c4: pd.DataFrame, composite_source: str, systems: pd.Series) -> dict:
    """Stage 4 counts of one model: n, composite / single, and each by organ-system breadth (and no_system)."""
    col = "encodecluster_composite" if composite_source == "encodecluster" else "composite"
    composite = as_bool(c4[col])
    universe = set().union(*systems)
    breadth = systems.map(len).map(lambda k: NO_SYSTEM[0] if k == 0 else "universal" if k == len(universe)
                                   else "shared" if k >= 2 else "organ_specific")
    out = {"n": len(c4), "composite": int(composite.sum()), "single": int((~composite).sum()),
           "n_systems": len(universe), "systems": sorted(universe), "by_breadth": {}}
    for kind, mask in zip(KINDS, (composite, ~composite)):
        for b, _ in BREADTH:
            out["by_breadth"][(kind, b)] = int((mask & (breadth == b)).sum())
    out["by_breadth"][NO_SYSTEM[0]] = int((breadth == NO_SYSTEM[0]).sum())
    return out


def check(counts_yaml: str, s6: dict, s4: dict, composite_source: str) -> None:
    """The counts against the run's motif_counts.yaml (a mismatch is an error)."""
    import yaml

    with open(counts_yaml) as handle:
        mc = yaml.safe_load(handle)
    problems = []

    def expect(what, got, want):
        if want is not None and got != want:
            problems.append(f"{what}: {got} here, {want} in motif_counts.yaml")

    expect("stage 6 motifs", s6["n"], mc.get("stage_6", {}).get("motifs"))
    sc6 = mc.get("single_composite", {}).get("stage_6", {})
    expect("stage 6 single", s6["single"], sc6.get("single"))
    expect("stage 6 composite", s6["composite"], sc6.get("composite"))
    for model, counts in s4.items():
        expect(f"stage 4 {model}", counts["n"], mc.get("stage_4", {}).get(model))
        if composite_source == "encodecluster":
            sc4 = mc.get("single_composite", {}).get("stage_4", {}).get(model, {})
            expect(f"stage 4 {model} single", counts["single"], sc4.get("single"))
            expect(f"stage 4 {model} composite", counts["composite"], sc4.get("composite"))
    if problems:
        raise ValueError(f"counts differ from {counts_yaml}:\n  " + "\n  ".join(problems))
    print(f"motif_counts.yaml: stage 6 and stage 4 counts agree ({counts_yaml})")


#### PANELS --------------------------------------------------------------------------------------------------------
def composite_bar(composite: int, single: int) -> dict:
    return {"label": "Composite, single", "total": composite + single, "align": "full",
            "segments": [(COMPOSITE, composite), (SINGLE, single)], "names": ["composite", "single"],
            "segment_labels": ["Composite", "Single"]}


def split_bar(label: str, counts: dict, keys: list, total: int, fmt: str, extra: tuple = None) -> tuple:
    """A full bar of composite x keys then single x keys (red / blue ramps), and its legend: column-major in
    len(keys) columns, so a composite row over a single row (fmt: entry text from kind and key text); extra: (name,
    color, text, count) appended if non-zero."""
    order = [(kind, k) for kind in KINDS for k, _ in keys]
    segments = [(RAMPS[kind][i], counts[(kind, k)]) for kind in KINDS for i, (k, _) in enumerate(keys)]
    names = [f"{kind}_{k}" for kind, k in order]
    legend = [(RAMPS[kind][i],
               bars.legend_text(fmt.format(kind=kind.capitalize(), text=text), counts[(kind, k)], total))
              for i, (k, text) in enumerate(keys) for kind in KINDS]
    if extra and extra[3]:
        segments.append((extra[1], extra[3]))
        names.append(extra[0])
        legend.append((extra[1], bars.legend_text(extra[2], extra[3], total)))
    bar = {"label": label, "total": total, "align": "full", "segments": segments, "names": names}
    return bar, legend


def build(s6: dict, s4: dict, annotated: bool) -> list:
    """The panels for draw_panels, each bar with names (its segments', for the TSV)."""
    n6 = s6["n"]
    model_bars = [{"label": "All motifs", "total": n6, "align": "full", "segments": [(ALL_COLOR, n6)],
                   "names": ["all"]}]
    for atlas, name, color in MODELS:
        model_bars.append({"label": name, "total": n6, "align": "left", "segments": [(color, s6["models"][atlas])],
                           "names": [name]})
    class_bar, class_legend = split_bar("By constituents", s6["by_class"], CLASSES, n6, "{kind}: {text}")
    panels = [
        {"title": "ENCODE: Stage #6 (All)", "bars": model_bars, "legend": [],
         "note": "Fraction of the final motifs (encodecluster, C6) with constituents from each model; a motif "
                 "shared by models counts in each"},
        {"title": "ENCODE: Stage #6 (Composite vs. Single; BPNet)",
         "bars": [composite_bar(s6["composite"], s6["single"]), class_bar],
         "legend": class_legend, "legend_ncol": len(CLASSES),
         "note": "BPNet (Direct): a direct BPNet constituent (direct type A, B or C); BPNet (Indirect): BPNet "
                 "constituents, none direct (type X); Others: ChromBPNet and ProCapNet constituents only"},
    ]
    for model, c in s4.items():
        no_system = (NO_SYSTEM[0], NO_SYSTEM[1], "No organ-system annotation", c["by_breadth"][NO_SYSTEM[0]])
        breadth_bar, breadth_legend = split_bar("By organ systems", c["by_breadth"], BREADTH, c["n"], "{kind} ({text})",
                                                no_system)
        source = "" if annotated else " (the run's raw annotations)"
        panels.append({
            "title": f"ENCODE: Stage #4 ({model})",
            "bars": [composite_bar(c["composite"], c["single"]), breadth_bar],
            "legend": breadth_legend, "legend_ncol": len(BREADTH) + (1 if no_system[3] else 0),
            "note": f"{model} clusters (modelcluster, C4) in the final compendium. Organ systems of their "
                    f"constituents' biosamples{source}: universal = all {c['n_systems']} of {model}'s; shared = 2 or "
                    "more, not all; organ-specific = 1"})
    return panels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encodecluster-metadata", required=True, help="C6 filtered metadata TSV")
    parser.add_argument("--chrombpnet-metadata", required=True, help="ChromBPNet C4 filtered metadata TSV")
    parser.add_argument("--procapnet-metadata", required=True, help="ProCapNet C4 filtered metadata TSV")
    parser.add_argument("--biosample-annotations",
                        help="biosample_annotations.tsv (ID, system_slims): the C4 clusters' organ systems from their "
                             "constituent experiments; default: the clusters' own system_slims")
    parser.add_argument("--motif-counts", help="The run's motif_counts.yaml, to check the counts against")
    parser.add_argument("--stage4-composite", choices=("encodecluster", "modelcluster"), default="encodecluster",
                        help="Stage 4 composite / single: the final C6 classification (as motif_counts.yaml) or the "
                             "C4 cluster's own")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--font-path", default=bars.DEFAULT_FONT, help="The figure's font (Arial)")
    args = parser.parse_args()
    bars.setup_font(args.font_path)
    c6 = read(args.encodecluster_metadata, ["name", "composite", "atlas", "direct_type"])
    s6 = stage6(c6)
    annotations = None
    if args.biosample_annotations:
        ann = read(args.biosample_annotations, ["ID", "system_slims"])
        annotations = dict(zip(ann["ID"], ann["system_slims"].map(tokens)))
    s4 = {}
    for model, path in (("ChromBPNet", args.chrombpnet_metadata), ("ProCapNet", args.procapnet_metadata)):
        c4 = read(path, ["name", "ID", "system_slims", "encodecluster_composite", "composite"])
        systems = c4["system_slims"].map(tokens) if annotations is None else cluster_systems(c4, annotations, model)
        s4[model] = stage4(c4, args.stage4_composite, systems)
        if annotations is not None and s4[model]["by_breadth"][NO_SYSTEM[0]]:
            raise ValueError(f"{model}: {s4[model]['by_breadth'][NO_SYSTEM[0]]} clusters have no organ system in "
                             f"{args.biosample_annotations}")
    if args.motif_counts:
        check(args.motif_counts, s6, s4, args.stage4_composite)
    panels = build(s6, s4, annotations is not None)
    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    for p in panels:
        for b in p["bars"]:
            for name, (_, count) in zip(b["names"], b["segments"]):
                rows.append({"panel": p["title"], "bar": b["label"], "segment": name, "count": count,
                             "total": b["total"], "fraction": count / b["total"] if b["total"] else float("nan")})
    for model, c in s4.items():
        rows.append({"panel": f"ENCODE: Stage #4 ({model})", "bar": "organ systems", "segment": ",".join(c["systems"]),
                     "count": c["n_systems"], "total": c["n_systems"], "fraction": 1.0})
    pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, "stage_breakdown.tsv"), sep="\t", index=False)
    bars.draw_panels(panels, os.path.join(args.output_dir, "stage_breakdown"), xlabel="Fraction of motifs")
    print(f"stage 6: {s6['n']} motifs ({s6['composite']} composite, {s6['single']} single); "
          + "; ".join(f"stage 4 {m}: {c['n']} ({c['composite']} composite, {c['single']} single; {c['n_systems']} "
                      f"organ systems)" for m, c in s4.items())
          + f" -> {args.output_dir}/stage_breakdown.{{svg,png,tsv}}")


if __name__ == "__main__":
    main()
