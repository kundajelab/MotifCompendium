#!/usr/bin/env python3
"""
DynSeq figures of categorized pleiotropy models: for a (cCRE, head), a few experiments of every cluster drawn as
reference-base letters scaled by their hypothetical SHAP, each above its gain-scaled ss-NMF reconstruction, with the
basis vectors below (library dynseq.plot_dynseq_tracks; one y scale for the tracks unless --no-shared-scale). A port of
Pooja's render_category_dynseq_v2.py (2026-11-21: track selection, admitted clusters only, the core span without a
FiNeMo window layout) and of her paired gallery driver render_joint_no_finemo_gallery.py (--gallery).

Per model: M and the cluster labels as pleiotropy_categorize.py has them (alpha --alpha; nearest uniform mixture of the
basis, library membership.assign_membership); per cluster (largest first; with --admitted-only only the clusters in the
row's admitted_cluster_sizes) the --tracks-per-cluster experiments nearest their cluster's mixture (representative) or
with the largest reference-base projected DynSeq peak (strongest). Each track is labelled with its experiment, cell type
(--tissue-csv), cluster ([admitted]/[small]), weights, r^2 and whether it passes the categorizer's reconstruction test
(Pearson r >= 0.60); each basis vector with its largest mean weight over the drawn clusters.

Inputs:
  --rows      the (cCRE, head) to draw: categorizer outputs (pleiotropy_categorize.py *.tsv.gz; ccre_id, head,
              sharing_category, admitted_cluster_sizes) or a selection TSV (her joint/individual selections:
              origin_model, selection_group, rank, ccre_id, model, category, head, admitted_cluster_sizes[,
              result_h5]); files or directories. Her category names (same_architecture, core_component,
              multi_cluster, low_power) are read as same_structure, shared_core, partially_shared, unvalidated
  --results   [MODEL=]PATH: the ss-NMF results the rows were categorized from (as pleiotropy_categorize.py --results:
              library results or her layout); MODEL= serves only the rows whose model column is MODEL (a selection
              pairs chrombpnet and procapnet rows). A row with a result_h5 column and no --results reads that file
  --inputs    the SHAP .h5 inputs the ss-NMF CLI read (default: each model's source_h5)
  --fasta     reference genome FASTA (with .fai) of the inputs' coordinates
  --tissue-csv  optional CSV with experiment, biosample, tissue columns

Outputs (--output-dir, a new directory):
  <ccre>.<head>.alpha<alpha>.<label>.png  one figure per row (label: the row's category, or --category-label);
                                          --gallery: renders/<origin_model>/<selection_group>_selection/<ccre>/
                                          <ccre>.<head>.alpha0.07.<model>_<category>.png
  examples.tsv  per figure: ccre_id, head, result_h5, selected_M, alpha, all/admitted cluster sizes, reconstruction
                pass/total, track_selection, rendered experiments, their projected peaks and cell types, png

  python pleiotropy_render.py --rows <categorize>/alpha070 --results <ss-NMF outdir>/results.h5 \\
      --fasta hg38.fa --output-dir <dir> [--track-selection strongest --admitted-only]
"""
import argparse
import csv
import glob
import gzip
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pleiotropy_categorize as categorize  # noqa: E402  (the model readers and the categorizer's primitives)

from MotifCompendium.analysis.factorization.channels import shap_4_to_8, shap_8_to_4_signed  # noqa: E402
from MotifCompendium.analysis.factorization.dynseq import (  # noqa: E402
    dynseq_values,
    pearson_r2,
    plot_dynseq_tracks,
    projection_scale,
)
from MotifCompendium.analysis.factorization.genome import IndexedFasta  # noqa: E402
from MotifCompendium.analysis.factorization.membership import reference_set  # noqa: E402

TRACK_SELECTIONS = ("representative", "strongest")


#### ROWS AND MODELS ------------------------------------------------------------------------------------------------
def read_rows(paths: list) -> list:
    """The rows of categorizer TSVs (.tsv.gz) and selection TSVs, in order (directories: their *.tsv.gz)."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            found = sorted(glob.glob(os.path.join(p, "*.tsv.gz"))) or sorted(glob.glob(os.path.join(p, "*.tsv")))
            if not found:
                raise FileNotFoundError(f"no TSVs in {p}")
            files.extend(found)
        else:
            files.append(p)
    rows = []
    for f in files:
        opener = gzip.open if f.endswith(".gz") else open
        with opener(f, "rt", newline="") as handle:
            rows.extend(csv.DictReader(handle, delimiter="\t"))
    return rows


def parse_counter_field(value: str) -> dict:
    """{label: size} of "C<k>=<n>;..." (admitted_cluster_sizes)."""
    result = {}
    for item in (value or "").split(";"):
        if not item:
            continue
        key, _, val = item.partition("=")
        if key.startswith("C") and val:
            result[int(key[1:])] = val
    return result


class ModelIndex:
    """(model name or None, cCRE, head kind) -> where its factorization is, over --results and the rows' result_h5."""

    def __init__(self, results: list, inputs, precision: str, prepared_cache_dir: str | None):
        self.inputs, self.precision, self.prepared_cache_dir = inputs, precision, prepared_cache_dir
        self.where = {}
        self.scanned = set()
        for spec in results or []:
            name, sep, path = spec.partition("=")
            name, path = (name, path) if sep and not os.path.exists(spec) else (None, spec)
            self._add(name, [path])

    def _add(self, name, paths):
        library, legacy = categorize.results_files(paths)
        for _source, head, ccre, opener in categorize.library_units(library):
            self.where[(name, ccre, categorize.head_kind(head))] = ("library", head, opener)
        for f in legacy:
            with h5py.File(f, "r") as h:
                if "models" in h:
                    pairs = [(c, hd) for c in h["models"] for hd in h["models"][c]]
                else:
                    pairs = [(c, hd) for c in h["ccres"] for hd in h["ccres"][c].get("decompositions", {})]
            for ccre, head in pairs:
                self.where[(name, ccre, categorize.head_kind(head))] = ("legacy", head, f)

    def model(self, row: dict) -> categorize.Model:
        ccre, kind, name = row["ccre_id"], categorize.head_kind(row["head"]), row.get("model") or None
        key = next((k for k in ((name, ccre, kind), (None, ccre, kind)) if k in self.where), None)
        if key is None:
            path = row.get("result_h5") or row.get("results_h5")
            if path and path not in self.scanned:
                self.scanned.add(path)
                self._add(f"row:{path}", [path])
            key = (f"row:{path}", ccre, kind) if path else None
        if key is None or key not in self.where:
            raise KeyError(f"no ss-NMF results for {ccre}/{row['head']}" + (f" ({name})" if name else ""))
        how, head, payload = self.where[key]
        if how == "library":
            return categorize.open_library_model(payload, ccre, head, self.inputs, self.precision)
        cache = {}
        try:
            model = next(categorize.iter_legacy(payload, self.prepared_cache_dir, {(ccre, head)}, cache))
        finally:
            for handle in cache.values():
                handle.close()
        return model


def load_tissue_map(path: str | None) -> dict:
    if not path:
        return {}
    with open(path, newline="") as handle:
        return {row["experiment"]: (row.get("biosample", ""), row.get("tissue", ""))
                for row in csv.DictReader(handle) if row.get("experiment")}


def component_text(weights: np.ndarray) -> str:
    return "+".join(f"B{i}={value:.2f}" for i, value in enumerate(weights) if value > 1e-4)


#### RENDERING (render_category_dynseq_v2.render_one) -----------------------------------------------------------------
def model_windows(model: categorize.Model, width: int) -> list:
    """Genomic (start, end) segments of the matrix's columns: her FiNeMo layout when it covers the matrix, else the
    core span (no-FiNeMo inputs)."""
    if model.windows and sum(e - s for s, e in model.windows) == width:
        return [(int(s), int(e)) for s, e in model.windows]
    if model.core_start is None or model.core_end is None or model.chrom is None:
        raise KeyError(f"{model.ccre_id}/{model.head}: no chrom/core_start/core_end")
    if model.core_end - model.core_start != width:
        raise ValueError(f"{model.ccre_id}/{model.head}: matrix width {width} != core width "
                         f"{model.core_end - model.core_start} and no window layout (a cropped input)")
    return [(model.core_start, model.core_end)]


def render_one(model: categorize.Model, alpha: float, fasta, output_dir: str, tracks_per_cluster: int,
               category_label: str, tissue_map: dict, reconstruction_min_pearson: float, admitted_sizes: dict,
               whitelist=None, admitted_only: bool = False, track_selection: str = "representative",
               shared_scale: bool = True, xlim=None, result_name: str = "") -> tuple:
    """Draw one model; returns (png path, summary row)."""
    ccre, head = model.ccre_id, model.head
    m = model.select(alpha)
    weights, components = model.load(m)
    x4 = model.x4
    names = list(model.experiments) if model.experiments is not None else [f"exp{i}" for i in range(len(x4))]
    windows = model_windows(model, int(x4.shape[-1]))

    if whitelist is not None:
        keep = categorize.whitelist_mask(whitelist, ccre, head, names)
        if keep.sum() == 0:
            raise ValueError(f"{ccre}/{head}: no trusted experiments in whitelist")
        x4 = x4[keep]
        weights = weights[keep]
        names = [n for n, k in zip(names, keep) if k]

    sequence = "".join(fasta.fetch(model.chrom, int(start), int(end)) for start, end in windows)
    visible_peaks = dynseq_values(x4, sequence, mode="projected").max(axis=1)

    x8 = shap_4_to_8(x4)
    flat = x8.reshape(len(x8), -1)
    norms = np.linalg.norm(flat, axis=1)
    scaled = flat / np.where(norms == 0, 1.0, norms)[:, None]
    references = reference_set(m)[0]
    labels = np.asarray(categorize.cluster_labels(scaled, weights, components), dtype=int)
    reference_reconstructions = references @ components
    distance_to_assigned = np.linalg.norm(scaled - reference_reconstructions[labels], axis=1)
    reconstruction8 = (weights @ components).reshape(x8.shape)
    r2 = pearson_r2(x8, reconstruction8)
    pearson = categorize.row_pearson(scaled, weights @ components)
    reconstruction_pass = pearson >= reconstruction_min_pearson

    all_labels = sorted(np.unique(labels).tolist())
    if admitted_only:
        if not admitted_sizes:
            raise ValueError(f"{ccre}/{head}: no admitted clusters in final categorization")
        all_labels = [label for label in all_labels if label in admitted_sizes]
    all_labels.sort(key=lambda label: (-(labels == label).sum(), int(label)))
    chosen = []
    for label in all_labels:
        members = np.flatnonzero(labels == label)
        if track_selection == "representative":
            order = members[np.argsort(distance_to_assigned[members], kind="stable")]
        elif track_selection == "strongest":
            order = members[np.argsort(-visible_peaks[members], kind="stable")]
        else:
            raise ValueError(f"track_selection must be one of {TRACK_SELECTIONS}, not {track_selection!r}")
        chosen.extend(order[:tracks_per_cluster].tolist())
    if not chosen:
        raise ValueError(f"{ccre}: no experiments available to render")
    chosen = np.asarray(chosen, dtype=int)
    observed = x4[chosen]
    reconstructed = shap_8_to_4_signed(reconstruction8[chosen])
    gain = projection_scale(observed, reconstructed)
    reconstructed *= gain[:, None, None]
    basis = shap_8_to_4_signed(components.reshape(m, 8, x8.shape[2]))

    def cluster_tag(label: int) -> str:
        if not admitted_sizes:
            return f"C{label}"
        return f"C{label}[admitted]" if label in admitted_sizes else f"C{label}[small]"

    # one weight per basis vector: its largest mean over the drawn clusters (a flat mean would dilute a vector
    # strong in one cluster and absent in the others)
    chosen_labels = labels[chosen]
    per_cluster_means = np.stack([weights[chosen[chosen_labels == label]].mean(axis=0)
                                  for label in np.unique(chosen_labels)])
    basis_weights = per_cluster_means.max(axis=0)

    labels_text = [cluster_tag(labels[i]) for i in chosen]
    names_text = []
    for i in chosen:
        biosample, tissue = tissue_map.get(names[i], ("", ""))
        cell_label = biosample or tissue or "unknown"
        fit_tag = "PASS" if reconstruction_pass[i] else "FAIL"
        names_text.append(f"{names[i]}  {cell_label}  {cluster_tag(labels[i])}  {component_text(weights[i])}  "
                          f"r2={r2[i]:.3f}  recon={fit_tag}(r={pearson[i]:.2f})")
    category_slug = category_label.replace(" ", "_")
    output = os.path.join(output_dir, f"{ccre}.{head}.alpha{alpha:g}.{category_slug}.png")
    subtitle = (f"alpha={alpha:g} supplies the displayed clustering (M={m}); "
                f"reconstruction pass {int(reconstruction_pass.sum())}/{len(reconstruction_pass)}")
    plot_dynseq_tracks(
        observed, sequence, out_path=output, names=names_text, memberships=labels_text,
        chrom=model.chrom, start=model.core_start if model.core_start is not None else windows[0][0],
        title=f"DynSeq — {ccre} ({head}) — {category_label} — alpha={alpha:g}, M={m}", subtitle=subtitle,
        reconstruction=reconstructed, r2=r2[chosen], recon_gain=gain, basis=basis, basis_weights=basis_weights,
        color_by="membership", glyph="auto", width=15, track_height=.54, xlim=xlim, shared_scale=shared_scale,
    )
    cell = [tissue_map.get(names[i], ("", ""))[0] or tissue_map.get(names[i], ("", ""))[1] or "unknown"
            for i in chosen]
    return output, {
        "ccre_id": ccre, "head": head, "result_h5": result_name, "selected_M": m, "alpha": f"{alpha:g}",
        "all_cluster_sizes": ";".join(f"C{label}={int((labels == label).sum())}"
                                      for label in sorted(np.unique(labels))),
        "admitted_cluster_sizes": ";".join(f"C{k}={v}" for k, v in sorted(admitted_sizes.items())),
        "n_reconstruction_pass": int(reconstruction_pass.sum()),
        "n_reconstruction_total": len(reconstruction_pass),
        "track_selection": track_selection,
        "rendered_experiments": ";".join(names[i] for i in chosen),
        "rendered_experiment_peaks": ";".join(f"{visible_peaks[i]:.8g}" for i in chosen),
        "rendered_cell_types": ";".join(cell),
        "png": output,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", nargs="+", required=True,
                        help="Categorizer *.tsv.gz or selection TSVs (files or dirs): the (cCRE, head) to draw")
    parser.add_argument("--results", nargs="+",
                        help="[MODEL=]PATH ss-NMF results (library results or her layout); MODEL= for the rows of "
                             "that model column")
    parser.add_argument("--inputs", nargs="+", help="The SHAP .h5 inputs of the ss-NMF CLI (default: source_h5)")
    parser.add_argument("--fasta", required=True, help="Reference FASTA (with .fai)")
    parser.add_argument("--output-dir", required=True, help="A new directory")
    parser.add_argument("--tissue-csv", help="CSV with experiment, biosample, tissue columns (track labels)")
    parser.add_argument("--alpha", type=float, default=0.07, help="Selects M (and is printed in names and titles)")
    parser.add_argument("--tracks-per-cluster", type=int, default=3)
    parser.add_argument("--track-selection", choices=TRACK_SELECTIONS, default="representative",
                        help="Per cluster: nearest its mixture, or the largest projected DynSeq peaks")
    parser.add_argument("--admitted-only", action="store_true",
                        help="Draw only the clusters in the row's admitted_cluster_sizes")
    parser.add_argument("--reconstruction-min-pearson", type=float, default=0.60)
    parser.add_argument("--category-label", default="category",
                        help="Label (names, titles) for rows without a category / sharing_category column")
    parser.add_argument("--categories", nargs="+", help="Only the rows of these categories (e.g. shared_core "
                        "distinct; her names, e.g. core_component, are read as the current ones)")
    parser.add_argument("--whitelist-dir", help="Trust bit-matrix dir: only trusted experiments are drawn")
    parser.add_argument("--no-shared-scale", action="store_true",
                        help="Each track its own y scale (default: one scale for all observed + reconstructed)")
    parser.add_argument("--gallery", action="store_true",
                        help="Her paired gallery (selection TSVs): renders/<origin_model>/<selection_group>_selection/"
                             "<ccre>/, label <model>_<category>, admitted clusters only, strongest tracks")
    parser.add_argument("--start", type=int, default=0, help="First row (0-based)")
    parser.add_argument("--stop", type=int, default=None, help="Stop before this row")
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32",
                        help="As pleiotropy_categorize.py --precision")
    parser.add_argument("--prepared-cache-dir", help="Her layout: where the source_prepared files are now")
    args = parser.parse_args()
    if os.path.exists(args.output_dir):
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    rows = read_rows(args.rows)
    legacy = categorize.LEGACY_CATEGORIES  # her names (selections, older categorizer TSVs): the current ones
    for row in rows:
        for key in ("category", "sharing_category", "selection_group"):
            if row.get(key) in legacy:
                row[key] = legacy[row[key]]
    if args.categories:
        wanted = {legacy.get(c, c) for c in args.categories}
        rows = [r for r in rows if (r.get("category") or r.get("sharing_category")) in wanted]
    rows = rows[args.start:args.stop]
    inputs = categorize.InputIndex(args.inputs)
    index = ModelIndex(args.results, inputs, args.precision, args.prepared_cache_dir)
    tissue_map = load_tissue_map(args.tissue_csv)
    whitelist = categorize.load_whitelist(args.whitelist_dir) if args.whitelist_dir else None
    os.makedirs(args.output_dir)
    summaries = []
    with IndexedFasta(args.fasta) as fasta:
        for row in rows:
            category = row.get("category") or row.get("sharing_category") or args.category_label
            admitted = parse_counter_field(row.get("admitted_cluster_sizes", ""))
            model = index.model(row)
            if args.gallery:
                out = os.path.join(args.output_dir, "renders", row["origin_model"],
                                   row["selection_group"] + "_selection", row["ccre_id"])
                os.makedirs(out, exist_ok=True)
                png, summary = render_one(model, .07, fasta, out, args.tracks_per_cluster,
                                          f"{row['model']}_{row['category']}", tissue_map, .60, admitted,
                                          whitelist=whitelist, admitted_only=True, track_selection="strongest",
                                          shared_scale=not args.no_shared_scale,
                                          result_name=row.get("result_h5", ""))
                summary.update(origin_model=row["origin_model"], selection_group=row["selection_group"],
                               model=row["model"], category=row["category"], rank=row.get("rank", ""))
            else:
                png, summary = render_one(model, args.alpha, fasta, args.output_dir, args.tracks_per_cluster,
                                          category, tissue_map, args.reconstruction_min_pearson, admitted,
                                          whitelist=whitelist, admitted_only=args.admitted_only,
                                          track_selection=args.track_selection,
                                          shared_scale=not args.no_shared_scale,
                                          result_name=row.get("result_h5", "") or row.get("source_part", ""))
            summaries.append(summary)
            print(f"RENDERED ccre={row['ccre_id']} head={row['head']} png={png}", flush=True)
    if summaries:
        fields = list(dict.fromkeys(k for s in summaries for k in s))
        with open(os.path.join(args.output_dir, "examples.tsv"), "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(summaries)
    print(f"VALID_CATEGORY_DYNSEQ examples={len(summaries)} output={args.output_dir}")


if __name__ == "__main__":
    main()
