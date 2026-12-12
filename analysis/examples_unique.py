#!/usr/bin/env python3
"""The final motifs of an ENCODE MotifCompendium run that no motif database matches: MotifCompendium's summary table
(HTML) of them, with their composites and ZNFs drawn as examples.py's panels.

The final compendium (C6: <run>/encode/mc/motifcompendium_encodecluster_filtered.mc, else the earlier runs'
motifcompendium_encode_filtered.mc or motifcompendium_encode.mc: examples.encode_mc_path()) is labelled
by its best match in each of the five databases (JASPAR 2026 Core, HOCOMOCO V14 Core, CIS-BP V3, Codebook Top20,
CAP-SELEX Taipale-2025; IC-scaled), as compare_motifs.py labels it (annotate_from_compendium: one submotif, unsigned).
A motif is unique when no database motif matches it with a similarity above --threshold (0.75): its best over the
five <= the threshold.

Of the unique motifs:
  composites  those with a core and a flank reference subunit (a tri-composite: and a subflank; composite_reference_*,
              as the ENCODE pipeline places them for its ISM), drawn as examples.py's encode-composites
  ZNFs        those whose readable label (label_readable; a part of it: split at "::" and "-") is a ZNF's as the
              ENCODE BPNet pipeline classifies its TFs at its start (pipeline_bpnet: its family, TFClass family and
              HumanTF DBD, --tf-class, --human-tf; a ZNF: TFClass family name with "zinc" or "ZF", DBD with "C2H2",
              family with ZNF, ZSCAN, ZKSCAN or ZBTB, or a family starting with "Z"); drawn as examples.py's bpnet-znfs, each
              with its best B1H-aligned BPNet motif (aligned as pipeline_bpnet aligns them, with the imported
              MotifCompendium's defaults; examples.py's cache, --b1h-cache-dir, reused), those that have one
Their instances columns as examples.py's (the distance to the TSS: its cache, --tss-cache, extended), on its scale
(the axis to the final compendium's top motif).

Outputs (--output-dir, by default <run>/analysis/examples_unique):
  examples_unique.html  MotifCompendium's summary table (summary_table_html) of the unique motifs, by instances:
                        their logos, label, instances, sources, the best match over the databases, each database's
                        best match (name, score, logo), the composite and ZNF classes, the panel page each is drawn
                        on
  examples_unique.tsv   every final motif: its best match in each database (name, score), the best over them, unique,
                        composite, ZNF
  unique-composites-<k>.{svg,png}, unique-znfs-<k>.{svg,png}  the panels, PAGE (10) motifs per page; their
                        tables joined in unique-composites.tsv, unique-znfs.tsv

  python examples_unique.py --run-dir <run> --ref-jaspar ... --ref-capselex ... --ref-direct <reference> \\
      --b1h <b1h.mc> [--use-gpu]
"""
import argparse
import glob
import logging
import os
import re
import sys

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import MotifCompendium  # noqa: E402
import MotifCompendium.analysis.annotation as annotation  # noqa: E402

import compare_motifs  # noqa: E402
import examples  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline", "bpnet"))
import pipeline_bpnet  # noqa: E402  (its TF annotation: annotate_family, load_tfclass, annotate_tfclass, annotate_humantf)

DATABASES = [  # (key, label, argument)
    ("JASPAR", "JASPAR 2026 Core", "ref_jaspar"),
    ("HOCOMOCO", "HOCOMOCO V14 Core", "ref_hocomoco"),
    ("CISBP", "CIS-BP V3", "ref_cisbp"),
    ("Codebook", "Codebook Top20", "ref_codebook"),
    ("CAPSELEX", "CAP-SELEX Taipale-2025", "ref_capselex"),
]
EMPTY = ("", "nan", "None")
PAGE = 10  # motifs per panel page


#### MATCHES ------------------------------------------------------------------------------------------------------
def database_matches(encode_path: str, refs: dict, filter_flag_col: str) -> tuple:
    """Per final motif (by name), its best match in each database (name, score, orientation), the best over them;
    the databases (IC-scaled); and the final compendium (annotated)."""
    mc_encode = compare_motifs.load_compendium(encode_path, filter_flag_col)
    annotate = compare_motifs.Annotator(max_submotifs=1, min_score=0)
    loaded = {}
    for key, label, path in refs:
        mc_ref = compare_motifs.load_reference(path)
        annotate(mc_encode, "final", mc_ref, key)  # columns <key>_name0, _score0, _alignment_rc0
        loaded[key] = mc_ref
    meta = mc_encode.metadata
    table = pd.DataFrame({"name": meta["name"].to_numpy()})
    for key, _, _ in refs:
        table[f"{key}_name"] = meta[f"{key}_name0"].to_numpy()
        table[f"{key}_score"] = meta[f"{key}_score0"].astype(float).to_numpy()
        table[f"{key}_rc"] = meta[f"{key}_alignment_rc0"].astype(bool).to_numpy()
    scores = table[[f"{key}_score" for key, _, _ in refs]].to_numpy()
    best = scores.argmax(axis=1)
    keys = [key for key, _, _ in refs]
    table["best_database"] = [keys[b] for b in best]
    table["best_score"] = scores.max(axis=1)
    table["best_name"] = [table.at[i, f"{keys[b]}_name"] for i, b in enumerate(best)]
    table["best_rc"] = [table.at[i, f"{keys[b]}_rc"] for i, b in enumerate(best)]
    return table.set_index("name"), loaded, mc_encode


def label_parts(label: str) -> list:
    """A readable label's parts: its composite's subunits ("::") and their merged families ("-")."""
    return [p for p in re.split(r"::|-", str(label)) if p and p not in EMPTY]


def znf_parts(labels, tfclass_path: str, humantf_path: str) -> set:
    """The label parts that are a ZNF's, as pipeline_bpnet classifies its TFs at its start ("ENCODE: Identify ZNFs"):
    each part annotated as a TF name (its family, TFClass family, HumanTF DBD), a ZNF's when its TFClass family name
    contains "zinc" or "ZF", its DBD "C2H2", its family ZNF, ZSCAN, ZKSCAN or ZBTB, or its family starts with "Z"."""
    pipeline_bpnet.set_default_configs()
    cols = pipeline_bpnet.TFAnnotationCols
    parts = pd.DataFrame({"tf": sorted({p for label in labels for p in label_parts(label)})})
    pipeline_bpnet.annotate_family(parts, "tf")
    pipeline_bpnet.annotate_tfclass(parts, "tf", pipeline_bpnet.load_tfclass(tfclass_path))
    pipeline_bpnet.annotate_humantf(parts, "tf", pd.read_csv(humantf_path))
    mask = (
        parts[cols.tfclass_family_name_col].astype(str).str.contains("zinc|ZF", case=False, na=False)
        | parts[cols.humantf_dbd_col].astype(str).str.contains("C2H2", case=False, na=False)
        | parts[cols.family_col].astype(str).str.contains("ZNF|ZSCAN|ZKSCAN|ZBTB", case=False, na=False)
        | parts[cols.family_col].astype(str).str.lower().str.startswith("z", na=False)
    )
    logging.info(f"ZNF label parts: {int(mask.sum())} of {len(parts)}")
    return set(parts.loc[mask, "tf"])


def classes(encode: pd.DataFrame, znf: set) -> pd.DataFrame:
    """Per final motif (by name): composite (its core and flank reference subunits); ZNF (a part of its readable
    label is a ZNF's: znf_parts()), and those parts; its direct types and B1H ZNF references (of its constituents)."""
    direct = encode["direct_type"].astype(str)
    b1h = encode["znf_reference_name_constit_all"].astype(str)
    out = pd.DataFrame({
        "composite": examples.has_composite_reference(encode).to_numpy(),
        "composite_core": encode[f"{examples.COMPOSITE_REF}_name0"].to_numpy(),
        "composite_flank": encode[f"{examples.COMPOSITE_REF}_name1"].to_numpy(),
        "composite_subflank": (encode[f"{examples.COMPOSITE_REF}_name2"] if f"{examples.COMPOSITE_REF}_name2" in encode
                               else pd.Series(None, index=encode.index)).to_numpy(),
        "znf_label_parts": [",".join(p for p in label_parts(label) if p in znf) for label in encode["label_readable"]],
        "direct_type": np.where(direct.isin(EMPTY), "", direct).astype(str),
        "znf_b1h": np.where(b1h.isin(EMPTY), "", b1h).astype(str),
    }, index=encode["name"].to_numpy())
    out["znf"] = out["znf_label_parts"] != ""
    return out


def paged(draw, items: list, stem: str) -> list:
    """draw(items, page stem) per PAGE items: <stem>-<k>.{svg,png,tsv}; the pages' TSVs then joined in <stem>.tsv.
    Returns the pages' file names (without extension)."""
    for old in glob.glob(f"{stem}-[0-9][0-9].*"):  # an earlier run's pages
        os.remove(old)
    pages = []
    for k in range(0, len(items), PAGE):
        page = f"{stem}-{k // PAGE + 1:02d}"
        draw(items[k:k + PAGE], page)
        pages.append(page)
    if pages:
        pd.concat([pd.read_csv(f"{p}.tsv", sep="\t") for p in pages]).to_csv(f"{stem}.tsv", sep="\t", index=False)
        for p in pages:
            os.remove(f"{p}.tsv")
        logging.info(f"Saved {stem}.tsv")
    return [os.path.basename(p) for p in pages]


#### REPORT -------------------------------------------------------------------------------------------------------
REPORT_COLUMNS = ["name", "label_readable", "n_hits_total", "assay", "atlas", "head"]
TABLE_COLUMNS = ["best_database", "best_name", "best_score", "composite", "composite_core", "composite_flank",
                 "composite_subflank", "znf",
                 "znf_label_parts", "direct_type", "znf_b1h", "panel"]


def write_report(path: str, mc_encode, databases: dict, table: pd.DataFrame, names: list) -> None:
    """MotifCompendium's summary table of the motifs named (in that order): the final compendium's columns, the best
    match over the databases, each database's best match (name, score and logo: the annotation again, for these
    motifs, with its images), the classes and panel page."""
    mc = mc_encode[mc_encode["name"].isin(names)]
    for key, mc_ref in databases.items():
        annotation.annotate_from_compendium(mc, mc_ref, save_col_prefix=key, max_composite_size=1,
                                            min_match_similarity=0, label_unsigned=True, save_images=True,
                                            logo_plotting_kws={"ic_scale": False, "trim": ("trim", True)})
    for col in TABLE_COLUMNS:
        mc[col] = mc["name"].map(table[col]).to_numpy()
    order = {name: i for i, name in enumerate(names)}
    mc["_order"] = mc["name"].map(order).to_numpy()
    mc.sort(by="_order", inplace=True)
    columns = (REPORT_COLUMNS + TABLE_COLUMNS
               + [f"{key}_{x}" for key in databases for x in ("name0", "score0", "logo0")])
    mc.summary_table_html(path, columns=columns)
    logging.info(f"Saved {path}")


#### MAIN ---------------------------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="The ENCODE MotifCompendium run")
    for _, label, arg in DATABASES:
        parser.add_argument(f"--{arg.replace('_', '-')}", required=True, help=label)
    parser.add_argument("--ref-direct", required=True,
                        help="The reference motifs of the best labels and the composites' subunits (PFMs)")
    parser.add_argument("--b1h", required=True, help="The B1H ZNF motifs (one row per isoform, 3-bp fingers)")
    parser.add_argument("--output-dir", help="Default: <run-dir>/analysis/examples_unique")
    parser.add_argument("--threshold", type=float, default=0.75,
                        help="Unique: no database motif matches above it (default: 0.75)")
    parser.add_argument("--tf-class", required=True, help="TFClass (tfclass.tsv), as pipeline_bpnet's --tf-class")
    parser.add_argument("--human-tf", required=True,
                        help="The Human Transcription Factors (DatabaseExtract csv), as pipeline_bpnet's --human-tf")
    parser.add_argument("--tss-cache", help="Default: <run-dir>/analysis/examples/dist_to_tss_hist.npz (extended)")
    parser.add_argument("--b1h-cache-dir", help="examples.py's B1H alignments; default: <run-dir>/analysis/examples")
    parser.add_argument("--filter-flag-col", default="flag_remove")
    parser.add_argument("--processes", type=int, default=24, help="The hits scan's (the B1H alignments: <= 16)")
    parser.add_argument("--max-chunk", type=int, default=500)
    parser.add_argument("--max-cpus", type=int, default=32)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--font-path", default=examples.DEFAULT_FONT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    MotifCompendium.set_compute_options(max_chunk=args.max_chunk, max_cpus=args.max_cpus, use_gpu=args.use_gpu,
                                        ic_scaled_similarity=True, fast_plotting=False)
    output_dir = args.output_dir or os.path.join(args.run_dir, "analysis", "examples_unique")
    examples_dir = os.path.join(args.run_dir, "analysis", "examples")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(examples_dir, exist_ok=True)
    encode_path = examples.encode_mc_path(args.run_dir)
    encode = examples.read_metadata(encode_path)  # its rows: the file's
    ref = examples.read_metadata(args.ref_direct)
    tfs = dict(zip(ref["name"], ref["TF"]))

    # Best matches in each database; unique motifs; composite, ZNF
    refs = [(key, label, getattr(args, arg)) for key, label, arg in DATABASES]
    matches, databases, mc_encode = database_matches(encode_path, refs, args.filter_flag_col)
    table = encode.set_index("name")[["label_readable", "n_hits_total", "assay", "atlas", "head"]].rename(
        columns={"label_readable": "readable", "n_hits_total": "n_instances"})
    table = table.join(matches, how="inner").join(
        classes(encode, znf_parts(encode["label_readable"], args.tf_class, args.human_tf)))
    table["unique"] = table["best_score"] <= args.threshold
    logging.info(f"Unique (no database match > {args.threshold:g}): {int(table['unique'].sum())} of {len(table)}")
    for col, source, labels in (("assays", "assay", examples.ASSAYS), ("models", "atlas", examples.MODELS),
                                ("contribs", "head", examples.CONTRIBS)):
        names = dict(labels)
        table[col] = table[source].map(lambda v: ", ".join(names.get(x, x) for x in sorted(examples.split_list(v))))
    unique = table[table["unique"]].sort_values("n_instances", ascending=False)

    # The panels: the unique composites and ZNFs
    examples.set_plot_style(args.font_path)
    xmax = float(encode["n_hits_total"].max())
    rows_by_name = {name: i for i, name in enumerate(encode["name"])}
    hists = examples.dist_to_tss(os.path.join(args.run_dir, "encode", "export", "hits_annotated"),
                                 list(unique.index), args.tss_cache or os.path.join(examples_dir, "dist_to_tss_hist.npz"),
                                 args.processes, False)
    comp_rows = encode.iloc[[rows_by_name[n] for n in unique.index[unique["composite"]]]]
    comp_pages = paged(lambda items, stem: examples.panel_composites(items, xmax, stem),
                       examples.composite_items(comp_rows, encode_path, ref, args.ref_direct, hists, tfs)
                       if len(comp_rows) else [], os.path.join(output_dir, "unique-composites"))
    table["panel"] = ""
    for k, page in enumerate(comp_pages):  # each composite's page
        table.loc[comp_rows["name"].iloc[k * PAGE:(k + 1) * PAGE], "panel"] = f"{page}.png"
    znf_names = set(unique.index[unique["znf"]])
    b1h = examples.read_metadata(args.b1h)
    znf_c1 = examples.bpnet_c0_motifs(args.run_dir, znf_names, set(b1h["TF"]))
    table["znf_panel"] = False
    n_znf, znf_pages = 0, []
    if len(znf_c1):
        znf_c1 = examples.realign_b1h(znf_c1, b1h, args.b1h, min(args.processes, 16),
                                      args.b1h_cache_dir or examples_dir, False)
        znf_c1 = znf_c1[znf_c1["smith-waterman_score"].fillna(0) > 0]
        best = znf_c1.sort_values("smith-waterman_score", ascending=False).drop_duplicates("encodecluster_name")
        best = best.assign(_n=best["encodecluster_name"].map(table["n_instances"])).sort_values("_n", ascending=False)
        if len(best):
            alignment = "recomputed (" + ", ".join(f"{k} {v:g}" for k, v in examples.alignment_defaults().items()) + ")"
            znf_pages = paged(lambda items, stem: examples.panel_znfs(items, xmax, stem),
                              examples.znf_items(best, encode, encode_path, b1h, args.b1h, hists, alignment, True),
                              os.path.join(output_dir, "unique-znfs"))
            table.loc[best["encodecluster_name"], "znf_panel"] = True
            for k, page in enumerate(znf_pages):  # each ZNF's page (after its composite page, if both)
                for name in best["encodecluster_name"].iloc[k * PAGE:(k + 1) * PAGE]:
                    table.loc[name, "panel"] = ", ".join(x for x in (table.loc[name, "panel"], f"{page}.png") if x)
            n_znf = len(best)
    logging.info(f"Unique: {len(comp_rows)} composites, {len(znf_names)} ZNFs ({n_znf} drawn)")

    # The report: MotifCompendium's summary table, by instances
    write_report(os.path.join(output_dir, "examples_unique.html"), mc_encode, databases, table, list(unique.index))
    tsv = os.path.join(output_dir, "examples_unique.tsv")
    table.drop(columns=["assay", "atlas", "head"]).sort_values("best_score").to_csv(tsv, sep="\t")
    logging.info(f"Saved {tsv}")


if __name__ == "__main__":
    main()
