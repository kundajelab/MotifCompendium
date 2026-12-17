#!/usr/bin/env python
"""Curated tissue / organ and ENCODE slims of the ChromBPNet atlas (DNase / ATAC) experiments.

The script version of the chromatlas annotate_celltype.ipynb notebook (2025-10): it gives the ENCODE MotifCompendium
runs' raw/modisco_metadata_chromatlas_{counts,profile}.tsv byte for byte (with --sanitize-commas), and the chromatlas
runs' raw/modisco_metadata.tsv (v8, v19: no option; v20: --biosample-from-ontology --sanitize-commas biosample), but
for the name of the tissue column: "tissue", which the notebook and those tables (before 2026-12-17) call "celltype".
Input tables with the legacy name are read as "tissue".

Steps (notebook cells in brackets):
  1. Keyword map [3-6] (`keywords`): organ.tsv (one row per organ; its keywords in the columns tissue, tissue.1, ...,
     or the legacy celltype, celltype.1, ...) as (organ, tissue) rows, sorted by organ with pandas' default sort,
     duplicates dropped. That sort is quicksort, which is not stable: it alone decides the order of an organ's
     keywords, and so which keyword matches first (e.g. "t-cell" vs "t-helper"). Store its output (organ_final_v6.tsv
     for the runs above; built with pandas 2.3.1, numpy 2.2.6) and pass that file to `annotate`; `keywords` on an
     existing file checks that it is unchanged (a legacy organ, celltype header counts as organ, tissue).
  2. Slims [10]: the experiment's ENCODE cell / organ / developmental / system slims (--slims-tsv: columns experiment,
     cell_slims, organ_slims, developmental_slims, system_slims as Python list strings, term_name), joined with ",",
     spaces as "-"; biosample_name from --biosample-tsv (columns experiment, biosample_name).
  3. tissue [11, 14]: the first keyword, in map order, contained in the lower-cased biosample, else the biosample;
     organ: that keyword's organ, else the biosample.
  4. --sanitize-commas: a "," inside biosample / tissue / organ replaced as the atlas pipelines do
     (r"\\s*,[\\s-]*" -> "-", e.g. "Jurkat,-Clone-E6-1" -> "Jurkat-Clone-E6-1"); "--sanitize-commas biosample": in
     biosample only, after annotation (the chromatlas v20 table: its pipeline sanitized that column when loading it).

biosample is read from --metadata (the run manifest's names). Without a biosample column, or with
--biosample-from-ontology, it is the ENCODE term name with spaces as "-", except BIOSAMPLE_OVERRIDES (the chromatlas
manifest's two hand edits).

annotate_biosamples.py (this directory) starts from these values and completes every atlas experiment's annotation.

Usage:
  python annotate_tissue.py keywords --organ-tsv <organ.tsv> --output <organ_final.tsv>
  python annotate_tissue.py annotate --metadata <table.tsv> --organ-map <organ_final.tsv> --slims-tsv <tsv>
      --biosample-tsv <tsv> [--output <out.tsv>] [--sanitize-commas [all|biosample]] [--biosample-from-ontology]
      [--compare <recorded.tsv> ...]
"""

import argparse
import ast
import re
import sys
from pathlib import Path

import pandas as pd

SLIMS = ("cell_slims", "organ_slims", "developmental_slims", "system_slims")
TISSUE = "tissue"
LEGACY_TISSUE = "celltype"  # the tissue column's name in the notebook's tables and the runs before 2026-12-17
ANNOTATION_COLS = SLIMS + ("biosample_name", TISSUE, "organ")
SANITIZED_COLS = ("biosample", TISSUE, "organ")
COMMA = r"\s*,[\s-]*"  # the atlas pipelines' rule for "," in single-valued annotations

# The chromatlas manifest's biosample names that are not the term name with spaces as "-".
BIOSAMPLE_OVERRIDES = {
    "ENCSR000EPS": "NT2_D1",               # term "NT2/D1": no "/" in a name used in paths
    "ENCSR842VTJ": "CD8-positive-T-cell",  # term "CD8-positive, alpha-beta T cell"
}


def with_tissue(df):
    """The table with its legacy tissue column(s) ("celltype", "celltype.1", ...) named "tissue", "tissue.1", ..."""
    if TISSUE in df.columns or LEGACY_TISSUE not in df.columns:
        return df
    return df.rename(columns=lambda c: TISSUE + c[len(LEGACY_TISSUE):] if re.fullmatch(r"celltype(\.\d+)?", c) else c)


def build_keywords(organ_tsv):
    """The notebook's organ_final table: (organ, tissue keyword) rows in matching order."""
    organ_df = with_tissue(pd.read_csv(organ_tsv, sep="\t", header=0))
    keywords = organ_df[["organ", TISSUE]]
    for i in range(1, len(organ_df.columns) - 1):
        sub = organ_df[["organ", f"{TISSUE}.{i}"]].dropna().reset_index(drop=True)
        keywords = pd.concat([keywords, sub.rename(columns={f"{TISSUE}.{i}": TISSUE})], axis=0, ignore_index=True)
    keywords = keywords.sort_values(by=["organ"])  # default kind (quicksort), as the notebook; not stable
    return keywords.drop_duplicates(subset=["organ", TISSUE], keep="first").reset_index(drop=True)


def read_keywords(path):
    """A stored keyword order (organ_final table: organ, tissue; or the legacy organ, celltype)."""
    return with_tissue(pd.read_csv(path, sep="\t", header=0))


def keyword_map(keywords):
    """An organ_final table as the notebook reads it: (keywords in matching order, keyword -> organ; last row wins)."""
    return keywords[TISSUE].unique().tolist(), keywords.set_index(TISSUE)["organ"].to_dict()


def first_keyword(text, order):
    """The first keyword (in matching order) contained in the lower-cased text, else None."""
    text = text.lower()
    return next((k for k in order if k in text), None)


def chromatlas_name(term_name):
    """An ENCODE term's chromatlas biosample name: spaces as "-", then "," as the atlas pipelines replace it."""
    return re.sub(COMMA, "-", term_name.replace(" ", "-"))


def keyword_annotation(biosamples, keywords):
    """tissue, organ: the first keyword contained in the lower-cased biosample, else the biosample."""
    order, organ_of = keyword_map(keywords)
    tissue = biosamples.apply(first_keyword, order=order)
    return tissue.fillna(biosamples), tissue.map(organ_of).fillna(biosamples)


def annotate(metadata, keywords, slims_df, biosample_df, sanitize_commas=None, from_ontology=False):
    """metadata (ID, and biosample unless from_ontology) with the slims, biosample_name, tissue and organ."""
    metadata = with_tissue(metadata)
    ids = set(metadata["ID"])
    missing = sorted(ids - set(slims_df["experiment"]) | ids - set(biosample_df["experiment"]))
    if missing:
        raise ValueError(f"{len(missing)} experiment(s) not in the ENCODE exports (export them again): {missing[:5]}")
    slims_by_id = slims_df.set_index("experiment")
    out = metadata.copy()
    if from_ontology or "biosample" not in out.columns:
        term = out["ID"].map(slims_by_id["term_name"]).str.replace(" ", "-")
        out["biosample"] = out["ID"].map(BIOSAMPLE_OVERRIDES).fillna(term)
    for col in SLIMS:
        joined = out["ID"].map(lambda x, c=col: ",".join(ast.literal_eval(slims_by_id.at[x, c])))
        out[col] = joined.str.replace(" ", "-")
    out["biosample_name"] = out["ID"].map(biosample_df.set_index("experiment")["biosample_name"])
    out[TISSUE], out["organ"] = keyword_annotation(out["biosample"], keywords)
    if sanitize_commas:
        for col in SANITIZED_COLS if sanitize_commas == "all" else ("biosample",):
            out[col] = out[col].str.replace(COMMA, "-", regex=True)
    # Columns already in the table keep their place; new ones go last, in the notebook's order.
    return out[list(metadata.columns) + [c for c in ("biosample",) + ANNOTATION_COLS if c not in metadata.columns]]


def compare(table, recorded_path):
    """Number of differing annotation values against a recorded table (by file, else ID), with examples."""
    recorded = with_tissue(pd.read_csv(recorded_path, sep="\t", dtype=str, keep_default_na=False))
    key = "file" if "file" in table.columns and "file" in recorded.columns else "ID"
    if set(table[key]) != set(recorded[key]) or not recorded[key].is_unique:
        print(f"{recorded_path}: other experiments ({key} values differ or repeat)", file=sys.stderr)
        return 1
    recorded = recorded.set_index(key).loc[table[key]]
    n_diff = 0
    for col in ("biosample",) + ANNOTATION_COLS:
        if col not in recorded.columns:
            print(f"  {col}: not in {recorded_path}")
            continue
        diff = table[col].fillna("").to_numpy() != recorded[col].to_numpy()
        n_diff += int(diff.sum())
        examples = list(zip(table.loc[diff, col].head(3), recorded.loc[diff, col].head(3)))
        print(f"  {col}: {diff.sum()} differ" + (f", e.g. (this, recorded) {examples}" if diff.any() else ""))
    print(f"{recorded_path}: {n_diff} differing values")
    return n_diff


def cmd_keywords(args):
    keywords = build_keywords(args.organ_tsv)
    if args.output.exists():
        stored = read_keywords(args.output)
        if not stored.equals(keywords):
            print(f"Error: {args.output} differs from the order rebuilt from {args.organ_tsv}; not overwritten",
                  file=sys.stderr)
            return 1
        print(f"{args.output}: unchanged ({len(keywords)} keywords, {keywords.organ.nunique()} organs)")
        return 0
    keywords.to_csv(args.output, sep="\t", index=False, header=True)
    print(f"Wrote {args.output} ({len(keywords)} keywords, {keywords.organ.nunique()} organs)")
    return 0


def cmd_annotate(args):
    keywords = read_keywords(args.organ_map)
    slims_df = pd.read_csv(args.slims_tsv, sep="\t", header=0)
    biosample_df = pd.read_csv(args.biosample_tsv, sep="\t", header=0)
    metadata = pd.read_csv(args.metadata, sep="\t", dtype=str, keep_default_na=False)
    table = annotate(metadata, keywords, slims_df, biosample_df, args.sanitize_commas, args.biosample_from_ontology)
    status = 0
    for recorded in args.compare:
        status |= compare(table, recorded) > 0
    if args.output:
        table.to_csv(args.output, sep="\t", index=False, header=True)
        print(f"Wrote {args.output} ({len(table)} rows)")
    return int(status)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("keywords", help="the keyword order from organ.tsv (written, or checked against a stored one)")
    p.add_argument("--organ-tsv", type=Path, required=True,
                   help="organ.tsv: organ, tissue, tissue.1, ... (or celltype, ...)")
    p.add_argument("--output", type=Path, required=True, help="organ_final.tsv (checked if it exists)")
    p.set_defaults(func=cmd_keywords)
    p = sub.add_parser("annotate", help="add slims, biosample_name, tissue and organ to a metadata table")
    p.add_argument("--metadata", type=Path, required=True, help="TSV with ID (and biosample) per row")
    p.add_argument("--organ-map", type=Path, required=True, help="keyword order (`keywords` output)")
    p.add_argument("--slims-tsv", type=Path, required=True, help="ENCODE biosample-ontology export, per experiment")
    p.add_argument("--biosample-tsv", type=Path, required=True, help="ENCODE biosample export, per experiment")
    p.add_argument("--output", type=Path, help="annotated TSV (omit to only --compare)")
    p.add_argument("--sanitize-commas", nargs="?", const="all", choices=("all", "biosample"),
                   help="all: biosample, tissue, organ (the ENCODE run tables); biosample: only it (chromatlas v20)")
    p.add_argument("--biosample-from-ontology", action="store_true", help="biosample from the ENCODE term name")
    p.add_argument("--compare", type=Path, action="append", default=[], help="recorded table; exit 1 if it differs")
    p.set_defaults(func=cmd_annotate)
    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
