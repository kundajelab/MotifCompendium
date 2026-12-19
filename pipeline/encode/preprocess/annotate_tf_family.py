#!/usr/bin/env python
"""TF family annotations of the TF atlas (BPNet) experiments: family, TFClass family, HumanTFs DNA-binding domain.

The script version of the tfatlas update_metadata.ipynb notebook (2025-11), which wrote these columns into the TF
atlas's raw/modisco_metadata.tsv (both heads); the ENCODE MotifCompendium runs' raw/modisco_metadata_tfatlas_*.tsv
carry them. Every value is a function of the experiment's target (column target):
  family               the target without 1-3 trailing digits, unless it contains (upper-cased) one of FAMILIES
                       (the last listed match wins); a target containing "MX" -> MAX
  TFClass_family_name  of the first --tfclass-tsv row (any organism, file order) whose 'Genus Name' or 'TF Name'
  TFClass_family_id    contains the target (case-insensitive, as a regular expression); none: the target without a
                       leading "TF", else without a leading "T". Name words joined with "-"
  HumanTF_DBD          --humantf-csv 'DBD' of the target's 'HGNC symbol' (the last row of a repeated symbol), ";"
                       removed, spaces as "-"
  check_path           with --paths (the run's modisco_paths.tsv: file, path; no header): the file's MoDISco H5
                       exists and is larger than 888 bytes
Existing columns keep their place (and are overwritten); new ones go last in the order above.

Usage:
  python annotate_tf_family.py --metadata <modisco_metadata.tsv> --tfclass-tsv <tfclass.tsv>
      --humantf-csv <DatabaseExtract_v_1.01.csv> [--paths <modisco_paths.tsv>] [--output <out.tsv>]
      [--compare <recorded.tsv> ...]
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

TARGET = "target"
COLUMNS = ("family", "TFClass_family_name", "TFClass_family_id", "HumanTF_DBD")
CHECK_PATH = "check_path"
MIN_H5_BYTES = 888  # a MoDISco H5 of this size or less holds no patterns
FAMILIES = (
    "ARNT", "BCL", "BHLH", "CEBP", "CREB", "ESRR", "FOS", "FOX", "GABP", "GFI", "HOX", "PHOX",
    "JUN", "KIAA", "MAF", "MAX", "NFAT", "NFI", "NFE", "NFY", "PAX", "POU", "PPAR", "REL",
    "ROR", "RXR", "SP", "TCF", "TSC22", "YY", "ZNF", "ZSCAN", "CTCF", "HNF", "MEF", "HNF4",
)


def strip_number(target):
    """The target without its trailing number (up to 3 digits), as the notebook."""
    if len(target) > 3 and target[-3:].isdigit():
        return target[:-3]
    if target[-2:].isdigit():
        return target[:-2]
    if target[-1:].isdigit():
        return target[:-1]
    return target


def family(targets):
    out = targets.map(strip_number)
    upper = targets.str.upper()
    for name in FAMILIES:
        out[upper.str.contains(name)] = name
    out[targets.str.contains("MX")] = "MAX"
    return out


def tfclass_match(target, tfclass_df):
    """(Family Name, Family ID) of the first TFClass row whose genus or TF name contains the target, else Nones."""
    def rows(t):
        return tfclass_df[tfclass_df["Genus Name"].str.contains(str(t), case=False, na=False)
                          | tfclass_df["TF Name"].str.contains(str(t), case=False, na=False)]
    matches = rows(target)
    if matches.empty and target.startswith("TF"):
        matches = rows(target[2:])
    elif matches.empty and target.startswith("T"):
        matches = rows(target[1:])
    if matches.empty:
        return None, None
    return matches.iloc[0]["Family Name"], matches.iloc[0]["Family ID"]


def annotate(metadata, tfclass_df, humantf_df, paths_df=None):
    out = metadata.copy()
    targets = out[TARGET]
    out["family"] = family(targets)
    matched = {t: tfclass_match(t, tfclass_df) for t in targets.unique()}
    out["TFClass_family_name"] = targets.map(lambda t: matched[t][0]).str.split().str.join("-")
    out["TFClass_family_id"] = targets.map(lambda t: matched[t][1])
    dbd = humantf_df.set_index("HGNC symbol")["DBD"].to_dict()
    out["HumanTF_DBD"] = targets.map(dbd).str.replace(";", "", regex=False).str.replace(" ", "-", regex=False)
    if paths_df is not None:
        ok = paths_df["path"].map(lambda p: os.path.exists(p) and os.path.getsize(p) > MIN_H5_BYTES)
        out[CHECK_PATH] = out["file"].map(dict(zip(paths_df["file"], ok)))
    return out


def compare(table, recorded_path, columns):
    """Number of differing values against a recorded table (rows by file, else ID), with examples."""
    recorded = pd.read_csv(recorded_path, sep="\t", dtype=str, keep_default_na=False)
    key = "file" if "file" in table.columns and "file" in recorded.columns else "ID"
    if set(table[key]) != set(recorded[key]) or not recorded[key].is_unique:
        print(f"{recorded_path}: other experiments ({key} values differ or repeat)", file=sys.stderr)
        return 1
    recorded = recorded.set_index(key).loc[table[key]]
    n_diff = 0
    for col in columns:
        if col not in recorded.columns:
            print(f"  {col}: not in {recorded_path}")
            continue
        this = table[col].map(lambda v: "" if pd.isna(v) else str(v)).to_numpy()
        diff = this != recorded[col].to_numpy()
        n_diff += int(diff.sum())
        examples = list(zip(table.loc[diff, TARGET].head(3), this[diff][:3], recorded.loc[diff, col].head(3)))
        print(f"  {col}: {diff.sum()} differ" + (f", e.g. (target, this, recorded) {examples}" if diff.any() else ""))
    print(f"{recorded_path}: {n_diff} differing values")
    return n_diff


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", type=Path, required=True, help="TSV with file, ID, target per experiment")
    parser.add_argument("--tfclass-tsv", type=Path, required=True, help="TFClass table (Genus Name, TF Name, ...)")
    parser.add_argument("--humantf-csv", type=Path, required=True, help="HumanTFs DatabaseExtract_v_1.01.csv")
    parser.add_argument("--paths", type=Path, help="modisco_paths.tsv (file, path; no header): adds check_path")
    parser.add_argument("--output", type=Path, help="annotated TSV (omit to only --compare)")
    parser.add_argument("--compare", type=Path, action="append", default=[],
                        help="recorded table; exit 1 if it differs")
    args = parser.parse_args()

    metadata = pd.read_csv(args.metadata, sep="\t", dtype=str, keep_default_na=False)
    tfclass_df = pd.read_csv(args.tfclass_tsv, sep="\t", dtype=str)
    humantf_df = pd.read_csv(args.humantf_csv, dtype=str)
    paths_df = None
    if args.paths:
        paths_df = pd.read_csv(args.paths, sep="\t", header=None, names=["file", "path"], dtype=str)
    table = annotate(metadata, tfclass_df, humantf_df, paths_df)
    columns = COLUMNS + ((CHECK_PATH,) if paths_df is not None else ())
    status = 0
    for recorded in args.compare:
        status |= compare(table, recorded, columns) > 0
    if args.output:
        table.to_csv(args.output, sep="\t", index=False)
        print(f"Wrote {args.output} ({len(table)} rows)")
    sys.exit(int(status))


if __name__ == "__main__":
    main()
