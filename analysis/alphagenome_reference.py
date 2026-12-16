#!/usr/bin/env python3
"""The AlphaGenome Atlas motifs (v1 metadata parquets) as MotifCompendium objects, for reuse as references.

Two steps, in two environments (no env has both pyarrow and MotifCompendium's PyTables):
  convert  (pyarrow: e.g. the alphagenome env; MotifCompendium not needed)
           --atlas-dir (the Atlas's metadata, MOTIFS_README.md):
             compendium_motifs.parquet  its compendium motif clusters (2,601)
             source_motifs.parquet      every per-track TF-MoDISco motif (443,253)
           -> --work-dir, per table: <table>_cwm.npz (motifs: the contribution weight matrices, each L x 4, A C G T,
              as the Atlas trims them, zero-padded at the end to the longest, 30, as utils.motif.pad_motif pads;
              lengths: each one's L) and <table>_metadata.tsv.gz (the table's other columns, as given, in its order,
              after name: compendium_motif_id, source_motif_id)
  build    (MotifCompendium: this v1point1 package, e.g. the motifcompendium-v1 env)
           --work-dir (convert's) -> --output-dir:
             AlphaGenome_MotifCompendium.mc  its compendium, built (MotifCompendium.build: the pairwise similarities
                                             and alignments of its 2,601 motifs); load(..., safe=True) validates it
             AlphaGenome_all.mc              every source motif, without the pairwise similarities among them
                                             (443,253^2: too many): similarity, alignment_rc and alignment_h are
                                             empty (0 x 0) arrays. Load it with load(..., safe=False); it can be
                                             compared with other sets (annotate_from_compendium, compute_similarities)
                                             but not subset, clustered or drawn as a heatmap
           Both: no images; the CWMs as given (signed; the Atlas negated the 41 unsigned clusters' and their source
           motifs' CWMs so their means are positive); metadata index 0..N-1 in the parquet's order. Files built
           with next_version are read by v1point1's load() through load_old() (the "V1.0.9 to next_version"
           layout), the empty matrices as saved.

  python alphagenome_reference.py convert --atlas-dir <alphagenome>/motifcompendium/v1 --work-dir <tmp>
  PYTHONPATH=<this repository>/src python alphagenome_reference.py build --work-dir <tmp> \\
      --output-dir <motifcompendium>/reference/AlphaGenome [--use-gpu]
"""
import argparse
import logging
import os

import numpy as np
import pandas as pd

TABLES = {  # table: (its name column, the output .mc, with the pairwise similarities)
    "compendium_motifs": ("compendium_motif_id", "AlphaGenome_MotifCompendium.mc", True),
    "source_motifs": ("source_motif_id", "AlphaGenome_all.mc", False),
}
MATRIX = "contribution_weight_matrix"
MATRICES = ("position_frequency_matrix", "contribution_weight_matrix")


# convert (pyarrow)

def unwrap(column) -> tuple:
    """A BigQuery-struct-wrapped list<list<double>> column (struct<list: list<struct<element: struct<list:
    list<struct<element: double>>>>>>) as (values, per-motif lengths): values (sum of lengths x 4)."""
    arr = column.combine_chunks()
    rows = arr.field("list")  # list<struct<element: struct<list: list<struct<element: double>>>>>: one per motif
    lengths = np.diff(rows.offsets.to_numpy())
    positions = rows.values.field("element").field("list")  # one per position: list<struct<element: double>>
    if not (np.diff(positions.offsets.to_numpy()) == 4).all():
        raise ValueError("a position without 4 values (A, C, G, T)")
    values = positions.values.field("element").to_numpy(zero_copy_only=False).reshape(-1, 4)
    return values, lengths


def stack(values: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """(N, max length, 4): each motif's positions, zero-padded at the end."""
    out = np.zeros((len(lengths), int(lengths.max()), 4))
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    for i, (s, n) in enumerate(zip(starts, lengths)):
        out[i, :n] = values[s:s + n]
    return out


def convert_table(path: str, name_col: str, out_stem: str) -> None:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    values, lengths = unwrap(table.column(MATRIX))
    motifs = stack(values, lengths)
    metadata = table.drop_columns([c for c in MATRICES if c in table.column_names]).to_pandas()
    metadata.insert(0, "name", metadata[name_col].astype(str))
    if metadata["name"].duplicated().any():
        raise ValueError(f"{path}: {name_col} not unique")
    np.savez(f"{out_stem}_cwm.npz", motifs=motifs, lengths=lengths)
    metadata.to_csv(f"{out_stem}_metadata.tsv.gz", sep="\t", index=False)
    logging.info(f"{os.path.basename(path)}: {len(metadata)} motifs, length {lengths.min()}-{lengths.max()} "
                 f"(padded to {motifs.shape[1]}) -> {out_stem}_cwm.npz, _metadata.tsv.gz")


def convert(args: argparse.Namespace) -> None:
    os.makedirs(args.work_dir, exist_ok=True)
    for table, (name_col, _, _) in TABLES.items():
        convert_table(os.path.join(args.atlas_dir, f"{table}.parquet"), name_col,
                      os.path.join(args.work_dir, table))


# build (MotifCompendium)

def read_table(stem: str) -> tuple:
    motifs = np.load(f"{stem}_cwm.npz")["motifs"]
    metadata = pd.read_csv(f"{stem}_metadata.tsv.gz", sep="\t", low_memory=False)
    if len(metadata) != len(motifs):
        raise ValueError(f"{stem}: {len(motifs)} motifs, {len(metadata)} metadata rows")
    return motifs, metadata


def without_similarity(motifs: np.ndarray, metadata: pd.DataFrame):
    """A MotifCompendium of motifs without their pairwise similarities: empty (0 x 0) matrices in their place."""
    import MotifCompendium

    return MotifCompendium.MotifCompendium(
        motifs, np.zeros((0, 0), dtype=np.single), np.zeros((0, 0), dtype=np.bool_),
        np.zeros((0, 0), dtype=np.short), metadata, pd.DataFrame(index=pd.RangeIndex(len(metadata))), safe=False)


def build(args: argparse.Namespace) -> None:
    import MotifCompendium
    import MotifCompendium.utils.motif as utils_motif

    MotifCompendium.set_compute_options(max_chunk=args.max_chunk, max_cpus=args.max_cpus, use_gpu=args.use_gpu)
    os.makedirs(args.output_dir, exist_ok=True)
    for table, (_, out_name, with_similarity) in TABLES.items():
        motifs, metadata = read_table(os.path.join(args.work_dir, table))
        utils_motif.validate_motif_stack_standard(motifs)
        out = os.path.join(args.output_dir, out_name)
        if with_similarity:
            mc = MotifCompendium.build(motifs, metadata, safe=True)
        else:
            mc = without_similarity(motifs, metadata)
        mc.save(out)
        check = MotifCompendium.load(out, safe=with_similarity)  # read back: the same motifs and metadata
        if not (np.array_equal(check.motifs, motifs) and check.metadata.equals(mc.metadata)):
            raise ValueError(f"{out}: not read back as saved")
        logging.info(f"{table}: {len(mc)} motifs ({motifs.shape[1]} bp), "
                     f"{'with' if with_similarity else 'without'} pairwise similarities -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("convert", help="The parquets as motif stacks (pyarrow)")
    p.add_argument("--atlas-dir", required=True, help="The AlphaGenome Atlas metadata (v1 parquets)")
    p.add_argument("--work-dir", required=True, help="Where to write the motif stacks")
    p = steps.add_parser("build", help="The motif stacks as MotifCompendium objects (MotifCompendium)")
    p.add_argument("--work-dir", required=True, help="convert's --work-dir")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--max-chunk", type=int, default=1000)
    p.add_argument("--max-cpus", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    {"convert": convert, "build": build}[args.step](args)


if __name__ == "__main__":
    main()
