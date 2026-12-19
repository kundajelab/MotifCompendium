#!/usr/bin/env python3
"""Each motif database clustered once, as the ENCODE pipeline clusters its motifs (without its recursive Leiden): how
many motif patterns each collapses to.

Per reference (--references NAME=PATH ...; by default the five databases of the ENCODE analyses, and the five in one,
by their paths in --reference-dir, the motifcompendium/reference directory; relative paths are relative to it):
  cluster()           CPM Leiden at similarity 0.88 (seeds 100 and 200, iterated to convergence; largest clusters
                      first), then K-centroids reassignment (assignment threshold 0.1): pipeline_bpnet's main
                      clustering (pipeline/bpnet/configs.py ClusterArgs), one round, no recursion; on the whole
                      reference (no cluster_within; no weights: a reference has no seqlets), on its stored
                      similarities
  cluster_averages()  the cluster-level compendium, as the pipeline builds it (medoid-aligned averages;
                      aggregations: num_constituents; name, TF, family, source, HumanTF_DBD concatenated)
MotifCompendium: the one imported (next_version: the motifcompendium-gpu env). Logos IC-scaled (the references are
PFMs).

Outputs (--output-dir, e.g. <reference-dir>/clustering), per reference in <name>/:
  <name>_cluster.mc        the clusters (cluster-level compendium)
  <name>_cluster.html      their summary table (logos, constituents)
  <name>_cluster.meme      their motifs (probabilities: the references are PFMs)
  <name>_membership.tsv    each reference motif's cluster
  <name>_motif.mc          the reference with its cluster column (only with --save-motifs: it carries the reference's
                           pairwise similarity and alignment matrices)
and clustering_summary.tsv: per reference, its motifs, clusters, singletons, the largest cluster, the median size.

  python cluster_references.py --reference-dir <reference> \
      --output-dir <reference>/clustering [--use-gpu] [--references JASPAR=<path> ...]
"""
import argparse
import logging
import os
import time

import numpy as np
import pandas as pd

import MotifCompendium
import MotifCompendium.utils.analysis as utils_analysis
import MotifCompendium.utils.motif as utils_motif

REFERENCES = {  # the five databases of the ENCODE analyses (analysis/compare_motifs.py), and the five in one
    "JASPAR_2026_Core": "JASP/2026/JASP_HUMAN-CORE-2026_PFM.mc",
    "HOCOMOCO_V14_Core": "HOCO/V14/HOCO_HUMAN-CORE-V14_PFM.mc",
    "CISBP_V3": "CISBP/CISBP_V3_HUMAN_PFM.mc",
    "Codebook_Top20": "CDBK/CDBK_HUMAN-TOP20_PFM.mc",
    "CAPSELEX_Taipale2025": "CAP-SELEX/Taipale-CAPSLX-2025_PFM.mc",
    "All_five": "ENCODE/2026/ENCODE-JASP_HOCO_CISBP_CDBK_CAPSLX_PFM.mc",
}
# pipeline/bpnet/configs.py ClusterArgs (the main clustering)
SIM_THRESHOLD = 0.88
SEEDS = [100, 200]
N_ITERATIONS = -1  # to convergence
ASSIGNMENT_THRESHOLD = 0.1
CLUSTER_COL = "cluster"
AGGREGATE_CONCAT = ["name", "TF", "family", "source", "HumanTF_DBD"]


def cluster_reference(name: str, path: str, output_dir: str, save_motifs: bool) -> dict:
    start = time.time()
    logging.info(f"{name}: loading {path}")
    mc = MotifCompendium.load(path, safe=False)
    n = len(mc)
    mc.cluster(  # one algorithm after the other, each from the previous one's clustering
        algorithm=["cpm_leiden", "k_centroids"],
        similarity_threshold=SIM_THRESHOLD,
        save_name=CLUSTER_COL,
        largest_clusters_first=True,
        algorithm_kwargs=[
            {"n_iterations": N_ITERATIONS, "seeds": SEEDS},
            {"n_iterations": N_ITERATIONS, "assignment_threshold": ASSIGNMENT_THRESHOLD},
        ],
    )
    sizes = mc.metadata[CLUSTER_COL].value_counts()
    logging.info(f"{name}: {n} motifs -> {len(sizes)} clusters ({time.time() - start:.0f}s)")

    out_dir = os.path.join(output_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, name)
    mc.metadata[["name", CLUSTER_COL] + [c for c in ("TF", "family", "source") if c in mc.metadata.columns]].to_csv(
        f"{stem}_membership.tsv", sep="\t", index=False)
    if save_motifs:
        mc.save(f"{stem}_motif.mc")

    aggregations = [("name", "count", "num_constituents")] + [
        (c, "concat", f"{c}_constituents" if c == "name" else c) for c in AGGREGATE_CONCAT if c in mc.metadata.columns]
    mc_cluster = mc.cluster_averages(clustering=CLUSTER_COL, aggregations=aggregations, compute_quality_stats=False)
    mc_cluster.metadata["name"] = [f"{name}_cluster_{c}" for c in mc_cluster.metadata["source_cluster"]]
    mc_cluster.sort(by="num_constituents", ascending=False, inplace=True)
    mc_cluster.save(f"{stem}_cluster.mc")
    mc_cluster.metadata.to_csv(f"{stem}_cluster.tsv", sep="\t", index=False)
    columns = ["name", "num_constituents"] + [c for c in ("TF", "family", "HumanTF_DBD", "source", "name_constituents")
                                              if c in mc_cluster.metadata.columns]
    motifs_ic = utils_motif.ic_scale(mc_cluster.motifs)  # IC-scaled logos (summary_table_html draws them as given)
    mc_cluster.add_logos(motifs_ic, "logo (fwd)", trim=True)
    mc_cluster.add_logos(utils_motif.reverse_complement(motifs_ic), "logo (rev)", trim=True)
    mc_cluster.summary_table_html(f"{stem}_cluster.html", columns=columns, logo_trimming=True)
    utils_analysis.export_compendium_meme(mc=mc_cluster, save_loc=f"{stem}_cluster.meme", name_col="name",
                                          trim_importance=0, probabilities=True)
    logging.info(f"{name}: saved {out_dir} ({time.time() - start:.0f}s)")
    return {"reference": name, "path": path, "n_motifs": n, "n_clusters": len(sizes),
            "n_singletons": int((sizes == 1).sum()), "largest_cluster": int(sizes.max()),
            "median_cluster_size": float(np.median(sizes)), "motifs_per_cluster": n / len(sizes)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--references", nargs="+", metavar="NAME=PATH",
                        help=f"Default: {', '.join(REFERENCES)} (their paths in --reference-dir)")
    parser.add_argument("--reference-dir", required=True,
                        help="The references' directory (motifcompendium/reference): relative paths are in it")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--save-motifs", action="store_true", help="Also save each reference with its cluster column")
    parser.add_argument("--max-chunk", type=int, default=500)
    parser.add_argument("--max-cpus", type=int, default=16)
    parser.add_argument("--use-gpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    MotifCompendium.set_compute_options(max_chunk=args.max_chunk, max_cpus=args.max_cpus, use_gpu=args.use_gpu,
                                        ic_scale=True, fast_plotting=True)
    logging.info(f"MotifCompendium: {os.path.dirname(MotifCompendium.__file__)}")
    references = dict(r.split("=", 1) for r in args.references) if args.references else REFERENCES
    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, "clustering_summary.tsv")
    rows = []
    for name, path in references.items():
        rows.append(cluster_reference(name, path if os.path.isabs(path) else os.path.join(args.reference_dir, path),
                                      args.output_dir, args.save_motifs))
        pd.DataFrame(rows).to_csv(summary_path, sep="\t", index=False)  # after each, so a partial run keeps its rows
    logging.info(f"Saved {summary_path}")
    print(pd.DataFrame(rows)[["reference", "n_motifs", "n_clusters", "n_singletons", "largest_cluster",
                              "motifs_per_cluster"]].to_string(index=False))


if __name__ == "__main__":
    main()
