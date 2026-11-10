import os
import sys
import time
import argparse
import logging
import concurrent.futures
import json
import h5py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import MotifCompendium
import MotifCompendium.utils.config as utils_config
import MotifCompendium.analysis.annotation as annotation
import MotifCompendium.analysis.evaluation as evaluation
import MotifCompendium.analysis.filtering as filtering
import MotifCompendium.utils.clustering as utils_clustering
import MotifCompendium.utils.loader as utils_loader
import MotifCompendium.utils.motif as utils_motif
import MotifCompendium.utils.plotting as utils_plotting
import MotifCompendium.utils.similarity as utils_similarity
import MotifCompendium.utils.visualization as utils_visualization

import configs


def setup_parser():
    parser = argparse.ArgumentParser(description="Run a MotifCompendium pipeline: Basic.")

    parser.add_argument("-im", "--input-mc", type=str, default=None, help="Path to the input MotifCompendium object.")
    parser.add_argument("-io", "--input-old-mc", type=str, default=None, help="Path to the input old MotifCompendium object.")
    parser.add_argument("-ih", "--input-modisco-h5s", nargs="+", type=str, default=None, help="Path(s) to the input TF-MoDISco (lite) H5 file(s).")
    parser.add_argument("-sh", "--input-subpatterns", action="store_true", help="Use subpatterns (instead of main patterns) when loading input TF-MoDISco (lite) H5 file(s).")
    parser.add_argument("-ip", "--input-pfms", nargs="+", type=str, default=None, help="Path(s) to the input motif PFM files, in PFM or MEME format.")
    parser.add_argument("-in", "--input-names", nargs="+", type=str, default=None, help="Nickname(s) of the input file(s): TF-MoDISco (lite) H5, PFMs, MEME.")

    parser.add_argument("-o", "--output-dir", type=str, required=True, help="Path to the output directory.")
    parser.add_argument("--save-clustered", action="store_true", help="Also save the motifs with their cluster assignments: mc/motifcompendium_clustered.mc. (Default: not saved; the assignments are in export/motifcompendium_metadata.tsv)")
    parser.add_argument("--save-labeled", action="store_true", help="Also save the labeled motifs, clusters, meta-clusters, sub-clusters before filtering: mc/motifcompendium_*labeled.mc. (Default: not saved)")
    parser.add_argument("-m", "--metadata", type=str, default=None, help="Path to the metadata file, per input file or motif: CSV, TSV format.")
    parser.add_argument("--finemo-paths", type=str, default=None, help="Path to the FiNeMo paths file (TSV, no header: input name, FiNeMo hits file), for the number of hits per motif (counted in the hits file) and its filter (7_minhits). If not provided, the filter is skipped.")
    parser.add_argument("-r", "--reference", type=str, default=None, help="Path to the main reference motif file: MotifCompendium object, or PFM, MEME .txt format.")
    parser.add_argument("--add-reference", nargs="+", type=str, default=None, help="Path(s) to additional reference motif files for final labeling: MotifCompendium object, or PFM, MEME .txt format.")
    parser.add_argument("--modisco-region-width", type=int, default=400, help="Width of region used during TF-Modisco run. (Default: 400 bp)")
    
    parser.add_argument("--no-filter", action="store_false", dest="filter", help="Do not apply ANY filters to motifs, clusters, meta-clusters, sub-clusters. This will override all other filter options.")
    parser.add_argument("--strict-filter", action="store_true", help="Apply a strict filter, that does not add back motifs even when matched with a database.")

    parser.add_argument("--sim-scan", nargs="+", type=float, default=None, help="List of similarity thresholds to scan during clustering.")
    parser.add_argument("--sim-threshold", type=float, default=0.88, help="Similarity threshold to apply during clustering.")
    parser.add_argument("--sim-threshold-meta", type=float, default=None, help="Similarity threshold to apply during clustering ON TOP of clusters, to create meta-clusters (meta-cluster > cluster). If not provided, will not create meta-clusters.")
    parser.add_argument("--sim-threshold-sub", type=float, default=None, help="Similarity threshold to apply during clustering WITHIN clusters, to create sub-clusters (sub-cluster < cluster) If not provided, will not create sub-clusters.")
    parser.add_argument("--sim-threshold-force", type=float, default=None, help="Maximum similarity ensured between clusters, meta-clusters, sub-clusters, by recursive connected components clustering. If not provided, will not enforce minimum similarity.")
    parser.add_argument("--sim-threshold-clean", type=float, default=None, help="Mimimum increase in similarity to change clustering assignment during cleanup using K-means.")
    parser.add_argument("--cluster-on", type=str, default=None, help="Prior categorization to cluster on, provided as a column in the metadata. If not provided, will cluster each motif individually. CANNOT have cluster-on and cluster-within at the same time.")
    parser.add_argument("--cluster-within", type=str, default=None, help="Prior categorization to cluster within, provided as a column in the metadata. If not provided, will cluster each motif individually. CANNOT have cluster-on and cluster-within at the same time.")
    parser.add_argument("--cluster-recursive", action="store_true", help="Recursively cluster meta-clusters, and sub-clusters.")
    parser.add_argument("--quality", action="store_true", help="Generate quality metrics and plots to check clustering quality.")
    
    parser.add_argument("--html-motif-collection", action="store_true", help="Generate HTML collection of motif constituents per cluster.")
    parser.add_argument("--html-motif-table", action="store_true", help="Generate HTML summary table of individual motifs.")
    parser.add_argument("--html-motif-removed", action="store_true", help="Generate HTML summary table of removed motifs.")
    parser.add_argument("--html-cluster-table", action="store_true", help="Generate HTML summary table of clusters, meta-clusters, sub-clusters.")
    parser.add_argument("--html-cluster-removed", action="store_true", help="Generate HTML summary table of removed clusters, meta-clusters, sub-clusters.")
    parser.add_argument("--html-max-rows", type=int, default=None, help="Maximum number of rows to display in HTML tables.")
    parser.add_argument("--logo-trimming", type=bool_or_float, default=True, help="Trim flanks of logo images: True: Standard trimming; False: No trimming; [0, 1]: Trim flanks with contribution less than <logo-trimming> * max contribution.")
    parser.add_argument("--fast-plot", action="store_true", help="Reduce the resolution of logo images for faster plotting.")

    parser.add_argument("-g", "--use-gpu", action="store_true", help="Use GPU for processing.")
    parser.add_argument("-cp", "--max-cpus", type=int, default=1, help="Maximum number of CPUs to use.")
    parser.add_argument("-ch", "--max-chunk", type=int, default=1000, help="Maximum number of motifs to process at a time. Set to -1 to use no chunking.")
    parser.add_argument("--var-chunk", action="store_true", help="Starting from max_chunk, dynamically reduce chunk size, based on available CPU/GPU memory.")
    parser.add_argument("--unsafe", action="store_false", dest="safe", help="Do not check the validity of the MotifCompendium objects.")
    parser.add_argument("--no-ic", action="store_false", dest="ic", help="Do not scale motifs by information content.")
    parser.add_argument("-t", "--time", action="store_true", help="Print time taken for each step.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print verbose output.")

    return parser.parse_args()


#### DEFAULT OPTIONS ------------------------------------------------------------
def set_default_options():
    global OutputPaths
    global MetadataCols
    global MotifMatchArgs
    global ClusterArgs
    global VisualizeArgs
    global MotifFilterArgs
    global MotifFilterArgs

    OutputPaths = configs.OutputPaths()
    MetadataCols = configs.MetadataCols()
    MotifMatchArgs = configs.MotifMatchArgs()
    ClusterArgs = configs.ClusterArgs()
    VisualizeArgs = configs.VisualizeArgs()
    MotifFilterArgs = configs.MotifFilterArgs()


#### FUNCTIONS -------------------------------------------------------------------
def bool_or_float(value: str):
    """Parse a CLI argument as either bool or float."""
    if isinstance(value, bool) or isinstance(value, float):
        return value

    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "t", "yes", "y", "1"}:
            return True
        if v in {"false", "f", "no", "n", "0"}:
            return False
        try:
            return float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"Invalid value for bool_or_float: {value}")

    raise argparse.ArgumentTypeError(f"Unexpected type {type(value)} for bool_or_float")


def build_inputs_dict(input_list: list, name_list: list | None) -> dict:
    """
    Build a dictionary of input files.
    
    Args:
        input_list (list): List of input files: TF-Modisco H5, PFM, MEME.
        name_list (list | None): List of names for the input files. If None, use the base name of the input files.

    Returns:
        dict: Dictionary of input files: key: name, value: path.
    """
    if name_list is None:
        name_list = [os.path.basename(h5) for h5 in input_list]
    inputs_dict = dict(zip(name_list, input_list))
    return inputs_dict

def label_motifs(
    mc: MotifCompendium,
    reference: str,
    label_col: str,
    max_submotifs: int,
    min_score: float,
    save_images: bool,
    args: argparse.Namespace,
) -> None:
    """
    Label motifs in the MotifCompendium object based on a reference file.
    
    Args:
        mc (MotifCompendium): The MotifCompendium object.
        reference (str): Path to the reference file.
        label_col (str): Column name to save the labels.
        args (argparse.Namespace): The command line arguments.
        
    Returns:
        None
    """
    # Match reference motifs
    if reference.endswith(".mc"):
        ref_mc = MotifCompendium.load(reference, safe=args.safe)
        annotation.annotate_from_compendium(
            mc,
            ref_mc,
            reference_label_col="name",
            save_col_prefix=label_col,
            method="per_round",
            min_match_similarity=min_score,
            max_composite_size=max_submotifs,
            label_unsigned=True,
            save_images=save_images,
            logo_plotting_kws={"ic_scale": False, "trim": args.logo_trimming},
        )

    elif reference.endswith("pfm.txt") or reference.endswith("pfm") or reference.endswith("meme.txt") or reference.endswith(".meme"):
        annotation.annotate_from_pfm_file(
            mc,
            pfm_file=reference,
            save_col_prefix=label_col,
            method="per_round",
            min_match_similarity=min_score,
            max_composite_size=max_submotifs,
            label_unsigned=True,
            save_images=save_images,
            logo_plotting_kws={"ic_scale": False, "trim": args.logo_trimming},
        )

    else:
        logging.error("Reference file must be a MotifCompendium object or PFM, MEME .txt file.")
        raise ValueError(
            "Reference file must be a MotifCompendium object or PFM, MEME .txt file."
        )


def filter_motifs(
    mc: MotifCompendium,
    MotifFilterArgs: configs.MotifFilterArgs,
    filter_flag_col: str,
    args: argparse.Namespace,
) -> None:
    """
    Apply motif filters to the MotifCompendium object.
    
    Args:
        mc (MotifCompendium): The MotifCompendium object.
        MotifFilterArgs (configs.MotifFilterArgs): The filter arguments.
        filter_flag_col (str): The column name to use for the filter flag.
        args (argparse.Namespace): The command line arguments.
        
    Returns:
        None
    """
    # Filter #1: Calculate filter metrics
    if args.verbose:
        logging.info(f"Calculating filter metrics:\n"
                f"  {MotifFilterArgs.motif_metrics}\n"
        )
    if args.time:
        start_time = time.time()
    filtering.calculate_filters(
        mc=mc,
        metric_list=MotifFilterArgs.motif_metrics,
        ic_scale=False,
    )
    if args.time:
        logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    # Filter #2: Apply filters as flag
    if args.verbose:
        logging.info(f"Applying filters as flag:\n"
                f"  {MotifFilterArgs.motif_filters}\n"
        )
    if args.time:
        start_time = time.time()
    for filter_args in MotifFilterArgs.motif_filters:
        if filter_args.apply_motif:
            apply_filter_threshold(
                mc=mc,
                flag_col=filter_flag_col,
                metric=filter_args.metric,
                operation=filter_args.operation,
                threshold=filter_args.threshold,
                override=filter_args.override,
            )
    if args.verbose:
        logging.info(f"Total number of motifs flagged: {len(mc[mc[filter_flag_col]])}")
    if args.time:
        logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    # Filter #3: Override flag: Good matches
    if args.reference:
        if args.verbose:
            logging.info(
                f"Overriding flags for matches above threshold:\n"
                f'Threshold {i}: {MotifFilterArgs.override_filters[i].threshold}\n' for i in enumerate(MotifFilterArgs.override_filters)
            )
        if args.time:
            start_time = time.time()
        for override_filter_args in MotifFilterArgs.override_filters:
            if override_filter_args.apply_motif:
                apply_filter_threshold(
                    mc=mc,
                    flag_col=filter_flag_col,
                    metric=override_filter_args.metric,
                    operation=override_filter_args.operation,
                    threshold=override_filter_args.threshold,
                    override=override_filter_args.override,
                )
        if args.verbose:
            logging.info(f"Total number of motifs flagged: {len(mc[mc[filter_flag_col]])}")
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    # # Filter #4: Override flag: First motif
    # if args.first_posmotif:
    #     if args.verbose:
    #         logging.info(f"Overriding flags for first positive motif...")
    #     mc[filter_flag_col] = (mc[filter_flag_col] & 
    #         ((~mc["name"].str.contains("pattern_0")) |
    #          (mc["posneg"] != "pos")))
    # if args.verbose:
    #     logging.info(f"Total number of first positive motifs: {len(mc[mc['name'].str.contains('pattern_0') & (mc['posneg'] == 'pos')])}")

    # Filter #5: Apply strict filters
    if args.strict_filter:
        if args.verbose:
            logging.info(
                f"Applying strict filters:\n"
                f"  {MotifFilterArgs.strict_filters}"
            )
        if args.time:
            start_time = time.time()
        for strict_filter_args in MotifFilterArgs.strict_filters:
            if strict_filter_args.apply_motif:
                apply_filter_threshold(
                    mc=mc,
                    flag_col=filter_flag_col,
                    metric=strict_filter_args.metric,
                    operation=strict_filter_args.operation,
                    threshold=strict_filter_args.threshold,
                    override=strict_filter_args.override,
                )
        if args.verbose:
            logging.info(f"Total number of motifs flagged: {len(mc[mc[filter_flag_col]])}")
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    # # Filter #6: Select first positive motif only
    # if args.first_posmotif_only:
    #     if args.verbose:
    #         logging.info(f"Selecting first positive motif only...")
    #     if args.time:
    #         start_time = time.time()
    #     mc[filter_flag_col] = True
    #     mc[filter_flag_col] = (mc[filter_flag_col] & 
    #         ((~mc["name"].str.contains("pattern_0")) |
    #          (mc["posneg"] != "pos")))
    #     if args.verbose:
    #         logging.info(f"Total number of first positive motifs: {len(mc[mc['name'].str.contains('pattern_0') & (mc['posneg'] == 'pos')])}")
    #     if args.time:
    #         logging.info(f"Time taken: {time.time() - start_time:.2f}s")


def filter_clusters(
    mc: MotifCompendium,
    MotifFilterArgs: configs.MotifFilterArgs,
    filter_flag_col: str,
    args: argparse.Namespace,
) -> None:
    """
    Apply cluster filters to the MotifCompendium object.

    Args:
        mc (MotifCompendium): The MotifCompendium object.
        MotifFilterArgs (configs.MotifFilterArgs): The filter arguments.
        filter_flag_col (str): The column name to use for the filter flag.
        args (argparse.Namespace): The command line arguments.

    Returns:
        None
    """
    # Filter #1: Calculate and flag filters
    if args.verbose:
        logging.info(f"Calculating filter metrics:\n"
            f"  {MotifFilterArgs.motif_metrics}"
        )
    if args.time:
        start_time = time.time()
    filtering.calculate_filters(
        mc=mc,
        metric_list=MotifFilterArgs.motif_metrics,
        ic_scale=False,
    )
    if args.time:
        logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    if args.verbose:
        logging.info(f"Applying filters as flag:\n"
            f"  {MotifFilterArgs.motif_filters}"
        )
    if args.time:
        start_time = time.time()
    for filter_args in MotifFilterArgs.motif_filters:
        if filter_args.apply_cluster:
            apply_filter_threshold(
                mc=mc,
                flag_col=filter_flag_col,
                metric=filter_args.metric,
                operation=filter_args.operation,
                threshold=filter_args.threshold,
                override=filter_args.override,
            )
    if args.verbose:
        logging.info(f"Number of flagged motifs: {len(mc[mc[filter_flag_col]])}")
    if args.time:
        logging.info(f"Time taken: {time.time() - start_time:.2f}s")


    # # Filter #2: Flag singleton clusters
    # if args.rm_singletons:
    #     if args.verbose:
    #         logging.info(f"Flagging singleton clusters...")
    #     if args.time:
    #         start_time = time.time()
    #     mc[filter_flag_col] = mc["num_motifs"] == 1
    #     if args.verbose:
    #         logging.info(f"Number of singleton clusters: {len(mc[mc['num_motifs'] == 1])}")
    #     if args.time:
    #         logging.info(f"Time taken: {time.time() - start_time:.2f}s")


    # Filter #3: Override flags, for good matches
    if args.reference:
        if args.verbose:
            logging.info(
                f"Overriding flags for matches above threshold:\n"
                f'Threshold {i}: {MotifFilterArgs.override_filters[i].threshold}\n' for i in enumerate(MotifFilterArgs.override_filters)
            )
        if args.time:
            start_time = time.time()
        for override_filter_args in MotifFilterArgs.override_filters:
            if override_filter_args.apply_cluster:
                apply_filter_threshold(
                    mc=mc,
                    flag_col=filter_flag_col,
                    metric=override_filter_args.metric,
                    operation=override_filter_args.operation,
                    threshold=override_filter_args.threshold,
                    override=override_filter_args.override,
                )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    # Filter #4: Apply strict filters
    if args.strict_filter:
        if args.verbose:
            logging.info(
                f"Applying strict filters:\n"
                f"  {MotifFilterArgs.strict_filters}"
            )
        if args.time:
            start_time = time.time()
        for strict_filter_args in MotifFilterArgs.strict_filters:
            if strict_filter_args.apply_cluster:
                apply_filter_threshold(
                    mc=mc,
                    flag_col=filter_flag_col,
                    metric=strict_filter_args.metric,
                    operation=strict_filter_args.operation,
                    threshold=strict_filter_args.threshold,
                    override=strict_filter_args.override,
                )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

def apply_filter_threshold(
    mc: MotifCompendium,
    flag_col: str,
    metric: str,
    operation: str,
    threshold: float,
    override: bool,
) -> None:
    """
    Apply a filter threshold to the MotifCompendium object.
    
    Args:
        mc (MotifCompendium): The MotifCompendium object.
        flag_col (str): The column name to use for the filter flag.
        metric (str): The metric to use for the filter.
        operation (str): The operation to use for the filter. One of: <, <=, >, >=, ==, !=
        threshold (float): The threshold to use for the filter.
        override (bool): Whether to override the existing flag or not.
    
    Returns:
        None
    """
    # Filters on the number of FiNeMo hits: Skipped if no FiNeMo paths are provided (see add_num_hits)
    if metric == MetadataCols.num_hits_col and metric not in mc.columns():
        logging.info(f"Skipping filter on {metric}: no FiNeMo paths provided")
        return

    if override is True:
        if operation == "<":
            mc[flag_col] = mc[flag_col] & (mc[metric] < threshold)
        elif operation == "<=":
            mc[flag_col] = mc[flag_col] & (mc[metric] <= threshold)
        elif operation == ">":
            mc[flag_col] = mc[flag_col] & (mc[metric] > threshold)
        elif operation == ">=":
            mc[flag_col] = mc[flag_col] & (mc[metric] >= threshold)
        elif operation == "==":
            mc[flag_col] = mc[flag_col] & (mc[metric] == threshold)
        elif operation == "!=":
            mc[flag_col] = mc[flag_col] & (mc[metric] != threshold)
        elif operation == "isna":
            mc[flag_col] = mc[flag_col] & (mc[metric].isna())
        elif operation == "notna":
            mc[flag_col] = mc[flag_col] & (mc[metric].notna())
        else:
            raise ValueError("Invalid operation for filter threshold.")
    elif override is False:
        if operation == "<":
            mc[flag_col] = mc[flag_col] | (mc[metric] < threshold)
        elif operation == "<=":
            mc[flag_col] = mc[flag_col] | (mc[metric] <= threshold)
        elif operation == ">":
            mc[flag_col] = mc[flag_col] | (mc[metric] > threshold)
        elif operation == ">=":
            mc[flag_col] = mc[flag_col] | (mc[metric] >= threshold)
        elif operation == "==":
            mc[flag_col] = mc[flag_col] | (mc[metric] == threshold)
        elif operation == "!=":
            mc[flag_col] = mc[flag_col] | (mc[metric] != threshold)
        elif operation == "isna":
            mc[flag_col] = mc[flag_col] | (mc[metric].isna())
        elif operation == "notna":
            mc[flag_col] = mc[flag_col] | (mc[metric].notna())
        else:
            raise ValueError("Invalid operation for filter threshold.")

def add_num_hits(
    mc: MotifCompendium,
    finemo_paths: str | None,
    num_hits_col: str,
    finemo_path_col: str = "finemo_path",
    name_col: str = "name",
    posneg_col: str = "posneg",
    model_col: str = "model",
    max_workers: int = 1,
) -> bool:
    """
    Add the number of FiNeMo hits per motif, counted in its model's hits file, if a FiNeMo paths file is provided.

    finemo_paths is a TSV without header: per model (input name), its FiNeMo hits file, as BED (the motif name in
    the 4th column, e.g. hits.bed.gz) or FiNeMo hits TSV (a motif_name column). Hits are matched to motifs by
    pos/neg and pattern number, because the TF-MoDISco pattern names can be renamed after FiNeMo ran (e.g.
    pos_patterns.pattern_0 vs. pos_patterns.ENCSR000AHD_ChIP_CTCF_MCF-7_ENCSR867WPY_counts_pattern_0). A motif
    without hits has 0.

    Args:
        mc (MotifCompendium): The MotifCompendium object.
        finemo_paths (str | None): Path to the FiNeMo paths file (TSV, no header: model, FiNeMo hits file).
        num_hits_col (str): The column name to save the number of hits to.
        finemo_path_col (str): The column name to save each motif's FiNeMo hits file to.
        name_col (str): The column name of the motif names.
        posneg_col (str): The column name of pos/neg.
        model_col (str): The column name of the models.
        max_workers (int): Number of hits files to read at a time.

    Returns:
        bool: True if num_hits_col was added. False if no FiNeMo paths file is provided, in which
            case the filters on num_hits_col are skipped (see apply_filter_threshold).
    """
    if not finemo_paths:
        logging.info(f"No FiNeMo paths provided: {num_hits_col} is not calculated, and its filters are skipped.")
        return False

    # FiNeMo hits file per model
    finemo_df = pd.read_csv(finemo_paths, sep="\t", header=None, usecols=[0, 1], names=["model", "finemo"], dtype=str)
    if finemo_df["model"].duplicated().any():
        raise ValueError(f"Models are listed more than once in the FiNeMo paths file: {finemo_paths}")
    model_finemo = mc[model_col].astype(str).map(finemo_df.set_index("model")["finemo"])
    if model_finemo.isna().any():
        missing_models = mc.metadata.loc[model_finemo.isna().to_numpy(), model_col].unique()
        raise ValueError(f"No FiNeMo path in {finemo_paths} for {len(missing_models)} model(s): {', '.join(map(str, missing_models[:10]))}")

    def pattern_key(posneg: pd.Series, names: pd.Series) -> pd.Series:
        # "pos" / "neg" + "." + pattern number (from the trailing "pattern_{#}"; subpatterns do not match)
        return posneg.str[:3] + "." + names.str.extract(r"(?:^|[^A-Za-z])pattern_(\d+)$", expand=False)

    motif_keys = pattern_key(mc[posneg_col], mc[name_col])
    if motif_keys.isna().any():
        unkeyed = mc.metadata.loc[motif_keys.isna().to_numpy(), name_col]
        raise ValueError(f"{len(unkeyed)} motif name(s) without a pattern number (subpatterns?), e.g.: {', '.join(unkeyed[:5])}")

    def count_hits(hits_path: str) -> pd.Series:
        # Hits per pos/neg pattern, in one hits file (an empty file: no hits)
        try:
            if hits_path.endswith((".bed", ".bed.gz")):
                motif_names = pd.read_csv(hits_path, sep="\t", header=None, usecols=[3])[3]
            else:
                motif_names = pd.read_csv(hits_path, sep="\t", usecols=["motif_name"])["motif_name"]
        except pd.errors.EmptyDataError:
            return pd.Series(dtype=int)
        # Count per motif name, then key the names (far fewer than the hits)
        name_counts = motif_names.astype(str).value_counts()
        names = name_counts.index.to_series()
        keys = pattern_key(names.str.split(".").str[0], names)
        if keys.isna().any():
            raise ValueError(f"FiNeMo hits with motif names that are not pos/neg patterns ({', '.join(names[keys.isna()][:5])}): {hits_path}")
        return name_counts.groupby(keys.to_numpy()).sum()

    # Count: the hits of each model's hits file
    hits_paths = model_finemo.unique()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        hits_counts = dict(zip(hits_paths, executor.map(count_hits, hits_paths)))

    # Match: (hits file, pos/neg pattern number); a motif without hits has 0
    hits_lookup = pd.concat(hits_counts)
    motif_index = pd.MultiIndex.from_arrays([model_finemo, motif_keys])
    mc[num_hits_col] = hits_lookup.reindex(motif_index).fillna(0).astype(int).to_numpy()
    mc[finemo_path_col] = model_finemo.to_numpy()

    # Check: the hits are of their model's motifs (a hits file none of whose hits match is a mismatch)
    matched = hits_lookup.index.isin(motif_index)
    if (~matched).any():
        paths_matched = set(hits_lookup.index[matched].get_level_values(0))
        paths_unmatched = sorted(set(hits_lookup.index[~matched].get_level_values(0)) - paths_matched)
        if paths_unmatched:
            raise ValueError(f"No FiNeMo hit matches a motif of its model in {len(paths_unmatched)} hits file(s), e.g.: {paths_unmatched[0]}")
        logging.warning(f"{int(hits_lookup[~matched].sum())} FiNeMo hits of {int((~matched).sum())} pattern(s) are not of their model's motifs (ignored).")

    logging.info(f"Added {num_hits_col}, counted in {len(hits_counts)} FiNeMo hits files: {(mc[num_hits_col] == 0).sum()} of {len(mc)} motifs have no hits.")
    return True


def generate_quality_plots(
    mc: MotifCompendium,
    cluster_col_name: str,
    quality_dir: str,
    args: argparse.Namespace,
) -> None:
    """
    Generate quality plots for the MotifCompendium object.
    
    Args:
        mc (MotifCompendium): The MotifCompendium object.
        args (argparse.Namespace): The command line arguments.
        
    Returns:
        None
    """
    # Quality: Histogram
    histogram_path = os.path.join(quality_dir, f"histogram_{cluster_col_name}.png")
    if args.verbose:
        logging.info(f"Summarizing cluster quality (Histogram): {histogram_path}...")
    if args.time:
        start_time = time.time()
    evaluation.judge_clustering(
        mc=mc,
        cluster_col=cluster_col_name,
        save_loc=histogram_path,
    )
    if args.time:
        logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    # Quality: Heatmap
    # heatmap_path = os.path.join(quality_dir, f"heatmap_{cluster_col_name}.png")
    # if args.verbose:
    #     logging.info(f"Summarizing cluster quality (Heatmap): {heatmap_path}...")
    # if args.time:
    #     start_time = time.time()
    # mc.heatmap(
    #     sort_by=cluster_col_name,
    #     save_loc=heatmap_path,
    # )
    # plt.savefig(heatmap_path)
    # if args.time:
    #     logging.info(f"Time taken: {time.time() - start_time:.2f}s")

def aggregate_weighted_avg(mc: MotifCompendium, mc_cluster: MotifCompendium, 
        cluster_col: str, agg_col: str, new_col: str, weight_col: str | None, ) -> None:
    """
    Aggregate the MotifCompendium object by weighted average.
    
    Args:
        mc (MotifCompendium): The sub MotifCompendium object.
        mc_cluster (MotifCompendium): The cluster averaged MotifCompendium object.
        cluster_col (str): The column name of clusterings.
        agg_col (str): The column name to aggregate.
        new_col (str): The column name to save the new weighted average.
        weight_col (str): The column name to use for weights.
        
    Returns:
        None
    """
    if agg_col not in mc.columns():
        raise ValueError(f"Column {agg_col} not found in metadata.")

    if weight_col and weight_col not in mc.columns():
        raise ValueError(f"Column {weight_col} not found in metadata.")

    weighted_avgs = []
    for cluster_id in mc_cluster["source_cluster"]:
        mc_subset = mc[mc[cluster_col] == cluster_id]
        if len(mc_subset) == 0:
            weighted_avgs.append(np.nan)
            continue
        if weight_col:
            weighted_avg = (mc_subset[agg_col] * mc_subset[weight_col]).sum() / mc_subset[weight_col].sum()
        else:
            weighted_avg = mc_subset[agg_col].mean()
        weighted_avgs.append(weighted_avg)
    mc_cluster[new_col] = weighted_avgs

#### MAIN -----------------------------------------------------------------------
if __name__ == "__main__":
    args = setup_parser()

    ### OPTIONS -----------------------------------------------------------------
    # Set default options
    set_default_options()

    # Set up logging
    if args.verbose:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[logging.StreamHandler(sys.stdout)]
        )
    else:
        logging.basicConfig(level=logging.WARNING)

    # Set compute options
    if args.verbose:
        logging.info(
            f"Setting compute options:\n"
            f"  max_chunk={args.max_chunk},\n"
            f"  max_cpus={args.max_cpus},\n"
            f"  use_gpu={args.use_gpu},\n"
            f"  ic_scale={args.ic},\n"
            f"  fast_plot={args.fast_plot},\n"
        )

    MotifCompendium.set_compute_options(
        max_chunk=args.max_chunk,
        max_cpus=args.max_cpus,
        use_gpu=args.use_gpu,
        ic_scaled_similarity=args.ic,
        fast_plotting=args.fast_plot,
    )

    # Check output
    if args.verbose:
        logging.info("Checking output directory...")
        logging.info(f"Output directory: {args.output_dir}")
    if not os.path.exists(args.output_dir):
        logging.info(f"Creating output directory: {args.output_dir}...")
        os.makedirs(args.output_dir, exist_ok=True)
    mc_dir = os.path.join(args.output_dir, "mc")  # MotifCompendium objects
    os.makedirs(mc_dir, exist_ok=True)


    ### BUILD --------------------------------------------------------------------
    # Load the input MotifCompendium object
    if args.input_mc:
        # Check input
        if args.verbose:
            logging.info("Checking input paths...")
        if not os.path.exists(args.input_mc):
            logging.error(f"Input MotifCompendium object not found: {args.input_mc}")
            raise FileNotFoundError(f"Input MotifCompendium object not found: {args.input_mc}")

        # Load MotifCompendium object
        if args.verbose:
            logging.info(f"Loading input MotifCompendium object: {args.input_mc}...")
        if args.time:
            start_time = time.time()
        mc = MotifCompendium.load(args.input_mc, safe=args.safe)
        if args.verbose:
            logging.info(
                f"Completed loading MotifCompendium object:\n"
                f"  Total number of motifs: {len(mc)}\n"
                f"  Metadata columns: {mc.columns()}"
            )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    # Load the input old MotifCompendium object
    elif args.input_old_mc:
        # Check input
        if args.verbose:
            logging.info("Checking input paths...")
        if not os.path.exists(args.input_old_mc):
            logging.error(f"Input old MotifCompendium object not found: {args.input_old_mc}")
            raise FileNotFoundError(f"Input old MotifCompendium object not found: {args.input_old_mc}")

        # Load old MotifCompendium object
        if args.verbose:
            logging.info(f"Loading input old MotifCompendium object: {args.input_old_mc}...")
        if args.time:
            start_time = time.time()
        mc = MotifCompendium.load_old_compendium(
            args.input_old_mc,
        )
        if args.verbose:
            logging.info(
                f"Completed loading and rebuilding old MotifCompendium object:\n"
                f"  Total number of motifs: {len(mc)}\n"
                f"  Metadata columns: {mc.columns()}"
            )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    # Load the input H5 files
    elif args.input_modisco_h5s:
        # Check input
        if args.verbose:
            logging.info("Checking input paths...")
        failed_h5s = []
        for h5 in args.input_modisco_h5s:
            # Check if H5 file exists
            if not os.path.exists(h5):
                logging.error(f"Input H5 file not found: {h5}")
                failed_h5s.append(h5)

            # Check if H5 file is not empty
            elif os.path.getsize(h5) <= 888: # 888 bytes is the minimum size for a valid HDF5 file
                logging.error(f"Input H5 file is empty: {h5}")
                failed_h5s.append(h5)
            
            # Check if H5 file is a valid Modisco file
            else:
                with h5py.File(h5, "r") as f:
                    if "pos_patterns" not in f and "neg_patterns" not in f:
                        logging.error(f"Input H5 file is not a valid Modisco file: {h5}")
                        failed_h5s.append(h5)

        if failed_h5s:
            logging.error(f"Failed to load the following H5 files: {', '.join(failed_h5s)}")
            raise ValueError(f"Failed to load the following H5 files: {', '.join(failed_h5s)}")

        # Build MotifCompendium object
        modisco_dict = build_inputs_dict(args.input_modisco_h5s, args.input_names)
        if args.verbose:
            logging.info("Loading input H5 files...")
        while True:
            try:
                if args.verbose:
                    logging.info("Building MotifCompendium object from input H5 files...")
                if args.time:
                    start_time = time.time()
                mc = MotifCompendium.build_from_modisco(
                    modisco_dict=modisco_dict,
                    load_subpatterns=args.input_subpatterns,
                    modisco_region_width=args.modisco_region_width,
                    safe=args.safe,
                    summit_distance="median",
                    match_seqlet_dtype=True,
                )
                mc.rename_columns({"avgdist_summit": "avg_dist_from_summit"})
                if args.verbose:
                    logging.info(
                        f"Completed building MotifCompendium object:\n"
                        f"  Total number of motifs: {len(mc)}\n"
                        f"  Metadata columns: {mc.columns()}"
                    )
                if args.time:
                    logging.info(f"Time taken: {time.time() - start_time:.2f}s")
                break

            except Exception as e:
                logging.error(f"Error: {e}")
                if not args.var_chunk:
                    raise ValueError("Error building MotifCompendium object.")

                args.max_chunk = args.max_chunk - 100
                MotifCompendium.set_compute_options(max_chunk=args.max_chunk)
                logging.info(f"Retrying with max_chunk={args.max_chunk}...")
                if args.max_chunk <= 0:
                    logging.critical("Error building MotifCompendium object. max_chunk has reached 0.")
                    raise ValueError("Error building MotifCompendium object.")

        # Input paths, per model: TF-MoDISco H5
        mc[MetadataCols.modisco_path_col] = mc["model"].map(modisco_dict)

    # Load the input PFM files
    elif args.input_pfms:
        # Check input
        if args.verbose:
            logging.info("Checking input paths...")
        failed_pfms = []
        for pfm in args.input_pfms:
            # Check if PFM file exists
            if not os.path.exists(pfm):
                logging.error(f"Input PFM file not found: {pfm}")
                failed_pfms.append(pfm)

            # Check if PFM file is not empty
            elif os.path.getsize(pfm) <= 0:
                logging.error(f"Input PFM file is empty: {pfm}")
                failed_pfms.append(pfm)

        if failed_pfms:
            logging.error(f"Failed to load the following PFM files: {', '.join(failed_pfms)}")
            raise ValueError(f"Failed to load the following PFM files: {', '.join(failed_pfms)}")

        # Build MotifCompendium object from PFMs
        pfm_dict = build_inputs_dict(args.input_pfms, args.input_names)
        if args.verbose:
            logging.info("Loading input PFM files...")
        if args.time:
            start_time = time.time()
        mc = MotifCompendium.build_from_pfm(
            pfm_dict=pfm_dict,
            safe=args.safe,
            prefix_names=True,
            add_posneg=True,
            file_col="source",
        )
        if args.verbose:
            logging.info(
                f"Completed building MotifCompendium object from PFMs:\n"
                f"  Total number of motifs: {len(mc)}\n"
                f"  Metadata columns: {mc.columns()}"
            )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

        # Input paths, per model: PFM file
        mc[MetadataCols.pfm_path_col] = mc["source"].map(pfm_dict)

    else:
        logging.error("Input MotifCompendium object or H5 files must be provided.")
        raise ValueError("Input MotifCompendium object or H5 files must be provided.")

    # Load metadata
    if args.metadata:
        if args.verbose:
            logging.info(f"Loading metadata: {args.metadata}...")
        if args.metadata.endswith(".csv"):
            metadata_df = pd.read_csv(args.metadata)
        elif args.metadata.endswith(".tsv"):
            metadata_df = pd.read_csv(args.metadata, sep="\t")
        else:
            logging.error("Metadata file must be a CSV or TSV file.")
            raise ValueError("Metadata file must be a CSV or TSV file.")
        
        # Metadata cannot contain special column names
        select_cols = ["name", "num_seqlets", "posneg", "avg_dist_from_summit"]
        for col in select_cols:
            if col in metadata_df.columns:
                logging.error(f"Metadata file cannot contain column name: {col}")
                raise ValueError(f"Metadata file cannot contain column name: {col}")

        # Merge metadata
        if len(metadata_df) == len(mc):
            # Metadata per motif
            mc.metadata = mc.metadata.merge(
                metadata_df,
                left_index=True,
                right_index=True,
                how="left",
                suffixes=("", "_drop"),
            )
        else:
            # Metadata per model
            if "model" not in mc.metadata.columns:
                if "source" in mc.metadata.columns:
                    mc.metadata = mc.metadata.merge(
                        metadata_df,
                        left_on="source",
                        right_on=metadata_df.columns[0],
                        how="left",
                        suffixes=("", "_drop"),
                    )
                else:
                    logging.error("MotifCompendium metadata does not contain 'model' or 'source' column for merging metadata.")
                    raise ValueError("MotifCompendium metadata does not contain 'model' or 'source' column for merging metadata.")
            else:
                mc.metadata = mc.metadata.merge(
                    metadata_df,
                    left_on="model",
                    right_on=metadata_df.columns[0],
                    how="left",
                    suffixes=("", "_drop"),
                )

        # Drop duplicate columns
        mc.metadata = mc.metadata.loc[:, ~mc.metadata.columns.str.endswith("_drop")]
        mc.metadata = mc.metadata.loc[:, ~mc.metadata.columns.duplicated()]

        if args.verbose:
            logging.info(f"Metadata columns: {mc.columns()}")

        # Add metadata columns
        aggregate_cols = [agg[0] for agg in ClusterArgs.aggregate_metadata]
        for col in metadata_df.columns:
            # Aggregate
            if col not in aggregate_cols:
                ClusterArgs.aggregate_metadata.append((col, "concat", f"{col}"))
            # HTML table columns
            if col not in VisualizeArgs.html_table_cols_base:
                VisualizeArgs.html_table_cols_base.append(col)

    # FiNeMo hits: Number of hits per motif, if a FiNeMo paths file is provided
    add_num_hits(
        mc=mc,
        finemo_paths=args.finemo_paths,
        num_hits_col=MetadataCols.num_hits_col,
        finemo_path_col=MetadataCols.finemo_path_col,
        max_workers=args.max_cpus,
    )

    # Add default columns
    mc.add_motif_strings(
        name=MetadataCols.motif_string_col,
        importance=True,
        ic_scale=False,
    )

    # Save MotifCompendium object
    mc_path = os.path.join(mc_dir, OutputPaths.mc_full)
    if args.verbose:
        logging.info(f"Saving MotifCompendium object: {mc_path}...")
    if args.time:
        start_time = time.time()
    mc.save(mc_path)
    if args.time:
        logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    ### LABEL: MOTIFS -----------------------------------------------------------
    if args.reference is None:
        args.reference = MotifMatchArgs.reference_default

    ## Apply labels
    if args.reference:
        if args.verbose:
            logging.info(f"Matching motifs to reference file: {args.reference}...\n"
                    f"Label column: {MetadataCols.label_column_prefix}"
            )
        if args.time:
            start_time = time.time()
        label_motifs(
            mc=mc,
            reference=args.reference,
            label_col=MetadataCols.label_column_prefix,
            max_submotifs=MotifMatchArgs.max_submotifs,
            min_score=MotifMatchArgs.min_score,
            save_images=MotifMatchArgs.save_images_motif,
            args=args,
        )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

        ## Additional labels
        if args.add_reference:
            html_addlabel_cols = []
            for reference in args.add_reference:
                label_col = os.path.splitext(os.path.basename(reference))[0]
                if args.verbose:
                    logging.info(f"Adding labels to clusters, from reference file: {reference}...")
                if args.time:
                    start_time = time.time()
                label_motifs(
                    mc=mc,
                    reference=reference,
                    label_col=label_col,
                    max_submotifs=1,
                    min_score=MotifMatchArgs.min_score,
                    save_images=MotifMatchArgs.save_images_motif,
                    args=args,
                )
                if args.time:
                    logging.info(f"Time taken: {time.time() - start_time:.2f}s")

                # Update HTML table columns
                html_addlabel_cols.extend([f"{label_col}_logo0", f"{label_col}_name0", f"{label_col}_score0"])
                if args.verbose:
                    logging.info(f"Adding the following columns to HTML table: {html_addlabel_cols}")
                VisualizeArgs.html_table_cols_label.extend(html_addlabel_cols)

        ## Save MotifCompendium object (--save-labeled)
        if args.save_labeled:
            mc_path = os.path.join(mc_dir, OutputPaths.mc_labeled)
            if args.verbose:
                logging.info(f"Saving labeled MotifCompendium object: {mc_path}...")
            if args.time:
                start_time = time.time()
            mc.save(mc_path)
            if args.time:
                logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    ### FILTER: MOTIFS ----------------------------------------------------------
    if args.filter:
        # Apply filters
        if args.verbose:
            logging.info(f"Applying filters to motifs...")
        mc[MetadataCols.filter_flag_col] = False
        filter_motifs(
            mc=mc,
            MotifFilterArgs=MotifFilterArgs,
            filter_flag_col=MetadataCols.filter_flag_col,
            args=args,
        )

        # Remove flagged motifs
        if args.verbose:
            logging.info(f"Removing flagged motifs...")
        mc_removed = mc[mc[MetadataCols.filter_flag_col]]
        mc = mc[~mc[MetadataCols.filter_flag_col]]
        if args.verbose:
            logging.info(f"Number of motifs after removing flagged motifs: {len(mc)}\n"
                        f"Number of motifs removed: {len(mc_removed)}")

        # Save MotifCompendium objects
        mc_path = os.path.join(mc_dir, OutputPaths.mc_filtered)
        mc_removed_path = os.path.join(mc_dir, OutputPaths.mc_removed)
        if args.verbose:
            logging.info(
                f"Saving filtered MotifCompendium objects:\n"
                f"  Filtered: {mc_path}\n"
                f"  Removed: {mc_removed_path}"
            )
        if args.time:
            start_time = time.time()
        mc.save(mc_path)
        mc_removed.save(mc_removed_path)
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")


    ### CLUSTERING ---------------------------------------------------------------
    # Set options
    if args.sim_scan:
        sim_thresholds = args.sim_scan
        if args.sim_threshold not in sim_thresholds:
            sim_thresholds.append(args.sim_threshold)
    else:
        sim_thresholds = [args.sim_threshold]

    # Column names
    cluster_on_name = None
    cluster_within_name = None
    recursive_name = None
    force_name = None
    clean_name = None
    if args.cluster_within:
        cluster_within_name = f"Within-{args.cluster_within}"
    if args.cluster_on:
        cluster_on_name = f"On-{args.cluster_on}"
    if args.cluster_recursive:
        recursive_name = f"_rec"
    if args.sim_threshold_force:
        force_name = f"_force{args.sim_threshold_force}"
    if args.sim_threshold_clean:
        clean_name = f"_clean{args.sim_threshold_clean}"

    # Scale and weight column
    if ClusterArgs.select_scale_col not in mc.columns():
        logging.warning(f"Selected motif scale '{ClusterArgs.select_scale_col}' not found in metadata. Not performing scaling during cluster aggregation.")
        ClusterArgs.select_scale_col = None
    if ClusterArgs.select_weight_col not in mc.columns():
        logging.warning(f"Selected weight '{ClusterArgs.select_weight_col}' not found in metadata. Not performing weighted average during cluster aggregation.")
        ClusterArgs.select_weight_col = None

    if ClusterArgs.select_weight_col and ClusterArgs.select_scale_col:
        mc.metadata[ClusterArgs.scaled_weight_col] = mc.metadata[ClusterArgs.select_weight_col] * mc.metadata[ClusterArgs.select_scale_col]
    elif ClusterArgs.select_weight_col:
        mc.metadata[ClusterArgs.scaled_weight_col] = mc.metadata[ClusterArgs.select_weight_col]
    elif ClusterArgs.select_scale_col:
        mc.metadata[ClusterArgs.scaled_weight_col] = mc.metadata[ClusterArgs.select_scale_col]
    else:
        ClusterArgs.scaled_weight_col = None

    # Cluster: Cluster, Meta-cluster, Sub-cluster
    for sim_threshold in sim_thresholds:
        while True:
            try:
                ## Cluster: Cluster motifs
                cluster_col_name = f"{cluster_within_name or ''}{cluster_on_name or ''}{ClusterArgs.algorithm}-{sim_threshold}{recursive_name or ''}{clean_name or ''}{force_name or ''}"
                if args.verbose:
                    logging.info(f"Clustering motifs using: {cluster_col_name}...")
                if args.time:
                    start_time = time.time()
                if args.cluster_on and args.cluster_within: # Cluster ON and WITHIN
                    mc.cluster(
                        algorithm=ClusterArgs.algorithm,
                        similarity_threshold=sim_threshold,
                        cluster_within_on=(args.cluster_within, args.cluster_on),
                        cluster_on_reference="medoid",
                        cluster_on_weight=ClusterArgs.scaled_weight_col,
                        save_name=cluster_col_name,
                        largest_clusters_first=True,
                        seeds=ClusterArgs.seeds,
                        **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm],
                    )
                elif args.cluster_on and not args.cluster_within: # Cluster ON only
                    mc.cluster(
                        algorithm=ClusterArgs.algorithm,
                        similarity_threshold=sim_threshold,
                        cluster_on=args.cluster_on,
                        cluster_on_reference="medoid",
                        cluster_on_weight=ClusterArgs.scaled_weight_col,
                        save_name=cluster_col_name,
                        largest_clusters_first=True,
                        seeds=ClusterArgs.seeds,
                        **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm],
                    )
                elif not args.cluster_on and args.cluster_within: # Cluster WITHIN only
                    mc.cluster(
                        algorithm=ClusterArgs.algorithm,
                        similarity_threshold=sim_threshold,
                        cluster_within=args.cluster_within,
                        save_name=cluster_col_name,
                        largest_clusters_first=True,
                        seeds=ClusterArgs.seeds,
                        **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm],
                    )
                else: # Cluster STANDARD
                    mc.cluster(
                        algorithm=ClusterArgs.algorithm,
                        similarity_threshold=sim_threshold,
                        save_name=cluster_col_name,
                        largest_clusters_first=True,
                        seeds=ClusterArgs.seeds,
                        **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm],
                    )
                # Clean up: K-means cluster
                if args.sim_threshold_clean:
                    if args.verbose:
                        logging.info(f"Cleaning up motifs using: {clean_name}...")
                    mc.cluster(
                        algorithm=ClusterArgs.algorithm_clean,
                        assignment_threshold=args.sim_threshold_clean,
                        init_clustering_col=cluster_col_name,
                        weight_col=ClusterArgs.scaled_weight_col,
                        save_name=cluster_col_name,
                        largest_clusters_first=True,
                    )
                if args.verbose:
                    logging.info(f"  Finished round: {mc[cluster_col_name].nunique()}...")

                # Recursive cluster
                if args.cluster_recursive:
                    membership_cluster = mc[cluster_col_name]
                    if args.verbose:
                            logging.info(f"Recursively clustering using: {cluster_col_name}")
                    for i in range(ClusterArgs.max_iter):
                        if args.verbose:
                            logging.info(f"  Iteration {i+1}... ({mc[cluster_col_name].nunique()} clusters)")
                        if args.cluster_within:
                            mc.cluster(
                                algorithm=ClusterArgs.algorithm,
                                similarity_threshold=sim_threshold,
                                cluster_within_on=(args.cluster_within, cluster_col_name),
                                cluster_on_reference="medoid",
                                cluster_on_weight=ClusterArgs.scaled_weight_col,
                                save_name=cluster_col_name,
                                largest_clusters_first=True,
                                seeds=ClusterArgs.seeds,
                                **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm],
                            )
                        else:
                            mc.cluster(
                                algorithm=ClusterArgs.algorithm,
                                similarity_threshold=sim_threshold,
                                cluster_on=cluster_col_name,
                                cluster_on_reference="medoid",
                                cluster_on_weight=ClusterArgs.scaled_weight_col,
                                save_name=cluster_col_name,
                                largest_clusters_first=True,
                                seeds=ClusterArgs.seeds,
                                **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm],
                            )
                        # Clean up: K-means cluster
                        if args.sim_threshold_clean:
                            if args.verbose:
                                logging.info(f"  Cleaning up {i+1}... ({mc[cluster_col_name].nunique()} clusters)")
                            mc.cluster(
                                algorithm=ClusterArgs.algorithm_clean,
                                assignment_threshold=args.sim_threshold_clean,
                                init_clustering_col=cluster_col_name,
                                weight_col=ClusterArgs.scaled_weight_col,
                                save_name=cluster_col_name,
                                largest_clusters_first=True,
                            )
                        # Check convergence
                        new_membership_cluster = mc[cluster_col_name]
                        if np.array_equal(membership_cluster, new_membership_cluster):
                            if args.verbose:
                                logging.info(f"  Finished round: {mc[cluster_col_name].nunique()}...")
                            break
                        else:
                            membership_cluster = new_membership_cluster

                # Force-cluster
                if args.sim_threshold_force:
                    membership_cluster = mc[cluster_col_name]
                    if args.verbose:
                        logging.info(f"Force-clustering motifs using: {ClusterArgs.algorithm_force}_{args.sim_threshold_force}...")
                    for i in range(ClusterArgs.max_iter):
                        if args.verbose:
                            logging.info(f"  Iteration {i+1}... ({mc[cluster_col_name].nunique()} clusters)")
                        if args.cluster_within:
                            mc.cluster(
                                algorithm=ClusterArgs.algorithm_force,
                                similarity_threshold=args.sim_threshold_force,
                                cluster_within_on=(args.cluster_within, cluster_col_name),
                                cluster_on_reference="medoid",
                                cluster_on_weight=ClusterArgs.scaled_weight_col,
                                save_name=cluster_col_name,
                                largest_clusters_first=True,
                                seed=ClusterArgs.seeds[0],
                                **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm_force],
                            )
                        else:
                            mc.cluster(
                                algorithm=ClusterArgs.algorithm_force,
                                similarity_threshold=args.sim_threshold_force,
                                cluster_on=cluster_col_name,
                                cluster_on_reference="medoid",
                                cluster_on_weight=ClusterArgs.scaled_weight_col,
                                save_name=cluster_col_name,
                                largest_clusters_first=True,
                                seed=ClusterArgs.seeds[0],
                                **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm_force],
                            )
                        # Clean up: K-means cluster
                        if args.sim_threshold_clean:
                            if args.verbose:
                                logging.info(f"  Cleaning up {i+1}... ({mc[cluster_col_name].nunique()} clusters)")
                            mc.cluster(
                                algorithm=ClusterArgs.algorithm_clean,
                                assignment_threshold=args.sim_threshold_clean,
                                init_clustering_col=cluster_col_name,
                                weight_col=ClusterArgs.scaled_weight_col,
                                save_name=cluster_col_name,
                                largest_clusters_first=True,
                            )
                        # Check convergence
                        new_membership_cluster = mc[cluster_col_name]
                        if np.array_equal(membership_cluster, new_membership_cluster):
                            if args.verbose:
                                logging.info(f"  Finished round: {mc[cluster_col_name].nunique()}...")
                            break
                        else:
                            membership_cluster = new_membership_cluster

                if args.verbose:
                    logging.info(f"Total number of clusters ({cluster_col_name}): {mc[cluster_col_name].nunique()}")
                if args.time:
                    logging.info(f"Time taken: {time.time() - start_time:.2f}s")
                # Add to aggregate metadata
                ClusterArgs.aggregate_metadata.append((cluster_col_name, "concat", cluster_col_name))


                ## Meta-cluster: Cluster on top of clusters
                if args.sim_threshold_meta:
                    metacluster_col_name = f"{cluster_col_name}-meta{ClusterArgs.algorithm_meta}_{args.sim_threshold_meta}{recursive_name or ''}{force_name or ''}"
                    if args.verbose:
                        logging.info(f"Meta-clustering motifs using: {ClusterArgs.algorithm_meta}_{args.sim_threshold_meta}{recursive_name or ''}{force_name or ''}...")
                    if args.time:
                        start_time = time.time()
                    mc.cluster(
                        algorithm=ClusterArgs.algorithm_meta,
                        similarity_threshold=args.sim_threshold_meta,
                        cluster_on=cluster_col_name,
                        cluster_on_reference="medoid",
                        cluster_on_weight=ClusterArgs.scaled_weight_col,
                        save_name=metacluster_col_name,
                        largest_clusters_first=True,
                        seeds=ClusterArgs.seeds,
                        **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm_meta],
                    )
                    # Clean up: K-means cluster
                    if args.sim_threshold_clean:
                        if args.verbose:
                            logging.info(f"Cleaning up motifs using: {clean_name}... ({mc[metacluster_col_name].nunique()} clusters)")
                        mc.cluster(
                            algorithm=ClusterArgs.algorithm_clean,
                            assignment_threshold=args.sim_threshold_clean,
                            init_clustering_col=metacluster_col_name,
                            weight_col=ClusterArgs.scaled_weight_col,
                            save_name=metacluster_col_name,
                            largest_clusters_first=True,
                        )
                    if args.verbose:
                        logging.info(f"  Finished round: {mc[metacluster_col_name].nunique()}...")

                    # Recursive cluster:
                    if args.cluster_recursive:
                        membership_metacluster = mc[metacluster_col_name]
                        if args.verbose:
                                logging.info(f"Recursively clustering using: {metacluster_col_name}")
                        for i in range(ClusterArgs.max_iter):
                            if args.verbose:
                                logging.info(f"  Iteration {i+1}... ({mc[metacluster_col_name].nunique()} clusters)")
                            mc.cluster(
                                algorithm=ClusterArgs.algorithm_meta,
                                similarity_threshold=args.sim_threshold_meta,
                                cluster_on=metacluster_col_name,
                                cluster_on_reference="medoid",
                                cluster_on_weight=ClusterArgs.scaled_weight_col,
                                save_name=metacluster_col_name,
                                largest_clusters_first=True,
                                seeds=ClusterArgs.seeds,
                                **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm_meta],
                            )

                            # Clean up: K-means cluster
                            if args.sim_threshold_clean:
                                if args.verbose:
                                    logging.info(f"Cleaning up motifs using: {clean_name}... ({mc[metacluster_col_name].nunique()} clusters)")
                                mc.cluster(
                                    algorithm=ClusterArgs.algorithm_clean,
                                    assignment_threshold=args.sim_threshold_clean,
                                    init_clustering_col=metacluster_col_name,
                                    weight_col=ClusterArgs.scaled_weight_col,
                                    save_name=metacluster_col_name,
                                    largest_clusters_first=True,
                                )

                            # Check convergence
                            new_membership_metacluster = mc[metacluster_col_name]
                            if np.array_equal(membership_metacluster, new_membership_metacluster):
                                if args.verbose:
                                    logging.info(f"  Finished round: {mc[metacluster_col_name].nunique()}...")
                                break
                            else:
                                membership_metacluster = new_membership_metacluster

                    # Force-cluster:
                    if args.sim_threshold_force:
                        membership_metacluster = mc[metacluster_col_name]
                        if args.verbose:
                            logging.info(f"Force-clustering motifs using: {ClusterArgs.algorithm_force}_{args.sim_threshold_force}...")
                        for i in range(ClusterArgs.max_iter):
                            if args.verbose:
                                logging.info(f"  Iteration {i+1}... ({mc[metacluster_col_name].nunique()} clusters)")
                            mc.cluster(
                                algorithm=ClusterArgs.algorithm_force,
                                similarity_threshold=args.sim_threshold_force,
                                cluster_on=metacluster_col_name,
                                cluster_on_reference="medoid",
                                cluster_on_weight=ClusterArgs.scaled_weight_col,
                                save_name=metacluster_col_name,
                                largest_clusters_first=True,
                                seed=ClusterArgs.seeds[0],
                                **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm_force],
                            )
                            # Clean up: K-means cluster
                            if args.sim_threshold_clean:
                                if args.verbose:
                                    logging.info(f"Cleaning up motifs using: {clean_name}... ({mc[metacluster_col_name].nunique()} clusters)")
                                mc.cluster(
                                    algorithm=ClusterArgs.algorithm_clean,
                                    assignment_threshold=args.sim_threshold_clean,
                                    init_clustering_col=metacluster_col_name,
                                    weight_col=ClusterArgs.scaled_weight_col,
                                    save_name=metacluster_col_name,
                                    largest_clusters_first=True,
                                )

                            # Check convergence
                            new_membership_metacluster = mc[metacluster_col_name]
                            if np.array_equal(membership_metacluster, new_membership_metacluster):
                                if args.verbose:
                                    logging.info(f"  Finished round: {mc[metacluster_col_name].nunique()}...")
                                break
                            else:
                                membership_metacluster = new_membership_metacluster

                    if args.verbose:
                        logging.info(f"Total number of meta-clusters ({metacluster_col_name}): {mc[metacluster_col_name].nunique()}")
                    if args.time:
                        logging.info(f"Time taken: {time.time() - start_time:.2f}s")
                    # Add to aggregate metadata
                    ClusterArgs.aggregate_metadata.append((metacluster_col_name, "concat", metacluster_col_name))


                ## Sub-cluster: Cluster motifs within clusters
                if args.sim_threshold_sub:
                    subcluster_col_name = f"{cluster_col_name}-sub{ClusterArgs.algorithm_sub}_{args.sim_threshold_sub}{recursive_name or ''}{force_name or ''}"
                    if args.verbose:
                        logging.info(f"Sub-clustering motifs within {cluster_col_name} using: {ClusterArgs.algorithm_sub}_{args.sim_threshold_sub}{recursive_name or ''}{force_name or ''}...")
                    if args.time:
                        start_time = time.time()
                    mc.cluster(
                        algorithm=ClusterArgs.algorithm_sub,
                        similarity_threshold=args.sim_threshold_sub,
                        cluster_within=cluster_col_name,
                        save_name=subcluster_col_name,
                        largest_clusters_first=True,
                        seeds=ClusterArgs.seeds,
                        **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm_sub],
                    )
                    # Clean up: K-means cluster
                    if args.sim_threshold_clean:
                        if args.verbose:
                            logging.info(f"Cleaning up motifs using: {clean_name}... ({mc[subcluster_col_name].nunique()} clusters)")
                        mc.cluster(
                            algorithm=ClusterArgs.algorithm_clean,
                            assignment_threshold=args.sim_threshold_clean,
                            init_clustering_col=subcluster_col_name,
                            weight_col=ClusterArgs.scaled_weight_col,
                            save_name=subcluster_col_name,
                            largest_clusters_first=True,
                        )
                    if args.verbose:
                        logging.info(f"  Finished round: {mc[subcluster_col_name].nunique()}...")

                    # Recursive cluster:
                    if args.cluster_recursive:
                        membership_subcluster = mc[subcluster_col_name]
                        if args.verbose:
                                logging.info(f"Recursively clustering using: {subcluster_col_name}")
                        for i in range(ClusterArgs.max_iter):
                            if args.verbose:
                                logging.info(f"  Iteration {i+1}... ({mc[subcluster_col_name].nunique()} clusters)")
                            mc.cluster(
                                algorithm=ClusterArgs.algorithm_sub,
                                similarity_threshold=args.sim_threshold_sub,
                                cluster_within_on=(cluster_col_name, subcluster_col_name),
                                cluster_on_reference="medoid",
                                cluster_on_weight=ClusterArgs.scaled_weight_col,
                                save_name=subcluster_col_name,
                                largest_clusters_first=True,
                                seeds=ClusterArgs.seeds,
                                **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm_sub],
                            )
                            # Clean up: K-means cluster
                            if args.sim_threshold_clean:
                                if args.verbose:
                                    logging.info(f"  Cleaning up {i+1}... ({mc[subcluster_col_name].nunique()} clusters)")
                                mc.cluster(
                                    algorithm=ClusterArgs.algorithm_clean,
                                    assignment_threshold=args.sim_threshold_clean,
                                    init_clustering_col=subcluster_col_name,
                                    weight_col=ClusterArgs.scaled_weight_col,
                                    save_name=subcluster_col_name,
                                    largest_clusters_first=True,
                                )

                            # Check convergence
                            new_membership_subcluster = mc[subcluster_col_name]
                            if np.array_equal(membership_subcluster, new_membership_subcluster):
                                if args.verbose:
                                    logging.info(f"  Finished round: {mc[subcluster_col_name].nunique()}...")
                                break
                            else:
                                membership_subcluster = new_membership_subcluster
                    # Force-cluster:
                    if args.sim_threshold_force:
                        membership_subcluster = mc[subcluster_col_name]
                        if args.verbose:
                            logging.info(f"Force-clustering motifs using: {ClusterArgs.algorithm_force}_{args.sim_threshold_force}...")
                        for i in range(ClusterArgs.max_iter):
                            if args.verbose:
                                logging.info(f"  Iteration {i+1}... ({mc[subcluster_col_name].nunique()} clusters)")
                            mc.cluster(
                                algorithm=ClusterArgs.algorithm_force,
                                similarity_threshold=args.sim_threshold_force,
                                cluster_within_on=(cluster_col_name, subcluster_col_name),
                                cluster_on_reference="medoid",
                                cluster_on_weight=ClusterArgs.scaled_weight_col,
                                save_name=subcluster_col_name,
                                largest_clusters_first=True,
                                seed=ClusterArgs.seeds[0],
                                **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm_force],
                            )
                            # Clean up: K-means cluster
                            if args.sim_threshold_clean:
                                if args.verbose:
                                    logging.info(f"  Cleaning up {i+1}... ({mc[subcluster_col_name].nunique()} clusters)")
                                mc.cluster(
                                    algorithm=ClusterArgs.algorithm_clean,
                                    assignment_threshold=args.sim_threshold_clean,
                                    init_clustering_col=subcluster_col_name,
                                    weight_col=ClusterArgs.scaled_weight_col,
                                    save_name=subcluster_col_name,
                                    largest_clusters_first=True,
                                )
                            # Check convergence
                            new_membership_subcluster = mc[subcluster_col_name]
                            if np.array_equal(membership_subcluster, new_membership_subcluster):
                                if args.verbose:
                                    logging.info(f"  Finished round: {mc[subcluster_col_name].nunique()}...")
                                break
                            else:
                                membership_subcluster = new_membership_subcluster

                    if args.verbose:
                        logging.info(f"Total number of sub-clusters ({subcluster_col_name}): {mc[subcluster_col_name].nunique()}")
                    if args.time:
                        logging.info(f"Time taken: {time.time() - start_time:.2f}s")
                    # Add to aggregate metadata
                    ClusterArgs.aggregate_metadata.append((subcluster_col_name, "concat", subcluster_col_name))

                # Quality: Inspect cluster quality
                if args.quality:
                    # Make directory
                    quality_dir = os.path.join(args.output_dir, "quality")
                    if not os.path.exists(quality_dir):
                        if args.verbose:
                            logging.info(f"Creating quality directory: {quality_dir}...")
                        os.makedirs(quality_dir, exist_ok=True)

                    # Cluster: Quality plots
                    if args.verbose:
                        logging.info(f"Generating cluster quality plots...")
                    generate_quality_plots(
                        mc=mc,
                        cluster_col_name=cluster_col_name,
                        quality_dir=quality_dir,
                        args=args,
                    )

                    # Meta-cluster: Quality plots
                    if args.sim_threshold_meta:
                        if args.verbose:
                            logging.info(f"Generating meta-cluster quality plots...")
                        generate_quality_plots(
                            mc=mc,
                            cluster_col_name=metacluster_col_name,
                            quality_dir=quality_dir,
                            args=args,
                        )

                    # Sub-cluster: Quality plots
                    if args.sim_threshold_sub:
                        if args.verbose:
                            logging.info(f"Generating sub-cluster quality plots...")
                        generate_quality_plots(
                            mc=mc,
                            cluster_col_name=subcluster_col_name,
                            quality_dir=quality_dir,
                            args=args,
                        )
                break
            except Exception as e:
                logging.error(f"Error: {e}")
                if not args.var_chunk:
                    raise ValueError("Error building MotifCompendium object.")

                args.max_chunk = args.max_chunk - 100
                MotifCompendium.set_compute_options(max_chunk=args.max_chunk)
                logging.info(f"Retrying with max_chunk={args.max_chunk}...")
                if args.max_chunk <= 0:
                    logging.critical("Error clustering motifs. max_chunk has reached 0.")
                    raise ValueError("Error clustering motifs.")

    # Sort MotifCompendium object
    if args.sim_threshold_meta:
        mc.metadata[MetadataCols.sort_cluster_col] = mc.metadata[metacluster_col_name]
    elif args.sim_threshold:
        mc.metadata[MetadataCols.sort_cluster_col] = mc.metadata[cluster_col_name]
    else:
        # Cluster: Using same conditions
        if args.verbose:
            logging.info(f"Sorting averages by clusters...")
        mc.cluster(
            algorithm=ClusterArgs.algorithm,
            similarity_threshold=MotifMatchArgs.sort_threshold,
            save_name=MetadataCols.sort_cluster_col,
            largest_clusters_first=True,
            **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm],
        )

    # Save MotifCompendium object (--save-clustered)
    if args.save_clustered:
        mc_path = os.path.join(mc_dir, OutputPaths.mc_clustered)
        if args.verbose:
            logging.info(f"Saving clustered MotifCompendium object: {mc_path}...")
        if args.time:
            start_time = time.time()
        mc.save(mc_path)
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")


    ### AVERAGE ------------------------------------------------------------------
    # Clusters: Average motifs
    if args.verbose:
        logging.info(f"Averaging motifs per cluster: {cluster_col_name}...")
    # Aggregate metadata columns
    aggregate_metadata = [
        (col, agg, new_col)
        for col, agg, new_col in ClusterArgs.aggregate_metadata
        if col in mc.columns()
    ]
    ClusterArgs.aggregate_metadata = aggregate_metadata
    if args.verbose:
        logging.info(f"Aggregating the following metadata columns: {ClusterArgs.aggregate_metadata}")
    while True:
        try:
            if args.time:
                start_time = time.time()
            mc_cluster = mc.cluster_averages(
                clustering=cluster_col_name,
                aggregations=ClusterArgs.aggregate_metadata,
                weight_col=ClusterArgs.scaled_weight_col,
                compute_quality_stats=args.quality,
                reference="medoid",
                concat_split=True,
                logo_plotting_kws={"ic_scale": False, "trim": False},
            )
            if args.verbose:
                logging.info(
                    f"Completed averaging motifs per cluster:\n"
                    f"  Total number of clusters: {len(mc_cluster)}\n"
                    f"  Metadata columns: {mc_cluster.columns()}"
                )
            if args.time:
                logging.info(f"Time taken: {time.time() - start_time:.2f}s")
            break

        except Exception as e:
            logging.error(f"Error: {e}")
            if not args.var_chunk:
                    raise ValueError("Error building MotifCompendium object.")

            args.max_chunk = args.max_chunk - 100
            MotifCompendium.set_compute_options(max_chunk=args.max_chunk)
            logging.info(f"Retrying with max_chunk={args.max_chunk}...")
            if args.max_chunk <= 0:
                logging.critical("Error averaging motifs per cluster. max_chunk has reached 0.")
                raise ValueError("Error averaging motifs per cluster.")

    # Metadata: Add default metadata columns
    mc_cluster["posneg"] = utils_motif.motif_posneg_sum(mc_cluster.get_standard_motif_stack())
    mc_cluster.add_motif_strings(
        name=MetadataCols.motif_string_col,
        importance=True,
        ic_scale=False,
    )
    # Update scale, with weight only
    if ClusterArgs.select_scale_col:
        aggregate_weighted_avg(
            mc=mc,
            mc_cluster=mc_cluster,
            cluster_col=cluster_col_name,
            agg_col=ClusterArgs.select_scale_col,
            new_col=ClusterArgs.select_scale_col,
            weight_col=ClusterArgs.select_weight_col,
        )

    # Sort by cluster
    if args.sim_threshold_meta:
        mc_cluster.metadata.rename(
            columns={metacluster_col_name: MetadataCols.sort_cluster_col},
            inplace=True,
        )
    else:
        # Cluster: Using same conditions
        if args.verbose:
            logging.info(f"Sorting averages by clusters...")
        mc_cluster.cluster(
            algorithm=ClusterArgs.algorithm,
            similarity_threshold=MotifMatchArgs.sort_threshold,
            save_name=MetadataCols.sort_cluster_col,
            largest_clusters_first=True,
            **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm],
        )

    # Sort by positive, then negative clusters
    mc_cluster.sort(by=["posneg", "num_motifs"], ascending=False, inplace=True)

    # Save Average MotifCompendium object
    mc_cluster_path = os.path.join(mc_dir, OutputPaths.mc_cluster)
    if args.verbose:
        logging.info(f"Saving average MotifCompendium object: {mc_cluster_path}...")
    if args.time:
        start_time = time.time()
    mc_cluster.save(mc_cluster_path)
    if args.time:
        logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    # Meta-clusters: Average clusters
    if args.sim_threshold_meta:
        metacluster_col_name = f"{cluster_col_name}-meta{ClusterArgs.algorithm_meta}_{args.sim_threshold_meta}{recursive_name or ''}{force_name or ''}"
        if args.verbose:
            logging.info(f"Averaging motifs per meta-cluster: {metacluster_col_name}...")
        aggregate_metadata_meta = [
            (col, agg, new_col)
            for col, agg, new_col in ClusterArgs.aggregate_metadata
            if col in mc.columns()
        ]
        if args.verbose:
            logging.info(f"Aggregating the following metadata columns: {aggregate_metadata_meta}")
        mc_metacluster = mc.cluster_averages(
            clustering=metacluster_col_name,
            aggregations=aggregate_metadata_meta,
            weight_col=ClusterArgs.scaled_weight_col,
            compute_quality_stats=args.quality,
            reference="medoid",
            concat_split=True,
            logo_plotting_kws={"ic_scale": False, "trim": False},
        )
        if args.verbose:
            logging.info(
                f"Completed averaging motifs per meta-cluster:\n"
                f"  Total number of clusters: {len(mc_metacluster)}\n"
                f"  Metadata columns: {mc_metacluster.columns()}"
            )
        if args.time:
            start_time = time.time()

        # Metadata: Add default metadata columns
        mc_metacluster["posneg"] = utils_motif.motif_posneg_sum(mc_metacluster.get_standard_motif_stack())
        mc_metacluster.add_motif_strings(
            name=MetadataCols.motif_string_col,
            importance=True,
            ic_scale=False,
        )
        # Update scale, with weight only
        if ClusterArgs.select_scale_col:
            aggregate_weighted_avg(
                mc=mc,
                mc_cluster=mc_metacluster,
                cluster_col=metacluster_col_name,
                agg_col=ClusterArgs.select_scale_col,
                new_col=ClusterArgs.select_scale_col,
                weight_col=ClusterArgs.select_weight_col,
            )

        # Sort by cluster
        if args.verbose:
            logging.info(f"Sorting averages by clusters...")
        mc_metacluster.cluster(
            algorithm=ClusterArgs.algorithm,
            similarity_threshold=MotifMatchArgs.sort_threshold,
            save_name=MetadataCols.sort_cluster_col,
            largest_clusters_first=True,
            **ClusterArgs.algorithm_kwargs[ClusterArgs.algorithm],
        )

        # Sort by positive, then negative clusters
        mc_metacluster.sort(by=["posneg", "num_motifs"], ascending=False, inplace=True)

        # Save Average MotifCompendium object (meta-cluster)
        mc_metacluster_path = os.path.join(mc_dir, OutputPaths.mc_metacluster)
        if args.verbose:
            logging.info(f"Saving average MotifCompendium object (meta-cluster): {mc_metacluster_path}...")
        if args.time:
            start_time = time.time()
        mc_metacluster.save(mc_metacluster_path)
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")


    # Cluster: Sub-clusters
    if args.sim_threshold_sub:
        subcluster_col_name = f"{cluster_col_name}-sub{ClusterArgs.algorithm_sub}_{args.sim_threshold_sub}{recursive_name or ''}{force_name or ''}"
        if args.verbose:
            logging.info(f"Averaging motifs per sub-cluster: {subcluster_col_name}...")
        aggregate_metadata_sub = [
            (col, agg, new_col)
            for col, agg, new_col in ClusterArgs.aggregate_metadata
            if col in mc.columns()
        ]
        if args.verbose:
            logging.info(f"Aggregating the following metadata columns: {aggregate_metadata_sub}")
        mc_subcluster = mc.cluster_averages(
            clustering=subcluster_col_name,
            aggregations=aggregate_metadata_sub,
            weight_col=ClusterArgs.scaled_weight_col,
            compute_quality_stats=args.quality,
            reference="medoid",
            concat_split=True,
            logo_plotting_kws={"ic_scale": False, "trim": False},
        )
        if args.verbose:
            logging.info(
                f"Completed averaging motifs per sub-cluster:\n"
                f"  Total number of clusters: {len(mc_subcluster)}\n"
                f"  Metadata columns: {mc_subcluster.columns()}"
            )
        if args.time:
            start_time = time.time()

        # Metadata: Add default columns
        mc_subcluster["posneg"] = utils_motif.motif_posneg_sum(mc_subcluster.get_standard_motif_stack())
        mc_subcluster.add_motif_strings(
            name=MetadataCols.motif_string_col,
            importance=True,
            ic_scale=False,
        )
        # Update scale, with weight only
        if ClusterArgs.select_scale_col:
            aggregate_weighted_avg(
                mc=mc,
                mc_cluster=mc_subcluster,
                cluster_col=subcluster_col_name,
                agg_col=ClusterArgs.select_scale_col,
                new_col=ClusterArgs.select_scale_col,
                weight_col=ClusterArgs.select_weight_col,
            )

        # Sort Sub MotifCompendium object
        if args.sort_cluster:
            # Sort by cluster
            mc_subcluster.metadata.rename(
                columns={cluster_col_name: MetadataCols.sort_cluster_col},
                inplace=True,
            )
            mc_subcluster.sort(by=["num_motifs"], ascending=False, inplace=True)
            mc_subcluster.sort(by=[MetadataCols.sort_cluster_col], ascending=True, inplace=True)
        else:
            # Sort by positive, then negative clusters
            mc_metacluster.sort(by=["posneg", "num_motifs"], ascending=False, inplace=True)

        # Save Average MotifCompendium object (sub-cluster)
        mc_subcluster_path = os.path.join(mc_dir, OutputPaths.mc_subcluster)
        if args.verbose:
            logging.info(f"Saving average MotifCompendium object (sub-cluster): {mc_subcluster_path}...")
        if args.time:
            start_time = time.time()
        mc_subcluster.save(mc_subcluster_path)
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")
    
    ### LABEL: CLUSTERS ---------------------------------------------------------------------
    if args.reference:
        ## Clusters: Apply labels
        if args.verbose:
            logging.info(f"Matching clusters to reference file: {args.reference}...\n"
                    f"Label column: {MetadataCols.label_column_prefix}"
            )
        if args.time:
            start_time = time.time()
        label_motifs(
            mc=mc_cluster,
            reference=args.reference,
            label_col=MetadataCols.label_column_prefix,
            max_submotifs=MotifMatchArgs.max_submotifs,
            min_score=MotifMatchArgs.min_score,
            save_images=MotifMatchArgs.save_images_cluster,
            args=args,
        )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")
        
        ## Meta-cluster: Apply labels
        if args.sim_threshold_meta:
            if args.verbose:
                logging.info(f"Matching meta-clusters to reference file: {args.reference}...\n"
                        f"Label column: {MetadataCols.label_column_prefix}"
                )
            if args.time:
                start_time = time.time()
            label_motifs(
                mc=mc_metacluster,
                reference=args.reference,
                label_col=MetadataCols.label_column_prefix,
                max_submotifs=MotifMatchArgs.max_submotifs,
                min_score=MotifMatchArgs.min_score,
                save_images=MotifMatchArgs.save_images_metacluster,
                args=args,
            )
            if args.time:
                logging.info(f"Time taken: {time.time() - start_time:.2f}s")

        ## Sub-cluster: Apply filters
        if args.sim_threshold_sub:
            if args.verbose:
                logging.info(f"Matching sub-clusters to reference file: {args.reference}...\n"
                        f"Label column: {MetadataCols.label_column_prefix}"
                )
            if args.time:
                start_time = time.time()
            label_motifs(
                mc=mc_subcluster,
                reference=args.reference,
                label_col=MetadataCols.label_column_prefix,
                max_submotifs=MotifMatchArgs.max_submotifs,
                min_score=MotifMatchArgs.min_score,
                save_images=MotifMatchArgs.save_images_subcluster,
                args=args,
            )
            if args.time:
                logging.info(f"Time taken: {time.time() - start_time:.2f}s")

        ## Additional labels
        if args.add_reference:
            html_addlabel_cols = []
            for reference in args.add_reference:
                label_col = os.path.splitext(os.path.basename(reference))[0]

                ## Label: Cluster
                if args.verbose:
                    logging.info(f"Adding labels to clusters, from reference file: {reference}...")
                if args.time:
                    start_time = time.time()
                label_motifs(
                    mc=mc_cluster,
                    reference=reference,
                    label_col=label_col,
                    max_submotifs=1,
                    min_score=MotifMatchArgs.min_score,
                    save_images=MotifMatchArgs.save_images_cluster,
                    args=args,
                )
                if args.time:
                    logging.info(f"Time taken: {time.time() - start_time:.2f}s")

                ## Label: Meta-cluster
                if args.sim_threshold_meta:
                    if args.verbose:
                        logging.info(f"Adding labels to meta-clusters, from reference file: {reference}...")
                    if args.time:
                        start_time = time.time()
                    label_motifs(
                        mc=mc_metacluster,
                        reference=reference,
                        label_col=label_col,
                        max_submotifs=1,
                        min_score=MotifMatchArgs.min_score,
                        save_images=MotifMatchArgs.save_images_metacluster,
                        args=args,
                    )
                    if args.time:
                        logging.info(f"Time taken: {time.time() - start_time:.2f}s")

                # Label: Sub-cluster
                if args.sim_threshold_sub:
                    if args.verbose:
                        logging.info(f"Adding labels to sub-clusters, from reference file: {reference}...")
                    if args.time:
                        start_time = time.time()
                    label_motifs(
                        mc=mc_subcluster,
                        reference=reference,
                        label_col=label_col,
                        max_submotifs=1,
                        min_score=MotifMatchArgs.min_score,
                        save_images=MotifMatchArgs.save_images_subcluster,
                        args=args,
                    )
                    if args.time:
                        logging.info(f"Time taken: {time.time() - start_time:.2f}s") 

        ## Save MotifCompendium objects (--save-labeled)
        if args.save_labeled:
            # Clusters: Save
            mc_cluster_path = os.path.join(mc_dir, OutputPaths.mc_cluster_labeled)
            if args.verbose:
                logging.info(f"Saving labeled cluster MotifCompendium object: {mc_cluster_path}...")
            if args.time:
                start_time = time.time()
            mc_cluster.save(mc_cluster_path)
            if args.time:
                logging.info(f"Time taken: {time.time() - start_time:.2f}s")
        
            # Meta-clusters: Save
            if args.sim_threshold_meta:
                mc_metacluster_path = os.path.join(mc_dir, OutputPaths.mc_metacluster_labeled)
                if args.verbose:
                    logging.info(f"Saving labeled meta-cluster MotifCompendium object: {mc_metacluster_path}...")
                if args.time:
                    start_time = time.time()
                mc_metacluster.save(mc_metacluster_path)
                if args.time:
                    logging.info(f"Time taken: {time.time() - start_time:.2f}s")

            # Sub-clusters: Save
            if args.sim_threshold_sub:
                mc_subcluster_path = os.path.join(mc_dir, OutputPaths.mc_subcluster_labeled)
                if args.verbose:
                    logging.info(f"Saving labeled sub-cluster MotifCompendium object: {mc_subcluster_path}...")
                if args.time:
                    start_time = time.time()
                mc_subcluster.save(mc_subcluster_path)
                if args.time:
                    logging.info(f"Time taken: {time.time() - start_time:.2f}s")


    ### FILTER: CLUSTERS --------------------------------------------------------------------
    if args.filter:
        ## Cluster: Apply filters
        if args.verbose:
            logging.info(f"Applying filters to clusters...")
        mc_cluster[MetadataCols.filter_flag_col] = False
        filter_clusters(
            mc=mc_cluster,
            MotifFilterArgs=MotifFilterArgs,
            filter_flag_col=MetadataCols.filter_flag_col,
            args=args,
        )

        # Remove flagged clusters
        if args.verbose:
            logging.info(f"Removing flagged clusters...")
        mc_cluster_removed = mc_cluster[mc_cluster[MetadataCols.filter_flag_col]]
        mc_cluster = mc_cluster[~mc_cluster[MetadataCols.filter_flag_col]]
        if args.verbose:
            logging.info(f"Number of clusters after removing flagged: {len(mc_cluster)}\n"
                        f"Number of clusters removed: {len(mc_cluster_removed)}")

        # Save MotifCompendium objects
        mc_cluster_path = os.path.join(mc_dir, OutputPaths.mc_cluster_filtered)
        mc_cluster_removed_path = os.path.join(mc_dir, OutputPaths.mc_cluster_removed)
        if args.verbose:
            logging.info(
                f"Saving filtered clusters:\n"
                f"  Filtered: {mc_cluster_path}\n"
                f"  Removed: {mc_cluster_removed_path}"
            )
        if args.time:
            start_time = time.time()
        mc_cluster.save(mc_cluster_path)
        mc_cluster_removed.save(mc_cluster_removed_path)
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

        ## Meta-cluster: Apply filters
        if args.sim_threshold_meta:
            if args.verbose:
                logging.info(f"Applying filters to meta-clusters...")
            mc_metacluster[MetadataCols.filter_flag_col] = False
            filter_clusters(
                mc=mc_metacluster,
                MotifFilterArgs=MotifFilterArgs,
                filter_flag_col=MetadataCols.filter_flag_col,
                args=args,
            )
            # Remove flagged clusters
            if args.verbose:
                logging.info(f"Removing flagged meta-clusters...")
            mc_metacluster_removed = mc_metacluster[mc_metacluster[MetadataCols.filter_flag_col]]
            mc_metacluster = mc_metacluster[~mc_metacluster[MetadataCols.filter_flag_col]]
            if args.verbose:
                logging.info(f"Number of meta-clusters after removing flagged: {len(mc_metacluster)}\n"
                            f"Number of meta-clusters removed: {len(mc_metacluster_removed)}")
            # Save MotifCompendium objects
            mc_metacluster_path = os.path.join(mc_dir, OutputPaths.mc_metacluster_filtered)
            mc_metacluster_removed_path = os.path.join(mc_dir, OutputPaths.mc_metacluster_removed)
            if args.verbose:
                logging.info(
                    f"Saving filtered meta-clusters:\n"
                    f"  Filtered: {mc_metacluster_path}\n"
                    f"  Removed: {mc_metacluster_removed_path}"
                )
            if args.time:
                start_time = time.time()
            mc_metacluster.save(mc_metacluster_path)
            mc_metacluster_removed.save(mc_metacluster_removed_path)
            if args.time:
                logging.info(f"Time taken: {time.time() - start_time:.2f}s")

        ## Sub-cluster: Apply filters
        if args.sim_threshold_sub:
            if args.verbose:
                logging.info(f"Applying filters to sub-clusters...")
            mc_subcluster[MetadataCols.filter_flag_col] = False
            filter_clusters(
                mc=mc_subcluster,
                MotifFilterArgs=MotifFilterArgs,
                filter_flag_col=MetadataCols.filter_flag_col,
                args=args,
            )

            # Remove flagged motifs
            if args.verbose:
                logging.info(f"Removing flagged sub-clusters...")
            mc_subcluster_removed = mc_subcluster[mc_subcluster[MetadataCols.filter_flag_col]]
            mc_subcluster = mc_subcluster[~mc_subcluster[MetadataCols.filter_flag_col]]
            if args.verbose:
                logging.info(f"Number of sub-clusters after removing flagged: {len(mc_subcluster)}\n"
                            f"Number of sub-clusters removed: {len(mc_subcluster_removed)}")
                
            # Save MotifCompendium objects
            mc_subcluster_path = os.path.join(mc_dir, OutputPaths.mc_subcluster_filtered)
            mc_subcluster_removed_path = os.path.join(mc_dir, OutputPaths.mc_subcluster_removed)
            if args.verbose:
                logging.info(
                    f"Saving filtered sub-clusters:\n"
                    f"  Filtered: {mc_subcluster_path}\n"
                    f"  Removed: {mc_subcluster_removed_path}"
                )
            if args.time:
                start_time = time.time()
            mc_subcluster.save(mc_subcluster_path)
            mc_subcluster_removed.save(mc_subcluster_removed_path)
            if args.time:
                logging.info(f"Time taken: {time.time() - start_time:.2f}s")


    ## VISUALIZE ----------------------------------------------------------------
    # Create HTML directory
    if args.html_motif_collection or args.html_motif_table or args.html_motif_removed or args.html_cluster_table or args.html_cluster_removed:
        # Check if HTML directory exists
        html_dir = os.path.join(args.output_dir, "html")
        if not os.path.exists(html_dir):
            if args.verbose:
                logging.info(f"Creating HTML directory: {html_dir}...")
            os.makedirs(html_dir, exist_ok=True)

    # Select HTML table columns
    if args.verbose:
        logging.info(f"Setting HTML table columns...")
    if args.reference:
        VisualizeArgs.html_table_cols_base.extend(VisualizeArgs.html_table_cols_label)
    if args.quality:
        VisualizeArgs.html_table_cols_base.extend(VisualizeArgs.html_table_cols_quality)

    ## MOTIFS
    # Visualize: Motif collection
    if args.html_motif_collection:
        # Create HTML collection
        html_motif_collection_path = os.path.join(html_dir, OutputPaths.html_motif_collection)
        if args.verbose:
            logging.info(f"Visualizing motif collection: {html_motif_collection_path}...\n"
                        f"Number of motifs: {len(mc)}")
        if args.time:
            start_time = time.time()
        mc.motif_collection_html(
            html_out=html_motif_collection_path,
            group_by=cluster_col_name,
            average_motif=True,
            ic_scale=False,
        )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    # Visualize: Motif table
    if args.html_motif_table:
        # Check html table columns
        VisualizeArgs.html_table_cols_motif = [
            col for col in VisualizeArgs.html_table_cols_base
            if col in mc.columns() or col in mc.images()
        ]
        if args.verbose:
            logging.info(f"Visualizing the following columns for motif table: {VisualizeArgs.html_table_cols_motif}")

        # Set max_rows
        max_rows_series = pd.Series([True] * len(mc), dtype=bool)
        if args.html_max_rows:
            html_max_rows = min(args.html_max_rows, len(mc))
            max_rows_series = pd.Series([True] * html_max_rows + [False] * (len(mc) - html_max_rows), index=mc.metadata.index, dtype=bool)
        mc_html = mc[max_rows_series]

        # Create HTML table
        html_motif_table_path = os.path.join(html_dir, OutputPaths.html_motif_table)
        if args.verbose:
            logging.info(f"Visualizing motif table: {html_motif_table_path}...\n"
                        f"Number of motifs: {len(mc)}")
        if args.time:
            start_time = time.time()
        mc_html.summary_table_html(
            html_out=html_motif_table_path,
            columns=VisualizeArgs.html_table_cols_motif,
            editable=VisualizeArgs.editable,
            logo_plotting_kws={"ic_scale": False, "trim": args.logo_trimming},
        )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    # Visualize: Motifs removed
    if args.html_motif_removed and args.filter:
        # Visualize all metadata columns
        VisualizeArgs.html_table_cols_motif_removed = mc_removed.columns() + mc_removed.images()
        if args.verbose:
            logging.info(f"Visualizing the following columns for removed motif table: {VisualizeArgs.html_table_cols_motif_removed}")

        # Set max_rows
        max_rows_series = pd.Series([True] * len(mc_removed), dtype=bool)
        if args.html_max_rows:
            html_max_rows = min(args.html_max_rows, len(mc_removed))
            max_rows_series = pd.Series([True] * html_max_rows + [False] * (len(mc_removed) - html_max_rows), index=mc_removed.metadata.index, dtype=bool)
        mc_removed_html = mc_removed[max_rows_series]

        # Create HTML table
        html_motif_removed_path = os.path.join(html_dir, OutputPaths.html_motif_removed)
        if args.verbose:
            logging.info(f"Visualizing removed motifs: {html_motif_removed_path}...\n"
                        f"Number of motifs removed: {len(mc_removed)}")
        if args.time:
            start_time = time.time()
        mc_removed_html.summary_table_html(
            html_out=html_motif_removed_path,
            columns=VisualizeArgs.html_table_cols_motif_removed,
            editable=VisualizeArgs.editable,
            logo_plotting_kws={"ic_scale": False, "trim": args.logo_trimming},
        )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

    ## CLUSTERS
    # Visualize: Cluster table
    if args.html_cluster_table:
        # Check html table columns
        VisualizeArgs.html_table_cols_cluster = [
            col for col in VisualizeArgs.html_table_cols_base
            if col in mc_cluster.columns() or col in mc_cluster.images()
        ]
        if args.verbose:
            logging.info(f"Visualizing the following columns for cluster table: {VisualizeArgs.html_table_cols_cluster}")

        # Set max_rows
        max_rows_series = pd.Series([True] * len(mc_cluster), dtype=bool)
        if args.html_max_rows:
            html_max_rows = min(args.html_max_rows, len(mc_cluster))
            max_rows_series = pd.Series([True] * html_max_rows + [False] * (len(mc_cluster) - html_max_rows), index=mc_cluster.metadata.index, dtype=bool)
        mc_cluster_html = mc_cluster[max_rows_series]

        # Cluster: Create HTML table
        html_cluster_table_path = os.path.join(html_dir, OutputPaths.html_cluster_table)
        if args.verbose:
            logging.info(f"Visualizing cluster table: {html_cluster_table_path}...\n"
                        f"Number of clusters: {len(mc_cluster)}")
        if args.time:
            start_time = time.time()
        mc_cluster_html.summary_table_html(
            html_out=html_cluster_table_path,
            columns=VisualizeArgs.html_table_cols_cluster,
            editable=VisualizeArgs.editable,
            logo_plotting_kws={"ic_scale": False, "trim": args.logo_trimming},
        )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")
        
        # Meta-cluster: Create HTML table
        if args.sim_threshold_meta:
            # Check html table columns
            VisualizeArgs.html_table_cols_metacluster = [
                col for col in VisualizeArgs.html_table_cols_base
                if col in mc_metacluster.columns() or col in mc_metacluster.images()
            ]
            if args.verbose:
                logging.info(f"Visualizing the following columns for meta-cluster table: {VisualizeArgs.html_table_cols_metacluster}")

            # Set max_rows
            max_rows_series = pd.Series([True] * len(mc_metacluster), dtype=bool)
            if args.html_max_rows:
                html_max_rows = min(args.html_max_rows, len(mc_metacluster))
                max_rows_series = pd.Series([True] * html_max_rows + [False] * (len(mc_metacluster) - html_max_rows), index=mc_metacluster.metadata.index, dtype=bool)
            mc_metacluster_html = mc_metacluster[max_rows_series]

            # Create HTML table
            html_metacluster_table_path = os.path.join(html_dir, OutputPaths.html_metacluster_table)
            if args.verbose:
                logging.info(f"Visualizing meta-cluster table: {html_metacluster_table_path}...\n"
                             f"Number of meta-clusters: {len(mc_metacluster)}")
            if args.time:
                start_time = time.time()
            mc_metacluster_html.summary_table_html(
                html_out=html_metacluster_table_path,
                columns=VisualizeArgs.html_table_cols_metacluster,
                editable=VisualizeArgs.editable,
                logo_plotting_kws={"ic_scale": False, "trim": args.logo_trimming},
            )
            if args.time:
                logging.info(f"Time taken: {time.time() - start_time:.2f}s")

        # Sub-cluster: Create HTML table
        if args.sim_threshold_sub:
            # Check html table columns
            VisualizeArgs.html_table_cols_subcluster = [
                col for col in VisualizeArgs.html_table_cols_base
                if col in mc_subcluster.columns() or col in mc_subcluster.images()
            ]
            if args.verbose:
                logging.info(f"Visualizing the following columns for sub-cluster table: {VisualizeArgs.html_table_cols_subcluster}")
            
            # Set max_rows
            max_rows_series = pd.Series([True] * len(mc_subcluster), dtype=bool)
            if args.html_max_rows:
                html_max_rows = min(args.html_max_rows, len(mc_subcluster))
                max_rows_series = pd.Series([True] * html_max_rows + [False] * (len(mc_subcluster) - html_max_rows), index=mc_subcluster.metadata.index, dtype=bool)
            mc_subcluster_html = mc_subcluster[max_rows_series]

            # Create HTML table
            html_subcluster_table_path = os.path.join(html_dir, OutputPaths.html_subcluster_table)
            if args.verbose:
                logging.info(f"Visualizing sub-cluster table: {html_subcluster_table_path}...\n"
                             f"Number of sub-clusters: {len(mc_subcluster)}")
            if args.time:
                start_time = time.time()
            mc_subcluster_html.summary_table_html(
                html_out=html_subcluster_table_path,
                columns=VisualizeArgs.html_table_cols_subcluster,
                editable=VisualizeArgs.editable,
                logo_plotting_kws={"ic_scale": False, "trim": args.logo_trimming},
            )
            if args.time:
                logging.info(f"Time taken: {time.time() - start_time:.2f}s")
    
    # Visualize: Clusters removed
    if args.html_cluster_removed and args.filter:
        # Visualize all metadata columns
        VisualizeArgs.html_table_cols_cluster_removed = mc_cluster_removed.columns() + mc_cluster_removed.images()
        if args.verbose:
            logging.info(f"Visualizing the following columns for removed cluster table: {VisualizeArgs.html_table_cols_cluster_removed}")

        # Set max_rows
        max_rows_series = pd.Series([True] * len(mc_cluster_removed), dtype=bool)
        if args.html_max_rows:
            html_max_rows = min(args.html_max_rows, len(mc_cluster_removed))
            max_rows_series = pd.Series([True] * html_max_rows + [False] * (len(mc_cluster_removed) - html_max_rows), index=mc_cluster_removed.metadata.index, dtype=bool)
        mc_cluster_removed_html = mc_cluster_removed[max_rows_series]

        # Cluster: Create HTML table
        html_cluster_removed_path = os.path.join(html_dir, OutputPaths.html_cluster_removed)
        if args.verbose:
            logging.info(f"Visualizing removed clusters: {html_cluster_removed_path}...\n"
                            f"Number of clusters removed: {len(mc_cluster_removed)}")
        if args.time:
            start_time = time.time()
        mc_cluster_removed_html.summary_table_html(
            html_out=html_cluster_removed_path,
            columns=VisualizeArgs.html_table_cols_cluster_removed,
            editable=VisualizeArgs.editable,
            logo_plotting_kws={"ic_scale": False, "trim": args.logo_trimming},
        )
        if args.time:
            logging.info(f"Time taken: {time.time() - start_time:.2f}s")

        # Meta-cluster: Create HTML table
        if args.sim_threshold_meta:
            # Visualize all metadata columns
            VisualizeArgs.html_table_cols_metacluster_removed = mc_metacluster_removed.columns() + mc_metacluster_removed.images()
            if args.verbose:
                logging.info(f"Visualizing the following columns for removed meta-cluster table: {VisualizeArgs.html_table_cols_metacluster_removed}")

            # Set max_rows
            max_rows_series = pd.Series([True] * len(mc_metacluster_removed), dtype=bool)
            if args.html_max_rows:
                html_max_rows = min(args.html_max_rows, len(mc_metacluster_removed))
                max_rows_series = pd.Series([True] * html_max_rows + [False] * (len(mc_metacluster_removed) - html_max_rows), index=mc_metacluster_removed.metadata.index, dtype=bool)
            mc_metacluster_removed_html = mc_metacluster_removed[max_rows_series]

            # Create HTML table
            html_metacluster_removed_path = os.path.join(html_dir, OutputPaths.html_metacluster_removed)
            if args.verbose:
                logging.info(f"Visualizing removed meta-clusters: {html_metacluster_removed_path}...\n"
                             f"Number of meta-clusters removed: {len(mc_metacluster_removed)}")
            if args.time:
                start_time = time.time()
            mc_metacluster_removed_html.summary_table_html(
                html_out=html_metacluster_removed_path,
                columns=VisualizeArgs.html_table_cols_metacluster_removed,
                editable=VisualizeArgs.editable,
                logo_plotting_kws={"ic_scale": False, "trim": args.logo_trimming},
            )
            if args.time:
                logging.info(f"Time taken: {time.time() - start_time:.2f}s")
            
        # Sub-cluster: Create HTML table
        if args.sim_threshold_sub:
            # Visualize all metadata columns
            VisualizeArgs.html_table_cols_subcluster_removed = mc_subcluster_removed.columns() + mc_subcluster_removed.images()
            if args.verbose:
                logging.info(f"Visualizing the following columns for removed cluster table: {VisualizeArgs.html_table_cols_subcluster_removed}")

            # Set max_rows
            max_rows_series = pd.Series([True] * len(mc_subcluster_removed), dtype=bool)
            if args.html_max_rows:
                html_max_rows = min(args.html_max_rows, len(mc_subcluster_removed))
                max_rows_series = pd.Series([True] * html_max_rows + [False] * (len(mc_subcluster_removed) - html_max_rows), index=mc_subcluster_removed.metadata.index, dtype=bool)
            mc_subcluster_removed_html = mc_subcluster_removed[max_rows_series]

            # Create HTML table
            html_subcluster_removed_path = os.path.join(html_dir, OutputPaths.html_subcluster_removed)
            if args.verbose:
                logging.info(f"Visualizing removed sub-clusters: {html_subcluster_removed_path}...\n"
                             f"Number of sub-clusters removed: {len(mc_subcluster_removed)}")
            if args.time:
                start_time = time.time()
            mc_subcluster_removed_html.summary_table_html(
                html_out=html_subcluster_removed_path,
                columns=VisualizeArgs.html_table_cols_subcluster_removed,
                editable=VisualizeArgs.editable,
                logo_plotting_kws={"ic_scale": False, "trim": args.logo_trimming},
            )
            if args.time:
                logging.info(f"Time taken: {time.time() - start_time:.2f}s")


    ### EXPORT -----------------------------------------------------------------
    export_dir = os.path.join(args.output_dir, "export")
    os.makedirs(export_dir, exist_ok=True)
    
    ## ARGUMENTS ---------------------------------------------------------------
    # Save arguments
    arg_json = os.path.join(export_dir, "args.json")
    if args.verbose:
        logging.info(f"Saving arguments to: {arg_json}...")
    all_args = [
        {"args": vars(args)},
        {"OutputPaths": vars(OutputPaths)},
        {"MotifMatchArgs": vars(MotifMatchArgs)},
        {"ClusterArgs": vars(ClusterArgs)},
        {"MetadataCols": vars(MetadataCols)},
        {"MotifFilterArgs": MotifFilterArgs.to_dict()},
        {"VisualizeArgs": vars(VisualizeArgs)},
    ]
    with open(arg_json, "w") as f:
        json.dump(all_args, f, indent=4)
    
    
    ## METADATA --------------------------------------------------------------
    # Save metadata
    motifs_metadata_tsv = os.path.join(export_dir, "motifcompendium_metadata.tsv")
    clusters_metadata_tsv = os.path.join(export_dir, "motifcompendium_cluster_metadata.tsv")
    if args.sim_threshold_meta:
        metaclusters_metadata_tsv = os.path.join(export_dir, "motifcompendium_metacluster_metadata.tsv")
    if args.sim_threshold_sub:
        subclusters_metadata_tsv = os.path.join(export_dir, "motifcompendium_subcluster_metadata.tsv")
    
    if args.verbose:
        logging.info(f"Saving metadata to: {export_dir}...")

    # Prepare metadata
    motifs_metadata = pd.concat([mc.metadata, mc_removed.metadata], axis=0, ignore_index=True) if args.filter else mc.metadata
    clusters_metadata = pd.concat([mc_cluster.metadata, mc_cluster_removed.metadata], axis=0, ignore_index=True) if args.filter else mc_cluster.metadata
    if args.sim_threshold_meta:
        metaclusters_metadata = pd.concat([mc_metacluster.metadata, mc_metacluster_removed.metadata], axis=0, ignore_index=True) if args.filter else mc_metacluster.metadata
    if args.sim_threshold_sub:
        subclusters_metadata = pd.concat([mc_subcluster.metadata, mc_subcluster_removed.metadata], axis=0, ignore_index=True) if args.filter else mc_subcluster.metadata

    # Export metadata as TSV
    motifs_metadata.to_csv(motifs_metadata_tsv, sep="\t", index=False)
    clusters_metadata.to_csv(clusters_metadata_tsv, sep="\t", index=False)
    if args.sim_threshold_meta:
        metaclusters_metadata.to_csv(metaclusters_metadata_tsv, sep="\t", index=False)
    if args.sim_threshold_sub:
        subclusters_metadata.to_csv(subclusters_metadata_tsv, sep="\t", index=False)

    ## END ----------------------------------------------------------------
    print(f"MotifCompendium pipeline completed successfully. Outputs saved to {args.output_dir}.")
    