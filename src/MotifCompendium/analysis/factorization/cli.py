"""Command line entry point.

Examples
--------
Fit both heads for every test cCRE and write results::

    python -m MotifCompendium.analysis.factorization.cli run \
        --hypothetical-shap /oak/stanford/groups/akundaje/cmyun/motifcompendium/pleiotropy/data/test \
        --outdir /oak/stanford/groups/akundaje/cmyun/motifcompendium/pleiotropy/results/test \
        --head profile counts --max-components 8 --alpha 0.05 --plots

Label the basis vectors with known motifs while fitting (a PFM / MEME file,
a TF-MoDISco HDF5 or a MotifCompendium .mc; needs MotifCompendium).  The basis
is always matched projected onto the reference sequence, so hypothetical SHAP
needs the FASTA; already-projected SHAP (``--projected-shap``) does not::

    python -m MotifCompendium.analysis.factorization.cli run --hypothetical-shap .../data/test --outdir .../results/test \
        --plots --annotate .../MotifCompendium-Database-Human.meme.txt \
        --fasta .../hg38.fa

or afterwards, on bundles that are already written::

    python -m MotifCompendium.analysis.factorization.cli annotate --model .../results/test --fasta .../hg38.fa \
        --reference .../motifcompendium_cluster_hr.mc --label-col readable_name

Just look at what is in the files::

    python -m MotifCompendium.analysis.factorization.cli inspect --input .../data/test
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict
from typing import Any, Sequence

from .annotation import DEFAULT_MAX_SUBMOTIFS, DEFAULT_MIN_SCORE, REFERENCE_KINDS
from .membership import CLEANUPS
from .dynseq import COLOR_BY, VALUE_MODES
from .model_selection import DEFAULT_ALPHA, DEFAULT_MIN_SIMILARITY
from .io import (
    HEADS,
    ROW_SCALINGS,
    discover_h5,
    read_shap,
    resolve_head,
    write_csv,
)
from .pipeline import RunConfig, run_many


def _add_run_args(p: argparse.ArgumentParser) -> None:
    # input: hypothetical SHAP (the default kind) or already-projected SHAP
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--hypothetical-shap",
        "--input",
        "-i",
        dest="hyp_inputs",
        nargs="+",
        metavar="PATH",
        help="hypothetical SHAP (every base scored at every position; "
        "recommended): directories, globs or .h5 files. With "
        "--annotate this also needs --fasta, to project the basis "
        "onto each cCRE's sequence (the coordinates come from the "
        "files' chrom / core_start / core_end attributes)",
    )
    src.add_argument(
        "--projected-shap",
        dest="proj_inputs",
        nargs="+",
        metavar="PATH",
        help="SHAP already projected onto the reference sequence (only "
        "the reference base scored at each position; checked): "
        "directories, globs or .h5 files. Needs no FASTA",
    )
    p.add_argument("--outdir", "-o", default=None, help="where to write results")
    p.add_argument(
        "--head",
        "-H",
        nargs="+",
        default=list(HEADS),
        help="heads to model separately (profile/counts, or the full "
        "HDF5 head names)",
    )
    # preprocessing
    p.add_argument(
        "--row-scaling",
        default="l2",
        choices=list(ROW_SCALINGS),
        help="per-row rescaling before fitting (default: l2)",
    )
    p.add_argument(
        "--min-score",
        type=float,
        default=0.01,
        help="raw |SHAP| below this is treated as noise and zeroed, "
        "before any normalisation (0 disables)",
    )
    p.add_argument(
        "--min-peak-score",
        type=float,
        default=0.05,
        help="experiments whose largest raw |SHAP| is below this are "
        "excluded from the analysis entirely (0 disables)",
    )
    # model selection
    p.add_argument(
        "--max-components",
        type=int,
        default=8,
        help="largest M in the sweep (default: 8)",
    )
    p.add_argument(
        "--m-values",
        type=int,
        nargs="+",
        default=None,
        help="explicit list of M values (overrides --max-components)",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="penalty per basis vector, as a fraction of ||X||_F^2: a "
        "basis vector is kept only if it explains more than this "
        "much of the total signal (under l2 row scaling "
        "||X||_F^2 = N, so 0.05 ~ 5 percentage points of R2)",
    )
    p.add_argument(
        "--min-similarity",
        type=_cosine,
        default=DEFAULT_MIN_SIMILARITY,
        metavar="COS",
        help="after the fit, while two basis vectors have cosine "
        "similarity >= this, step down to the sweep's solution with "
        "one fewer basis vector; repeat until every pair is below. "
        "Also the threshold for --membership-cleanup merge "
        "(0-1, default 0.95; 'none' turns both off)",
    )
    # inner fit
    p.add_argument(
        "--init",
        default="furthest_sum",
        choices=["furthest_sum", "kmeans", "random_rows", "svd"],
    )
    p.add_argument("--n-restarts", type=int, default=3)
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--inner-max-iter", type=int, default=300)
    p.add_argument("--inner-tol", type=float, default=1e-10)
    p.add_argument("--no-warm-start", dest="warm_start", action="store_false")
    p.add_argument("--no-reinit-unused", dest="reinit_unused", action="store_false")
    p.add_argument(
        "--signed-basis",
        dest="nonneg_basis",
        action="store_false",
        help="allow negative basis entries; by default B >= 0, which "
        "matches the non-negative 8-channel encoding",
    )
    p.add_argument("--ridge", type=float, default=0.0)
    p.add_argument("--random-state", type=int, default=0)
    # membership
    p.add_argument(
        "--membership-space",
        default="subsets",
        choices=["subsets", "uniform", "weights"],
        help="subsets (default): an experiment's membership is the set "
        "of basis vectors that each explain more than alpha of it, "
        "chosen like M; uniform: the nearest uniform mixture, by "
        "reconstruction; weights: the same, by weights (all three "
        "are written)",
    )
    p.add_argument(
        "--membership-cleanup",
        default="none",
        choices=list(CLEANUPS),
        help="after the subset memberships: kmeans = nearest-centroid "
        "reassignment until convergence, started from them; merge = "
        "merge clusters whose centroids have cosine > --min-similarity, "
        "most similar first; kmeans+merge = both (default: none)",
    )
    p.add_argument(
        "--membership-kmeans-threshold",
        type=float,
        default=0.0,
        help="k-means clean-up: an experiment moves only if its best "
        "centroid is at least this much more similar (cosine) than "
        "its own (MotifCompendium's BPNet pipeline uses 0.1)",
    )
    p.add_argument(
        "--membership-metric",
        default="euclidean",
        choices=["euclidean", "l1", "cosine"],
    )
    p.add_argument(
        "--max-subset-size",
        type=int,
        default=None,
        help="cap the number of basis vectors mixed in a reference "
        "(default: no cap, i.e. all 2**M - 1 references)",
    )
    # basis annotation
    p.add_argument(
        "--annotate",
        "--motifs",
        dest="annotate",
        default=None,
        metavar="REFERENCE",
        help="label each basis vector with its best-matching known motif "
        "(via MotifCompendium): a PFM or MEME file, a TF-MoDISco "
        "HDF5, or a MotifCompendium .mc. Labels appear in every "
        "figure, e.g. 'B0 (CTCF)' and "
        "'C3 (CTCF+GATA) = B0 (CTCF) + B1 (GATA)'",
    )
    p.add_argument(
        "--fasta",
        "-f",
        default=None,
        help="reference genome FASTA (needs a .fai). Required to annotate "
        "hypothetical SHAP: the basis is always matched projected "
        "onto each cCRE's reference sequence",
    )
    _add_annotation_args(p, prefix="annotate-")
    # batching / hardware
    p.add_argument(
        "--device",
        default="cpu",
        help="where to fit: cpu, cuda, cuda:K, or several GPUs as "
        "cuda:0,cuda:1 (one worker process each); GPUs need CuPy",
    )
    p.add_argument(
        "--dtype",
        default="float64",
        choices=["float64", "float32"],
        help="working precision (float32 is for GPUs with slow float64, "
        "e.g. L40S; tolerances are raised to what float32 resolves)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="most regions fitted together in one padded batch (default: "
        "as many as similar shapes and, on a GPU, memory allow)",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="regions read and fitted per round (bounds host memory)",
    )
    p.add_argument(
        "--max-pad-ratio",
        type=float,
        default=None,
        help="largest padded / real volume of a batch (default: 1.25 on "
        "the CPU, 4 on a GPU, where fewer, larger batches win)",
    )
    p.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="worker processes on the CPU (one BLAS thread each)",
    )
    p.add_argument(
        "--shard",
        default=None,
        metavar="K/N",
        help="fit only every N-th (cCRE, head) starting at K (0-based), "
        "e.g. $SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT; outputs are "
        "tagged .shard{K}of{N} -- combine them with the merge command",
    )
    p.add_argument(
        "--combined-output",
        action="store_true",
        help="write one results.h5 (bundles as groups head/ccre) and one "
        "CSV per table instead of files per region",
    )
    p.add_argument("--plots", action="store_true", help="also write diagnostic PNGs")
    p.add_argument("--quiet", action="store_true")


def _add_annotation_args(p: argparse.ArgumentParser, prefix: str = "") -> None:
    """Matching options shared by ``run --annotate`` and ``annotate``."""
    dest = "annotate_" if prefix else ""
    p.add_argument(
        f"--{prefix}kind",
        dest=f"{dest}kind",
        default="auto",
        choices=list(REFERENCE_KINDS),
        help="reference format (default: detected from the contents)",
    )
    p.add_argument(
        f"--{prefix}label-col",
        dest=f"{dest}label_col",
        default="name",
        help="metadata column holding the labels of a .mc reference "
        "(e.g. readable_name); PFM / MEME labels are the motif names",
    )
    p.add_argument(
        f"--{prefix}min-score",
        dest=f"{dest}min_score",
        type=float,
        default=DEFAULT_MIN_SCORE,
        help="minimum MotifCompendium similarity for a label (see the ss-NMF "
        "Q&A for how often base-shuffled basis vectors pass it)",
    )
    p.add_argument(
        f"--{prefix}max-submotifs",
        dest=f"{dest}max_submotifs",
        type=int,
        default=DEFAULT_MAX_SUBMOTIFS,
        help="rounds of matching per basis vector: the best match is "
        "subtracted and the residual matched again (labels joined by "
        "'&'); 1 keeps only the best match; -1 repeats until no match "
        "is left",
    )
    p.add_argument(
        f"--{prefix}signed",
        dest=f"{dest}label_unsigned",
        action="store_false",
        help="match signs too (by default a negative basis vector can "
        "take a positive reference motif's label)",
    )


def _cosine(value: str) -> float | None:
    if str(value).lower() in ("none", "off"):
        return None
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError(f"a cosine similarity in [0, 1], got {value}")
    return v


def _config_from_args(args: argparse.Namespace) -> RunConfig:
    return RunConfig(
        shap_type="projected" if args.proj_inputs else "hypothetical",
        row_scaling=args.row_scaling,
        min_score=args.min_score,
        min_peak_score=args.min_peak_score,
        max_components=args.max_components,
        m_values=tuple(args.m_values) if args.m_values else None,
        alpha=args.alpha,
        min_similarity=args.min_similarity,
        init=args.init,
        n_restarts=args.n_restarts,
        max_iter=args.max_iter,
        tol=args.tol,
        inner_max_iter=args.inner_max_iter,
        inner_tol=args.inner_tol,
        warm_start=args.warm_start,
        reinit_unused=args.reinit_unused,
        nonneg_basis=args.nonneg_basis,
        ridge=args.ridge,
        random_state=args.random_state,
        membership_space=args.membership_space,
        membership_cleanup=args.membership_cleanup,
        membership_kmeans_threshold=args.membership_kmeans_threshold,
        membership_metric=args.membership_metric,
        max_subset_size=args.max_subset_size,
        annotate=args.annotate,
        annotate_kind=args.annotate_kind,
        annotate_label_col=args.annotate_label_col,
        annotate_min_score=args.annotate_min_score,
        annotate_max_submotifs=args.annotate_max_submotifs,
        annotate_label_unsigned=args.annotate_label_unsigned,
        fasta=args.fasta,
        verbose=not args.quiet,
    )


def cmd_run(args: argparse.Namespace) -> int:
    if args.plots and not args.outdir:
        print("--plots requires --outdir", file=sys.stderr)
        return 2
    cfg = _config_from_args(args)
    try:
        cfg.check_annotation_inputs()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Keep only the summary rows; each run is saved (and plotted) as soon as
    # it is finished, so a large input set never holds every run's arrays.
    rows: list[dict[str, Any]] = []
    run_many(
        args.proj_inputs or args.hyp_inputs,
        heads=args.head,
        config=cfg,
        outdir=args.outdir,
        progress=not args.quiet,
        keep_outputs=False,
        plots=args.plots,
        summaries_out=rows,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        max_pad_ratio=args.max_pad_ratio,
        n_jobs=args.n_jobs,
        shard=args.shard,
        combined_output=args.combined_output,
    )
    if args.plots and rows and not args.shard:
        from .plots import plot_summary

        plot_summary(rows, os.path.join(args.outdir, "plots"))
    if not args.quiet:
        print(f"\n{len(rows)} run(s):")
        for r in rows:
            print(
                f"  {r['ccre_id']:14s} {r['head']:17s} N={r['n_examples']:5d} "
                f"M={r['n_components']:2d} R2={r['r2']:.3f} "
                f"clusters={r['n_clusters']:3d}/{r['n_references']:3d}"
            )
        if args.outdir:
            print(f"\nwrote results to {args.outdir}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from .pipeline import discover_units

    rows: list[dict[str, Any]] = []
    print(
        f"{'file':22s} {'ccre_id':14s} {'head':18s} {'N':>6s} {'L':>5s} {'||X||_F':>10s}"
    )
    for path, head, index in discover_units(args.input, list(HEADS)):
        try:
            d = read_shap(path, head, index=index)
        except KeyError:
            continue
        import numpy as np

        nrm = float(np.linalg.norm(d.X))
        print(
            f"{os.path.basename(path)[:21]:22s} {d.ccre_id:14s} {head:18s} "
            f"{d.n_examples:6d} {d.length:5d} {nrm:10.4g}"
        )
        rows.append(
            {
                "path": path,
                "ccre_id": d.ccre_id,
                "head": head,
                "n_examples": d.n_examples,
                "n_channels": d.n_channels,
                "length": d.length,
                "frobenius_norm": nrm,
            }
        )
    if args.out_csv:
        write_csv(args.out_csv, rows)
        print(f"wrote {args.out_csv}")
    return 0


# --------------------------------------------------------------------------- #
# dynseq
# --------------------------------------------------------------------------- #
def _is_combined(path: str) -> bool:
    import h5py

    try:
        with h5py.File(path, "r") as f:
            return str(f.attrs.get("format", "")) == "ss_nmf_results"
    except OSError:
        return False


def _discover_models(paths: Sequence[str]) -> list[str]:
    """Expand files / directories / globs into model addresses.

    ``*.model.h5`` bundles, every bundle of a combined ``results*.h5``, and
    ``results.h5::<head>/<ccre>`` addresses as given.
    """
    import glob as _glob

    from .io import model_addresses

    found: list[str] = []
    for p in paths:
        if "::" in p:
            found.append(p)
        elif os.path.isdir(p):
            found.extend(
                sorted(_glob.glob(os.path.join(p, "**", "*.model.h5"), recursive=True))
            )
            for c in sorted(_glob.glob(os.path.join(p, "results*.h5"))):
                if _is_combined(c):
                    found.extend(model_addresses(c))
        elif any(ch in p for ch in "*?["):
            for m in sorted(_glob.glob(p)):
                if os.path.isfile(m):
                    found.extend(model_addresses(m) if _is_combined(m) else [m])
        elif os.path.isfile(p):
            found.extend(model_addresses(p) if _is_combined(p) else [p])
        else:
            raise FileNotFoundError(p)
    if not found:
        raise FileNotFoundError(f"no *.model.h5 found under {list(paths)}")
    seen, out = set(), []
    for f in found:
        key = f if "::" in f else os.path.realpath(f)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def _source_for(source: str | None, bundle) -> str | None:
    """``--input``: a file as given, or ``<dir>/<ccre>.h5``."""
    if source and os.path.isdir(source):
        return os.path.join(source, f"{bundle.ccre_id}.h5")
    return source


def cmd_dynseq(args: argparse.Namespace) -> int:
    from .dynseq import dynseq_from_model
    from .io import read_model_h5

    models = _discover_models(args.model)
    if args.experiments and len(models) > 1:
        print("--experiments only makes sense with a single --model", file=sys.stderr)
        return 2

    written = []
    verdicts: dict[str, int] = {}
    for mpath in models:
        source = _source_for(args.input, read_model_h5(mpath))
        if args.check_offsets:
            from .dynseq import region_from_attrs
            from .genome import (
                IndexedFasta,
                check_reference_offsets,
                summarize_offset_check,
            )
            from .io import read_model_h5 as _rm
            from .io import read_shap as _rs

            bundle = _rm(mpath)
            data = _rs(
                bundle.resolve_source_h5(source), bundle.head, index=bundle.source_index
            )
            chrom, start, end = region_from_attrs(data.attrs)
            with IndexedFasta(args.fasta) as fa:
                rows = check_reference_offsets(data.X, fa, chrom, start, end)
            key = "ref_is_argmax_top"
            best = max(rows, key=lambda r: r[key]) if rows else None
            print(
                f"[{bundle.ccre_id}:{bundle.head}] {chrom}:{start}-{end}  "
                f"(ref base is top-|SHAP| at the most-weighted 5% of positions; "
                f"chance 0.25)"
            )
            for r in rows:
                flag = "  <- best" if r is best else ""
                print(
                    f"    shift {r['shift']:+d}: {r[key]:.3f}"
                    f"   [all positions {r['ref_is_argmax']:.3f}, "
                    f"mean projected {r['mean_projected']:+.3f}]{flag}"
                )
            verdict, message = summarize_offset_check(rows)
            stream = sys.stderr if verdict == "misaligned" else sys.stdout
            prefix = "WARNING: " if verdict == "misaligned" else "-> "
            print(f"    {prefix}{message}", file=stream)
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
            continue

        out_path = None
        if args.outdir:
            bundle = read_model_h5(mpath)
            suffix = "dynseq_mean" if args.aggregate else "dynseq"
            out_path = os.path.join(
                args.outdir, bundle.head, f"{bundle.ccre_id}.{suffix}.png"
            )
        p = dynseq_from_model(
            mpath,
            args.fasta,
            out_path=out_path,
            input_h5=source,
            membership_space=args.membership_space,
            value_mode=args.value_mode,
            color_by=args.color_by,
            per_cluster=(
                None
                if args.per_cluster is not None and args.per_cluster <= 0
                else args.per_cluster
            ),
            max_tracks=args.max_tracks,
            experiments=args.experiments,
            aggregate=args.aggregate,
            reconstruct=args.reconstruct,
            show_basis=args.show_basis,
            mask_tracks=args.mask_tracks,
            scaled=args.scaled,
            shared_scale=args.shared_scale,
            glyph=args.glyph,
            flip_negative=args.flip_negative,
            xlim=tuple(args.xlim) if args.xlim else None,
            width=args.width,
            track_height=args.track_height,
        )
        written.append(p)
        if not args.quiet:
            print(f"  {p}", flush=True)
    if args.check_offsets:
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(verdicts.items()))
        print(f"\nchecked {len(models)} model(s) -- {summary}")
        return 0
    if not args.quiet:
        print(f"\nwrote {len(written)} figure(s)")
    return 0


# --------------------------------------------------------------------------- #
# annotate
# --------------------------------------------------------------------------- #
def cmd_annotate(args: argparse.Namespace) -> int:
    """Label the basis vectors of already-fitted bundles, in place."""
    from .annotation import load_reference
    from .genome import IndexedFasta
    from .io import read_model_h5
    from .pipeline import annotate_saved_run

    models = _discover_models(args.model)
    ref = load_reference(args.reference, kind=args.kind, label_col=args.label_col)
    fasta = IndexedFasta(args.fasta) if args.fasta else None
    if not args.quiet:
        print(
            f"annotating {len(models)} bundle(s) against {ref.description}", flush=True
        )
    rows: list[dict[str, Any]] = []
    combined: dict[str, dict[tuple[str, str], Any]] = {}
    for mpath in models:
        source = _source_for(args.input, read_model_h5(mpath))
        res = annotate_saved_run(
            mpath,
            ref,
            min_score=args.min_score,
            max_submotifs=args.max_submotifs,
            label_unsigned=args.label_unsigned,
            fasta=fasta,
            input_h5=source,
        )
        b, ann = res["bundle"], res["annotation"]
        rows.extend(
            {"ccre_id": b.ccre_id, "head": b.head, **r} for r in ann.table(b.weights)
        )
        if "::" in mpath:
            cpath = os.path.realpath(mpath.split("::", 1)[0])
            combined.setdefault(cpath, {})[(b.ccre_id, b.head)] = (
                res["shown"],
                ann.table(b.weights),
            )
        if not args.quiet:
            print(
                f"  {b.ccre_id:14s} {b.head:17s} {'; '.join(res['basis_names'])}",
                flush=True,
            )
    if fasta is not None:
        fasta.close()
    # combined results: rewrite their tables once
    from .pipeline import add_annotated_column_combined

    for path, per in combined.items():
        d = os.path.dirname(os.path.abspath(path))
        base = os.path.basename(path)
        stem = base[:-3] if base.endswith(".h5") else os.path.splitext(base)[0]
        tag = stem[len("results") :] if stem.startswith("results") else f".{stem}"
        shown = {k: v[0] for k, v in per.items()}
        for kind in ("membership", "clusters"):
            add_annotated_column_combined(os.path.join(d, f"{kind}{tag}.csv"), shown)
        ann_csv = os.path.join(d, f"basis_annotation{tag}.csv")
        new_rows = [
            {"ccre_id": k[0], "head": k[1], **r}
            for k, v in per.items()
            for r in v[1]
        ]
        if os.path.isfile(ann_csv):
            import csv

            with open(ann_csv, newline="") as fh:
                rd = csv.DictReader(fh)
                existing_cols = list(rd.fieldnames or [])
                kept = [
                    r for r in rd if (r.get("ccre_id"), r.get("head")) not in per
                ]
            all_rows = kept + new_rows
            cols = list(existing_cols)
            for r in new_rows:
                for c in r:
                    if c not in cols:
                        cols.append(c)
            write_csv(ann_csv, all_rows, columns=cols or None)
        else:
            write_csv(ann_csv, new_rows)
    if args.out_csv:
        write_csv(args.out_csv, rows)
        if not args.quiet:
            print(f"\nwrote {args.out_csv}")
    if not args.quiet:
        n_lab = sum(bool(r["label"]) for r in rows)
        print(
            f"\n{n_lab}/{len(rows)} basis vectors labelled "
            f"(min score {args.min_score:g}); redraw dynseq figures to show them"
        )
    return 0


# --------------------------------------------------------------------------- #
# alpha
# --------------------------------------------------------------------------- #
def cmd_stack(args: argparse.Namespace) -> int:
    from .io import write_stacked

    R = write_stacked(args.out, args.input, heads=args.head)
    print(f"wrote {R} cCREs to {args.out}")
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    import glob as _glob
    import re

    from .pipeline import merge_outputs

    tags = sorted(
        {
            m.group(1)
            for f in _glob.glob(os.path.join(args.outdir, "*.shard*of*.*"))
            if (m := re.search(r"(\.shard\d+of\d+)\.", os.path.basename(f)))
        }
    )
    if not tags:
        print(f"no .shard*of* outputs in {args.outdir}", file=sys.stderr)
        return 2
    merge_outputs(args.outdir, tags, accumulate=True)
    print(f"merged {len(tags)} shard(s) in {args.outdir}")
    return 0


def cmd_alpha(args: argparse.Namespace) -> int:
    """Derive alpha from bi-cross-validation instead of guessing it."""
    import numpy as np

    from .alpha_selection import NoUsableFolds, recommend_alpha
    from .backend import get_backend
    from .pipeline import AllExperimentsExcluded, discover_units, prepare_matrix

    heads = [resolve_head(h) for h in args.head]
    backend = get_backend(args.device, args.dtype)
    rows: list[dict[str, Any]] = []
    for path, head, index in discover_units(args.input, heads):
        data = read_shap(path, head, index=index)
        try:
            prep = prepare_matrix(
                data,
                row_scaling=args.row_scaling,
                min_score=args.min_score,
                min_peak_score=args.min_peak_score,
            )
        except AllExperimentsExcluded as exc:
            if not args.quiet:
                print(f"    SKIPPED: {exc}", flush=True)
            continue
        X = prep.X
        try:
            rec = recommend_alpha(
                X,
                max_components=args.max_components,
                n_folds=args.n_folds,
                n_col_folds=args.n_col_folds,
                # the model's channels (8, sign-split), not the input's 4
                n_channels=X.shape[1] // data.length,
                random_state=args.random_state,
                n_restarts=args.n_restarts,
                verbose=False,
                backend=backend,
            )
        except NoUsableFolds as exc:
            # too few experiments to hold any out; record and carry on
            if not args.quiet:
                print(f"    SKIPPED: {data.ccre_id}:{head}: {exc}", flush=True)
            continue
        row = {
            "ccre_id": data.ccre_id,
            "head": head,
            "n_examples": prep.n_kept,
            "M_cv": rec.M_cv,
            "M_1se": rec.M_1se,
            "alpha": rec.alpha,
            "alpha_lo": rec.alpha_lo,
            "alpha_hi": rec.alpha_hi,
            "alpha_abs": rec.alpha_abs,
            "alpha_aic": rec.alpha_aic,
            "alpha_bic": rec.alpha_bic,
            "sq_norm_X": rec.sq_norm_X,
        }
        rows.append(row)
        if not args.quiet:
            print(
                f"[{data.ccre_id}:{head}] N={prep.n_kept:5d}  "
                f"M_cv={rec.M_cv:2d} M_1se={rec.M_1se:2d}  "
                f"alpha in [{rec.alpha_lo:.4g}, {rec.alpha_hi:.4g}] "
                f"-> {rec.alpha:.4g}",
                flush=True,
            )
        if args.cv_csv:
            write_csv(
                os.path.join(args.cv_csv, f"{data.ccre_id}.{head}.bcv.csv"),
                [{"ccre_id": data.ccre_id, "head": head, **r} for r in rec.table()],
            )
    if args.out_csv:
        write_csv(args.out_csv, rows)
        print(f"\nwrote {args.out_csv}")
    rel = np.asarray([r["alpha"] for r in rows], dtype=float)
    rel = rel[np.isfinite(rel)]
    if rel.size:
        print(
            f"\nrecommended alpha across {rel.size} run(s): "
            f"median {np.median(rel):.4g}  (IQR {np.percentile(rel, 25):.4g}"
            f"-{np.percentile(rel, 75):.4g}, range {rel.min():.4g}-{rel.max():.4g})"
        )
        print(
            f"median M_1se = {np.median([r['M_1se'] for r in rows]):.1f}, "
            f"median M_cv = {np.median([r['M_cv'] for r in rows]):.1f}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m MotifCompendium.analysis.factorization.cli",
        description="ss-NMF: simplex-structured non-negative matrix factorization "
        "of per-cCRE SHAP attributions, with simplex-reference "
        "clustering of the resulting weights.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser(
        "run",
        help="fit + assign memberships",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_run_args(run)
    run.set_defaults(func=cmd_run)
    insp = sub.add_parser("inspect", help="list shapes/norms in the input files")
    insp.add_argument("--input", "-i", nargs="+", required=True)
    insp.add_argument("--out-csv", default=None)
    insp.set_defaults(func=cmd_inspect)

    dyn = sub.add_parser(
        "dynseq",
        help="DynSeq tracks of the input SHAP scores, coloured by membership",
        description="Draw the input (4, L) SHAP scores of a cCRE as dynseq tracks "
        "(reference letters scaled by attribution), one track per "
        "experiment, coloured by the membership the model assigned it. "
        "Requires a reference genome FASTA with a .fai index.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    dyn.add_argument(
        "--model",
        "-m",
        nargs="+",
        required=True,
        help="*.model.h5 bundle(s), or a results directory / glob",
    )
    dyn.add_argument(
        "--fasta",
        "-f",
        required=True,
        help="reference genome FASTA (needs <fasta>.fai), e.g. "
        "/oak/stanford/groups/akundaje/cmyun/chromatlas/"
        "reference/hg38/hg38.fa",
    )
    dyn.add_argument(
        "--input",
        "-i",
        default=None,
        help="source SHAP .h5, or the directory holding them "
        "(default: the path recorded in the model bundle)",
    )
    dyn.add_argument(
        "--outdir",
        "-o",
        default=None,
        help="write to <outdir>/<head>/<ccre>.dynseq.png "
        "(default: next to the model bundle)",
    )
    dyn.add_argument(
        "--membership-space",
        default=None,
        choices=["subsets", "uniform", "weights"],
        help="default: the one the run used (uniform for bundles "
        "written before subset memberships)",
    )
    dyn.add_argument(
        "--value-mode",
        default="projected",
        choices=list(VALUE_MODES),
        help="letter height: reference-base score, that score minus "
        "the per-position mean, or the sum over all 4 channels",
    )
    dyn.add_argument("--color-by", default="membership", choices=list(COLOR_BY))
    dyn.add_argument(
        "--per-cluster",
        type=int,
        default=2,
        help="tracks to show per membership (<=0 means all)",
    )
    dyn.add_argument("--max-tracks", type=int, default=24)
    dyn.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="show exactly these experiments (single --model only)",
    )
    dyn.add_argument(
        "--aggregate",
        action="store_true",
        help="one mean track per membership instead of individual "
        "experiments -> <ccre>.dynseq_mean.png",
    )
    dyn.add_argument(
        "--no-reconstruct",
        dest="reconstruct",
        action="store_false",
        help="omit the reconstruction A*B track drawn under each "
        "observed track (on by default; least-squares rescaled "
        "into the drawn units, and where the Pearson r2 is "
        "annotated)",
    )
    dyn.add_argument(
        "--no-basis",
        dest="show_basis",
        action="store_false",
        help="omit the learned basis vector tracks appended at the "
        "bottom of the figure (on by default)",
    )
    dyn.add_argument(
        "--mask-tracks",
        action="store_true",
        help="draw the min_score-masked values the fit was given "
        "instead of the raw unmasked attributions (r2 and the "
        "reconstruction gain follow whichever is drawn)",
    )
    dyn.add_argument(
        "--scaled",
        action="store_true",
        help="draw row-normalised attributions instead of raw input units",
    )
    dyn.add_argument(
        "--shared-scale",
        action="store_true",
        help="one y-scale for all tracks (default: per-track autoscale, "
        "since raw per-experiment norms span ~2 orders of magnitude)",
    )
    dyn.add_argument(
        "--glyph",
        default="auto",
        choices=["auto", "letters", "bars"],
        help="'auto' uses letters up to 400 positions, then bars",
    )
    dyn.add_argument(
        "--no-flip-negative",
        dest="flip_negative",
        action="store_false",
        help="draw negative letters upright below the axis instead of " "mirrored",
    )
    dyn.add_argument(
        "--xlim",
        type=int,
        nargs=2,
        default=None,
        metavar=("START", "END"),
        help="zoom to these 0-based offsets within the core window",
    )
    dyn.add_argument("--width", type=float, default=12.0, help="figure width (inches)")
    dyn.add_argument("--track-height", type=float, default=0.46)
    dyn.add_argument(
        "--check-offsets",
        action="store_true",
        help="don't plot; report whether the reference sequence is "
        "aligned to the attributions (the reference base should "
        "be the top-|SHAP| channel well above chance at shift 0)",
    )
    dyn.add_argument("--quiet", action="store_true")
    dyn.set_defaults(func=cmd_dynseq)

    ann = sub.add_parser(
        "annotate",
        help="label the basis vectors of fitted bundles with known motifs",
        description="Build a MotifCompendium of each bundle's basis vectors and "
        "label every basis vector with its best-matching reference "
        "motif (MotifCompendium annotate_from_pfm_file / "
        "annotate_from_compendium). Updates the bundles in "
        "place and writes <ccre>.basis_annotation.csv and "
        "<ccre>.basis.mc next to them.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ann.add_argument(
        "--model",
        "-m",
        nargs="+",
        required=True,
        help="*.model.h5 bundle(s), or a results directory / glob",
    )
    ann.add_argument(
        "--reference",
        "-r",
        required=True,
        help="PFM or MEME file, TF-MoDISco HDF5, or MotifCompendium .mc",
    )
    ann.add_argument(
        "--fasta",
        "-f",
        default=None,
        help="reference genome FASTA (needs a .fai); required for bundles "
        "fitted on hypothetical SHAP, whose basis is projected onto "
        "the cCRE's sequence before matching",
    )
    ann.add_argument(
        "--input",
        "-i",
        default=None,
        help="source SHAP .h5 (or its directory) for bundles fitted on "
        "projected SHAP (default: the path recorded in the bundle)",
    )
    _add_annotation_args(ann)
    ann.add_argument(
        "--out-csv",
        default=None,
        help="also write one table with every bundle's basis labels",
    )
    ann.add_argument("--quiet", action="store_true")
    ann.set_defaults(func=cmd_annotate)

    stk = sub.add_parser(
        "stack",
        help="stack per-cCRE SHAP files into one (R, N, 4, L) input file",
        description="Write a stacked input file (one array per head, zero-padded "
        "to the largest N and L, with per-cCRE n_experiments / "
        "core_width) from per-cCRE files; `run` reads it like a "
        "directory of files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    stk.add_argument("--input", "-i", nargs="+", required=True)
    stk.add_argument("--out", "-o", required=True, help="stacked .h5 to write")
    stk.add_argument("--head", "-H", nargs="+", default=list(HEADS))
    stk.set_defaults(func=cmd_stack)

    mrg = sub.add_parser(
        "merge",
        help="combine the outputs of `run --shard` jobs",
        description="Concatenate summary / skipped / combined-output CSVs and "
        "results.h5 files tagged .shard{K}of{N} in OUTDIR into "
        "untagged ones.",
    )
    mrg.add_argument("--outdir", "-o", required=True)
    mrg.set_defaults(func=cmd_merge)

    alp = sub.add_parser(
        "alpha",
        help="derive alpha from bi-cross-validation (no guessing)",
        description="Bi-cross-validate the number of basis vectors (hold out a "
        "block of experiments x positions), take the smallest M "
        "within one standard error of the best, and report the exact "
        "alpha interval that selects it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    alp.add_argument("--input", "-i", nargs="+", required=True)
    alp.add_argument("--head", "-H", nargs="+", default=list(HEADS))
    alp.add_argument("--row-scaling", default="l2", choices=list(ROW_SCALINGS))
    alp.add_argument("--min-score", type=float, default=0.01)
    alp.add_argument("--min-peak-score", type=float, default=0.05)
    alp.add_argument("--max-components", type=int, default=12)
    alp.add_argument("--n-folds", type=int, default=4, help="experiment (row) folds")
    alp.add_argument(
        "--n-col-folds",
        type=int,
        default=4,
        help="position (column) folds; positions keep all 4 channels",
    )
    alp.add_argument("--n-restarts", type=int, default=1)
    alp.add_argument("--random-state", type=int, default=0)
    alp.add_argument("--device", default="cpu", help="cpu, cuda or cuda:K")
    alp.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    alp.add_argument("--out-csv", default=None, help="one row per (cCRE, head)")
    alp.add_argument(
        "--cv-csv", default=None, help="directory for the full per-M bi-CV tables"
    )
    alp.add_argument("--quiet", action="store_true")
    alp.set_defaults(func=cmd_alpha)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
