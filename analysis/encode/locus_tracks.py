#!/usr/bin/env python3
"""
Model tracks over one genomic window (default: the MYC promoter and its TSSs), one figure per cell type, laid out like
the manuscript's Figure 3c:

  gene context (canonical GENCODE transcripts) with the window marked, and the window's TSSs (MANE TSS labeled),
  signal tracks        ProCapNet observed / predicted (stranded), ChromBPNet DNase and ATAC observed / predicted /
                       bias-corrected,
  contribution scores  (counts head, DeepLIFT/DeepSHAP projected onto the reference sequence) of ProCapNet, ChromBPNet
                       DNase and ATAC, and BPNet for the TFs whose own motif Fi-NeMo finds in the window, as DynSeq
                       logos (letters scaled by contribution), and
  expanded regions     the same logos over the window's strongest sites, side by side in genomic order, each joined
                       to its band in the full window, with one row of Fi-NeMo hits beneath (the non-overlapping union
                       over the models shown, each hit also shaded as a column through the expanded logos) and each
                       region's position from the MANE TSS.

Expanded regions: bases where a ProCapNet/ChromBPNet contribution exceeds --min-contribution, each widened to the
union hits within --region-flank bp of it, padded by --region-flank bp and merged when closer than --region-merge bp; the strongest
(peak contribution) are kept while they fit in --max-regions and --max-expanded-bp.

Experiments (--all-paths: <run>/raw/all_paths.tsv) are picked per cell type (the manifest's biosample column):
  ProCapNet, ChromBPNet DNase and ChromBPNet ATAC: one experiment each, among those with an observed bigWig,
    predictions and contribution scores (ChromBPNet: or the fold models to compute them), the one with the most
    observed reads in the window. Biosamples whose name matches --exclude-biosample (genetic modifications,
    treatments) are skipped.
  BPNet: one experiment per TF, among those whose own hits fall on a ProCapNet/ChromBPNet hit of the same motif
    cluster in an expanded region: no TF without such a hit shown. Own hits: direct (the pipeline's TF-motif
    annotation) and named for the TF (a token of the cluster label is the TF's family from the run's motif index
    (--motif-index) or its name, or its name is the token plus a numeral/letter: KLF-SP -> SP1, NFY -> NFYA; an MNT
    pattern clustered as KLF-SP does not count). Greedy: each step
    takes the TF that adds the most contribution-weighted hits not yet covered (ties: the most observed ChIP reads),
    until --max-tfs TFs or none adds; a TF whose hits all lose the non-overlapping union to another motif is dropped.
  --experiment ENCSR... forces an experiment into its cell type's slot (for BPNet: the forced experiments replace the
  automatic choice).

Labeled hits come from the run's export (--hits-dir: <run>/encode/export/hits_indexed, <experiment>.counts.hits.
indexed.bed.gz); flagged hits are left out unless --include-flagged. Same-motif overlapping hits cluster into one
non-overlapping union (BPNet: own hits only); the union of the ProCapNet/ChromBPNet hits in the expanded regions,
weighted by contribution, picks the BPNet TFs. Contribution scores and hits are all of the counts head.

Data (defaults are the atlases on Oak; coordinates 0-based, half-open):
  BPNet       <tfatlas>/shap/release_run_1/meanshap/E/counts_mean_shap_scores.h5 (observed reads, for ties:
              <tfatlas>/processed_data/E/E_{plus,minus}.bigWig)
  ChromBPNet  <chromatin-atlas>/<assay>/E/preprocessing/bigWigs/E.bigWig; average predictions from <chromatlas> or
              <vhecht>; counts contribution h5 from <vhecht> or <chromatlas> (else their bigWig). Missing predictions
              or contributions are computed from the manifest's fold models (bpnet-lite; tangermeme deep_lift_shap on
              the bias-free model's counts head), averaged over folds, unless --no-compute-missing.
  ProCapNet   <procap>/data/processed/bigwigs/E_*_{pl,mn}.bigWig, predictions/bpnet/bigwigs/E_{pl,mn}.bigWig,
              attributions/bpnet/bigwigs/E_count.bigWig
Contribution h5 files hold one row per peak window (2114 bp); each base takes the window whose center is nearest.

Outputs (--output-dir):
  locus_tracks_<celltype>.{svg,png}  the figure of each cell type
  locus_tracks_experiments.tsv       the experiments shown, the files each track came from, and (BPNet) the hit
                                     motifs that picked the TF
  locus_tracks_regions.tsv           the expanded regions: coordinates (and from the MANE TSS), peak contribution and
                                     its model, the hits shown (motif:start-end:confidence:models)

  python locus_tracks.py --all-paths <run>/raw/all_paths.tsv --hits-dir <run>/encode/export/hits_indexed \
      --output-dir <run>/analysis/locus_tracks
"""
import argparse
import glob
import gzip
import os
import re
from dataclasses import dataclass, field

import h5py
import hdf5plugin  # noqa: F401  (registers the compression filters of the BPNet contribution files)
import logomaker
import matplotlib
import numpy as np
import pandas as pd
import pyBigWig
import pyfaidx
import pysam

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

DEFAULT_REGION = "chr8:127735250-127736500"
DEFAULT_GTF = "/oak/stanford/groups/akundaje/cmyun/chromatlas/reference/gencode/gencode.v38.annotation.gtf.gz"
DEFAULT_FASTA = "/oak/stanford/groups/akundaje/cmyun/chromatlas/reference/hg38/hg38.fa"
DEFAULT_FONT = "/oak/stanford/groups/akundaje/cmyun/visualization/font/arial.ttf"
DEFAULT_ROOTS = {
    "tfatlas": "/oak/stanford/groups/akundaje/vir/tfatlas",
    "chromatin_atlas": "/oak/stanford/groups/akundaje/projects/chromatin-atlas-2022",
    "chromatlas": "/oak/stanford/groups/akundaje/cmyun/chromatlas",
    "vhecht": "/oak/stanford/groups/akundaje/vhecht/chromatin-atlas-2022",
    "procap": "/oak/stanford/groups/akundaje/ayhe/procap-atlas",
}
DEFAULT_EXCLUDE = r"degron|auxin|knock|CRISPR|shRNA|siRNA|treated|genetically modified"

# Okabe-Ito family hues (as model_counts.py); observed signal is neutral grey so predictions stand out.
FAMILY_COLORS = {"procapnet": "#009E73", "chrombpnet": "#E69F00", "bpnet": "#0072B2"}
OBSERVED_COLOR = "#8C8C8C"
CONTRIB_COLOR = "#303030"
HIGHLIGHT = "#CFE3F3"
HIT_COLORS = {"high": "#B2182B", "low": "#F4A582"}  # Fi-NeMo hit confidence
HIT_BAND = {"high": "#F3DCDE", "low": "#FDEDE5"}  # pale tints of HIT_COLORS: hit columns behind the expanded logos
HIT_INSET = 0.15  # bp trimmed off each side of a hit bar/column so adjacent hits stay apart
HIT_LANE_IN = 0.035  # height of one lane of hit bars (inches)
SEG_GAP_IN, MAX_IN_PER_BP = 0.06, 0.06  # expanded regions: gap between them, widest letter (inches)
LOGO_COLORS = {"A": "#008000", "C": "#0000FF", "G": "#FFA600", "T": "#FF0000"}
INK, MUTED = "#1f1f1f", "#6b6b6b"

SLOTS = [("procapnet", "PROCAP", "ProCapNet"), ("chrombpnet", "DNASE", "ChromBPNet DNase"),
         ("chrombpnet", "ATAC", "ChromBPNet ATAC")]
HIT_COLUMNS = ["chrom", "start", "end", "name", "score", "strand", "thick_start", "thick_end", "rgb", "category",
               "confidence", "head", "pattern", "encodecluster"]
INPUT_LEN, OUTPUT_LEN = 2114, 1000

# Layout, in inches.
FIG_WIDTH, LEFT, RIGHT = 7.5, 1.55, 0.5
PLOT_WIDTH = FIG_WIDTH - LEFT - RIGHT


# ----------------------------------------------------------------------------------------------------------- files
def readable(path) -> bool:
    if not isinstance(path, str) or not path:
        return False
    try:
        with open(path, "rb"):
            return True
    except OSError:
        return False


def first_readable(paths):
    return next((p for p in paths if readable(p)), None)


def first_complete(groups):
    return next((g for g in groups if all(readable(p) for p in g)), None)


def bigwig_values(path: str, chrom: str, start: int, end: int) -> np.ndarray:
    bw = pyBigWig.open(path)
    try:
        if chrom not in bw.chroms():
            return np.zeros(end - start)
        values = np.array(bw.values(chrom, start, end), dtype=float)
    finally:
        bw.close()
    return np.nan_to_num(values)


def contribution_h5_layout(path):
    """The layout of a contribution h5 (None when unreadable or incomplete)."""
    if not readable(path):
        return None
    try:
        with h5py.File(path, "r") as f:
            if not all(k in f for k in ("coords_chrom", "coords_start", "coords_end")):
                return None
            if "hyp_scores" in f and "input_seqs" in f:
                return "bpnet"
            if "projected_shap/seq" in f:
                return "projected"
            if "shap/seq" in f and "raw/seq" in f:
                return "hypothetical"
    except (OSError, KeyError):
        return None
    return None


def nearest_center(rows, starts, region) -> tuple:
    """Per base of the region, the value of the row (window) whose center is nearest; and which bases are covered."""
    _, start, end = region
    out, best = np.zeros(end - start), np.full(end - start, np.inf)
    for row, a in zip(rows, starts):
        lo, hi = max(start, a), min(end, a + row.shape[-1])
        pos = np.arange(lo, hi)
        dist = np.abs(pos + 0.5 - (a + row.shape[-1] / 2))
        better = dist < best[pos - start]
        out[pos[better] - start] = row[pos[better] - a]
        best[pos[better] - start] = dist[better]
    return out, np.isfinite(best)


def contribution_h5_values(path: str, layout: str, region):
    chrom, start, end = region
    with h5py.File(path, "r") as f:
        chroms = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in f["coords_chrom"][:]])
        starts, ends = f["coords_start"][:], f["coords_end"][:]
        idx = np.flatnonzero((chroms == chrom) & (starts < end) & (ends > start))
        if len(idx) == 0:
            return np.zeros(end - start), np.zeros(end - start, bool)
        if layout == "bpnet":  # (N, L, 4) hypothetical scores and one-hot input
            proj = (f["hyp_scores"][idx] * f["input_seqs"][idx]).sum(-1)
        elif layout == "projected":  # (N, 4, L)
            proj = f["projected_shap/seq"][idx].astype(np.float32).sum(1)
        else:
            proj = (f["shap/seq"][idx].astype(np.float32) * f["raw/seq"][idx]).sum(1)
    return nearest_center(proj, starts[idx], region)


def one_hot(seq: str) -> np.ndarray:
    codes = np.frombuffer(seq.upper().encode(), dtype=np.uint8)
    return np.stack([codes == ord(b) for b in "ACGT"]).astype(np.float32)


# ------------------------------------------------------------------------------------------------------ data sources
def track_files(row: pd.Series, roots: dict) -> dict:
    """Candidate files of an experiment's tracks: observed and predicted (lists of alternatives), contributions."""
    e = row["experiment"]
    if row["model"] == "bpnet":
        t = roots["tfatlas"]
        shap = f"{t}/shap/release_run_1/meanshap/{e}"
        return {"observed": [(f"{t}/processed_data/{e}/{e}_plus.bigWig", f"{t}/processed_data/{e}/{e}_minus.bigWig")],
                "predicted": [], "contrib_h5": [f"{shap}/counts_mean_shap_scores.h5"],
                "contrib_bw": [f"{shap}/counts_mean_shap_scores.bw"]}
    if row["model"] == "chrombpnet":
        a = row["assay"]
        cm = f"{roots['chromatlas']}/{a}/{e}/averages_across_folds"
        vh = f"{roots['vhecht']}/{a}/{e}/averages_across_folds"
        return {"observed": [(f"{roots['chromatin_atlas']}/{a}/{e}/preprocessing/bigWigs/{e}.bigWig",)],
                # (full, bias-corrected) pairs; "chrompnet" is the file's real spelling
                "predicted": [(f"{cm}/predictions/average_chrompnet_predictions.bw",
                               f"{cm}/predictions/average_nobias_predictions.bw"),
                              (f"{vh}/average_chrombpnet_predictions.bw", f"{vh}/average_chrombpnet_nobias_predictions.bw")],
                "contrib_h5": [f"{vh}/counts_mean_shap_scores.h5", f"{cm}/counts_mean_shap_scores.h5"],
                "contrib_bw": [f"{cm}/interpret/{e}.counts_scores.bw", f"{cm}/{e}.counts_scores.bw",
                               f"{vh}/counts_mean_shap_scores.bw"]}
    p = roots["procap"]
    observed = [(pl, pl[:-len("_pl.bigWig")] + "_mn.bigWig")
                for pl in sorted(glob.glob(f"{p}/data/processed/bigwigs/{e}_*_pl.bigWig"))]
    return {"observed": observed,
            "predicted": [(f"{p}/predictions/bpnet/bigwigs/{e}_pl.bigWig", f"{p}/predictions/bpnet/bigwigs/{e}_mn.bigWig")],
            "contrib_h5": [],
            "contrib_bw": [f"{p}/attributions/bpnet/bigwigs/{e}_count.bigWig"]}


def has_contributions(files: dict) -> bool:
    return any(contribution_h5_layout(p) for p in files["contrib_h5"]) or first_readable(files["contrib_bw"]) is not None


def fold_models(row: pd.Series):
    """(nobias, bias) model files of each ChromBPNet fold that has both."""
    out = []
    for k in range(int(row.get("n_folds", 0) or 0)):
        nobias, bias = row.get(f"nobias_fold{k}"), row.get(f"bias_fold{k}")
        if readable(nobias) and readable(bias):
            out.append((nobias, bias))
    return out


def hits_path(hits_dir: str, row: pd.Series) -> str:
    return f"{hits_dir}/{row['experiment']}.{row['head']}.hits.indexed.bed.gz"


def load_hits(hits_dir: str, row: pd.Series, region, include_flagged: bool) -> pd.DataFrame:
    chrom, start, end = region
    path = hits_path(hits_dir, row)
    lines = []
    if readable(path):
        tbx = pysam.TabixFile(path)
        try:
            lines = [x.split("\t") for x in tbx.fetch(chrom, start, end)] if chrom in tbx.contigs else []
        finally:
            tbx.close()
    hits = pd.DataFrame([x[:len(HIT_COLUMNS)] for x in lines], columns=HIT_COLUMNS)
    hits[["start", "end"]] = hits[["start", "end"]].astype(int)
    hits = hits[hits["head"] == "counts"]  # counts-head hit calls only (the file name says so; checked anyway)
    if not include_flagged:
        hits = hits[hits["confidence"] != "flag"]
    # the motif's cluster label (e.g. GATA_pos_high), shared across models; a BPNet direct hit's name is its TF instead
    hits["motif"] = hits["encodecluster"].str.replace(r"_\d+$", "", regex=True)
    return hits.reset_index(drop=True)


@dataclass
class Model:
    family: str
    assay: str
    label: str  # e.g. "ChromBPNet DNase", "BPNet MAX"
    row: pd.Series
    files: dict
    hits: pd.DataFrame
    reads: float = 0.0
    signals: list = field(default_factory=list)  # (name, values or (plus, minus), color, source)
    contrib: np.ndarray = None
    contrib_source: str = ""
    contrib_coverage: float = 0.0
    picked_for: str = ""
    tf_family: str = ""  # BPNet: the TF's family (the run's motif index), e.g. SP1 -> SP

    @property
    def experiment(self) -> str:
        return self.row["experiment"]


def observed_reads(files: dict, region):
    chrom, start, end = region
    group = first_complete(files["observed"])
    if group is None:
        return None, 0.0
    return group, float(sum(np.abs(bigwig_values(p, chrom, start, end)).sum() for p in group))


def candidate(row, roots, hits_dir, region, args):
    """A ProCapNet/ChromBPNet Model with its observed reads when the experiment has every input, else None."""
    files = track_files(row, roots)
    can_compute = row["model"] == "chrombpnet" and not args.no_compute_missing and bool(fold_models(row))
    if not ((first_complete(files["predicted"]) or can_compute) and (has_contributions(files) or can_compute)):
        return None
    group, reads = observed_reads(files, region)
    if group is None:
        return None
    return Model(row["model"], row["assay"], "", row, files, load_hits(hits_dir, row, region, args.include_flagged),
                 reads)


def window_inputs(fasta, region, step: int):
    """One-hot inputs centered every `step` bp so that every base of the region is within step/2 of a center."""
    chrom, start, end = region
    centers = [start + step // 2 + step * i for i in range(int(np.ceil((end - start) / step)))]
    x = np.stack([one_hot(str(fasta[chrom][c - INPUT_LEN // 2:c + INPUT_LEN // 2])) for c in centers])
    return x, centers


def predict_chrombpnet(model: Model, fasta, region, device: str):
    """Fold-averaged predicted signal (full and bias-corrected) over the window, from the manifest's fold models."""
    import torch
    from bpnetlite.bpnet import BPNet
    from bpnetlite.chrombpnet import ChromBPNet

    chrom, start, end = region
    x, centers = window_inputs(fasta, region, OUTPUT_LEN)
    x = torch.from_numpy(x).to(device)
    full, nobias = np.zeros((len(centers), OUTPUT_LEN)), np.zeros((len(centers), OUTPUT_LEN))
    folds = fold_models(model.row)
    for nobias_path, bias_path in folds:
        acc = BPNet.from_chrombpnet(nobias_path).to(device).eval()
        net = ChromBPNet(BPNet.from_chrombpnet(bias_path).to(device).eval(), acc).eval()
        with torch.no_grad():
            for out, m in ((full, net), (nobias, acc)):
                profile, counts = m(x)
                probs = torch.softmax(profile.reshape(len(centers), -1), -1)
                out += (probs * torch.exp(counts.reshape(-1, 1))).cpu().numpy()
    stitched = []
    for tiles in (full / len(folds), nobias / len(folds)):
        track = np.zeros(end - start)
        for c, tile in zip(centers, tiles):
            lo = c - OUTPUT_LEN // 2
            a, b = max(lo, start), min(lo + OUTPUT_LEN, end)
            track[a - start:b - start] = tile[a - lo:b - lo]
        stitched.append(track)
    return stitched, f"computed (bpnet-lite, {len(folds)} folds of {os.path.dirname(folds[0][0])})"


def contributions_chrombpnet(model: Model, fasta, region, device: str, n_shuffles: int):
    """Fold-averaged counts-head DeepLIFT/SHAP of the bias-free model over the window, projected."""
    from bpnetlite.bpnet import BPNet, CountWrapper
    import torch
    from tangermeme.deep_lift_shap import deep_lift_shap

    x, centers = window_inputs(fasta, region, 500)
    xt = torch.from_numpy(x)
    folds = fold_models(model.row)
    total = np.zeros(x.shape)
    for nobias_path, _ in folds:
        acc = BPNet.from_chrombpnet(nobias_path).eval()
        total += deep_lift_shap(CountWrapper(acc), xt, n_shuffles=n_shuffles, random_state=0, device=device,
                                verbose=False).cpu().numpy()
    proj = (total / len(folds) * x).sum(1)
    out, _ = nearest_center(proj, [c - INPUT_LEN // 2 for c in centers], region)
    return out, (f"computed (tangermeme deep_lift_shap, {n_shuffles} shuffles, {len(folds)} folds of "
                 f"{os.path.dirname(folds[0][0])})")


def load_tracks(model: Model, region, fasta, args) -> None:
    chrom, start, end = region
    color = FAMILY_COLORS[model.family]
    if model.family != "bpnet":  # BPNet: contributions only
        group = first_complete(model.files["observed"])
        pred = first_complete(model.files["predicted"])
        if model.family == "procapnet":
            for name, files, c in (("observed", group, OBSERVED_COLOR), ("predicted", pred, color)):
                plus, minus = (bigwig_values(p, chrom, start, end) for p in files)
                model.signals.append((name, (np.abs(plus), -np.abs(minus)), c, ";".join(files)))
        else:
            model.signals.append(("observed", bigwig_values(group[0], chrom, start, end), OBSERVED_COLOR, group[0]))
            if pred is not None:
                (full, nobias), source = [bigwig_values(p, chrom, start, end) for p in pred], ";".join(pred)
            else:
                (full, nobias), source = predict_chrombpnet(model, fasta, region, args.device)
            model.signals.append(("predicted", full, color, source))
            model.signals.append(("bias-corrected", nobias, color, source))
    h5 = next((p for p in model.files["contrib_h5"] if contribution_h5_layout(p)), None)
    bw = first_readable(model.files["contrib_bw"])
    if h5 is not None:
        model.contrib, covered = contribution_h5_values(h5, contribution_h5_layout(h5), region)
        model.contrib_source = h5
    elif bw is not None:
        model.contrib = bigwig_values(bw, chrom, start, end)
        covered = model.contrib != 0
        model.contrib_source = bw
    else:
        model.contrib, model.contrib_source = contributions_chrombpnet(model, fasta, region, args.device,
                                                                       args.n_shuffles)
        covered = np.ones(end - start, bool)
    model.contrib_coverage = float(np.mean(covered))


# -------------------------------------------------------------------------------------------- BPNet TF selection
def read_families(path) -> dict:
    """Experiment -> its TF's family (the run's motif index, e.g. SP1 -> SP, MXI1 -> MAX); {} if unreadable."""
    if not readable(path):
        print(f"motif index not readable ({path}): BPNet TFs matched to hit motifs by name only", flush=True)
        return {}
    index = pd.read_csv(path, sep="\t", usecols=["ID", "family"], low_memory=False).dropna().drop_duplicates("ID")
    return dict(zip(index["ID"], index["family"].astype(str)))


def names_tf(motif: str, target, tf_family) -> bool:
    """Whether a hit's motif label names the TF: a token of the label (KLF-SP_pos_high -> KLF, SP) is the TF's family
    or name, or the name is the token plus a numeral and/or one letter (SP -> SP1, NFY -> NFYA, HNF -> HNF4A; not
    SP -> SPI1)."""
    target, tf_family = str(target).upper(), str(tf_family).upper()
    base = re.sub(r"_(pos|neg)_(high|low)$", "", str(motif)).upper()
    for token in filter(None, re.split(r"[-:]+", base)):
        if token in (target, tf_family) or re.fullmatch(rf"{re.escape(token)}(\d+[A-Z]?\d*|[A-Z])", target):
            return True
    return False


def tf_hits(hits: pd.DataFrame, target, tf_family) -> pd.DataFrame:
    """A BPNet model's own hits: direct (the TF's motif by the pipeline's annotation) and named for the TF."""
    direct = hits[hits["category"] == "direct"]
    return direct[np.array([names_tf(x, target, tf_family) for x in direct["motif"]], dtype=bool)]


def union_hits(m) -> pd.DataFrame:
    """The hits a model adds to the union: all of a ProCapNet/ChromBPNet model's, a BPNet model's own (tf_hits)."""
    return tf_hits(m.hits, m.row["target"], m.tf_family) if m.family == "bpnet" else m.hits


def hit_union(models) -> pd.DataFrame:
    """Non-overlapping union of the models' hits (BPNet: only the TF's own, tf_hits): same-motif overlapping hits
    cluster, clusters kept greedily by the number of models calling them (then high confidence, shorter first),
    skipping any that overlap a kept one."""
    clusters = []
    records = [(h.motif, h.start, h.end, h.confidence, m.label) for m in models for h in union_hits(m).itertuples()]
    for motif in sorted({r[0] for r in records}):
        current = None
        for _, s, e, conf, label in sorted((r for r in records if r[0] == motif), key=lambda r: r[1]):
            if current is not None and s < current["end"]:
                current["end"] = max(current["end"], e)
            else:
                current = {"motif": motif, "start": s, "end": e, "models": set(), "n_high": 0}
                clusters.append(current)
            current["models"].add(label)
            current["n_high"] += conf == "high"
    clusters.sort(key=lambda c: (-len(c["models"]), -c["n_high"], c["end"] - c["start"], c["start"]))
    kept = []
    for c in clusters:
        if all(c["end"] <= k["start"] or c["start"] >= k["end"] for k in kept):
            kept.append(c)
    rows = [{"start": c["start"], "end": c["end"], "motif": c["motif"],
             "confidence": "high" if c["n_high"] else "low", "models": ";".join(sorted(c["models"]))} for c in kept]
    return pd.DataFrame(rows, columns=["start", "end", "motif", "confidence", "models"]).sort_values(
        "start").reset_index(drop=True)


def hit_importance(union: pd.DataFrame, models, region) -> np.ndarray:
    """Per union hit: mean |contribution| per bp relative to the window's, summed over the models."""
    _, start, _ = region
    score = np.zeros(len(union))
    for m in models:
        mean = np.abs(m.contrib).mean() + 1e-12
        for i, u in enumerate(union.itertuples()):
            score[i] += np.abs(m.contrib[u.start - start:u.end - start]).mean() / mean
    return score


def bpnet_model(row: pd.Series, roots, hits_dir, region, args, families: dict) -> Model:
    """A BPNet experiment forced with --experiment."""
    files = track_files(row, roots)
    if not has_contributions(files):
        raise ValueError(f"{row['experiment']}: no readable BPNet contribution scores")
    _, reads = observed_reads(files, region)
    return Model("bpnet", row["assay"], f"BPNet {row['target']}", row, files,
                 load_hits(hits_dir, row, region, args.include_flagged), reads, picked_for="--experiment",
                 tf_family=families.get(row["experiment"], ""))


def select_bpnet(rows: pd.DataFrame, union: pd.DataFrame, weight: np.ndarray, roots, hits_dir, region, args,
                 families: dict):
    """BPNet experiments, one per TF, whose own hits (tf_hits: direct, motif label naming the TF) fall on union hits of
    the same motif cluster (greedy)."""
    best = {}  # TF -> (score, Model, covered)
    for _, row in rows.iterrows():
        if not readable(hits_path(hits_dir, row)):
            continue
        hits = load_hits(hits_dir, row, region, args.include_flagged)
        tf_family = families.get(row["experiment"], "")
        direct = tf_hits(hits, row["target"], tf_family)
        covered = {i for i, u in enumerate(union.itertuples())
                   if ((direct["start"] < u.end) & (direct["end"] > u.start) & (direct["motif"] == u.motif)).any()}
        if not covered:
            continue
        files = track_files(row, roots)
        if not has_contributions(files):
            continue
        _, reads = observed_reads(files, region)
        score = (sum(weight[i] for i in covered), reads)
        if row["target"] not in best or score > best[row["target"]][0]:
            model = Model("bpnet", row["assay"], f"BPNet {row['target']}", row, files, hits, reads,
                          tf_family=tf_family)
            best[row["target"]] = (score, model, covered)
    chosen, covered_all = [], set()
    while best and len(chosen) < args.max_tfs:
        gain = {t: sum(weight[i] for i in best[t][2] - covered_all) for t in best}
        tf = max(best, key=lambda t: (gain[t], best[t][0][1]))
        if gain[tf] <= 0:
            break
        _, model, covered = best.pop(tf)
        model.picked_for = ";".join(sorted({union.loc[i, "motif"] for i in covered - covered_all}))
        chosen.append(model)
        covered_all |= covered
    return chosen


def expansion_regions(models, region, threshold: float, flank: int, merge: int, max_regions: int,
                      max_bp: int) -> pd.DataFrame:
    """Regions to expand: bases where a model's contribution exceeds threshold, each widened to the hits of the models'
    non-overlapping union within flank bp of it, padded by flank bp, and merged when closer than merge bp. The strongest
    (peak contribution) are kept while they fit in max_regions and max_bp; returned in genomic order."""
    _, start, end = region
    stack = np.stack([m.contrib for m in models])
    score = stack.max(0)
    union = hit_union(models)
    strong = np.flatnonzero(score > threshold) + start
    if not len(strong):
        print(f"  no contribution above {threshold}; expanding the strongest base ({score.max():.3g})", flush=True)
        strong = [int(np.argmax(score)) + start]
    intervals = []
    for p in strong:
        a, b = p, p + 1
        over = union[(union["start"] < b + flank) & (union["end"] > a - flank)]  # hits within the flank: whole
        if len(over):
            a, b = min(a, int(over["start"].min())), max(b, int(over["end"].max()))
        intervals.append([max(start, a - flank), min(end, b + flank)])
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + merge:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    rows = []
    for a, b in merged:
        part = stack[:, a - start:b - start]
        k, j = np.unravel_index(np.argmax(part), part.shape)
        rows.append({"start": a, "end": b, "peak": float(part[k, j]), "peak_model": models[k].label,
                     "peak_position": a + int(j)})
    ranked = pd.DataFrame(rows).sort_values(["peak", "start"], ascending=[False, True])
    kept, width = [], 0
    for r in ranked.itertuples():
        if kept and (len(kept) >= max_regions or width + r.end - r.start > max_bp):
            continue
        kept.append(r.Index)
        width += r.end - r.start
    return ranked.loc[kept].sort_values("start").reset_index(drop=True)


def overlapping(df: pd.DataFrame, regions: pd.DataFrame) -> pd.DataFrame:
    """Rows of df (start, end) overlapping any region."""
    mask = np.zeros(len(df), bool)
    for r in regions.itertuples():
        mask |= (df["start"].to_numpy() < r.end) & (df["end"].to_numpy() > r.start)
    return df[mask].reset_index(drop=True)


def drop_uncalled(models, regions: pd.DataFrame):
    """Drop automatically picked BPNet models none of whose hits make the union shown in the expanded regions (a
    same-place hit of another motif can win the non-overlapping union); repeat until every BPNet model is called for."""
    while True:
        shown = overlapping(hit_union(models), regions)
        called = {label for labels in shown["models"] for label in labels.split(";")}
        drop = {id(m) for m in models
                if m.family == "bpnet" and m.picked_for != "--experiment" and m.label not in called}
        if not drop:
            return models
        for m in models:
            if id(m) in drop:
                print(f"  {m.label} {m.experiment} dropped: none of its hits is shown in the expanded regions",
                      flush=True)
        models = [m for m in models if id(m) not in drop]


# -------------------------------------------------------------------------------------------------- annotation
def gtf_attribute(attrs: str, key: str) -> str:
    m = re.search(rf'{key} "([^"]+)"', attrs)
    return m.group(1) if m else ""


def read_gtf(path: str, chrom: str, start: int, end: int) -> pd.DataFrame:
    """Transcripts and exons overlapping [start, end) (the GTF is grouped by chromosome)."""
    rows, seen = [], False
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line.startswith(chrom + "\t"):
                if seen and not line.startswith("#"):
                    break
                continue
            seen = True
            parts = line.rstrip("\n").split("\t")
            if parts[2] not in ("transcript", "exon"):
                continue
            s, e = int(parts[3]) - 1, int(parts[4])
            if e <= start or s >= end:
                continue
            attrs = parts[8]
            rows.append({"feature": parts[2], "start": s, "end": e, "strand": parts[6],
                         "gene": gtf_attribute(attrs, "gene_name"), "transcript": gtf_attribute(attrs, "transcript_name"),
                         "tags": set(re.findall(r'tag "([^"]+)"', attrs))})
    return pd.DataFrame(rows, columns=["feature", "start", "end", "strand", "gene", "transcript", "tags"])


def gene_tss(genes: pd.DataFrame, gene: str) -> pd.DataFrame:
    """The gene's basic transcripts with their TSS (0-based) and whether each is the MANE Select transcript."""
    tx = genes[(genes["feature"] == "transcript") & (genes["gene"] == gene)
               & genes["tags"].map(lambda t: "basic" in t)].copy()
    tx["tss"] = np.where(tx["strand"] == "+", tx["start"], tx["end"] - 1)
    tx["mane"] = tx["tags"].map(lambda t: "MANE_Select" in t)
    return tx


# --------------------------------------------------------------------------------------------------------- plotting
def fmt(v: float) -> str:
    return f"{v:.2g}" if abs(v) < 10 else f"{v:.0f}"


class Layout:
    """Stacks panels top to bottom; heights in inches."""

    def __init__(self):
        self.items = []

    def add(self, key, height, gap=0.0):
        self.items.append((key, height, gap))

    def place(self):
        y, rects = 0.0, {}
        for key, height, gap in self.items:
            y += gap
            rects[key] = (y, height)
            y += height
        return rects, y


def axes_at(fig, height_total, top, height, left=LEFT, width=PLOT_WIDTH):
    return fig.add_axes([left / FIG_WIDTH, 1 - (top + height) / height_total, width / FIG_WIDTH, height / height_total])


def fig_x(ax, x):
    x0, x1 = ax.get_xlim()
    box = ax.get_position()
    return box.x0 + (x - x0) / (x1 - x0) * box.width


def clean(ax):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def range_labels(ax, lo, hi):
    x = 1 + 0.05 / (ax.get_position().width * ax.figure.get_figwidth())  # 0.05 in right of the axes, however narrow
    ax.text(x, 1.0, fmt(hi), transform=ax.transAxes, ha="left", va="top", fontsize=4.5, color=MUTED)
    if lo < 0:
        ax.text(x, 0.0, "−" + fmt(-lo), transform=ax.transAxes, ha="left", va="bottom", fontsize=4.5, color=MUTED)


def draw_signal(ax, values, color, region):
    _, start, end = region
    xs = np.arange(start, end + 1)
    parts = values if isinstance(values, tuple) else (values,)
    for part in parts:
        ax.fill_between(xs, 0, np.append(part, part[-1]), step="post", color=color, lw=0)
    lo = min(min(float(np.min(p)) for p in parts), 0.0)
    hi = max(float(np.max(p)) for p in parts)
    hi = hi if hi > 0 else 1.0
    ax.set_ylim(lo * 1.05, hi * 1.05)
    ax.set_xlim(start, end)
    clean(ax)
    ax.axhline(0, color="#BDBDBD", lw=0.3, zorder=0)
    range_labels(ax, lo, hi)


def bent_arrow(ax, x, direction, length, color, y0=0.1, y1=0.75, lw=0.8):
    ax.plot([x, x], [y0, y1], color=color, lw=lw, solid_capstyle="butt")
    ax.annotate("", xy=(x + direction * length, y1), xytext=(x, y1),
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "mutation_scale": 5, "shrinkA": 0,
                            "shrinkB": 0})


def draw_context(ax, genes: pd.DataFrame, context, region):
    c_start, c_end = context
    _, start, end = region
    ax.set_xlim(c_start, c_end)
    ax.set_ylim(-1.2, 1.4)
    clean(ax)
    canon = genes[(genes["feature"] == "transcript") & genes["tags"].map(lambda t: "Ensembl_canonical" in t)]
    span = c_end - c_start
    for t in canon.itertuples():
        exons = genes[(genes["feature"] == "exon") & (genes["transcript"] == t.transcript)]
        a, b = max(t.start, c_start), min(t.end, c_end)
        ax.plot([a, b], [0, 0], color=INK, lw=0.6)
        for xc in np.arange(a + span * 0.02, b - span * 0.01, span * 0.04):
            d = span * 0.006 * (1 if t.strand == "+" else -1)
            ax.plot([xc - d, xc, xc - d], [0.18, 0, -0.18], color=INK, lw=0.4)
        for ex in exons.itertuples():
            ax.add_patch(Rectangle((ex.start, -0.4), ex.end - ex.start, 0.8, color=INK, lw=0))
        ax.text((a + b) / 2, 0.55, t.gene, ha="center", va="bottom", fontsize=6.5, style="italic", color=INK)
    ax.add_patch(Rectangle((start, -1.0), end - start, 2.0, facecolor="none", edgecolor="#D55E00", lw=0.8))
    ax.text(c_start, -1.15, f"{c_start + 1:,}", ha="left", va="top", fontsize=5, color=MUTED)
    ax.text(c_end, -1.15, f"{c_end:,}", ha="right", va="top", fontsize=5, color=MUTED)


def draw_tss(ax, tss: pd.DataFrame, gene: str, region, offset=0.5):
    """TSS arrows of the gene's basic transcripts in the region: MANE TSS black (labeled), the others grey. Base p
    is drawn at p + offset (tracks: bases span [p, p + 1); logos: centered on p)."""
    _, start, end = region
    ax.set_xlim(start, end)
    ax.set_ylim(-0.5, 1.2)
    clean(ax)
    tss = tss[(tss["tss"] >= start) & (tss["tss"] < end)]
    length = (end - start) * 0.025
    for t in tss[~tss["mane"]].drop_duplicates("tss").itertuples():
        bent_arrow(ax, t.tss + offset, 1 if t.strand == "+" else -1, length, "#A0A0A0", y1=0.55, lw=0.6)
    for t in tss[tss["mane"]].itertuples():
        bent_arrow(ax, t.tss + offset, 1 if t.strand == "+" else -1, length, INK, y1=0.75)
        ax.text(t.tss + offset, 0.85, f"{gene} TSS (MANE)", ha="center", va="bottom", fontsize=6, color=INK)


def draw_logo(ax, values, seq, x0, lo, hi):
    """Contribution logo of seq with base i centered at x0 + i."""
    df = pd.DataFrame(one_hot(seq).T * values[:, None], columns=list("ACGT"), index=np.arange(x0, x0 + len(seq)))
    logomaker.Logo(df, ax=ax, color_scheme=LOGO_COLORS, show_spines=False, baseline_width=0.3, vpad=0.02,
                   width=0.9)
    ax.set_xlim(x0 - 0.5, x0 + len(seq) - 0.5)
    ax.set_ylim(lo, hi)
    ax.set_xticks([])
    ax.set_yticks([])


def display_label(name: str) -> str:
    """KLF-SP_pos_high -> KLF-SP; X_neg_low -> X (neg)."""
    m = re.fullmatch(r"(.*)_(pos|neg)_(high|low)", name)
    if m is None:
        return name
    return m.group(1) if m.group(2) == "pos" else f"{m.group(1)} (neg)"


def draw_hit_bars(ax, hits: pd.DataFrame, lo: float, hi: float, shift: float, inset: float = 0.0):
    """Fi-NeMo hits as bars at the top of the axes, base p spanning [p + shift, p + 1 + shift), trimmed by inset bp."""
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1)
    clean(ax)
    lane = HIT_LANE_IN / (ax.get_position().height * ax.figure.get_figheight())
    for h in hits.itertuples():
        a, b = max(h.start + shift, lo) + inset, min(h.end + shift, hi) - inset
        if b > a:
            ax.add_patch(Rectangle((a, 1 - lane), b - a, 0.75 * lane, color=HIT_COLORS.get(h.confidence, "#9E9E9E"),
                                   lw=0))


def place_labels(fig, items, y_top: float, row_height: float, rows: int, x_min: float, x_max: float,
                 fontsize: float, color=INK):
    """Labels (figure x of the center, text) in up to `rows` staggered rows from figure y y_top down, each in the
    first row where it clears the previous label; a label that fits no row is left out."""
    row_right = [-np.inf] * rows
    for x, text in sorted(items):
        half = len(text) * fontsize * 0.3 / 72 / fig.get_figwidth()  # ~0.6 em per character
        x = min(max(x, x_min + half), x_max - half)
        for r in range(rows):
            if x - half >= row_right[r]:
                fig.text(x, y_top - r * row_height, text, ha="center", va="top", fontsize=fontsize, color=color)
                row_right[r] = x + half + 0.02 / fig.get_figwidth()
                break


def plot_celltype(celltype: str, models, genes: pd.DataFrame, region, regions: pd.DataFrame, fasta, args, out_stem):
    chrom, start, end = region
    spans = list(zip(regions["start"], regions["end"]))
    context = (max(0, (start + end) // 2 - args.context // 2), (start + end) // 2 + args.context // 2)
    tss = gene_tss(genes, args.gene)
    mane = tss.loc[tss["mane"] & (tss["tss"] >= start) & (tss["tss"] < end), "tss"]
    mane_tss = int(mane.iloc[0]) if len(mane) else None
    signal_models = [m for m in models if m.signals]

    lay = Layout()
    lay.add("title", 0.25)
    lay.add("context", 0.5, gap=0.05)
    lay.add("tss", 0.32, gap=0.3)
    lay.add("scale", 0.2, gap=0.02)
    lay.add("signal_header", 0.16, gap=0.06)
    for gi, m in enumerate(signal_models):
        for si in range(len(m.signals)):
            lay.add(("signal", gi, si), 0.3, gap=0.1 if si == 0 and gi > 0 else 0.03)
    lay.add("contrib_header", 0.16, gap=0.16)
    for gi in range(len(models)):
        lay.add(("contrib", gi), 0.4, gap=0.04)
    for gi in range(len(models)):
        lay.add(("zoom", gi), 0.45, gap=0.6 if gi == 0 else 0.05)
    lay.add("zoom_hits", HIT_LANE_IN + 3 * 5.5 / 72 * 1.25 + 0.04, gap=0.06)
    lay.add("zoom_ruler", 2 * 5 / 72 * 1.25 + 0.08, gap=0.02)
    lay.add("footer", 0.36, gap=0.12)
    rects, total = lay.place()

    fig = plt.figure(figsize=(FIG_WIDTH, total))
    region_text = f"{chrom}:{start + 1:,}-{end:,}"

    def text_at(key, s, **kw):
        t, hh = rects[key]
        fig.text(0.1 / FIG_WIDTH, 1 - (t + hh / 2) / total, s, va="center", **kw)

    text_at("title", f"{celltype} · {args.gene} promoter · {region_text} (hg38)", fontsize=9, color=INK)
    ax_ctx = axes_at(fig, total, *rects["context"])
    draw_context(ax_ctx, genes, context, region)
    ax_tss = axes_at(fig, total, *rects["tss"])
    draw_tss(ax_tss, tss, args.gene, region)
    y_top, y_bot = ax_ctx.get_position().y0, ax_tss.get_position().y1
    fig.patches.append(Polygon([(fig_x(ax_ctx, start), y_top), (fig_x(ax_ctx, end), y_top),
                                (fig_x(ax_tss, end), y_bot), (fig_x(ax_tss, start), y_bot)],
                               closed=True, transform=fig.transFigure, facecolor="#F2F2F2", edgecolor="none",
                               zorder=-1))
    ax_scale = axes_at(fig, total, *rects["scale"])
    ax_scale.set_xlim(start, end)
    ax_scale.set_ylim(0, 1)
    clean(ax_scale)
    ax_scale.text(start, 0.5, region_text, fontsize=6, color=MUTED, va="center", ha="left")
    ax_scale.plot([end - 100, end], [0.5, 0.5], color=INK, lw=1)
    ax_scale.text(end - 105, 0.5, "100 bp", fontsize=6, color=INK, va="center", ha="right")

    def side_label(ax, text, color, fontsize=6):
        ax.text(-0.04 / (ax.get_position().width * FIG_WIDTH), 0.5, text, transform=ax.transAxes, ha="right",
                va="center", fontsize=fontsize, color=color)

    text_at("signal_header", "Signal (ProCapNet: + strand up, − strand down)", fontsize=7.5, color=INK)
    tss_axes = []
    for gi, m in enumerate(signal_models):
        for si, (name, values, color, _src) in enumerate(m.signals):
            ax = axes_at(fig, total, *rects[("signal", gi, si)])
            draw_signal(ax, values, color, region)
            side_label(ax, name, MUTED, 5.5)
            tss_axes.append(ax)
        tops = [rects[("signal", gi, si)] for si in range(len(m.signals))]
        yc = 1 - (tops[0][0] + tops[-1][0] + tops[-1][1]) / 2 / total
        fig.text(0.1 / FIG_WIDTH, yc, f"{m.label}\n{m.experiment}", fontsize=6.5, va="center",
                 color=FAMILY_COLORS[m.family], linespacing=1.3)

    text_at("contrib_header", "Contribution scores (counts head, DeepLIFT/DeepSHAP)", fontsize=7.5, color=INK)
    # full window as DynSeq logos (base p centered on p; the signal tracks above span [p, p + 1))
    contrib_axes = []
    window_seq = str(fasta[chrom][start:end]).upper()
    for gi, m in enumerate(models):
        ax = axes_at(fig, total, *rects[("contrib", gi)])
        hi = max(float(m.contrib.max()), 0.0) or 1.0
        lo = min(float(m.contrib.min()), -0.05 * hi)
        draw_logo(ax, m.contrib, window_seq, start, lo * 1.05, hi * 1.05)
        for a, b in spans:
            ax.axvspan(a - 0.5, b - 0.5, color=HIGHLIGHT, lw=0, zorder=-1)
        if mane_tss is not None:
            ax.axvline(mane_tss, color="#9E9E9E", lw=0.4, ls=(0, (2, 2)), zorder=-1)
        side_label(ax, m.label if m.family != "bpnet" else f"{m.label} ({m.experiment})",
                   FAMILY_COLORS[m.family])
        range_labels(ax, lo * 1.05, hi * 1.05)
        contrib_axes.append(ax)
    if mane_tss is not None:
        for ax in tss_axes:
            ax.axvline(mane_tss + 0.5, color="#9E9E9E", lw=0.4, ls=(0, (2, 2)), zorder=-1)

    # the expanded regions, side by side in genomic order, each as wide as its bp (up to MAX_IN_PER_BP)
    widths = [b - a for a, b in spans]
    per_bp = min(MAX_IN_PER_BP, (PLOT_WIDTH - SEG_GAP_IN * (len(spans) - 1)) / sum(widths))
    lefts = list(LEFT + np.cumsum([0] + [w * per_bp + SEG_GAP_IN for w in widths[:-1]]))
    shown = overlapping(hit_union(models), regions).rename(columns={"motif": "name"})
    band_top = rects[("zoom", 0)][0]
    band_height = rects["zoom_hits"][0] + 0.25 * HIT_LANE_IN - band_top
    segment_axes = [[] for _ in models]
    hit_axes = []
    for si, (a, b) in enumerate(spans):
        geometry = {"left": lefts[si], "width": widths[si] * per_bp}
        lo, hi = a - 0.5, b - 0.5
        here = shown[(shown["start"] < b) & (shown["end"] > a)]
        # each hit as a pale column from the top expanded row down to its bar, behind the letters (as in Figure 3c)
        ax_bands = axes_at(fig, total, band_top, band_height, **geometry)
        ax_bands.set_zorder(-1)
        ax_bands.set_xlim(lo, hi)
        ax_bands.set_ylim(0, 1)
        clean(ax_bands)
        for h in here.itertuples():
            ax_bands.axvspan(max(h.start, a) - 0.5 + HIT_INSET, min(h.end, b) - 0.5 - HIT_INSET,
                             color=HIT_BAND.get(h.confidence, "#EEEEEE"), lw=0)
        seq = str(fasta[chrom][a:b]).upper()
        for gi, m in enumerate(models):
            ax = axes_at(fig, total, *rects[("zoom", gi)], **geometry)
            ax.patch.set_visible(False)
            draw_logo(ax, m.contrib[a - start:b - start], seq, a, 0, 1)
            if mane_tss is not None and a <= mane_tss < b:
                ax.axvline(mane_tss, color="#9E9E9E", lw=0.4, ls=(0, (2, 2)), zorder=-1)
            segment_axes[gi].append(ax)
        ax_hits = axes_at(fig, total, *rects["zoom_hits"], **geometry)
        ax_hits.patch.set_visible(False)
        draw_hit_bars(ax_hits, here, lo, hi, -0.5, inset=HIT_INSET)
        hit_axes.append(ax_hits)
    for gi, m in enumerate(models):  # one scale per model across its regions
        values = np.concatenate([m.contrib[a - start:b - start] for a, b in spans])
        hi = max(float(values.max()), 0.0) or 1.0
        lo = min(float(values.min()), -0.05 * hi)
        for ax in segment_axes[gi]:
            ax.set_ylim(lo * 1.05, hi * 1.05)
        side_label(segment_axes[gi][0], m.label, FAMILY_COLORS[m.family])
        range_labels(segment_axes[gi][-1], lo * 1.05, hi * 1.05)
    side_label(hit_axes[0], "Fi-NeMo hits", INK)

    # hit labels under the bars, and each region's position (bp from the MANE TSS) under those, across all regions
    x_min, x_max = hit_axes[0].get_position().x0, hit_axes[-1].get_position().x1
    labels = []
    for h in shown.itertuples():
        si = next(i for i, (a, b) in enumerate(spans) if h.start < b and h.end > a)
        a, b = spans[si]
        labels.append((fig_x(hit_axes[si], (max(h.start, a) + min(h.end, b)) / 2 - 0.5), display_label(h.name)))
    hits_top = rects["zoom_hits"][0]
    place_labels(fig, labels, 1 - (hits_top + HIT_LANE_IN + 0.03) / total, 5.5 / 72 * 1.25 / total, 3, x_min, x_max,
                 5.5)
    ruler_top = rects["zoom_ruler"][0]
    ref = mane_tss if mane_tss is not None else (start + end) // 2
    positions = []
    for si, (a, b) in enumerate(spans):
        y = 1 - (ruler_top + 0.02) / total
        fig.lines.append(plt.Line2D([fig_x(hit_axes[si], a - 0.5), fig_x(hit_axes[si], b - 0.5)], [y, y],
                                    transform=fig.transFigure, color=MUTED, lw=0.4))
        if mane_tss is not None and a <= mane_tss < b:
            positions.append((fig_x(hit_axes[si], mane_tss), "TSS"))
        else:
            positions.append((fig_x(hit_axes[si], (a + b - 1) / 2), f"{(a + b - 1) // 2 - ref:+d}"))
    place_labels(fig, positions, 1 - (ruler_top + 0.05) / total, 5 / 72 * 1.25 / total, 2, x_min, x_max, 5, MUTED)
    fig.text(LEFT / FIG_WIDTH - 0.04 / FIG_WIDTH, 1 - (ruler_top + 0.05) / total,
             "bp from TSS" if mane_tss is not None else "bp from center", ha="right", va="top", fontsize=5,
             color=MUTED)

    # full-window bands -> expanded regions
    y_top, y_bot = contrib_axes[-1].get_position().y0, segment_axes[0][0].get_position().y1
    for si, (a, b) in enumerate(spans):
        box = segment_axes[0][si].get_position()
        corners = [(fig_x(contrib_axes[-1], a - 0.5), y_top), (fig_x(contrib_axes[-1], b - 0.5), y_top),
                   (box.x1, y_bot), (box.x0, y_bot)]
        fig.patches.append(Polygon(corners, closed=True, transform=fig.transFigure, facecolor=HIGHLIGHT,
                                   edgecolor="none", alpha=0.7, zorder=-1))

    text_at("footer", "Observed signal in grey, model predictions in the model's color; bias-corrected: ChromBPNet "
                      "without its bias model. Contribution scores as DynSeq logos (each row on its own scale).\n"
                      f"Blue bands: regions expanded below (a model's contribution > {args.min_contribution:g}; the "
                      f"strongest, at most {args.max_regions} regions / {args.max_expanded_bp} bp). Fi-NeMo hits "
                      "(bars, and shaded columns over the expanded logos):\nnon-overlapping union over the models shown "
                      "(BPNet: the TF's own motif; dark: high confidence, light: low; flagged hits left out). "
                      "Dotted line: MANE TSS.",
            fontsize=5.5, color=MUTED, linespacing=1.4)
    fig.savefig(out_stem + ".png", dpi=args.dpi)
    fig.savefig(out_stem + ".svg")
    plt.close(fig)


# -------------------------------------------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all-paths", required=True, help="The run's model manifest, <run>/raw/all_paths.tsv")
    parser.add_argument("--hits-dir", required=True, help="Labeled hits, <run>/encode/export/hits_indexed")
    parser.add_argument("--motif-index", default=None,
                        help="The run's motif index (TF families), default <run>/encode/metadata/"
                             "motifcompendium_encodecluster_motif_index.tsv next to --hits-dir")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--celltypes", nargs="+", default=["K562", "HepG2", "liver", "A549"],
                        help="Biosamples (the manifest's biosample column), one figure each")
    parser.add_argument("--region", default=DEFAULT_REGION, help="The window, chrom:start-end (0-based, half-open)")
    parser.add_argument("--gene", default="MYC", help="The gene whose TSSs are drawn")
    parser.add_argument("--min-contribution", type=float, default=0.009,
                        help="Expand regions where a ProCapNet/ChromBPNet contribution score exceeds this")
    parser.add_argument("--region-flank", type=int, default=3, help="bp added on each side of an expanded region")
    parser.add_argument("--region-merge", type=int, default=5, help="Merge expanded regions closer than this (bp)")
    parser.add_argument("--max-regions", type=int, default=10, help="Most expanded regions (the strongest first)")
    parser.add_argument("--max-expanded-bp", type=int, default=200, help="Most bp over all expanded regions")
    parser.add_argument("--context", type=int, default=15000, help="Width of the gene context panel (bp)")
    parser.add_argument("--gtf", default=DEFAULT_GTF)
    parser.add_argument("--fasta", default=DEFAULT_FASTA)
    parser.add_argument("--max-tfs", type=int, default=5, help="Most BPNet TFs per cell type")
    parser.add_argument("--experiment", action="append", default=[],
                        help="Force an experiment into its cell type's slot (repeatable)")
    parser.add_argument("--include-flagged", action="store_true", help="Keep flagged hits when picking BPNet TFs")
    parser.add_argument("--exclude-biosample", default=DEFAULT_EXCLUDE,
                        help="Regex on biosample_name of ProCapNet/ChromBPNet experiments to skip")
    parser.add_argument("--no-compute-missing", action="store_true",
                        help="Skip ChromBPNet experiments without stored predictions or contributions instead of "
                             "computing them from the fold models")
    parser.add_argument("--n-shuffles", type=int, default=20, help="Shuffles for computed DeepLIFT/SHAP")
    parser.add_argument("--device", default="cpu", help="Torch device for computed predictions and contributions")
    for key, path in DEFAULT_ROOTS.items():
        parser.add_argument(f"--{key.replace('_', '-')}-dir", default=path)
    parser.add_argument("--font-path", default=DEFAULT_FONT, help="The figure's font (Arial)")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    if os.path.exists(args.font_path):
        fm.fontManager.addfont(args.font_path)
        plt.rcParams["font.family"] = fm.FontProperties(fname=args.font_path).get_name()
    plt.rcParams["svg.fonttype"] = "none"
    os.makedirs(args.output_dir, exist_ok=True)
    roots = {key: getattr(args, f"{key}_dir") for key in DEFAULT_ROOTS}
    m = re.fullmatch(r"([^:]+):([\d,]+)-([\d,]+)", args.region)
    if m is None:
        raise ValueError(f"--region must be chrom:start-end, got {args.region}")
    region = (m.group(1), int(m.group(2).replace(",", "")), int(m.group(3).replace(",", "")))
    chrom, start, end = region

    paths = pd.read_csv(args.all_paths, sep="\t", low_memory=False)
    paths = paths[paths["head"] == "counts"].drop_duplicates("experiment")
    forced = set(args.experiment)
    unknown = forced - set(paths["experiment"])
    if unknown:
        raise ValueError(f"--experiment not in the manifest: {sorted(unknown)}")
    fasta = pyfaidx.Fasta(args.fasta)
    families = read_families(args.motif_index or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(args.hits_dir))), "metadata",
        "motifcompendium_encodecluster_motif_index.tsv"))
    context = (max(0, (start + end) // 2 - args.context // 2), (start + end) // 2 + args.context // 2)
    print(f"reading {args.gtf} around {chrom}:{context[0]}-{context[1]}", flush=True)
    genes = read_gtf(args.gtf, chrom, *context)

    tss = gene_tss(genes, args.gene)
    mane = tss.loc[tss["mane"] & (tss["tss"] >= start) & (tss["tss"] < end), "tss"]
    ref = int(mane.iloc[0]) if len(mane) else (start + end) // 2

    experiments, region_rows = [], []
    for celltype in args.celltypes:
        cell = paths[paths["biosample"] == celltype]
        if cell.empty:
            print(f"{celltype}: no experiments in the manifest; skipped", flush=True)
            continue
        models = []
        for family, assay, label in SLOTS:
            rows = cell[(cell["model"] == family) & (cell["assay"] == assay)]
            pinned = rows[rows["experiment"].isin(forced)]
            if pinned.empty:
                names = rows["biosample_name"].fillna("")
                rows = rows[~names.str.contains(args.exclude_biosample, case=False, regex=True)]
            else:
                rows = pinned
            cands = [c for c in (candidate(r, roots, args.hits_dir, region, args) for _, r in rows.iterrows()) if c]
            if not cands:
                print(f"{celltype}: no usable {label} experiment ({len(rows)} candidates)", flush=True)
                continue
            best = max(cands, key=lambda c: c.reads)
            best.label = label
            models.append(best)
        if not models:
            print(f"{celltype}: no ProCapNet/ChromBPNet experiment; skipped", flush=True)
            continue
        for m in models:
            load_tracks(m, region, fasta, args)
        # regions to expand, from the ProCapNet/ChromBPNet contributions; BPNet TFs only for the hits shown there
        regions = expansion_regions(models, region, args.min_contribution, args.region_flank, args.region_merge,
                                    args.max_regions, args.max_expanded_bp)
        union = overlapping(hit_union(models), regions)
        bp_rows = cell[cell["model"] == "bpnet"]
        forced_bp = bp_rows[bp_rows["experiment"].isin(forced)]
        if len(forced_bp):  # forced TFs replace the selection, whether or not their hits match
            bpnet = [bpnet_model(row, roots, args.hits_dir, region, args, families) for _, row in forced_bp.iterrows()]
        else:
            bpnet = select_bpnet(bp_rows, union, hit_importance(union, models, region), roots, args.hits_dir,
                                 region, args, families)
        for m in bpnet:
            load_tracks(m, region, fasta, args)
        models = drop_uncalled(models + bpnet, regions)
        print(f"{celltype}: " + ", ".join(f"{m.label} {m.experiment}" for m in models), flush=True)
        print("  expanded: " + ", ".join(f"{r.start - ref:+d}..{r.end - ref:+d}" for r in regions.itertuples()),
              flush=True)
        stem = os.path.join(args.output_dir, f"locus_tracks_{celltype}")
        plot_celltype(celltype, models, genes, region, regions, fasta, args, stem)
        print(f"  wrote {stem}.png/.svg", flush=True)
        shown = overlapping(hit_union(models), regions)
        for r in regions.itertuples():
            here = shown[(shown["start"] < r.end) & (shown["end"] > r.start)]
            region_rows.append({"celltype": celltype, "chrom": chrom, "start": r.start, "end": r.end,
                                "start_from_ref": r.start - ref, "end_from_ref": r.end - ref,
                                "peak_contribution": round(r.peak, 5), "peak_model": r.peak_model,
                                "peak_position": r.peak_position,
                                "hits": ";".join(f"{display_label(h.motif)}:{h.start}-{h.end}:{h.confidence}:{h.models}"
                                                 for h in here.itertuples())})
        for m in models:
            experiments.append({
                "celltype": celltype, "track": m.label, "family": m.family, "assay": m.assay,
                "experiment": m.experiment, "target": m.row.get("target", ""),
                "biosample_name": m.row.get("biosample_name", ""), "observed_reads": round(m.reads, 1),
                "picked_for_motifs": m.picked_for, "contrib_coverage": round(m.contrib_coverage, 3),
                **{f"{name}_source": src for name, _v, _c, src in m.signals}, "contrib_source": m.contrib_source})
    pd.DataFrame(experiments).to_csv(os.path.join(args.output_dir, "locus_tracks_experiments.tsv"), sep="\t",
                                     index=False)
    pd.DataFrame(region_rows).to_csv(os.path.join(args.output_dir, "locus_tracks_regions.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    main()
