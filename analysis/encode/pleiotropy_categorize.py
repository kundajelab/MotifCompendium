#!/usr/bin/env python3
"""
The sharing category of every (cCRE, head) ss-NMF model of the pleiotropy analysis: how the motifs of a cCRE are shared
across the clusters (experiment subsets) its factorization splits the experiments into. A port of Pooja's 2026-11-20
categorizer (categorize_sharing_structure.py, "shared rescue + gapped seqlets", with built-in seed consensus; plus the
helpers it imports from categorize_sharing_axis.py and sharing_null.py), on the library's ss-NMF results.

Per model: M is the factorization's (argmin over the stored decompositions of error + alpha * ||X||^2 * M; the library
CLI stores only its selected M). Each experiment's raw 8-channel track (shap_4_to_8 of its unmasked, unscaled
hypothetical SHAP) is L2-normalised and labelled by its nearest uniform mixture of the basis vectors (library
membership.assign_membership, space "uniform", euclidean; M = 1: one cluster); it passes the fit if the row Pearson r of
its track and its reconstruction is >= 0.60. A cluster is admitted if it has >= --min-cluster-size passing experiments
and their largest raw |SHAP| reaches the head's signal boundary (--signal-profile standard: counts 0.05, profile 0.03);
none admitted: unvalidated. The basis vectors are cut into seqlets (positions whose L2 activity over the 8 channels is >=
0.25 x the vector's peak; >= 2-bp stretches joined across gaps of <= 2 bp, >= 4 active bp), and seqlets of different
vectors are merged into one motif region when they overlap and their shapes match (circular-shift null z >= 2.0). A
region is clearly present in a cluster when the cluster's mean reconstruction matches its shape (null z >= 1.5) with
>= 0.25 x the region's largest amplitude over the clusters, and at least one cluster also reaches the absolute floor
(signal boundary x 0.33). The categories, from the sets of present regions per admitted cluster:
  same_structure    every admitted cluster has the same set (not pleiotropic)
  shared_core       a non-empty set is present in every cluster, some clusters have more
  partially_shared  no common region, but some pair of clusters shares one
  distinct          no pair shares a region
  unvalidated       no admitted cluster
(Pooja's names: same_architecture, core_component, multi_cluster, distinct, low_power; LEGACY_CATEGORIES maps them.)
Plus, for same_structure and shared_core, motif_identity (same_motif / different_motif: the shared regions'
raw cluster means compared over 10-bp sub-windows against a shift null).

The nulls draw from one numpy Generator per consensus seed (seeds --seed .. --seed + K - 1), created afresh for every
RNG stream and consumed in model order; a model is evaluated with the seeds in turn until one category has 3 votes
(--consensus-seeds 5), and the earliest seed's row with the majority category is kept. Labels therefore depend on how
models are grouped into streams, as in her runs:
  library results  one stream per results file (or per-region directory) and head, the cCREs sorted, cut into chunks
                   of --chunk-size (2000) cCREs: the files her bridge (bridge_cli_to_categorize.py) wrote
  her layout       one stream per file, in its order (her ChromBPNet factorization parts, her bridged ProCapNet files)

Inputs:
  --results  the library ss-NMF CLI's results (python -m MotifCompendium.analysis.factorization.cli run ...; the
             launcher pleiotropy/ss_nmf.sh fit; her manuscript settings --alpha 0.07, --min-peak-score 0.015): combined
             results*.h5 files (--combined-output) or their directory, per-region result directories
             (<outdir>/<head>/<ccre>.model.h5) or such files; or factorization .h5 files in her layout
             (models/<ccre>/<head>/decompositions/M_<k>, inputs in ccres/<ccre>/inputs/<head> or in the file named by
             the source_prepared attribute: --prepared-cache-dir)
  --inputs   the SHAP .h5 files the CLI read (per-cCRE or stacked; files or directories), to take each model's
             unmasked input rows from (default: the source_h5 each model records). Upstream of both: the extraction of
             conserved-core hypothetical SHAP (her stages 01-03, not in this repository)
  --whitelist-dir  optional trust bit matrix (pleiotropy_trust.py): only the trusted experiments of a (cCRE, head)

Outputs (--output-dir):
  alpha<1000 x alpha>/<stream>.tsv.gz  one row per model: ccre_id, head, sharing_category, reason, flags,
                                       motif_identity, motif_identity_evidence, alpha, selected_M,
                                       n_eligible_experiments, n_reconstruction_pass, n_admitted_clusters,
                                       admitted_cluster_sizes (C<k>=n;...), present_by_cluster (C<k>=M<g>,...|...),
                                       core_groups, source_part (the stream). Existing outputs are not overwritten.

  python pleiotropy_categorize.py --results <ss-NMF outdir>/results.h5 --output-dir <dir> [--alphas 0.07]
"""
import argparse
import csv
import glob
import gzip
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import h5py
import numpy as np

from MotifCompendium.analysis.factorization.channels import shap_4_to_8
from MotifCompendium.analysis.factorization.dynseq import projection_scale
from MotifCompendium.analysis.factorization.io import STACKED_FORMAT, read_shap
from MotifCompendium.analysis.factorization.membership import assign_membership
from MotifCompendium.analysis.factorization.pipeline import COMBINED_FORMAT

SIGNAL_PROFILES = {
    "strict": {"counts": 0.09, "profile": 0.09},
    "standard": {"counts": 0.05, "profile": 0.03},
    "loose": {"counts": 0.03, "profile": 0.02},
}
FIELDS = (
    "ccre_id", "head", "sharing_category", "reason", "flags",
    "motif_identity", "motif_identity_evidence",
    "alpha", "selected_M", "n_eligible_experiments", "n_reconstruction_pass",
    "n_admitted_clusters", "admitted_cluster_sizes",
    "present_by_cluster", "core_groups", "source_part",
)
CATEGORIES = ("same_structure", "shared_core", "partially_shared", "distinct", "unvalidated")
# Pooja's names of the categories (her categorizer TSVs and parquets): read as CATEGORIES
LEGACY_CATEGORIES = {"same_architecture": "same_structure", "core_component": "shared_core",
                     "multi_cluster": "partially_shared", "low_power": "unvalidated"}
CATEGORY_REASON = {
    "same_structure": "every admitted cluster has the identical set of clearly-present motifs",
    "shared_core": ("a non-empty set of motifs is clearly present in every admitted cluster, "
                    "but at least one cluster carries additional motifs beyond that core"),
    "partially_shared": ("no motif is clearly present in every admitted cluster, but at least one "
                         "pair of clusters shares a clearly-present motif"),
    "distinct": "no pair of admitted clusters shares any clearly-present motif",
}


@dataclass(frozen=True)
class Config:
    """The categorizer's knobs (her defaults)."""
    signal_boundary: float
    min_cluster_size: int = 2
    reconstruction_min_pearson: float = 0.60
    seqlet_relative_cutoff: float = 0.25
    min_seqlet_bp: int = 4
    min_seqlet_segment_bp: int = 2
    max_seqlet_gap_bp: int = 2
    z_bar: float = 1.5
    motif_amplitude_fraction: float = 0.33
    relative_amplitude_fraction: float = 0.25
    n_shuffles: int = 500
    identity_sub_width: int = 10
    identity_relative_cutoff: float = 0.25
    identity_z: float = 2.0
    identity_n_shuffles: int = 100


def head_kind(head: str) -> str:
    """counts or profile, from a head name (profile_raw_shap, counts, ...)."""
    return "counts" if "count" in head.lower() else "profile"


def text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


#### TRACK PRIMITIVES (categorize_sharing_axis.py) ----------------------------------------------------------------
def row_pearson(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Pearson r of each row pair (0 for a row without variance); signed, unlike the library's dynseq.pearson_r2."""
    left = np.asarray(observed, float).reshape(len(observed), -1).copy()
    right = np.asarray(predicted, float).reshape(len(predicted), -1).copy()
    left -= left.mean(axis=1, keepdims=True)
    right -= right.mean(axis=1, keepdims=True)
    numerator = np.einsum("ij,ij->i", left, right)
    denominator = np.sqrt(np.einsum("ij,ij->i", left, left) * np.einsum("ij,ij->i", right, right))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / np.maximum(denominator, 1e-300), 0.0)


def position_activity(vector: np.ndarray, n_positions: int) -> np.ndarray:
    """L2 norm over the 8 channels at every position of a flattened (8, L) track."""
    values = np.asarray(vector, float)
    if values.size != 8 * n_positions:
        raise ValueError(f"expected {8 * n_positions} values, got {values.size}")
    return np.linalg.norm(values.reshape(8, n_positions), axis=0)


def cluster_labels(normalized: np.ndarray, weights: np.ndarray, components: np.ndarray) -> np.ndarray:
    """Each row's nearest uniform mixture of the basis vectors, in reconstruction space (her reconstruction_labels:
    argmin over the references r of ||x - r B||^2); one cluster for M = 1."""
    if components.shape[0] == 1:
        return np.zeros(len(weights), dtype=int)
    return assign_membership(weights, X=normalized, components=components, space="uniform",
                             metric="euclidean").labels


#### NULL TESTS (sharing_null.py) ---------------------------------------------------------------------------------
def shape_cosine(track_a: np.ndarray, track_b: np.ndarray, n_positions: int, window: np.ndarray) -> float:
    """Cosine of two flattened (8, L) tracks over the positions of a window."""
    a = track_a.reshape(8, n_positions)[:, window].reshape(-1)
    b = track_b.reshape(8, n_positions)[:, window].reshape(-1)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def shape_match_zscore(track_a: np.ndarray, track_b: np.ndarray, n_positions: int, window: np.ndarray,
                       rng: np.random.Generator, n_shuffles: int) -> float:
    """z of the window cosine of A and B against B circularly shifted (all 8 channels together) n_shuffles times;
    draws n_shuffles shifts from rng (none for an empty window)."""
    if window.size == 0:
        return 0.0
    real_cos = shape_cosine(track_a, track_b, n_positions, window)
    b_channels = np.asarray(track_b, float).reshape(8, n_positions)
    shifts = rng.integers(0, n_positions, size=n_shuffles)
    null_values = np.asarray([
        shape_cosine(track_a, np.roll(b_channels, s, axis=1).reshape(-1), n_positions, window)
        for s in shifts
    ])
    mean, std = null_values.mean(), null_values.std()
    return float((real_cos - mean) / std) if std > 0 else (np.inf if real_cos > mean else 0.0)


def region_subwindows(track_a: np.ndarray, track_b: np.ndarray, n_positions: int, outer_window: np.ndarray,
                      sub_width: int = 10, relative_cutoff: float = 0.25) -> list:
    """The sliding sub-windows of an outer window where both tracks reach relative_cutoff of their own peak in it."""
    if outer_window.size == 0:
        return []
    lo, hi = int(outer_window.min()), int(outer_window.max())
    act_a = position_activity(track_a, n_positions)
    act_b = position_activity(track_b, n_positions)
    peak_a = float(act_a[outer_window].max(initial=0.0))
    peak_b = float(act_b[outer_window].max(initial=0.0))
    if not peak_a or not peak_b:
        return []
    subs = []
    for start in range(lo, hi - sub_width + 2):
        sub = np.arange(start, min(start + sub_width, hi + 1))
        if (float(act_a[sub].max(initial=0.0)) >= peak_a * relative_cutoff
                and float(act_b[sub].max(initial=0.0)) >= peak_b * relative_cutoff):
            subs.append(sub)
    return subs


def multi_region_motif_identity(track_a: np.ndarray, track_b: np.ndarray, n_positions: int,
                                outer_window: np.ndarray, rng: np.random.Generator, n_shuffles: int,
                                sub_width: int = 10, relative_cutoff: float = 0.25, z_identity: float = 2.0) -> tuple:
    """(verdict, min cosine, z): the minimum sub-window cosine of A and B against its value with B circularly
    shifted; same_motif when no sub-window qualifies or z >= z_identity."""
    subs = region_subwindows(track_a, track_b, n_positions, outer_window, sub_width, relative_cutoff)
    if not subs:
        return "same_motif", None, None

    def min_cosine_across(track_b_flat: np.ndarray) -> float:
        return min(shape_cosine(track_a, track_b_flat, n_positions, sub) for sub in subs)

    real_min = min_cosine_across(track_b)
    b_channels = np.asarray(track_b, float).reshape(8, n_positions)
    shifts = rng.integers(0, n_positions, size=n_shuffles)
    null_mins = np.asarray([min_cosine_across(np.roll(b_channels, s, axis=1).reshape(-1)) for s in shifts])
    mean, std = null_mins.mean(), null_mins.std()
    z = float((real_min - mean) / std) if std > 0 else (float("inf") if real_min > mean else 0.0)
    verdict = "same_motif" if z >= z_identity else "different_motif"
    return verdict, real_min, z


def pairwise_group_identity(track_a: np.ndarray, track_b: np.ndarray, group_windows: list, shared_groups: set,
                            n_positions: int, rng: np.random.Generator, n_shuffles: int, sub_width: int = 10,
                            relative_cutoff: float = 0.25, z_identity: float = 2.0) -> tuple:
    """same_motif iff every shared region passes multi_region_motif_identity; else different_motif, citing the
    failing region with the lowest z."""
    worst = None
    for g in sorted(shared_groups):
        window = group_windows[g]
        if window.size == 0:
            continue
        verdict, min_cos, z = multi_region_motif_identity(
            track_a, track_b, n_positions, window, rng, n_shuffles, sub_width, relative_cutoff, z_identity)
        if verdict == "different_motif" and (worst is None or z < worst[1]):
            worst = (g, z, min_cos)
    if worst is None:
        return "same_motif", ""
    g, z, min_cos = worst
    return "different_motif", f"group={g},min_cosine={min_cos:.3f},z={z:.3f}"


def structure_motif_identity(admitted: list, raw_centroids: dict, significant_groups: dict, group_windows: list,
                                n_positions: int, rng: np.random.Generator, n_shuffles: int, sub_width: int = 10,
                                relative_cutoff: float = 0.25, z_identity: float = 2.0) -> tuple:
    """same_motif unless some pair of admitted clusters fails pairwise_group_identity over the regions present in
    either (the last failing pair is cited)."""
    if len(admitted) < 2:
        return "same_motif", ""
    worst_evidence = None
    for i, left in enumerate(admitted):
        for right in admitted[i + 1:]:
            shared = significant_groups.get(left, set()) | significant_groups.get(right, set())
            verdict, evidence = pairwise_group_identity(
                raw_centroids[left], raw_centroids[right], group_windows, shared, n_positions,
                rng, n_shuffles, sub_width, relative_cutoff, z_identity)
            if verdict == "different_motif":
                worst_evidence = f"{left}+{right}:different_motif({evidence})"
    if worst_evidence is not None:
        return "different_motif", worst_evidence
    return "same_motif", ""


#### CATEGORIZER (categorize_sharing_structure.py, 2026-11-20) ---------------------------------------------------
def clearly_present_groups(cluster_reconstruction_centroid: np.ndarray, group_tracks: np.ndarray,
                           group_windows: list, amplitudes: np.ndarray, n_positions: int, rng: np.random.Generator,
                           n_shuffles: int, z_bar: float, min_amplitude) -> set:
    """The regions g of one cluster with amplitudes[g] >= the floor (scalar or per region) and a shape match of the
    cluster's reconstruction to the region (shape_match_zscore >= z_bar; drawn only for regions past the floor)."""
    present = set()
    floors = np.broadcast_to(np.asarray(min_amplitude, dtype=float), (len(group_windows),))
    for g, window in enumerate(group_windows):
        if window.size == 0 or amplitudes[g] < floors[g]:
            continue
        z = shape_match_zscore(group_tracks[g], cluster_reconstruction_centroid, n_positions, window, rng, n_shuffles)
        if z >= z_bar:
            present.add(g)
    return present


def establish_relative_presence(relative_present_by_label: dict, amplitudes_by_label: dict,
                                absolute_floor: float) -> tuple:
    """The shared rescue: a region stays present (in every cluster where it passed shape + relative floor) only if
    at least one of those clusters also reaches the absolute floor."""
    established = set()
    for label, present in relative_present_by_label.items():
        amplitudes = amplitudes_by_label[label]
        established.update(g for g in present if amplitudes[g] >= absolute_floor)
    final = {label: set(present) & established for label, present in relative_present_by_label.items()}
    return final, established


def sharing_structure(present_sets: list) -> tuple:
    """(category, core regions) from the per-cluster sets of present regions (pure set logic)."""
    k = len(present_sets)
    if k == 0:
        return "distinct", set()  # never reached: unvalidated is handled upstream
    if k == 1:
        return "same_structure", set(present_sets[0])
    union = set().union(*present_sets)
    intersection = set.intersection(*[set(s) for s in present_sets])
    if intersection and intersection == union:
        return "same_structure", intersection
    if intersection:
        return "shared_core", intersection
    if any(present_sets[i] & present_sets[j] for i in range(k) for j in range(i + 1, k)):
        return "partially_shared", set()
    return "distinct", set()


def _contiguous_runs(mask: np.ndarray) -> list:
    """Inclusive (lo, hi) of each run of True in a 1-D mask."""
    runs = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def _gapped_seqlet_runs(mask: np.ndarray, min_active_bp: int, min_segment_bp: int, max_gap_bp: int) -> list:
    """Spans of runs of >= min_segment_bp active positions joined across gaps of <= max_gap_bp, kept if they have
    >= min_active_bp active positions (AC__TC is a 4-bp motif; a lone 2-bp run is not)."""
    segments = [(lo, hi) for lo, hi in _contiguous_runs(mask) if hi - lo + 1 >= min_segment_bp]
    if not segments:
        return []
    groups = []
    current = [segments[0]]
    for lo, hi in segments[1:]:
        gap = lo - current[-1][1] - 1
        if gap <= max_gap_bp:
            current.append((lo, hi))
        else:
            groups.append(current)
            current = [(lo, hi)]
    groups.append(current)
    spans = []
    for group in groups:
        active_bp = sum(hi - lo + 1 for lo, hi in group)
        if active_bp >= min_active_bp:
            spans.append((group[0][0], group[-1][1]))
    return spans


def extract_motif_regions(components: np.ndarray, n_positions: int, cfg: Config, rng: np.random.Generator) -> tuple:
    """(windows, shapes) of the model's motif regions: the seqlets of every basis vector, merged (union-find) across
    vectors when their windows overlap and their shapes match on the overlap (shape_match_zscore >= identity_z);
    a region's shape is the mean of its seqlets' parent vectors."""
    seqlets = []  # (window positions, parent component)
    for comp in components:
        activity = position_activity(comp, n_positions)
        peak = float(activity.max(initial=0.0))
        if peak <= 0:
            continue
        mask = activity >= cfg.seqlet_relative_cutoff * peak
        for lo, hi in _gapped_seqlet_runs(mask, cfg.min_seqlet_bp, cfg.min_seqlet_segment_bp, cfg.max_seqlet_gap_bp):
            seqlets.append((np.arange(lo, hi + 1), comp))
    if not seqlets:
        return [], np.zeros((0, 8 * n_positions))

    parent = list(range(len(seqlets)))

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def merge(a: int, b: int) -> None:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i in range(len(seqlets)):
        wi, si = seqlets[i]
        for j in range(i + 1, len(seqlets)):
            wj, sj = seqlets[j]
            overlap = np.intersect1d(wi, wj)
            if overlap.size == 0:
                continue
            if shape_match_zscore(si, sj, n_positions, overlap, rng, cfg.n_shuffles) >= cfg.identity_z:
                merge(i, j)

    grouped: dict = {}
    for k in range(len(seqlets)):
        grouped.setdefault(root(k), []).append(k)
    windows, shapes = [], []
    for members in grouped.values():
        windows.append(np.unique(np.concatenate([seqlets[m][0] for m in members])))
        shapes.append(np.mean([seqlets[m][1] for m in members], axis=0))
    return windows, np.asarray(shapes)


def fmt(mapping: dict) -> str:
    return ";".join(f"{key}={value}" for key, value in sorted(mapping.items(), key=lambda kv: str(kv[0])))


def classify_sharing_structure(ccre_id: str, head: str, source_name: str, selected_m: int, weights: np.ndarray,
                               components: np.ndarray, labels: np.ndarray, raw: np.ndarray, normalized: np.ndarray,
                               cfg: Config, rng: np.random.Generator) -> dict:
    """The row of one model. rng is consumed in her draw order: seqlet merges, then clusters x regions, then the
    identity tests."""
    if rng is None:
        raise ValueError("classify_sharing_structure requires an rng")
    n_positions = raw.shape[1] // 8
    predicted = weights @ components
    pearson = row_pearson(normalized, predicted)
    scales = projection_scale(raw, predicted)
    pass_fit = pearson >= cfg.reconstruction_min_pearson
    predicted_norms = np.linalg.norm(predicted, axis=1)
    predicted_normalized = predicted / np.where(predicted_norms > 0, predicted_norms, 1.0)[:, None]
    n = int(pass_fit.sum())
    retained_counts = Counter(labels[pass_fit].tolist())

    def cluster_peak(label: int) -> float:
        take = pass_fit & (labels == label)
        if not take.any():
            return 0.0
        peaks = np.max(np.abs(raw[take].reshape(int(take.sum()), 8, n_positions)), axis=(1, 2))
        return float(peaks.max(initial=0.0))

    peak_by_label = {label: cluster_peak(label) for label in retained_counts}
    admitted = [label for label, count in sorted(retained_counts.items())
                if count >= cfg.min_cluster_size and peak_by_label[label] >= cfg.signal_boundary]

    flags = []
    if np.any(~pass_fit):
        flags.append("reconstruction_exclusions_present")

    if not admitted:
        any_signal = any(peak_by_label[label] >= cfg.signal_boundary for label in retained_counts)
        any_large_enough = any(count >= cfg.min_cluster_size for count in retained_counts.values())
        if not any_signal:
            flags.append("no_signal_anywhere")
            reason = "no reconstruction-qualified experiment anywhere crosses the signal boundary"
        elif not any_large_enough:
            reason = f"no cluster has at least {cfg.min_cluster_size} reconstruction-qualified experiments"
        else:
            reason = ("every cluster either lacks enough reconstruction-qualified experiments "
                      "or fails to cross the signal boundary, never both at once")
        return _finish(ccre_id, head, source_name, selected_m, n, pass_fit, admitted,
                       retained_counts, {}, set(), flags, "unvalidated", reason)

    region_windows, region_shapes = extract_motif_regions(components, n_positions, cfg, rng)
    absolute_floor = cfg.signal_boundary * cfg.motif_amplitude_fraction

    # pass 1 (no RNG): per cluster, the mean normalised reconstruction and each region's amplitude in raw units
    centroids: dict = {}
    amplitudes_by_label: dict = {}
    raw_centroids: dict = {}
    for label in admitted:
        take = pass_fit & (labels == label)
        centroid = predicted_normalized[take].mean(axis=0)
        mean_scale = float(scales[take].mean()) if take.any() else 0.0
        centroid_activity = position_activity(centroid, n_positions)
        centroids[label] = centroid
        amplitudes_by_label[label] = np.asarray([
            mean_scale * float(centroid_activity[w].max(initial=0.0)) if w.size else 0.0
            for w in region_windows])
        raw_centroids[label] = raw[take].mean(axis=0)

    if region_windows:
        region_max = np.array([
            max((amplitudes_by_label[label][ri] for label in admitted), default=0.0)
            for ri in range(len(region_windows))])
        relative_floors = cfg.relative_amplitude_fraction * region_max
    else:
        relative_floors = np.zeros(0)

    # pass 2: shape + relative presence per cluster (draw order: regions within cluster, clusters in label order)
    relative_present_by_label: dict = {}
    for label in admitted:
        relative_present_by_label[label] = clearly_present_groups(
            centroids[label], region_shapes, region_windows, amplitudes_by_label[label], n_positions, rng,
            cfg.n_shuffles, cfg.z_bar, relative_floors)
    present_by_label, _ = establish_relative_presence(relative_present_by_label, amplitudes_by_label, absolute_floor)

    present_sets = [present_by_label[label] for label in admitted]
    category, core_groups = sharing_structure(present_sets)

    motif_identity, motif_identity_evidence = "", ""
    if category == "same_structure":
        motif_identity, motif_identity_evidence = structure_motif_identity(
            admitted, raw_centroids, present_by_label, region_windows, n_positions, rng,
            cfg.identity_n_shuffles, cfg.identity_sub_width, cfg.identity_relative_cutoff, cfg.identity_z)
    elif category == "shared_core":
        motif_identity = "same_motif"
        for i, left in enumerate(admitted):
            for right in admitted[i + 1:]:
                verdict, evidence = pairwise_group_identity(
                    raw_centroids[left], raw_centroids[right], region_windows, core_groups, n_positions, rng,
                    cfg.identity_n_shuffles, cfg.identity_sub_width, cfg.identity_relative_cutoff, cfg.identity_z)
                if verdict == "different_motif":
                    motif_identity = "different_motif"
                    motif_identity_evidence = f"{left}+{right}:different_motif({evidence})"

    return _finish(ccre_id, head, source_name, selected_m, n, pass_fit, admitted, retained_counts, present_by_label,
                   core_groups, flags, category, CATEGORY_REASON[category], motif_identity, motif_identity_evidence)


def _finish(ccre_id, head, source_name, selected_m, n, pass_fit, admitted, retained_counts, present_by_label,
            core_groups, flags, category, reason, motif_identity="", motif_identity_evidence="") -> dict:
    admitted_counts = {label: retained_counts[label] for label in admitted}
    present_text = "|".join(
        f"C{label}=" + ",".join(f"M{g}" for g in sorted(present_by_label.get(label, set())))
        for label in admitted)
    return {
        "ccre_id": ccre_id, "head": head, "sharing_category": category,
        "reason": reason, "flags": ";".join(flags),
        "motif_identity": motif_identity, "motif_identity_evidence": motif_identity_evidence,
        "selected_M": selected_m, "n_eligible_experiments": len(pass_fit),
        "n_reconstruction_pass": n, "n_admitted_clusters": len(admitted),
        "admitted_cluster_sizes": fmt({f"C{k}": v for k, v in admitted_counts.items()}),
        "present_by_cluster": present_text,
        "core_groups": ",".join(f"M{g}" for g in sorted(core_groups)),
        "source_part": source_name,
    }


def consensus_row(seed_rows: list) -> dict:
    """The earliest seed's row with the majority category (first seen breaks ties)."""
    if not seed_rows:
        raise ValueError("consensus requires at least one seed row")
    winner = Counter(row["sharing_category"] for row in seed_rows).most_common(1)[0][0]
    return next(row for row in seed_rows if row["sharing_category"] == winner)


def consensus_seed_rows(classify, rngs, quorum: int = 3) -> list:
    """Evaluate the seeds in turn until one category reaches quorum, or the seeds run out."""
    seed_rows = []
    votes = Counter()
    for rng in rngs:
        row = classify(rng)
        seed_rows.append(row)
        votes[row["sharing_category"]] += 1
        if votes[row["sharing_category"]] >= quorum:
            break
    return seed_rows


#### MODELS ---------------------------------------------------------------------------------------------------------
@dataclass
class Model:
    """One (cCRE, head) factorization and its input rows, as the categorizer and the renderer read it."""
    ccre_id: str
    head: str
    sq_norm: float
    errors: dict  # M -> reconstruction error of the stored decomposition
    load: object  # M -> (weights (N, M), components (M, 8L)), float64
    x4: np.ndarray  # (N, 4, L) unmasked, unscaled input rows of the modelled experiments
    experiments: list | None
    chrom: str | None = None
    core_start: int | None = None
    core_end: int | None = None
    windows: list | None = None  # genomic (start, end) of the matrix's concatenated columns, if cropped
    alpha: float | None = None  # the alpha the stored M was selected at (library results: the only M stored)

    def select(self, alpha: float) -> int:
        """argmin_M error_M + alpha * ||X||^2 * M over the stored decompositions (ties: the smaller M)."""
        if self.alpha is not None and len(self.errors) == 1 and abs(alpha - self.alpha) > 1e-9:
            raise ValueError(f"{self.ccre_id}/{self.head}: only the M selected at alpha={self.alpha:g} is stored; "
                             f"re-run the factorization CLI with --alpha {alpha:g}")
        return min(self.errors, key=lambda m: (self.errors[m] + alpha * self.sq_norm * m, m))


def _attr(attrs, name, default=None):
    for key in (name, f"input/{name}"):
        if key in attrs:
            value = attrs[key]
            return text(value) if isinstance(value, (bytes, str)) else value
    return default


def file_kind(path: str) -> str:
    """combined (library results.h5), model (a library per-region .model.h5), stacked / input (SHAP inputs) or
    legacy (her factorization layout)."""
    with h5py.File(path, "r") as f:
        fmt_attr = text(f.attrs.get("format", ""))
        if fmt_attr == COMBINED_FORMAT:
            return "combined"
        if fmt_attr == STACKED_FORMAT:
            return "stacked"
        if "weights" in f and "basis_flat" in f:
            return "model"
        if "models" in f or ("ccres" in f and any("decompositions" in g for g in f["ccres"].values())):
            return "legacy"
        return "input"


class InputIndex:
    """cCRE id -> (SHAP input file, stacked row or None), from --inputs; else each model's recorded source."""

    def __init__(self, paths: list | None):
        self.where = {}
        for path in _expand(paths or [], "*.h5"):
            kind = file_kind(path)
            if kind == "stacked":
                with h5py.File(path, "r") as f:
                    ids = [text(c) for c in f["ccre_id"][:]]
                entries = [(c, (path, r)) for r, c in enumerate(ids)]
            elif kind == "input":
                with h5py.File(path, "r") as f:
                    entries = [(text(f.attrs.get("ccre_id", Path(path).stem)), (path, None))]
            else:
                continue
            for ccre, loc in entries:
                if ccre in self.where:
                    raise ValueError(f"cCRE {ccre} is in two inputs: {self.where[ccre][0]} and {loc[0]}")
                self.where[ccre] = loc

    def rows(self, ccre: str, head: str, attrs: dict, kept: list) -> np.ndarray:
        """The input rows of the kept experiments, in their order (her bridge: matched by name, columns cut to the
        stacked core_width)."""
        if ccre in self.where:
            path, index = self.where[ccre]
        else:
            path = _attr(attrs, "source_h5")
            index = _attr(attrs, "source_index")
            index = None if index in (None, "null") else int(index)
            if not path or not os.path.isfile(path):
                raise FileNotFoundError(f"{ccre}/{head}: input {path!r} not found; pass --inputs")
        data = read_shap(path, head, index)
        if data.ccre_id != ccre:
            raise ValueError(f"{path} row {index} is {data.ccre_id}, not {ccre}")
        pos = {str(e): j for j, e in enumerate(data.experiments)}
        missing = [e for e in kept if e not in pos]
        if missing:
            raise KeyError(f"{ccre}/{head}: {len(missing)} modelled experiments not in {path} (e.g. {missing[0]})")
        return data.X[[pos[e] for e in kept]]


def _expand(paths: list, pattern: str) -> list:
    out = []
    for p in paths:
        p = str(p)
        if os.path.isdir(p):
            out.extend(sorted(glob.glob(os.path.join(p, pattern))))
        elif any(ch in p for ch in "*?["):
            out.extend(sorted(glob.glob(p)))
        elif os.path.isfile(p):
            out.append(p)
        else:
            raise FileNotFoundError(p)
    return out


def _library_model(g: h5py.Group, ccre: str, head: str, inputs: InputIndex, precision: str) -> Model:
    attrs = dict(g.attrs)
    m = int(attrs["n_components"])
    nc = [int(x) for x in g["sweep/n_components"][:]]
    errors = {m: float(g["sweep/error"][:][nc.index(m)])}
    kept = [text(e) for e in g["experiments"][:]]
    weights = np.asarray(g["weights"][:], dtype=np.float64)
    components = np.asarray(g["basis_flat"][:], dtype=np.float64)
    x4 = np.asarray(inputs.rows(ccre, head, attrs, kept), dtype=np.float64)
    if precision == "float32":  # as her bridge (and her ChromBPNet part files) stored them
        weights, components, x4 = (np.asarray(a, dtype=np.float32).astype(np.float64)
                                   for a in (weights, components, x4))
    if x4.shape[0] != weights.shape[0] or 8 * x4.shape[2] != components.shape[1]:
        raise ValueError(f"{ccre}/{head}: inputs {x4.shape} do not match weights {weights.shape} / basis "
                         f"{components.shape}")
    alpha = attrs.get("alpha", g["sweep"].attrs.get("alpha"))
    chrom = _attr(attrs, "chrom")
    start, end = _attr(attrs, "core_start"), _attr(attrs, "core_end")
    return Model(ccre_id=ccre, head=head, sq_norm=float(attrs["sq_norm_X"]), errors=errors,
                 load=lambda _m: (weights, components), x4=x4, experiments=kept,
                 chrom=None if chrom is None else str(chrom), core_start=None if start is None else int(start),
                 core_end=None if end is None else int(end), alpha=None if alpha is None else float(alpha))


def library_units(files: list) -> list:
    """(source, head, ccre, opener) of every model in library results files (combined results*.h5, .model.h5)."""
    units = []
    for f in files:
        kind = file_kind(f)
        if kind == "combined":
            with h5py.File(f, "r") as h:
                for head in h:
                    for ccre in h[head]:
                        if "weights" in h[head][ccre]:
                            units.append((f, head, ccre, (f, f"{head}/{ccre}")))
        elif kind == "model":
            with h5py.File(f, "r") as h:
                head, ccre = text(h.attrs["head"]), text(h.attrs["ccre_id"])
            # per-region results: the run's output dir (<outdir>/<head>/<ccre>.model.h5) is the source
            units.append((os.path.dirname(os.path.dirname(os.path.abspath(f))), head, ccre, (f, None)))
        else:
            raise ValueError(f"{f} is not an ss-NMF results file ({kind})")
    return units


def results_files(paths: list) -> tuple:
    """(library files, legacy files) of --results: a directory holds library results (results*.h5,
    <head>/*.model.h5) or else factorization files in her layout."""
    library, legacy = [], []
    for p in paths:
        p = str(p)
        if os.path.isdir(p):
            files = [f for f in sorted(glob.glob(os.path.join(p, "results*.h5"))) if file_kind(f) == "combined"]
            files += sorted(glob.glob(os.path.join(p, "*", "*.model.h5")))
            if not files:
                files = [f for f in sorted(glob.glob(os.path.join(p, "*.h5"))) if file_kind(f) == "legacy"]
                if not files:
                    raise FileNotFoundError(f"no ss-NMF results in {p}")
        else:
            files = _expand([p], "*.h5")
        for f in files:
            (legacy if file_kind(f) == "legacy" else library).append(f)
    return library, legacy


def open_library_model(opener: tuple, ccre: str, head: str, inputs: InputIndex, precision: str) -> Model:
    path, group = opener
    with h5py.File(path, "r") as h:
        return _library_model(h[group] if group else h, ccre, head, inputs, precision)


def iter_legacy(path: str, prepared_cache_dir: str | None = None, candidates: set | None = None, cache: dict = None):
    """Models of one factorization file in her layout, in her order (models/<ccre>/<head>, or
    ccres/<ccre>/decompositions/<head>); inputs from the source_prepared file (--prepared-cache-dir) or from
    ccres/<ccre>/inputs/<head>."""
    cache = {} if cache is None else cache
    with h5py.File(path, "r") as source:
        root = source["models"] if "models" in source else source["ccres"]
        for ccre_id, ccre_group in root.items():
            groups = ccre_group.items() if "models" in source else ccre_group["decompositions"].items()
            for head, group in groups:
                if candidates is not None and (ccre_id, head) not in candidates:
                    continue
                decomposition_root = group["decompositions"] if "decompositions" in group else group
                options = {int(key[2:]): value for key, value in decomposition_root.items() if key.startswith("M_")}
                errors = {m: float(v.attrs["error"]) for m, v in options.items()}
                windows = None
                if "source_prepared" in group.attrs:
                    prepared_path = Path(text(group.attrs["source_prepared"]))
                    if prepared_cache_dir:
                        cached = Path(prepared_cache_dir) / prepared_path.name
                        if cached.is_file():
                            prepared_path = cached
                    prepared_file = cache.setdefault(prepared_path, h5py.File(prepared_path, "r"))
                    inp = prepared_file[f"ccres/{ccre_id}/{head}"]
                    if "finemo_layout" in inp:
                        windows = list(zip(inp["finemo_layout/site_start"][:].tolist(),
                                           inp["finemo_layout/site_end"][:].tolist()))
                else:
                    inp = source[f"ccres/{ccre_id}/inputs/{head}"]
                x4 = np.asarray(inp["shap_scores"][:], float)
                experiments = [text(e) for e in inp["experiments"][:]] if "experiments" in inp else None

                def load(m, options=options):
                    return (np.asarray(options[m]["weights"][:], float),
                            np.asarray(options[m]["components_flat"][:], float))

                attrs = dict(group.attrs)
                chrom = attrs.get("chrom")
                start, end = attrs.get("core_start"), attrs.get("core_end")
                yield Model(ccre_id=ccre_id, head=head, sq_norm=float(group.attrs["sq_norm_X"]), errors=errors,
                            load=load, x4=x4, experiments=experiments,
                            chrom=None if chrom is None else text(chrom),
                            core_start=None if start is None else int(start),
                            core_end=None if end is None else int(end), windows=windows)


#### TRUST WHITELIST -----------------------------------------------------------------------------------------------
def load_whitelist(directory) -> dict:
    """Her trust bit matrix (build_whitelist_bitmatrix.py / pleiotropy_trust.py)."""
    d = Path(directory)
    return {"ccre": np.load(d / "ccre_index.npy"),
            "exp": {e: i for i, e in enumerate((d / "experiments.txt").read_text().split())},
            "profile": np.load(d / "profile_bits.npy", mmap_mode="r"),
            "counts": np.load(d / "counts_bits.npy", mmap_mode="r")}


def whitelist_mask(wl: dict, ccre: str, head: str, names: list) -> np.ndarray:
    """Trusted experiments of (cCRE, head), by name (none if the cCRE is not in the matrix)."""
    pos = int(np.searchsorted(wl["ccre"], ccre))
    if pos < len(wl["ccre"]) and wl["ccre"][pos] == ccre:
        bitrow = np.unpackbits(wl[head_kind(head)][pos])
        cols = wl["exp"]
        return np.fromiter(((e in cols) and bool(bitrow[cols[e]]) for e in names), dtype=bool, count=len(names))
    return np.zeros(len(names), dtype=bool)


#### DRIVER ----------------------------------------------------------------------------------------------------------
def alpha_tag(alpha: float) -> str:
    return f"alpha{round(alpha * 1000):03d}"


def make_streams(results: list, chunk_size: int) -> list:
    """[(name, source_part, kind, payload)]: legacy files one stream each; library models per (source, head), sorted
    by cCRE, in chunks of chunk_size."""
    library, legacy = results_files(results)
    streams = [(Path(f).stem, Path(f).name, "legacy", f) for f in legacy]
    groups: dict = {}
    for source, head, ccre, opener in library_units(library):
        groups.setdefault((source, head), []).append((ccre, opener))
    for (source, head), units in groups.items():
        units.sort(key=lambda u: u[0])
        stem = Path(source).name
        stem = stem[:-3] if stem.endswith(".h5") else stem
        for k in range(0, len(units), chunk_size):
            name = f"{head_kind(head)}_{stem}_{k // chunk_size:05d}"
            streams.append((name, name, "library", (head, units[k:k + chunk_size])))
    names = [s[0] for s in streams]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"two RNG streams would write the same output ({dup[0]}); give the results distinct names")
    return streams


def iter_stream(stream, args, inputs: InputIndex, candidates: set | None):
    name, source_part, kind, payload = stream
    if kind == "legacy":
        cache = {}
        try:
            yield from iter_legacy(payload, args.prepared_cache_dir, candidates, cache)
        finally:
            for handle in cache.values():
                handle.close()
        return
    head, units = payload
    for ccre, opener in units:
        if candidates is not None and (ccre, head) not in candidates:
            continue
        yield open_library_model(opener, ccre, head, inputs, args.precision)


_WHITELISTS: dict = {}


def categorize_stream(stream, args, inputs: InputIndex) -> tuple:
    """Categorize one RNG stream; writes <output-dir>/alpha<...>/<stream>.tsv.gz per alpha."""
    name, source_part = stream[0], stream[1]
    candidates = None
    if args.candidate_list:
        candidates = {tuple(line.rstrip("\n").split("\t", 1)) for line in open(args.candidate_list) if line.strip()}
    wl = None
    if args.whitelist_dir:
        wl = _WHITELISTS.get(args.whitelist_dir) or _WHITELISTS.setdefault(args.whitelist_dir,
                                                                           load_whitelist(args.whitelist_dir))
    rngs = [np.random.default_rng(seed) for seed in range(args.seed, args.seed + args.consensus_seeds)]
    outputs = {a: Path(args.output_dir) / alpha_tag(a) / f"{name}.tsv.gz" for a in args.alphas}
    for output in outputs.values():
        if output.exists():
            raise FileExistsError(f"refusing to overwrite {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
    temporary = {a: Path(str(path) + ".tmp") for a, path in outputs.items()}
    handles, writers = {}, {}
    models = evaluations = 0
    try:
        for alpha, path in temporary.items():
            handles[alpha] = gzip.open(path, "wt", newline="")
            writers[alpha] = csv.DictWriter(handles[alpha], FIELDS, delimiter="\t", lineterminator="\n")
            writers[alpha].writeheader()
        for model in iter_stream(stream, args, inputs, candidates):
            selected = {alpha: model.select(alpha) for alpha in args.alphas}
            x4 = model.x4
            keep_mask = None
            if wl is not None:
                if model.experiments is None:
                    raise KeyError(f"--whitelist-dir set but no experiments for {model.ccre_id}/{model.head}")
                if len(model.experiments) != len(x4):
                    raise ValueError(f"experiments/shap length mismatch {model.ccre_id}/{model.head}: "
                                     f"{len(model.experiments)} vs {len(x4)}")
                keep_mask = whitelist_mask(wl, model.ccre_id, model.head, model.experiments)
                if not keep_mask.any():
                    continue  # no trusted experiment for this (cCRE, head)
                x4 = x4[keep_mask]
            raw = shap_4_to_8(x4).reshape(len(x4), -1)
            norms = np.linalg.norm(raw, axis=1)
            normalized = raw / np.where(norms > 0, norms, 1.0)[:, None]
            signal_boundary = (args.signal_boundary if args.signal_boundary is not None
                               else SIGNAL_PROFILES[args.signal_profile][head_kind(model.head)])
            cfg = Config(signal_boundary, min_cluster_size=args.min_cluster_size,
                         reconstruction_min_pearson=args.reconstruction_min_pearson, z_bar=args.z_bar,
                         motif_amplitude_fraction=args.motif_amplitude_fraction,
                         relative_amplitude_fraction=args.relative_amplitude_fraction, n_shuffles=args.n_shuffles,
                         seqlet_relative_cutoff=args.seqlet_relative_cutoff, min_seqlet_bp=args.min_seqlet_bp,
                         min_seqlet_segment_bp=args.min_seqlet_segment_bp, max_seqlet_gap_bp=args.max_seqlet_gap_bp,
                         identity_sub_width=args.identity_sub_width,
                         identity_relative_cutoff=args.identity_relative_cutoff, identity_z=args.identity_z,
                         identity_n_shuffles=args.identity_n_shuffles)
            rows = {}
            for selected_m in sorted(set(selected.values())):
                weights, components = model.load(selected_m)
                if keep_mask is not None:
                    weights = weights[keep_mask]
                labels = cluster_labels(normalized, weights, components)
                classify = partial(classify_sharing_structure, model.ccre_id, model.head, source_part, selected_m,
                                   weights, components, labels, raw, normalized, cfg)  # classify(rng)
                seed_rows = consensus_seed_rows(classify, rngs, args.consensus_quorum)
                rows[selected_m] = consensus_row(seed_rows)
                evaluations += len(seed_rows)
            for alpha in args.alphas:
                row = dict(rows[selected[alpha]])
                row["alpha"] = f"{alpha:g}"
                writers[alpha].writerow(row)
            models += 1
            if args.limit and models >= args.limit:
                break
        for handle in handles.values():
            handle.close()
        for alpha, path in temporary.items():
            path.replace(outputs[alpha])
    except BaseException:
        for handle in handles.values():
            if not handle.closed:
                handle.close()
        for path in temporary.values():
            path.unlink(missing_ok=True)
        raise
    return name, models, evaluations


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", nargs="+", required=True,
                        help="Library ss-NMF results (combined results*.h5, per-region dirs or .model.h5 files) or "
                             "factorization .h5 files in her layout")
    parser.add_argument("--inputs", nargs="+",
                        help="The SHAP .h5 inputs the CLI read (files or dirs; default: each model's source_h5)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.07],
                        help="Model-selection alphas (one output dir each; library results: their CLI alpha only)")
    parser.add_argument("--chunk-size", type=int, default=2000,
                        help="cCREs per RNG stream for library results (her bridge's files: 2000)")
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32",
                        help="Round library weights, basis and inputs to float32 first, as her bridged files held "
                             "them (float32), or use them as stored (float64)")
    parser.add_argument("--prepared-cache-dir", help="Her layout: where the source_prepared files are now")
    parser.add_argument("--signal-profile", choices=tuple(SIGNAL_PROFILES), default="standard")
    parser.add_argument("--signal-boundary", type=float, default=None,
                        help="One signal boundary (raw-SHAP units) for both heads instead of --signal-profile's")
    parser.add_argument("--candidate-list", help="TSV of the (ccre_id, head) to categorize, without a header")
    parser.add_argument("--whitelist-dir",
                        help="Trust bit-matrix dir (ccre_index.npy, experiments.txt, profile_bits.npy, "
                             "counts_bits.npy): each (cCRE, head) restricted to its trusted experiments; skipped "
                             "if none")
    parser.add_argument("--limit", type=int, help="At most this many models per RNG stream (smoke tests)")
    parser.add_argument("--reconstruction-min-pearson", type=float, default=0.60)
    parser.add_argument("--min-cluster-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0, help="First RNG seed")
    parser.add_argument("--consensus-seeds", type=int, default=5,
                        help="Seeds per model (--seed ..): the majority category, earliest seed's row")
    parser.add_argument("--consensus-quorum", type=int, default=3, help="Stop a model's seeds at this many votes")
    parser.add_argument("--z-bar", type=float, default=1.5, help="Shape-match null z for 'clearly present'")
    parser.add_argument("--motif-amplitude-fraction", type=float, default=0.33,
                        help="Absolute floor = signal boundary x this")
    parser.add_argument("--relative-amplitude-fraction", type=float, default=0.25,
                        help="Per-cluster floor: this x the region's largest amplitude over the clusters")
    parser.add_argument("--n-shuffles", type=int, default=500)
    parser.add_argument("--seqlet-relative-cutoff", type=float, default=0.25,
                        help="Seqlet positions: activity >= this x the basis vector's peak")
    parser.add_argument("--min-seqlet-bp", type=int, default=4, help="Minimum active bp of a motif region")
    parser.add_argument("--min-seqlet-segment-bp", type=int, default=2,
                        help="Minimum contiguous active bp of each joined stretch")
    parser.add_argument("--max-seqlet-gap-bp", type=int, default=2, help="Largest inactive gap joined in a region")
    parser.add_argument("--identity-sub-width", type=int, default=10)
    parser.add_argument("--identity-relative-cutoff", type=float, default=0.25)
    parser.add_argument("--identity-z", type=float, default=2.0)
    parser.add_argument("--identity-n-shuffles", type=int, default=100)
    parser.add_argument("--shard", help="K/N: only every N-th RNG stream, from the K-th (0-based), for arrays")
    parser.add_argument("--n-jobs", type=int, default=1, help="RNG streams categorized in parallel (processes)")
    args = parser.parse_args(argv)
    args.alphas = tuple(sorted(set(args.alphas)))
    if args.consensus_seeds < 1:
        parser.error("--consensus-seeds must be >= 1")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be >= 1")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    streams = make_streams(args.results, args.chunk_size)
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        streams = streams[k::n]
    print(f"pleiotropy_categorize: {len(streams)} RNG streams -> {args.output_dir}", flush=True)
    inputs = InputIndex(args.inputs)
    total_models = total_evals = 0
    if args.n_jobs > 1 and len(streams) > 1:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as pool:
            results = list(pool.map(categorize_stream, streams, [args] * len(streams), [inputs] * len(streams)))
    else:
        results = [categorize_stream(s, args, inputs) for s in streams]
    for name, models, evaluations in results:
        print(f"  {name}: {models} models, {evaluations} evaluations")
        total_models += models
        total_evals += evaluations
    print(f"SHARING_STRUCTURE_COMPLETE models={total_models} classification_evaluations={total_evals} "
          f"consensus_seeds={args.consensus_seeds}")


if __name__ == "__main__":
    sys.exit(main())
