"""End-to-end pipeline: HDF5 SHAP -> simplex factorization -> memberships.

For one cCRE file and one head (``profile_raw_shap`` or ``counts_raw_shap``):

1. load the ``(N, 4, L)`` attributions and flatten to ``(N, 4L)``;
2. optionally rescale rows (see :func:`MotifCompendium.analysis.factorization.io.apply_row_scaling`);
3. sweep ``M`` and select it by ``min ||X - A B||_F^2 + alpha*||X||^2 * M``;
4. assign every example to its nearest uniform-mixture reference
   (``2**M - 1`` references: single basis vectors, pairs, triples, ...);
5. optionally label each basis vector with its best-matching known motif
   (:mod:`MotifCompendium.analysis.factorization.annotation`, via MotifCompendium);
6. write an HDF5 bundle plus CSV/JSON summaries.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .annotation import (
    DEFAULT_MAX_SUBMOTIFS,
    DEFAULT_MIN_SCORE,
    BasisAnnotation,
    MotifReference,
    SHAP_TYPES,
    annotate_basis,
    check_annotation_args,
    check_projected,
    load_reference,
    projection_from_scores,
    projection_from_sequence,
    save_basis_compendium,
)
from .channels import CHANNELS_8, shap_4_to_8, shap_8_to_4_signed
from .genome import IndexedFasta, region_from_attrs
from .io import (
    HEADS,
    ShapData,
    apply_row_scaling,
    discover_h5,
    read_shap,
    resolve_head,
    read_model_h5,
    write_annotation_h5,
    write_csv,
    write_json,
    write_results_h5,
)
from .membership import (
    CLEANUPS,
    MembershipResult,
    assign_membership,
    cleanup_membership,
)
from .naming import basis_names, display_map
from .model_selection import (
    DEFAULT_ALPHA,
    DEFAULT_MIN_SIMILARITY,
    SelectionResult,
    alpha_path,
    select_n_components,
)

__all__ = [
    "AllExperimentsExcluded",
    "PreparedData",
    "prepare_matrix",
    "RunConfig",
    "RunOutput",
    "run_one",
    "run_many",
    "prepare_run",
    "finish_run",
    "discover_units",
    "parse_shard",
    "merge_outputs",
    "CombinedWriter",
    "cluster_rows",
    "sweep_rows",
    "annotation_rows",
    "summarize",
    "alpha_path_rows",
    "membership_rows",
    "save_run",
    "annotate_saved_run",
]

# penalties (fractions of ||X||_F^2) tabulated for every run, so the effect of
# alpha on the selected M can be read off without refitting
ALPHA_GRID = (
    1e-4,
    2e-4,
    5e-4,
    1e-3,
    2e-3,
    5e-3,
    1e-2,
    2e-2,
    5e-2,
    1e-1,
    2e-1,
    5e-1,
)


class AllExperimentsExcluded(RuntimeError):
    """Raised when ``min_peak_score`` leaves a (cCRE, head) with no experiments."""


@dataclass
class PreparedData:
    """The matrix actually handed to the factorization, and what got dropped."""

    X: np.ndarray  # (n_kept, 8L) after row scaling
    X_raw: np.ndarray  # (n_kept, 8L) raw, after min_score masking
    scales: np.ndarray  # (n_kept,)
    kept: np.ndarray  # indices into the original N, in order
    excluded: np.ndarray  # indices dropped by min_peak_score
    experiments: np.ndarray  # names of the kept experiments
    n_input: int  # N before exclusion
    row_peaks: np.ndarray  # (N,) max raw value per input row
    frac_entries_masked: float  # fraction of kept entries zeroed by min_score

    @property
    def n_kept(self) -> int:
        return int(self.X.shape[0])


def prepare_matrix(
    data: ShapData,
    row_scaling: str = "l2",
    min_score: float = 0.0,
    min_peak_score: float = 0.0,
    shap_type: str = "hypothetical",
) -> PreparedData:
    """Build the ``(n_kept, 8L)`` design matrix from one loaded head.

    Order of operations, which matters:

    1. re-encode the signed ``(4, L)`` attributions as non-negative ``(8, L)``
       (:func:`MotifCompendium.analysis.factorization.channels.shap_4_to_8`);
    2. **exclude** any experiment whose largest raw value is below
       ``min_peak_score`` -- a track with no peak anywhere is noise, and
       dropping it is cheaper than letting it pull a basis vector towards
       nothing.  The analysis then runs on the remaining rows;
    3. **mask** every remaining raw value below ``min_score`` to zero;
    4. only then apply row scaling.

    Steps 2 and 3 are both on the **raw, pre-normalisation** values.  In the
    8-channel encoding every entry is ``|signed value|`` placed in its sign's
    channel, so thresholding here is exactly thresholding ``|SHAP|`` in the
    4-channel form.  Pass ``0`` for either threshold to disable it.

    ``shap_type="projected"`` declares the scores already projected onto the
    reference sequence (one scored base per position); that is checked, so
    hypothetical scores passed as projected are rejected.
    """
    if min_score < 0 or min_peak_score < 0:
        raise ValueError("min_score and min_peak_score must be >= 0")
    if shap_type not in SHAP_TYPES:
        raise ValueError(f"shap_type must be one of {SHAP_TYPES}, got {shap_type!r}")
    if shap_type == "projected":
        check_projected(data.X, where=f"{data.ccre_id}:{data.head}")
    X8 = shap_4_to_8(data.X)
    N = X8.shape[0]
    flat = np.ascontiguousarray(X8.reshape(N, -1))

    row_peaks = flat.max(axis=1) if flat.size else np.zeros(N)
    keep_mask = row_peaks >= min_peak_score if min_peak_score > 0 else np.ones(N, bool)
    kept = np.flatnonzero(keep_mask)
    excluded = np.flatnonzero(~keep_mask)
    if kept.size == 0:
        raise AllExperimentsExcluded(
            f"{data.ccre_id}:{data.head}: all {N} experiments have max raw score "
            f"< min_peak_score={min_peak_score:g} "
            f"(largest peak seen: {float(row_peaks.max()) if N else 0.0:.4g})"
        )

    X_raw = flat[kept].copy()
    n_masked = 0
    if min_score > 0:
        below = (X_raw > 0) & (X_raw < min_score)
        n_masked = int(below.sum())
        X_raw[X_raw < min_score] = 0.0
    frac_masked = n_masked / max(X_raw.size, 1)

    X, scales = apply_row_scaling(X_raw, row_scaling)
    return PreparedData(
        X=X,
        X_raw=X_raw,
        scales=scales,
        kept=kept,
        excluded=excluded,
        experiments=np.asarray(data.experiments, dtype=object)[kept],
        n_input=N,
        row_peaks=row_peaks,
        frac_entries_masked=frac_masked,
    )


@dataclass
class RunConfig:
    """All knobs for one pipeline run."""

    #: "hypothetical" (every base scored; the default input) or "projected"
    #: (only the reference base scored)
    shap_type: str = "hypothetical"
    # preprocessing
    row_scaling: str = "l2"
    #: raw values below this are treated as noise and zeroed (pre-normalisation)
    min_score: float = 0.01
    #: experiments whose largest raw value is below this are dropped entirely
    min_peak_score: float = 0.05
    # model selection
    max_components: int = 8
    m_values: tuple[int, ...] | None = None
    alpha: float = DEFAULT_ALPHA  # penalty per basis vector, fraction of ||X||^2
    #: while two basis vectors have cosine similarity >= this, step down to the
    #: sweep's M - 1 solution, until every pair is below (None = off); also the
    #: threshold for merging membership clusters (membership_cleanup "merge")
    min_similarity: float | None = DEFAULT_MIN_SIMILARITY
    # inner fit
    init: str = "furthest_sum"
    n_restarts: int = 3
    max_iter: int = 300
    tol: float = 1e-8
    inner_max_iter: int = 300
    inner_tol: float = 1e-10
    warm_start: bool = True
    reinit_unused: bool = True
    nonneg_basis: bool = True  # B >= 0; the 8-channel encoding has X >= 0
    ridge: float = 0.0
    random_state: int = 0
    # membership
    #: subsets: per example, the basis vectors that each explain more than alpha
    #: of it (chosen like M); uniform / weights: nearest uniform mixture, in
    #: reconstruction / weight space
    membership_space: str = "subsets"
    #: none | kmeans | merge | kmeans+merge: clean up the subset memberships
    #: across experiments (nearest-centroid reassignment, then merging clusters
    #: whose centroids have cosine > min_similarity)
    membership_cleanup: str = "none"
    #: k-means clean-up: an experiment moves only if its best centroid beats its
    #: own by this much (cosine)
    membership_kmeans_threshold: float = 0.0
    membership_metric: str = "euclidean"
    max_subset_size: int | None = None
    # basis annotation: a PFM / MEME file, TF-MoDISco HDF5 or MotifCompendium
    # .mc to label the basis vectors against (None skips annotation)
    annotate: str | None = None
    annotate_kind: str = "auto"
    annotate_label_col: str = "name"
    annotate_min_score: float = DEFAULT_MIN_SCORE
    annotate_max_submotifs: int = DEFAULT_MAX_SUBMOTIFS
    annotate_label_unsigned: bool = True
    #: reference genome.  Annotation always matches the basis projected onto
    #: each cCRE's reference sequence; for hypothetical SHAP that sequence comes
    #: from here (at the input file's chrom / core_start / core_end), for
    #: projected SHAP it is read off the scores and this is not needed
    fasta: str | None = None
    # misc
    verbose: bool = False

    def check_annotation_inputs(self) -> None:
        """Fail before any fitting if annotation cannot project the basis."""
        if self.shap_type not in SHAP_TYPES:
            raise ValueError(
                f"shap_type must be one of {SHAP_TYPES}, got {self.shap_type!r}"
            )
        if self.annotate and self.shap_type == "hypothetical" and not self.fasta:
            raise ValueError(
                "annotating hypothetical SHAP needs the reference genome (--fasta): "
                "each basis vector is projected onto its cCRE's sequence before "
                "matching. Pass projected SHAP instead to skip the FASTA."
            )
        if self.annotate:
            check_annotation_args(self.annotate_min_score, self.annotate_max_submotifs)

    def load_annotation_reference(self) -> MotifReference | None:
        """The reference motif set named by ``annotate`` (loaded once per batch)."""
        if not self.annotate:
            return None
        return load_reference(
            self.annotate, kind=self.annotate_kind, label_col=self.annotate_label_col
        )

    def fit_kwargs(self) -> dict[str, Any]:
        return {
            "init": self.init,
            "n_restarts": self.n_restarts,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "inner_max_iter": self.inner_max_iter,
            "inner_tol": self.inner_tol,
            "reinit_unused": self.reinit_unused,
            "nonneg_basis": self.nonneg_basis,
            "ridge": self.ridge,
            "random_state": self.random_state,
        }


@dataclass
class RunOutput:
    """Everything produced for one (cCRE, head) pair."""

    data: ShapData = field(repr=False)
    config: RunConfig
    prep: PreparedData
    selection: SelectionResult = field(repr=False)
    memberships: dict[str, MembershipResult] = field(repr=False)
    metrics: dict[str, Any] = field(default_factory=dict)
    scales: np.ndarray = field(repr=False, default=None)
    X_scaled: np.ndarray = field(repr=False, default=None)
    elapsed_s: float = 0.0
    annotation: BasisAnnotation | None = field(repr=False, default=None)

    @property
    def experiments(self) -> np.ndarray:
        """The experiments actually modelled (low-peak rows excluded)."""
        return self.prep.experiments if self.prep is not None else self.data.experiments

    @property
    def primary(self) -> MembershipResult:
        return self.memberships[self.config.membership_space]

    @property
    def weights(self) -> np.ndarray:
        return self.selection.best.result.weights

    @property
    def components(self) -> np.ndarray:
        return self.selection.best.result.components

    @property
    def basis_labels(self) -> list[str] | None:
        """Motif label per basis vector ("" = unmatched); None if not annotated."""
        return None if self.annotation is None else list(self.annotation.labels)

    def basis_names(self) -> list[str]:
        """``B0 (CTCF)``-style names, or plain ``B0`` without annotation."""
        return basis_names(self.weights.shape[1], self.basis_labels)

    def membership_display(
        self, space: str | None = None, style: str = "full"
    ) -> dict[str, str]:
        """Canonical membership id (``B0+B1``) -> name shown in figures."""
        mem = self.memberships[space or self.config.membership_space]
        return display_map(
            mem.reference_names, mem.references, self.basis_labels, style
        )


# --------------------------------------------------------------------------- #
# core
# --------------------------------------------------------------------------- #
def _row_metrics(X: np.ndarray, recon: np.ndarray) -> dict[str, np.ndarray]:
    resid = X - recon
    row_err = np.einsum("ij,ij->i", resid, resid)
    row_sq = np.einsum("ij,ij->i", X, X)
    with np.errstate(divide="ignore", invalid="ignore"):
        row_r2 = np.where(row_sq > 0, 1.0 - row_err / row_sq, 1.0)
        denom = np.linalg.norm(X, axis=1) * np.linalg.norm(recon, axis=1)
        cos = np.where(
            denom > 0, np.einsum("ij,ij->i", X, recon) / np.maximum(denom, 1e-300), 0.0
        )
    return {"row_error": row_err, "row_r2": row_r2, "row_cosine": cos}


def _region_sequence(
    fasta: IndexedFasta | str | None, chrom: str, start: int, end: int, length: int
) -> str | None:
    if fasta is None:
        return None
    if isinstance(fasta, str):
        with IndexedFasta(fasta) as fa:
            seq = fa.fetch(chrom, start, end)
    else:
        seq = fasta.fetch(chrom, start, end)
    if len(seq) != length:
        raise ValueError(
            f"{chrom}:{start}-{end} is {len(seq)} bp but the attributions are {length} long"
        )
    return seq


def _annotation_projection(
    shap_type: str,
    X4: np.ndarray,
    region: tuple[str, int, int],
    fasta: IndexedFasta | str | None,
) -> tuple[np.ndarray, str]:
    """``(4, L)`` one-hot used to project the basis, and where it came from."""
    if shap_type == "projected":
        return projection_from_scores(X4), "scores"
    if fasta is None:
        raise ValueError(
            "annotating hypothetical SHAP needs the reference genome (--fasta)"
        )
    seq = _region_sequence(fasta, *region, X4.shape[2])
    return projection_from_sequence(seq), "fasta"


def _check_config(cfg: RunConfig) -> None:
    if cfg.membership_space not in ("weights", "uniform", "subsets"):
        raise ValueError(
            "membership_space must be 'subsets', 'uniform' or 'weights', "
            f"got {cfg.membership_space!r}"
        )
    if cfg.membership_cleanup not in CLEANUPS:
        raise ValueError(
            f"membership_cleanup must be one of {CLEANUPS}, got {cfg.membership_cleanup!r}"
        )
    if cfg.membership_cleanup != "none" and cfg.membership_space != "subsets":
        raise ValueError(
            "membership_cleanup starts from the 'subsets' memberships "
            "(--membership-space subsets)"
        )
    if "merge" in cfg.membership_cleanup and cfg.min_similarity is None:
        raise ValueError("membership_cleanup 'merge' needs --min-similarity")
    cfg.check_annotation_inputs()


def prepare_run(data: ShapData, cfg: RunConfig) -> PreparedData:
    """8-channel re-encoding, noise masking, low-peak exclusion, row scaling --
    in that order, see `prepare_matrix`."""
    return prepare_matrix(
        data,
        row_scaling=cfg.row_scaling,
        min_score=cfg.min_score,
        min_peak_score=cfg.min_peak_score,
        shap_type=cfg.shap_type,
    )


def _selection_kwargs(cfg: RunConfig) -> dict[str, Any]:
    return dict(
        M_values=list(cfg.m_values) if cfg.m_values else None,
        max_components=cfg.max_components,
        alpha=cfg.alpha,
        min_similarity=cfg.min_similarity,
        warm_start=cfg.warm_start,
        **cfg.fit_kwargs(),
    )


def run_one(
    data: ShapData,
    config: RunConfig | None = None,
    reference: MotifReference | None = None,
    fasta: IndexedFasta | None = None,
    backend: Any = None,
) -> RunOutput:
    """Fit + assign memberships (+ annotate the basis) for one ``ShapData``.

    ``reference`` and ``fasta`` are the preloaded motif set and genome for
    ``config.annotate`` / ``config.fasta``; pass them when running many files
    so each is opened once (``run_many`` does).  ``backend``
    (:func:`MotifCompendium.analysis.factorization.backend.get_backend`) can put the fit on a GPU.
    """
    cfg = config or RunConfig()
    _check_config(cfg)
    t0 = time.time()
    prep = prepare_run(data, cfg)
    selection = select_n_components(
        prep.X, verbose=cfg.verbose, backend=backend, **_selection_kwargs(cfg)
    )
    return finish_run(
        data,
        prep,
        selection,
        cfg,
        reference=reference,
        fasta=fasta,
        fit_seconds=time.time() - t0,
    )


_COMPUTE = object()


def finish_run(
    data: ShapData,
    prep: PreparedData,
    selection: SelectionResult,
    cfg: RunConfig,
    *,
    reference: MotifReference | None = None,
    fasta: IndexedFasta | None = None,
    annotation: Any = _COMPUTE,
    fit_seconds: float = 0.0,
) -> RunOutput:
    """Everything after the fit: memberships, annotation, metrics.

    ``annotation`` may be precomputed (batched annotation); by default it is
    computed here when ``cfg.annotate`` is set.
    """
    t0 = time.time()
    X, X_raw, scales = prep.X, prep.X_raw, prep.scales
    N = prep.n_kept
    res = selection.best.result
    A, B = res.weights, res.components
    recon = A @ B

    # memberships in every space (cheap; the configured one is "primary")
    memberships = {
        "weights": assign_membership(
            A,
            space="weights",
            metric=cfg.membership_metric,
            max_subset_size=cfg.max_subset_size,
        ),
        "uniform": assign_membership(
            A,
            X=X,
            components=B,
            space="uniform",
            metric=cfg.membership_metric,
            max_subset_size=cfg.max_subset_size,
        ),
        "subsets": assign_membership(
            A,
            X=X,
            components=B,
            space="subsets",
            max_subset_size=cfg.max_subset_size,
            alpha=cfg.alpha,
        ),
    }
    if cfg.membership_cleanup != "none":
        memberships["subsets"] = cleanup_membership(
            memberships["subsets"],
            X=X,
            components=B,
            alpha=cfg.alpha,
            method=cfg.membership_cleanup,
            min_similarity=cfg.min_similarity,
            assignment_threshold=cfg.membership_kmeans_threshold,
        )

    # label each basis vector with its best-matching known motif
    if annotation is _COMPUTE:
        annotation = None
        if cfg.annotate:
            ref = (
                reference if reference is not None else cfg.load_annotation_reference()
            )
            projection, projected_from = _annotation_projection(
                cfg.shap_type,
                data.X,
                (
                    region_from_attrs(data.attrs)
                    if cfg.shap_type == "hypothetical"
                    else ("", 0, 0)
                ),
                fasta if fasta is not None else cfg.fasta,
            )
            annotation = annotate_basis(
                B.reshape(B.shape[0], -1, data.length),
                ref,
                min_score=cfg.annotate_min_score,
                max_submotifs=cfg.annotate_max_submotifs,
                label_unsigned=cfg.annotate_label_unsigned,
                projection=projection,
                projected_from=projected_from,
            )

    # metrics in the fitted (scaled) space
    row_m = _row_metrics(X, recon)
    sq_norm_X = float(np.dot(X.ravel(), X.ravel()))
    Xc = X - X.mean(axis=0, keepdims=True)
    tss_centered = float(np.dot(Xc.ravel(), Xc.ravel()))

    # metrics back in original units: X_raw[i] = scales[i] * X[i]
    recon_raw = recon * scales[:, None]
    err_raw = float(np.sum((X_raw - recon_raw) ** 2))
    sq_norm_raw = float(np.dot(X_raw.ravel(), X_raw.ravel()))

    prim = memberships[cfg.membership_space]
    agree = float(
        np.mean(memberships["weights"].labels == memberships["uniform"].labels)
    )

    metrics = {
        "ccre_id": data.ccre_id,
        "head": data.head,
        "path": data.path,
        "shap_type": cfg.shap_type,
        "n_examples": N,
        "n_examples_input": prep.n_input,
        "n_excluded_low_peak": int(prep.excluded.size),
        "min_score": cfg.min_score,
        "min_peak_score": cfg.min_peak_score,
        "frac_entries_masked": prep.frac_entries_masked,
        "max_row_peak": float(prep.row_peaks.max()) if prep.n_input else 0.0,
        "n_channels": data.n_channels,
        "n_model_channels": len(CHANNELS_8),
        "length": data.length,
        "n_features": int(X.shape[1]),
        "row_scaling": cfg.row_scaling,
        "alpha": selection.alpha,
        "alpha_abs": selection.alpha_abs,
        "n_components": selection.n_components,
        # the penalty's own choice; larger than n_components when
        # min_similarity stepped M down
        "n_components_alpha": selection.n_components_alpha,
        "min_similarity": selection.min_similarity,
        "max_pairwise_cos": selection.best.max_pairwise_cos,
        "effective_n_components": selection.best.effective_n_components,
        "max_components_searched": int(max(e.n_components for e in selection.entries)),
        # True when the sweep ran out of room: the penalty never turned M around,
        # so a larger --max-components could still be preferred.
        "cap_binding": bool(
            selection.n_components_alpha
            == max(e.n_components for e in selection.entries)
            and len(selection.entries) > 1
        ),
        "error": selection.best.error,
        "penalized_objective": selection.objective,
        "r2": selection.best.r2,
        "r2_centered": (
            (1.0 - selection.best.error / tss_centered) if tss_centered > 0 else 1.0
        ),
        "sq_norm_X": sq_norm_X,
        "error_original_units": err_raw,
        "r2_original_units": (1.0 - err_raw / sq_norm_raw) if sq_norm_raw > 0 else 1.0,
        "mean_row_r2": float(np.mean(row_m["row_r2"])),
        "median_row_r2": float(np.median(row_m["row_r2"])),
        "mean_row_cosine": float(np.mean(row_m["row_cosine"])),
        "membership_space": cfg.membership_space,
        "membership_metric": cfg.membership_metric,
        "n_references": int(prim.references.shape[0]),
        "n_clusters": prim.n_clusters,
        "n_clusters_weights": memberships["weights"].n_clusters,
        "n_clusters_uniform": memberships["uniform"].n_clusters,
        "n_clusters_subsets": memberships["subsets"].n_clusters,
        "membership_cleanup": cfg.membership_cleanup,
        # experiments whose membership the clean-up changed
        "membership_changed_by_cleanup": (
            0
            if memberships["subsets"].initial_labels is None
            else int(
                np.sum(
                    memberships["subsets"].labels
                    != memberships["subsets"].initial_labels
                )
            )
        ),
        "membership_agreement": agree,
        "largest_cluster_frac": float(
            np.max(np.bincount(prim.labels, minlength=prim.references.shape[0]))
            / max(N, 1)
        ),
        "mean_max_weight": float(np.mean(A.max(axis=1))),
        "basis_min": float(B.min()),  # >= 0 when nonneg_basis
        "reconstruction_min": float(recon.min()),
        "basis_norm_min": float(np.linalg.norm(B, axis=1).min()),
        "basis_norm_max": float(np.linalg.norm(B, axis=1).max()),
        "mean_weight_entropy": float(
            np.mean(
                -(
                    np.sum(
                        np.where(A > 0, A * np.log(np.maximum(A, 1e-300)), 0.0), axis=1
                    )
                )
            )
        ),
        "n_iter": selection.best.n_iter,
        "converged": bool(selection.best.converged),
    }
    metrics.update(
        {
            k: float(v)
            for k, v in (
                ("min_row_r2", np.min(row_m["row_r2"])),
                ("max_row_r2", np.max(row_m["row_r2"])),
            )
        }
    )
    if annotation is not None:
        metrics["n_basis_labeled"] = annotation.n_labeled
        metrics["basis_names"] = "; ".join(basis_names(A.shape[1], annotation.labels))
        metrics["annotation_reference"] = annotation.reference
        metrics["annotation_projected_from"] = annotation.projected_from

    out = RunOutput(
        data=data,
        config=cfg,
        prep=prep,
        selection=selection,
        memberships=memberships,
        metrics=metrics,
        scales=scales,
        X_scaled=X,
        elapsed_s=fit_seconds + (time.time() - t0),
        annotation=annotation,
    )
    out.metrics["elapsed_s"] = out.elapsed_s
    out._row_metrics = row_m  # type: ignore[attr-defined]
    return out


# --------------------------------------------------------------------------- #
# serialisation
# --------------------------------------------------------------------------- #
def membership_rows(out: RunOutput) -> list[dict[str, Any]]:
    """One row per example: experiment, membership, weights, fit quality."""
    A = out.weights
    M = A.shape[1]
    rows = []
    rm = getattr(out, "_row_metrics", None)
    w_mem = out.memberships["weights"]
    r_mem = out.memberships["uniform"]
    s_mem = out.memberships.get("subsets")
    prim = out.memberships[out.config.membership_space]
    shown = out.membership_display() if out.annotation is not None else None
    for i, exp in enumerate(out.experiments):
        row: dict[str, Any] = {
            "ccre_id": out.data.ccre_id,
            "head": out.data.head,
            "experiment": str(exp),
            "membership": prim.label_names[i],
            "membership_weights_space": w_mem.label_names[i],
            "membership_uniform_space": r_mem.label_names[i],
            "distance_weights_space": float(w_mem.distance_to_assigned[i]),
            "distance_uniform_space": float(r_mem.distance_to_assigned[i]),
            "row_scale": float(out.scales[i]),
        }
        if s_mem is not None:
            row["membership_subsets_space"] = s_mem.label_names[i]
            row["distance_subsets_space"] = float(s_mem.distance_to_assigned[i])
            if s_mem.initial_labels is not None:
                row["membership_before_cleanup"] = s_mem.reference_names[
                    int(s_mem.initial_labels[i])
                ]
        if shown is not None:
            row["membership_annotated"] = shown[row["membership"]]
        if rm is not None:
            row["row_r2"] = float(rm["row_r2"][i])
            row["row_cosine"] = float(rm["row_cosine"][i])
        for k in range(M):
            row[f"w{k}"] = float(A[i, k])
        rows.append(row)
    return rows


def alpha_path_rows(out: RunOutput) -> list[dict[str, Any]]:
    """Which ``M`` each relative penalty would have selected (no refitting)."""
    sq = out.selection.sq_norm_X
    own = out.selection.alpha
    # the standard grid, plus this run's own alpha so the table always contains
    # the operating point that was actually used
    alphas = sorted(set(ALPHA_GRID) | {own})
    rows = []
    for entry in alpha_path(
        out.selection.entries, alphas, sq, out.selection.min_similarity
    ):
        rows.append(
            {
                "ccre_id": out.data.ccre_id,
                "head": out.data.head,
                "alpha": entry["alpha"],
                "alpha_abs": entry["alpha_abs"],
                "n_components": entry["n_components"],
                "error": entry["error"],
                "r2": entry["r2"],
                "objective": entry["objective"],
                "used_in_this_run": entry["alpha"] == own,
            }
        )
    return rows


def _bundle_payload(out: RunOutput) -> dict[str, Any]:
    data = out.data
    A = out.weights
    B = out.components
    sel = out.selection
    rm = getattr(out, "_row_metrics", {})
    n_model_channels = B.shape[1] // data.length
    basis_3d = B.reshape(B.shape[0], n_model_channels, data.length)
    # a signed 4-channel view of the basis, for plotting and interpretation
    basis_signed4 = shap_8_to_4_signed(basis_3d)

    heads: dict[str, Any] = {}
    for space, mem in out.memberships.items():
        heads[f"membership_{space}"] = {
            "arrays": {
                "labels": mem.labels,
                "distances": mem.distances.astype(np.float32),
                "references": mem.references,
                "subset_sizes": mem.subset_sizes,
                "distance_to_assigned": mem.distance_to_assigned,
                **(
                    {}
                    if mem.initial_labels is None
                    else {"initial_labels": mem.initial_labels}
                ),
            },
            "strings": {
                "label_names": [str(s) for s in mem.label_names],
                "reference_names": mem.reference_names,
            },
            "attrs": {
                "space": mem.space,
                "metric": mem.metric,
                "n_references": int(mem.references.shape[0]),
                "n_clusters": mem.n_clusters,
                "cleanup": mem.cleanup,
            },
        }

    heads["sweep"] = {
        "arrays": {
            "n_components": np.asarray(
                [e.n_components for e in sel.entries], dtype=np.int64
            ),
            "error": np.asarray([e.error for e in sel.entries]),
            "r2": np.asarray([e.r2 for e in sel.entries]),
            "objective": np.asarray([e.penalized(sel.alpha_abs) for e in sel.entries]),
            "effective_n_components": np.asarray(
                [e.effective_n_components for e in sel.entries], dtype=np.int64
            ),
        },
        "attrs": {"alpha": sel.alpha, "alpha_abs": sel.alpha_abs},
    }

    attrs: dict[str, Any] = {
        "ccre_id": data.ccre_id,
        "head": data.head,
        "source_h5": data.path,
        "model": "simplex_constrained_factorization",
        "objective": "min_{M,A,B} ||X - A B||_F^2 + alpha*M  s.t. A>=0, rows(A) sum to 1",
    }
    for k, v in data.attrs.items():
        if isinstance(v, (int, float, str, bool)):
            attrs[f"input/{k}"] = v
    for k, v in out.metrics.items():
        # None becomes "null" (the writer's convention) so an unused knob such
        # is still present as an attribute rather than missing
        if v is None or isinstance(v, (int, float, str, bool)):
            attrs[k] = v
    for k, v in asdict(out.config).items():
        attrs[f"config/{k}"] = (
            "null" if v is None else (list(v) if isinstance(v, tuple) else v)
        )

    if out.annotation is not None:
        heads["annotation"] = out.annotation.payload()

    payload = {
        "arrays": {
            "weights": A,
            "basis": basis_3d,
            "basis_signed4": basis_signed4,
            "basis_flat": B,
            # not unit norm, and not normalisable: the simplex constraint on A
            # fixes the scale of each basis vector (see the ss-NMF Q&A, "Are
            # the basis vectors L2-normalised?")
            "basis_norms": np.linalg.norm(B, axis=1),
            "row_scales": out.scales,
            "reconstruction": (A @ B)
            .astype(np.float32)
            .reshape(A.shape[0], n_model_channels, data.length),
        },
        "strings": {
            "experiments": [str(e) for e in out.experiments],
            "excluded_experiments": [
                str(data.experiments[i])
                for i in (out.prep.excluded if out.prep is not None else [])
            ],
            **(
                {"basis_labels": out.basis_labels, "basis_names": out.basis_names()}
                if out.annotation is not None
                else {}
            ),
        },
        "attrs": attrs,
        "subgroups": heads,
    }
    for name, arr in rm.items():
        payload["arrays"][name] = np.asarray(arr)
    return payload


def cluster_rows(out: RunOutput) -> list[dict[str, Any]]:
    """Per occupied cluster, both distance spaces (``clusters.csv``)."""
    rows = []
    shown = out.membership_display() if out.annotation is not None else None
    for space, mem in out.memberships.items():
        for r in mem.cluster_table():
            row = {
                "ccre_id": out.data.ccre_id,
                "head": out.data.head,
                "space": space,
                **r,
            }
            if shown is not None:
                row["membership_annotated"] = shown[r["membership"]]
            rows.append(row)
    return rows


def sweep_rows(out: RunOutput) -> list[dict[str, Any]]:
    return [
        {"ccre_id": out.data.ccre_id, "head": out.data.head, **r}
        for r in out.selection.table()
    ]


def annotation_rows(out: RunOutput) -> list[dict[str, Any]]:
    if out.annotation is None:
        return []
    return [
        {"ccre_id": out.data.ccre_id, "head": out.data.head, **r}
        for r in out.annotation.table(out.weights)
    ]


def save_run(out: RunOutput, outdir: str) -> dict[str, str]:
    """Write the HDF5 bundle, membership CSV and sweep CSV for one run."""
    sub = os.path.join(outdir, out.data.head)
    stem = os.path.join(sub, out.data.ccre_id)
    paths = {
        "h5": f"{stem}.model.h5",
        "membership_csv": f"{stem}.membership.csv",
        "sweep_csv": f"{stem}.sweep.csv",
        "clusters_csv": f"{stem}.clusters.csv",
        "alpha_path_csv": f"{stem}.alpha_path.csv",
    }
    if out.annotation is not None:
        paths["basis_annotation_csv"] = f"{stem}.basis_annotation.csv"
        paths["basis_mc"] = f"{stem}.basis.mc"
    write_results_h5(paths["h5"], _bundle_payload(out))
    write_csv(paths["membership_csv"], membership_rows(out))
    write_csv(paths["sweep_csv"], out.selection.table())
    write_csv(paths["alpha_path_csv"], alpha_path_rows(out))
    write_csv(paths["clusters_csv"], cluster_rows(out))
    if out.annotation is not None:
        write_csv(paths["basis_annotation_csv"], annotation_rows(out))
        save_basis_compendium(out.annotation, paths["basis_mc"])
    return paths


COMBINED_FORMAT = "ss_nmf_results"
_COMBINED_TABLES = ("membership", "clusters", "sweep", "alpha_path", "basis_annotation")


class CombinedWriter:
    """All runs of a batch in one ``results.h5`` plus one CSV per table.

    Each bundle becomes the group ``/<head>/<ccre>`` (address
    ``results.h5::<head>/<ccre>``), and the per-run CSVs are concatenated into
    ``membership.csv``, ``clusters.csv``, ``sweep.csv``, ``alpha_path.csv`` and
    ``basis_annotation.csv``; no per-region files are written.  CSV columns are
    fixed from the configuration (weights ``w0..w{max M - 1}``), so runs with
    different ``M`` share one header; a run with columns no earlier run had
    (greedy annotation keeps one set of match columns per round) widens it.
    """

    def __init__(self, outdir: str, cfg: RunConfig, tag: str = "") -> None:
        import csv
        import h5py

        self._csv = csv
        os.makedirs(outdir, exist_ok=True)
        self.outdir = outdir
        self.tag = tag
        self.h5_path = os.path.join(outdir, f"results{tag}.h5")
        self.f = h5py.File(self.h5_path, "w")
        self.f.attrs["format"] = COMBINED_FORMAT
        self.max_M = max(cfg.m_values) if cfg.m_values else int(cfg.max_components)
        self._writers: dict[str, Any] = {}
        self._handles: dict[str, Any] = {}

    def _columns(self, table: str, row: dict[str, Any]) -> list[str]:
        cols = list(row.keys())
        if table == "membership":
            cols = [c for c in cols if not (c.startswith("w") and c[1:].isdigit())]
            cols += [f"w{k}" for k in range(self.max_M)]
        return cols

    def _open(
        self, table: str, cols: list[str], rows: Sequence[dict[str, Any]] = ()
    ) -> None:
        """(Re)write ``<table>.csv`` with header ``cols`` (and ``rows``); kept open."""
        fh = open(os.path.join(self.outdir, f"{table}{self.tag}.csv"), "w", newline="")
        w = self._csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
        self._handles[table], self._writers[table] = fh, w

    def _write(self, table: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        if table not in self._writers:
            self._open(table, self._columns(table, rows[0]))
        cols = list(self._writers[table].fieldnames)
        new = list(dict.fromkeys(c for r in rows for c in r if c not in cols))
        if new:
            # rewrite what is there under the wider header (rare: only when a
            # run needs more columns than every run before it)
            self._handles[table].close()
            with open(
                os.path.join(self.outdir, f"{table}{self.tag}.csv"), newline=""
            ) as fh:
                old = list(self._csv.DictReader(fh))
            self._open(table, cols + new, old)
        for r in rows:
            self._writers[table].writerow(r)

    def add(self, out: RunOutput) -> str:
        group = f"{out.data.head}/{out.data.ccre_id}"
        if group in self.f:
            del self.f[group]
        from .io import _write_payload

        _write_payload(self.f.create_group(group), _bundle_payload(out))
        self._write("membership", membership_rows(out))
        self._write("clusters", cluster_rows(out))
        self._write("sweep", sweep_rows(out))
        self._write("alpha_path", alpha_path_rows(out))
        self._write("basis_annotation", annotation_rows(out))
        return f"{self.h5_path}::{group}"

    def close(self) -> None:
        self.f.close()
        for fh in self._handles.values():
            fh.close()


def merge_outputs(
    outdir: str, tags: Sequence[str], final_tag: str = "", accumulate: bool = False
) -> None:
    """Merge per-worker / per-shard outputs (``results<tag>.h5``, ``<table><tag>.csv``,
    ``summary<tag>.csv``, ``skipped<tag>.csv``) into ``<name><final_tag>``.

    accumulate=False (run_many's own workers): the merged files hold exactly these parts, as a
    single-process run writes them (an earlier combined output is replaced). accumulate=True (the
    ``merge`` command, which may run as shards finish): an existing combined output is kept, and
    the parts' cCREs replace their earlier groups and rows (keyed by ccre_id and head) in the
    HDF5 file and in every CSV alike.
    """
    import h5py

    parts = [os.path.join(outdir, f"results{t}.h5") for t in tags]
    parts = [p for p in parts if os.path.isfile(p)]
    if parts:
        target = os.path.join(outdir, f"results{final_tag}.h5")
        mode = (
            "a"
            if accumulate
            or any(os.path.abspath(p) == os.path.abspath(target) for p in parts)
            else "w"
        )
        with h5py.File(target, mode) as dst:
            dst.attrs["format"] = COMBINED_FORMAT
            for p in parts:
                if os.path.abspath(p) == os.path.abspath(target):
                    continue
                with h5py.File(p, "r") as src:
                    for head in src:
                        g = dst.require_group(head)
                        for ccre in src[head]:
                            if ccre in g:
                                del g[ccre]
                            src.copy(src[head][ccre], g, name=ccre)
                os.remove(p)
    for table in _COMBINED_TABLES + ("summary", "skipped"):
        files = [os.path.join(outdir, f"{table}{t}.csv") for t in tags]
        files = [f for f in files if os.path.isfile(f)]
        target = os.path.join(outdir, f"{table}{final_tag}.csv")
        files = [f for f in files if os.path.abspath(f) != os.path.abspath(target)]
        if not files:
            continue
        import csv

        rows: list[dict[str, Any]] = []
        cols: list[str] = []
        for f in files:
            with open(f, newline="") as fh:
                rd = csv.DictReader(fh)
                for c in rd.fieldnames or []:
                    if c not in cols:
                        cols.append(c)
                rows.extend(rd)
        if accumulate and os.path.isfile(target):
            # Keep the earlier rows, except those of the cCREs these parts bring again
            with open(target, newline="") as fh:
                rd = csv.DictReader(fh)
                old_cols = list(rd.fieldnames or [])
                old_rows = list(rd)
            key = [c for c in ("ccre_id", "head") if c in cols and c in old_cols]
            if key:
                new_keys = {tuple(r.get(c, "") for c in key) for r in rows}
                old_rows = [
                    r for r in old_rows if tuple(r.get(c, "") for c in key) not in new_keys
                ]
            cols = old_cols + [c for c in cols if c not in old_cols]
            rows = old_rows + rows
        write_csv(target, rows, columns=cols)
        for f in files:
            os.remove(f)


def _add_annotated_column(path: str, shown: dict[str, str]) -> None:
    """Add (or refresh) ``membership_annotated`` in a membership / clusters CSV."""
    import csv

    if not os.path.isfile(path):
        return
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        cols = list(reader.fieldnames or [])
    if not rows or "membership" not in cols:
        return
    if "membership_annotated" not in cols:
        cols.insert(cols.index("membership") + 1, "membership_annotated")
    for r in rows:
        r["membership_annotated"] = shown.get(r["membership"], r["membership"])
    write_csv(path, rows, columns=cols)


def add_annotated_column_combined(
    path: str, shown: dict[tuple[str, str], dict[str, str]]
) -> None:
    """``membership_annotated`` for a combined membership / clusters CSV;
    ``shown`` maps ``(ccre_id, head)`` to that run's display map."""
    import csv

    if not os.path.isfile(path):
        return
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        cols = list(reader.fieldnames or [])
    if not rows or "membership" not in cols:
        return
    if "membership_annotated" not in cols:
        cols.insert(cols.index("membership") + 1, "membership_annotated")
    for r in rows:
        m = shown.get((r["ccre_id"], r["head"]))
        if m is not None:
            r["membership_annotated"] = m.get(r["membership"], r["membership"])
    write_csv(path, rows, columns=cols)


def annotate_saved_run(
    model_path: str,
    reference: MotifReference,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    max_submotifs: int = DEFAULT_MAX_SUBMOTIFS,
    label_unsigned: bool = True,
    fasta: IndexedFasta | str | None = None,
    input_h5: str | None = None,
) -> dict[str, Any]:
    """Annotate the basis of an already-written ``<ccre>.model.h5`` in place.

    The basis is matched in projected form.  A bundle fitted on hypothetical
    SHAP needs ``fasta`` (the sequence is fetched at the bundle's recorded
    ``chrom`` / ``core_start`` / ``core_end``); one fitted on projected SHAP
    reads the projection off its source scores (``input_h5``, default: the
    recorded ``source_h5``).

    Adds the ``annotation`` group (and ``basis_labels`` / ``basis_names``) to
    the bundle, writes ``<ccre>.basis_annotation.csv`` and ``<ccre>.basis.mc``
    next to it, and adds a ``membership_annotated`` column to its membership
    and clusters CSVs.  The dynseq figures read the labels from the bundle;
    the diagnostic PNGs are drawn by ``run --plots`` (refit with
    ``--annotate`` to label them).
    """
    bundle = read_model_h5(model_path)
    shap_type = str(bundle.attrs.get("config/shap_type", "hypothetical"))
    if shap_type == "projected":
        X4 = read_shap(
            bundle.resolve_source_h5(input_h5), bundle.head, index=bundle.source_index
        ).X
        region = ("", 0, 0)
    else:
        if fasta is None:
            raise ValueError(
                f"{model_path} was fitted on hypothetical SHAP: annotating it needs "
                "the reference genome (--fasta) to project the basis"
            )
        X4 = np.zeros((1, 4, bundle.basis.shape[2]))
        region = bundle.region()
    projection, projected_from = _annotation_projection(shap_type, X4, region, fasta)
    annotation = annotate_basis(
        bundle.basis,
        reference,
        min_score=min_score,
        max_submotifs=max_submotifs,
        label_unsigned=label_unsigned,
        projection=projection,
        projected_from=projected_from,
    )
    names = basis_names(bundle.n_components, annotation.labels)
    write_annotation_h5(model_path, annotation.payload(), names)
    mem = next(iter(bundle.memberships.values()))
    shown = display_map(mem["reference_names"], mem["references"], annotation.labels)
    from .io import split_address

    if split_address(model_path)[1] is not None:
        # a bundle inside a combined results.h5: its CSVs are the combined
        # tables, which the caller rewrites once for all bundles
        return {
            "paths": {"h5": model_path},
            "annotation": annotation,
            "basis_names": names,
            "bundle": bundle,
            "shown": shown,
        }
    suffix = ".model.h5"
    stem = (
        model_path[: -len(suffix)]
        if model_path.endswith(suffix)
        else os.path.splitext(model_path)[0]
    )
    paths = {
        "h5": model_path,
        "basis_annotation_csv": f"{stem}.basis_annotation.csv",
        "basis_mc": f"{stem}.basis.mc",
    }
    write_csv(
        paths["basis_annotation_csv"],
        [
            {"ccre_id": bundle.ccre_id, "head": bundle.head, **r}
            for r in annotation.table(bundle.weights)
        ],
    )
    save_basis_compendium(annotation, paths["basis_mc"])
    for kind in ("membership", "clusters"):
        _add_annotated_column(f"{stem}.{kind}.csv", shown)
    return {
        "paths": paths,
        "annotation": annotation,
        "basis_names": names,
        "bundle": bundle,
        "shown": shown,
    }


def discover_units(
    inputs: Sequence[str], heads: Sequence[str]
) -> list[tuple[str, str, int | None]]:
    """``(path, head, index)`` for every (cCRE, head) to fit.

    Per-cCRE files give ``index=None``; a stacked ``(R, N, 4, L)`` file gives one
    unit per cCRE.  Order: files as discovered, cCREs in file order, then heads.
    """
    from .io import is_stacked, stacked_size

    units: list[tuple[str, str, int | None]] = []
    for path in discover_h5(list(inputs)):
        if is_stacked(path):
            for r in range(stacked_size(path)):
                units.extend((path, h, r) for h in heads)
        else:
            units.extend((path, h, None) for h in heads)
    return units


def parse_shard(shard: str | tuple[int, int] | None) -> tuple[int, int] | None:
    """``"k/n"`` (0 <= k < n) -> ``(k, n)``."""
    if shard is None or isinstance(shard, tuple):
        return shard
    k, sep, n = str(shard).partition("/")
    if not sep:
        raise ValueError(f"shard must be 'k/n', got {shard!r}")
    k, n = int(k), int(n)
    if not 0 <= k < n:
        raise ValueError(f"shard index must satisfy 0 <= k < n, got {k}/{n}")
    return k, n


def _skip_row(data: ShapData, cfg: RunConfig) -> dict[str, Any]:
    return {
        "ccre_id": data.ccre_id,
        "head": data.head,
        "n_examples_input": data.n_examples,
        "reason": "all experiments below min_peak_score",
        "min_peak_score": cfg.min_peak_score,
        "max_row_peak": (
            float(shap_4_to_8(data.X).reshape(data.n_examples, -1).max())
            if data.n_examples
            else 0.0
        ),
    }


def _print_run(out: RunOutput) -> None:
    m = out.metrics
    print(
        f"[{m['ccre_id']}:{m['head']}] kept {m['n_examples']}/{m['n_examples_input']}  "
        f"M={m['n_components']} (eff {m['effective_n_components']}) "
        f"R2={m['r2']:.3f} clusters={m['n_clusters']}/{m['n_references']} "
        f"agree={m['membership_agreement']:.2f}",
        flush=True,
    )
    if out.annotation is not None:
        print(f"    basis: {m['basis_names']}", flush=True)


def _annotate_chunk(datas, preps, sels, cfg, reference, fasta, backend):
    """Batched basis annotation for a chunk of fitted runs (None if off)."""
    from .annotation import annotate_many

    if not cfg.annotate:
        return [None] * len(sels)
    bases, projections, sources = [], [], []
    for data, sel in zip(datas, sels):
        B = sel.best.result.components
        bases.append(B.reshape(B.shape[0], -1, data.length))
        proj, src = _annotation_projection(
            cfg.shap_type,
            data.X,
            (
                region_from_attrs(data.attrs)
                if cfg.shap_type == "hypothetical"
                else ("", 0, 0)
            ),
            fasta if fasta is not None else cfg.fasta,
        )
        projections.append(proj)
        sources.append(src)
    return annotate_many(
        bases,
        projections,
        reference,
        min_score=cfg.annotate_min_score,
        max_submotifs=cfg.annotate_max_submotifs,
        label_unsigned=cfg.annotate_label_unsigned,
        projected_from=sources,
        use_gpu=bool(backend is not None and backend.is_gpu),
        device_id=None if backend is None else backend.device_id,
    )


def _run_units(
    units: Sequence[tuple[str, str, int | None]],
    cfg: RunConfig,
    outdir: str | None,
    *,
    device: str = "cpu",
    dtype: str = "float64",
    batch_size: int | None = None,
    chunk_size: int = 256,
    max_pad_ratio: float | None = None,
    plots: bool = False,
    combined: bool = False,
    tag: str = "",
    progress: bool = True,
    on_run: Callable[[RunOutput], None] | None = None,
    keep_outputs: bool = False,
    threads: int | None = None,
    positions: Sequence[int] | None = None,
) -> tuple[list[RunOutput], list[dict[str, Any]], list[dict[str, Any]]]:
    """Fit ``units`` chunk by chunk: prepare, batched fit, batched annotation,
    then finish and save each run.  Runs in a worker process for --n-jobs /
    multiple GPUs, in-process otherwise."""
    from .backend import get_backend
    from .model_selection import select_many

    if threads is not None:
        try:
            from threadpoolctl import threadpool_limits

            threadpool_limits(threads)
        except ImportError:  # pragma: no cover
            pass
    backend = get_backend(device, dtype)
    reference = cfg.load_annotation_reference()
    fasta = (
        IndexedFasta(cfg.fasta)
        if (reference and cfg.fasta and cfg.shap_type == "hypothetical")
        else None
    )
    writer = CombinedWriter(outdir, cfg, tag) if (combined and outdir) else None
    outs: list[RunOutput] = []
    summaries: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    try:
        for c0 in range(0, len(units), max(int(chunk_size), 1)):
            datas, preps, pos = [], [], []
            for j, (path, head, index) in enumerate(units[c0 : c0 + chunk_size]):
                data = read_shap(path, head, index=index)
                try:
                    preps.append(prepare_run(data, cfg))
                    datas.append(data)
                    pos.append(c0 + j if positions is None else positions[c0 + j])
                except AllExperimentsExcluded as exc:
                    skipped.append(_skip_row(data, cfg))
                    if progress:
                        print(f"[{data.ccre_id}:{head}] SKIPPED: {exc}", flush=True)
            if not preps:
                continue
            t0 = time.time()
            sels = select_many(
                [p.X for p in preps],
                backend=backend,
                batch_size=batch_size,
                max_pad_ratio=max_pad_ratio,
                **_selection_kwargs(cfg),
            )
            share = (time.time() - t0) / len(sels)
            anns = _annotate_chunk(datas, preps, sels, cfg, reference, fasta, backend)
            for data, prep, sel, ann, p_ in zip(datas, preps, sels, anns, pos):
                out = finish_run(
                    data,
                    prep,
                    sel,
                    cfg,
                    reference=reference,
                    fasta=fasta,
                    annotation=ann if cfg.annotate else None,
                    fit_seconds=share,
                )
                out.metrics["elapsed_s"] = out.elapsed_s
                if outdir:
                    if writer is not None:
                        out.paths = {"h5": writer.add(out)}  # type: ignore[attr-defined]
                    else:
                        out.paths = save_run(out, outdir)  # type: ignore[attr-defined]
                    if plots:
                        from .plots import plot_run

                        plot_run(out, os.path.join(outdir, out.data.head, "plots"))
                if on_run is not None:
                    on_run(out)
                summaries.append(
                    {**out.metrics, **({"_pos": p_} if positions is not None else {})}
                )
                if keep_outputs:
                    outs.append(out)
                if progress:
                    _print_run(out)
    finally:
        if fasta is not None:
            fasta.close()
        if writer is not None:
            writer.close()
    return outs, summaries, skipped


def _worker(args):
    units, cfg, outdir, kw = args
    outs, summaries, skipped = _run_units(units, cfg, outdir, **kw)
    return outs, summaries, skipped


def run_many(
    inputs: Sequence[str],
    heads: Sequence[str] = HEADS,
    config: RunConfig | None = None,
    outdir: str | None = None,
    progress: bool = True,
    on_run: Callable[[RunOutput], None] | None = None,
    keep_outputs: bool = True,
    *,
    device: str = "cpu",
    dtype: str = "float64",
    batch_size: int | None = None,
    chunk_size: int = 256,
    max_pad_ratio: float | None = None,
    n_jobs: int = 1,
    shard: str | tuple[int, int] | None = None,
    combined_output: bool = False,
    plots: bool = False,
    summaries_out: list[dict[str, Any]] | None = None,
) -> list[RunOutput]:
    """Run every (cCRE, head) combination, optionally writing outputs.

    Regions are fitted in padded batches (:func:`MotifCompendium.analysis.factorization.model_selection.select_many`)
    on ``device`` (``cpu``, ``cuda``, ``cuda:K``, or several GPUs as
    ``cuda:0,cuda:1`` -- one worker process each) in ``dtype``; on the CPU,
    ``n_jobs > 1`` splits the regions over that many processes.  ``shard="k/n"``
    fits only every ``n``-th region starting at ``k`` (for Slurm arrays) and
    tags its summary / combined files with ``.shard{k}of{n}`` (merge them with
    :func:`merge_outputs` / the CLI's ``merge`` command).  ``combined_output`` writes one
    ``results.h5`` plus concatenated CSVs instead of per-region files.

    A (cCRE, head) whose every experiment falls below ``min_peak_score`` is
    skipped rather than fatal; those are listed in ``skipped.csv``.

    ``on_run`` is called with each :class:`RunOutput` as soon as it is finished
    (and saved) -- in-process runs only; with worker processes use ``plots``.
    Set ``keep_outputs=False`` to have the returned list stay empty;
    ``summary.csv`` is written either way, and ``summaries_out`` (a list)
    receives the summary rows.
    """
    cfg = config or RunConfig()
    _check_config(cfg)
    heads = [resolve_head(g) for g in heads]
    units = discover_units(inputs, heads)
    sh = parse_shard(shard)
    tag = ""
    if sh is not None:
        units = units[sh[0] :: sh[1]]
        tag = f".shard{sh[0]}of{sh[1]}"
    devices = [d.strip() for d in str(device).split(",") if d.strip()]
    if progress and cfg.annotate:
        print(f"annotating basis vectors against {cfg.annotate}", flush=True)
    kw = dict(
        dtype=dtype,
        batch_size=batch_size,
        chunk_size=chunk_size,
        max_pad_ratio=max_pad_ratio,
        plots=plots,
        combined=combined_output,
        progress=progress,
    )

    workers = (
        len(devices)
        if len(devices) > 1
        else (max(int(n_jobs), 1) if devices[0] == "cpu" else 1)
    )
    outs: list[RunOutput] = []
    if workers == 1 or len(units) <= 1:
        outs, summaries, skipped = _run_units(
            units,
            cfg,
            outdir,
            device=devices[0],
            tag=tag,
            on_run=on_run,
            keep_outputs=keep_outputs,
            **kw,
        )
    else:
        if on_run is not None:
            raise ValueError(
                "on_run is only supported in-process (n_jobs=1, one device)"
            )
        import multiprocessing as mp

        parts = [list(range(w, len(units), workers)) for w in range(workers)]
        tags = [f"{tag}.part{w}" for w in range(workers)]
        jobs = []
        for w in range(workers):
            dev = devices[w] if len(devices) > 1 else devices[0]
            jobs.append(
                (
                    [units[i] for i in parts[w]],
                    cfg,
                    outdir,
                    dict(
                        kw,
                        device=dev,
                        tag=tags[w],
                        positions=parts[w],
                        keep_outputs=keep_outputs,
                        threads=1 if dev == "cpu" else None,
                    ),
                )
            )
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            results = pool.map(_worker, jobs)
        raw_outs = [o for res in results for o in res[0]]
        summaries = [r for res in results for r in res[1]]
        skipped = [r for res in results for r in res[2]]
        if outdir and combined_output:
            merge_outputs(outdir, tags, final_tag=tag)
        # back to input order (workers took interleaved slices)
        order = sorted(range(len(summaries)), key=lambda i: summaries[i]["_pos"])
        summaries = [summaries[i] for i in order]
        for r in summaries:
            r.pop("_pos", None)
        if keep_outputs:
            outs = [raw_outs[i] for i in order]
    if summaries_out is not None:
        summaries_out.extend(summaries)
    if outdir:
        write_csv(os.path.join(outdir, f"summary{tag}.csv"), summaries)
        if skipped:
            write_csv(os.path.join(outdir, f"skipped{tag}.csv"), skipped)
        write_json(
            os.path.join(outdir, f"run_config{tag}.json"),
            {
                "config": asdict(cfg),
                "subgroups": heads,
                "n_units": len(units),
                "inputs": list(inputs),
                "device": device,
                "dtype": dtype,
                "batch_size": batch_size,
                "n_jobs": n_jobs,
                "shard": None if sh is None else f"{sh[0]}/{sh[1]}",
                "combined_output": combined_output,
                **({"annotation_reference": cfg.annotate} if cfg.annotate else {}),
            },
        )
    return outs


def summarize(outs: Sequence[RunOutput]) -> list[dict[str, Any]]:
    """Flat one-row-per-run summary table."""
    return [dict(o.metrics) for o in outs]
