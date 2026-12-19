"""Label the learned basis vectors with known motifs, using MotifCompendium.

Each basis vector is an ``(8, L)`` non-negative attribution pattern.  Folded to
the signed 4-channel view (:func:`.channels.shap_8_to_4_signed`) it is a
contribution-weight matrix as long as the cCRE core, so the ``M`` basis vectors
can be stacked into a MotifCompendium as ``M`` "motifs" of shape ``(L, 4)`` and
matched against a labelled reference:

=====================  =====================================================
reference              how it is matched
=====================  =====================================================
PFM or MEME text file  ``MotifCompendium.utils.analysis.assign_label_from_pfms``
TF-MoDISco HDF5        ``MotifCompendium.build_from_modisco``, then
                       ``assign_label_from_other_compendium``
MotifCompendium ``.mc``  ``MotifCompendium.load``, then
                       ``assign_label_from_other_compendium``
=====================  =====================================================

What is matched: always the *projected* basis.  Each position keeps only the
score of the cCRE's reference base -- the *actual* contribution, as in
TF-MoDISco ``contrib_scores`` CWMs.  The projection comes from

* the reference genome, for hypothetical SHAP input (all four bases scored at
  every position): one-hot of the cCRE's sequence, fetched at the input file's
  ``chrom`` / ``core_start`` / ``core_end`` (:func:`projection_from_sequence`);
* the scores themselves, for SHAP input that is already projected: the one base
  per position that carries signal (:func:`projection_from_scores`).

Matching hypothetical scores as they are is not offered: on the test set,
base-shuffled copies of the hypothetical basis vectors scored almost as high as
the real ones (median 0.54-0.56 vs 0.60), while the projected ones separated
(0.68 vs 0.78-0.80; see QnA.md).

The match score is MotifCompendium's similarity: the cosine between the two
(IC-scaled, sign-split) motifs at their best shift and strand.  The default
threshold is 0.7, below MotifCompendium's own 0.8: a basis vector whose signal
is split between two equal sites scores ~1/sqrt(2) = 0.71 on its first match.
On the projected test-set basis 0.7 labelled 60-72% of basis vectors, against
37-39% of base-shuffled copies (0.8: 43-51% vs 9-11%; 0.85: 28-34% vs 3-4%).

The best match is subtracted and the residual matched again (MotifCompendium's
composite matching), so one basis vector that carries two sites gets both
labels, joined by ``&``.  ``max_submotifs`` rounds are run (default 3; ``1``
keeps only the best match).  ``-1`` repeats until a round finds no match
(greedy).
"""

from __future__ import annotations

import atexit
import os
import re
import shutil
import tempfile
import warnings
from dataclasses import dataclass, field
from typing import Any, Sequence

import h5py
import numpy as np

import MotifCompendium
import MotifCompendium.utils.analysis as utils_analysis
import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.loader as utils_loader
import MotifCompendium.utils.motif as utils_motif

from .channels import shap_8_to_4_signed
from .genome import one_hot

__all__ = [
    "SHAP_TYPES",
    "projection_from_sequence",
    "projection_from_scores",
    "check_projected",
    "REFERENCE_KINDS",
    "DEFAULT_MIN_SCORE",
    "DEFAULT_MAX_SUBMOTIFS",
    "SUBMOTIF_SEP",
    "check_annotation_args",
    "MotifReference",
    "BasisAnnotation",
    "detect_reference_kind",
    "load_reference",
    "basis_motifs",
    "build_basis_compendium",
    "annotate_basis",
    "annotate_many",
    "save_basis_compendium",
]

REFERENCE_KINDS = ("auto", "pfm", "meme", "modisco", "mc")
#: the two kinds of SHAP input: hypothetical (every base scored at every
#: position) or projected (only the reference base scored)
SHAP_TYPES = ("hypothetical", "projected")
#: projected input may have this fraction of (experiment, position) cells with
#: more than one non-zero base before it is rejected as hypothetical
MAX_MULTI_BASE_FRAC = 1e-3
#: below MotifCompendium's own 0.8, so that a two-site basis vector (~0.71)
#: still gets its first label; base-shuffled copies pass it far more often
DEFAULT_MIN_SCORE = 0.7
#: rounds of composite matching; -1 = greedy, until a round finds no match
#: (MotifCompendium's ``max_submotifs=-1``)
DEFAULT_MAX_SUBMOTIFS = 3
#: joins the labels of one basis vector's sub-motifs; '+' is taken by memberships
SUBMOTIF_SEP = " & "

class _mc_quiet:
    """Silence MotifCompendium's numerical RuntimeWarnings (padded zero positions,
    alignment-symmetry notes); they are not actionable here.

    Also numpy >= 2.4's warning about ``np.divide(..., where=...)`` without
    ``out`` in its L2 normalisation: the uninitialised entries are those of
    zero-norm motifs, and `annotate_basis` never passes one.
    """

    def __enter__(self):
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.filterwarnings("ignore", message="'where' used without 'out'")
        # but do say when greedy matching stopped at its round cap
        warnings.filterwarnings("default", message="greedy matching stopped")
        self._e = np.errstate(all="ignore")
        self._e.__enter__()
        return self

    def __exit__(self, *exc):
        self._e.__exit__(*exc)
        return self._w.__exit__(*exc)


# --------------------------------------------------------------------------- #
# reference motifs
# --------------------------------------------------------------------------- #
def detect_reference_kind(path: str) -> str:
    """``pfm`` / ``meme`` / ``modisco`` / ``mc``, from the file's contents.

    MotifCompendium's own PFM loader decides by file *name* (``"meme"`` anywhere
    in the path, else ``"pfm"`` in the basename, case-sensitive), so a file
    called ``PFM.txt`` would be rejected and a PFM file under a ``meme-chip/``
    directory parsed as MEME.  Sniffing the contents avoids both.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            keys = set(f.keys())
        if keys & {"pos_patterns", "neg_patterns"}:
            return "modisco"
        if {"motifs", "metadata"} <= keys:
            return "mc"
        raise ValueError(
            f"{path} is HDF5 but neither a TF-MoDISco result (pos_patterns / "
            f"neg_patterns) nor a MotifCompendium (motifs + metadata); keys: "
            f"{sorted(keys)}"
        )
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith("MEME version"):
                return "meme"
            if s.startswith(">"):
                return "pfm"
            break
    raise ValueError(
        f"cannot tell what {path} is: expected a PFM file (records start with "
        "'>name' followed by one 'A C G T' row per position), a MEME file "
        "('MEME version ...'), a TF-MoDISco HDF5 or a MotifCompendium .mc"
    )


def _model_name(path: str) -> str:
    """A MotifCompendium model name for a modisco file: no '-' or '.' allowed."""
    stem = os.path.basename(path)
    for ext in (".h5", ".hdf5"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
    return re.sub(r"[^A-Za-z0-9_]", "_", stem) or "modisco"


@dataclass
class MotifReference:
    """A labelled motif set, loaded once and reused for every run."""

    path: str
    kind: str                          # pfm | meme | modisco | mc
    label_col: str = "name"
    n_motifs: int = 0
    compendium: Any = field(default=None, repr=False)   # modisco / mc
    loader_path: str | None = None     # pfm / meme: a name MotifCompendium accepts

    @property
    def description(self) -> str:
        return f"{os.path.basename(self.path)} ({self.kind}, {self.n_motifs} motifs)"


_STAGING_DIRS: list[str] = []


@atexit.register
def _cleanup_staging() -> None:  # pragma: no cover - process exit
    for d in _STAGING_DIRS:
        shutil.rmtree(d, ignore_errors=True)


#: sentinel header closing a staged PFM file (see `_stage_text_reference`)
_PFM_END = ">__ss_nmf_end_of_file__"


def _stage_text_reference(path: str, kind: str) -> str:
    """Path to ``path`` under a name MotifCompendium's loader dispatches on.

    PFM files are staged as a cleaned copy rather than a link, to work around
    two quirks of MotifCompendium's PFM parser: it stores a record only when it
    reaches the *next* ``>`` header, so the last motif of a file is silently
    dropped, and it fails on blank lines.  The copy drops blank lines and ends
    with a sentinel header, which closes the last record and is itself never
    stored.
    """
    path = os.path.abspath(path)
    if kind == "meme" and "meme" in path:
        return path
    d = tempfile.mkdtemp(prefix="ss_nmf_ref_")
    _STAGING_DIRS.append(d)
    staged = os.path.join(d, f"reference.{kind}")
    if kind == "pfm":
        with open(path, "r") as src, open(staged, "w") as dst:
            for line in src:
                if line.strip():
                    dst.write(line.rstrip("\n") + "\n")
            dst.write(_PFM_END + "\n")
    else:
        os.symlink(path, staged)
    return staged


def _count_pfm_records(path: str) -> int:
    with open(path, "r") as fh:
        return sum(1 for line in fh if line.lstrip().startswith(">"))


def load_reference(
    path: str,
    kind: str = "auto",
    label_col: str = "name",
    modisco_region_width: int = 400,
) -> MotifReference:
    """Load (and validate) a reference motif set.

    ``label_col`` is the metadata column holding the label for a ``.mc``
    reference (``name`` for one built from TF-MoDISco, where names look like
    ``<model>-pos.pattern_0``).  PFM / MEME labels are the motif names in the
    file.
    """
    if kind not in REFERENCE_KINDS:
        raise ValueError(f"kind must be one of {REFERENCE_KINDS}, got {kind!r}")
    if kind == "auto":
        kind = detect_reference_kind(path)
    ref = MotifReference(path=os.path.abspath(path), kind=kind, label_col=label_col)
    with _mc_quiet():
        if kind in ("pfm", "meme"):
            ref.loader_path = _stage_text_reference(path, kind)
            motifs, _ = utils_loader.load_pfm(ref.loader_path)
            ref.n_motifs = int(motifs.shape[0])
            ref.label_col = "name"
            if kind == "pfm" and ref.n_motifs != _count_pfm_records(path):
                raise ValueError(
                    f"{path}: MotifCompendium read {ref.n_motifs} motifs but the "
                    f"file has {_count_pfm_records(path)} '>' records"
                )
        elif kind == "modisco":
            ref.compendium = MotifCompendium.build_from_modisco(
                {_model_name(path): os.path.abspath(path)},
                modisco_region_width=modisco_region_width,
            )
        else:
            ref.compendium = MotifCompendium.load(path)
    if ref.compendium is not None:
        ref.n_motifs = len(ref.compendium)
        if label_col not in ref.compendium.metadata.columns:
            raise KeyError(
                f"label column {label_col!r} not in {path}; available: "
                f"{list(ref.compendium.metadata.columns)}"
            )
    if ref.n_motifs == 0:
        raise ValueError(f"{path} holds no motifs")
    return ref


# --------------------------------------------------------------------------- #
# the basis as a MotifCompendium
# --------------------------------------------------------------------------- #
def projection_from_sequence(sequence: str) -> np.ndarray:
    """``(4, L)`` one-hot of the reference sequence (ambiguous bases: zero)."""
    return one_hot(sequence)


def projection_from_scores(X: np.ndarray) -> np.ndarray:
    """``(4, L)`` one-hot implied by already-projected scores ``(N, 4, L)``.

    In projected SHAP the reference base is the only one with a score, the same
    base for every experiment of a cCRE, so it is read off as the base with the
    largest summed ``|score|`` at each position.  Positions with no signal in
    any experiment get no base.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[1] != 4:
        raise ValueError(f"expected (N, 4, L) scores, got {X.shape}")
    col = np.abs(X).sum(axis=0)                       # (4, L)
    out = np.zeros_like(col)
    has = col.max(axis=0) > 0
    out[col.argmax(axis=0)[has], np.flatnonzero(has)] = 1.0
    return out


def check_projected(X: np.ndarray, where: str = "") -> float:
    """Raise if ``(N, 4, L)`` scores look hypothetical rather than projected.

    Returns the fraction of (experiment, position) cells with more than one
    non-zero base; above ``MAX_MULTI_BASE_FRAC`` the input is rejected.
    """
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1] != 4:
        raise ValueError(f"expected (N, 4, L) scores, got {X.shape}")
    multi = (np.count_nonzero(X, axis=1) > 1)
    frac = float(multi.mean()) if multi.size else 0.0
    if frac > MAX_MULTI_BASE_FRAC:
        raise ValueError(
            f"{where + ': ' if where else ''}{frac:.1%} of (experiment, position) "
            "cells score more than one base, so these are hypothetical SHAP scores, "
            "not projected ones; pass them as hypothetical SHAP (with a FASTA)"
        )
    return frac


def basis_motifs(basis: np.ndarray, projection: np.ndarray | None = None) -> np.ndarray:
    """``(M, 8, L)`` or ``(M, 4, L)`` basis -> ``(M, L, 4)`` signed motifs.

    The model's sign-split channels are folded back to one signed value per
    base (``A+ - A-`` ...), the CWM convention, and moved channels-last as
    MotifCompendium expects.  ``projection`` (a ``(4, L)`` one-hot, see
    :func:`projection_from_sequence` / :func:`projection_from_scores`) keeps
    only the reference base's score at each position -- the actual
    contribution.
    """
    B = np.asarray(basis, dtype=np.float64)
    if B.ndim != 3 or B.shape[1] not in (4, 8):
        raise ValueError(f"basis must be (M, 8, L) or (M, 4, L), got {B.shape}")
    if B.shape[1] == 8:
        B = shap_8_to_4_signed(B)
    if projection is not None:
        P = np.asarray(projection, dtype=np.float64)
        if P.shape != B.shape[1:]:
            raise ValueError(f"projection {P.shape} does not match the basis {B.shape[1:]}")
        B = B * P[None]
    return np.ascontiguousarray(np.transpose(B, (0, 2, 1)))


def build_basis_compendium(basis: np.ndarray, names: Sequence[str] | None = None):
    """A MotifCompendium holding the basis vectors as motifs."""
    import pandas as pd

    motifs = basis_motifs(basis)
    M = motifs.shape[0]
    meta = pd.DataFrame({"name": list(names) if names is not None else [f"B{k}" for k in range(M)]})
    if len(meta) != M:
        raise ValueError(f"{len(meta)} names for {M} basis vectors")
    with _mc_quiet():
        return MotifCompendium.build(motifs, metadata=meta)


@dataclass
class BasisAnnotation:
    """Per-basis-vector motif labels (``""`` = no reference matched)."""

    labels: list[str]                   # (M,) joined with SUBMOTIF_SEP
    # S = rounds of matching kept: max_submotifs, or with -1 (greedy) as many
    # as this cCRE's most composite basis vector needed (at least 1)
    match_names: np.ndarray             # (M, S) str, "" where unmatched
    match_scores: np.ndarray            # (M, S) float, 0 where unmatched
    match_alignment_h: np.ndarray       # (M, S) int
    match_alignment_rc: np.ndarray      # (M, S) bool
    reference: str
    reference_kind: str
    label_col: str
    min_score: float
    max_submotifs: int                  # as requested (-1 = greedy)
    label_unsigned: bool = True
    projected_from: str = "fasta"       # fasta | scores (already-projected input)
    compendium: Any = field(default=None, repr=False)   # the basis MotifCompendium

    @property
    def n_components(self) -> int:
        return len(self.labels)

    @property
    def n_labeled(self) -> int:
        return int(sum(bool(x) for x in self.labels))

    def table(self, weights: np.ndarray | None = None) -> list[dict[str, Any]]:
        """One row per basis vector (CSV friendly)."""
        from .naming import basis_name

        rows = []
        for k, lab in enumerate(self.labels):
            row: dict[str, Any] = {
                "basis": f"B{k}",
                "label": lab,
                "display_name": basis_name(k, self.labels),
            }
            if weights is not None:
                row["mean_weight"] = float(np.asarray(weights)[:, k].mean())
            row["reference"] = self.reference
            row["min_score"] = self.min_score
            row["projected_from"] = self.projected_from
            # one set per round, last: with greedy matching the number of
            # rounds differs between cCREs, and tables merge by column union
            for i in range(self.match_names.shape[1]):
                row[f"match_name{i}"] = str(self.match_names[k, i])
                row[f"match_score{i}"] = float(self.match_scores[k, i])
                row[f"match_alignment_h{i}"] = int(self.match_alignment_h[k, i])
                row[f"match_alignment_rc{i}"] = bool(self.match_alignment_rc[k, i])
            rows.append(row)
        return rows

    def payload(self) -> dict[str, Any]:
        """HDF5 subgroup for :func:`.io.write_results_h5`."""
        S = self.match_names.shape[1]
        return {
            "arrays": {
                "match_scores": self.match_scores,
                "match_alignment_h": self.match_alignment_h.astype(np.int64),
                "match_alignment_rc": self.match_alignment_rc.astype(np.int8),
            },
            "strings": {
                "labels": list(self.labels),
                # row-major (M, S), reshaped on read
                "match_names": [str(x) for x in self.match_names.ravel()],
            },
            "attrs": {
                "reference": self.reference,
                "reference_kind": self.reference_kind,
                "label_col": self.label_col,
                "min_score": float(self.min_score),
                "max_submotifs": int(self.max_submotifs),
                "n_submotif_slots": int(S),
                "label_unsigned": bool(self.label_unsigned),
                "projected_from": self.projected_from,
                "n_labeled": self.n_labeled,
            },
        }


def _unmatched(M: int, S: int) -> tuple[np.ndarray, ...]:
    return (
        np.full((M, S), "", dtype=object),
        np.zeros((M, S)),
        np.zeros((M, S), dtype=np.int64),
        np.zeros((M, S), dtype=bool),
    )


def _live(motifs: np.ndarray) -> np.ndarray:
    """Indices of motifs with something to compare.

    A basis vector that is all zero, or zero after MotifCompendium's IC scaling
    (every scored position flat across bases), is left unlabelled:
    MotifCompendium would L2-normalise it with ``np.divide(..., where=norm != 0)``
    and no ``out``, i.e. compare uninitialised memory.
    """
    scored = np.abs(motifs)
    if utils_config.get_ic_scale():
        with _mc_quiet():
            scored = utils_motif.ic_scale(scored)
    return np.flatnonzero(np.abs(scored).sum(axis=(1, 2)) > 0)


def _assign(mc, reference: MotifReference, min_score: float, max_submotifs: int,
            label_unsigned: bool) -> None:
    kwargs = dict(
        save_col_prefix="match",
        min_score=float(min_score),
        max_submotifs=int(max_submotifs),
        label_unsigned=bool(label_unsigned),
        save_images=False,
    )
    with _mc_quiet():
        if reference.kind in ("pfm", "meme"):
            utils_analysis.assign_label_from_pfms(mc, reference.loader_path, **kwargs)
        else:
            utils_analysis.assign_label_from_other_compendium(
                mc, reference.compendium, from_label_col=reference.label_col, **kwargs
            )


def _n_rounds(md) -> int:
    """Rounds of match columns (``match_name0``, ``match_name1``, ...) written."""
    return sum(1 for c in md.columns if re.fullmatch(r"match_name\d+", str(c)))


def _round_of(column: str) -> int:
    """``match_alignment_h2`` -> 2."""
    return int(re.search(r"(\d+)$", column).group(1))


def _rounds_used(names: np.ndarray) -> int:
    """Rounds up to the last one that labelled any of these basis vectors (>= 1)."""
    used = np.flatnonzero((names != "").any(axis=0))
    return int(used[-1]) + 1 if used.size else 1


def _read_matches(md, S: int, min_score: float):
    """``(names, scores, shift, strand)`` arrays ``(n, S)`` from match columns."""
    n = len(md)
    names, scores, align_h, align_rc = _unmatched(n, S)
    for i in range(S):
        sc = np.asarray(md[f"match_score{i}"], dtype=np.float64)
        nm = [("" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v))
              for v in md[f"match_name{i}"]]
        ok = (sc >= float(min_score)) & (sc > 0) & np.asarray([bool(x) for x in nm])
        names[:, i] = np.where(ok, np.asarray(nm, dtype=object), "")
        scores[:, i] = np.where(ok, sc, 0.0)
        align_h[:, i] = np.where(ok, np.asarray(md[f"match_alignment_h{i}"], dtype=np.int64), 0)
        align_rc[:, i] = ok & np.asarray(md[f"match_alignment_rc{i}"], dtype=bool)
    return names, scores, align_h, align_rc


def check_annotation_args(min_score: float, max_submotifs: int) -> None:
    if not 0.0 <= float(min_score) <= 1.0:
        raise ValueError("min_score must be in [0, 1]")
    if not (int(max_submotifs) >= 1 or int(max_submotifs) == -1):
        raise ValueError("max_submotifs must be >= 1, or -1 (greedy: until no more matches)")


def _make_annotation(names, scores, align_h, align_rc, reference, min_score, max_submotifs,
                     label_unsigned, projected_from, mc) -> BasisAnnotation:
    M = names.shape[0]
    return BasisAnnotation(
        labels=[SUBMOTIF_SEP.join(n for n in names[k] if n) for k in range(M)],
        match_names=names,
        match_scores=scores,
        match_alignment_h=align_h,
        match_alignment_rc=align_rc,
        reference=reference.path,
        reference_kind=reference.kind,
        label_col=reference.label_col,
        min_score=float(min_score),
        max_submotifs=int(max_submotifs),
        label_unsigned=bool(label_unsigned),
        projected_from=str(projected_from),
        compendium=mc,
    )


def annotate_basis(
    basis: np.ndarray,
    reference: MotifReference,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    max_submotifs: int = DEFAULT_MAX_SUBMOTIFS,
    label_unsigned: bool = True,
    projection: np.ndarray,
    projected_from: str = "fasta",
    keep_compendium: bool = True,
) -> BasisAnnotation:
    """Label every basis vector against ``reference``.

    ``projection`` is the ``(4, L)`` one-hot of the cCRE's reference bases;
    the basis is always matched in projected form (see :func:`basis_motifs`).
    ``projected_from`` records where it came from (``fasta`` or ``scores``).

    Builds a MotifCompendium of the (non-zero) basis vectors, runs
    MotifCompendium's label assignment, and reads back the
    ``match_name{i}`` / ``match_score{i}`` / ``match_alignment_*{i}`` columns
    for each round: ``max_submotifs`` of them, or with ``-1`` (greedy) up to
    the last round that labelled a basis vector.  A basis vector with nothing to
    compare (see :func:`_live`) is left unlabelled.
    """
    check_annotation_args(min_score, max_submotifs)
    if projection is None:
        raise ValueError("annotation matches the projected basis: pass a projection")
    greedy = int(max_submotifs) == -1
    motifs = basis_motifs(basis, projection=projection)
    M = motifs.shape[0]
    live = _live(motifs)
    mc, got = None, None
    if live.size:
        mc = build_basis_compendium(np.transpose(motifs[live], (0, 2, 1)),
                                    names=[f"B{k}" for k in live])
        _assign(mc, reference, min_score, max_submotifs, label_unsigned)
        got = _read_matches(mc.metadata, _n_rounds(mc.metadata), min_score)
    if not greedy:
        S = int(max_submotifs)
    else:
        S = 1 if got is None else _rounds_used(got[0])
    names, scores, align_h, align_rc = _unmatched(M, S)
    if got is not None:
        for full, part in zip((names, scores, align_h, align_rc), got):
            full[live] = part[:, :S]
    return _make_annotation(names, scores, align_h, align_rc, reference, min_score,
                            max_submotifs, label_unsigned, projected_from,
                            mc if keep_compendium else None)


def _label_only_compendium(motifs: np.ndarray, names: Sequence[str]):
    """A MotifCompendium used only for label assignment.

    ``assign_label_from_*`` reads only the motifs and metadata, so the pairwise
    similarity among these motifs -- quadratic in their number, and what makes
    ``MotifCompendium.build`` expensive for thousands of basis vectors -- is not
    computed.  Not meant to be saved or clustered.
    """
    import pandas as pd

    meta = pd.DataFrame({"name": list(names)})
    return MotifCompendium.MotifCompendium(
        np.ascontiguousarray(motifs, dtype=np.float64),
        np.zeros((0, 0), dtype=np.single),
        np.zeros((0, 0), dtype=np.bool_),
        np.zeros((0, 0), dtype=np.short),
        meta,
        pd.DataFrame(index=meta.index),
        False,
    )


class _mc_compute:
    """Temporarily set MotifCompendium's compute options (GPU, chunking)."""

    def __init__(self, use_gpu: bool, device_id: int | None, length: int,
                 budget_bytes: float = 1e9) -> None:
        # the similarity kernel builds a (chunk, 2L - 1, 3L - 2) float64 matrix
        # per channel; keep it near `budget_bytes`
        per = (2 * length - 1) * (3 * length - 2) * 8
        self.chunk = int(max(16, min(4096, budget_bytes // max(per, 1))))
        self.use_gpu = bool(use_gpu)
        self.device_id = device_id

    def __enter__(self):
        self._old = (utils_config.get_use_gpu(), utils_config.get_max_chunk())
        utils_config.set_use_gpu(self.use_gpu)
        utils_config.set_max_chunk(self.chunk)
        self._dev = None
        if self.use_gpu and self.device_id is not None:
            import cupy

            self._dev = cupy.cuda.Device(self.device_id)
            self._dev.__enter__()
        return self

    def __exit__(self, *exc):
        if self._dev is not None:
            self._dev.__exit__(*exc)
        utils_config.set_use_gpu(self._old[0])
        utils_config.set_max_chunk(self._old[1])
        return False


def annotate_many(
    bases: Sequence[np.ndarray],
    projections: Sequence[np.ndarray],
    reference: MotifReference,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    max_submotifs: int = DEFAULT_MAX_SUBMOTIFS,
    label_unsigned: bool = True,
    projected_from: str | Sequence[str] = "fasta",
    use_gpu: bool = False,
    device_id: int | None = None,
    keep_compendium: bool = True,
) -> list[BasisAnnotation]:
    """:func:`annotate_basis` for many regions, in as few labelling calls as
    give the same result.

    Basis vectors are labelled together in one ``assign_label_from_*`` call
    (so a PFM / MEME reference is parsed once, and MotifCompendium's GPU path
    can be used), zero-padded to the longest region of the call.

    - **One round** (``max_submotifs = 1``): every region goes into one call.
      Zero padding does not change the first match: the similarity is a cosine
      at the best shift, the reference motif is zero-padded anyway, and the
      extra shifts only overlap zeros.
    - **Composite matching**: one call per region length.  Each later round
      subtracts the match by least squares over the motif's length, and a
      reference that overhangs the region's end is cut there.  Padding would
      move that end: less of the match is subtracted, and the leftover can be
      matched again (on the test set, a spurious second zinc-finger label).

    Each region still gets its own MotifCompendium of its basis (for
    ``<ccre>.basis.mc``), carrying its match columns.

    With ``max_submotifs = -1`` (greedy) every basis vector is matched until it
    has no match left -- the joint call runs as long as any one does, and each
    basis vector's rounds depend on it alone -- and each region keeps the rounds
    up to its own last match, as :func:`annotate_basis` would.
    """
    check_annotation_args(min_score, max_submotifs)
    greedy = int(max_submotifs) == -1
    srcs = ([projected_from] * len(bases) if isinstance(projected_from, str)
            else list(projected_from))
    per = []
    for basis, proj in zip(bases, projections):
        if proj is None:
            raise ValueError("annotation matches the projected basis: pass a projection")
        motifs = basis_motifs(basis, projection=proj)
        per.append((motifs, _live(motifs)))
    # one call for everything with one round, else one per region length
    groups: dict[int, list[tuple[int, int]]] = {}
    for r, (motifs, live) in enumerate(per):
        key = 0 if int(max_submotifs) == 1 else motifs.shape[1]
        groups.setdefault(key, []).extend((r, int(k)) for k in live)
    found = {}
    for owners in groups.values():
        if not owners:
            continue
        L_g = max(per[r][0].shape[1] for r, _ in owners)
        stacked = np.zeros((len(owners), L_g, 4))
        for j, (r, k) in enumerate(owners):
            stacked[j, : per[r][0].shape[1]] = per[r][0][k]
        mc = _label_only_compendium(stacked, [f"{r}:B{k}" for r, k in owners])
        with _mc_compute(use_gpu, device_id, L_g):
            _assign(mc, reference, min_score, max_submotifs, label_unsigned)
        got = _read_matches(mc.metadata, _n_rounds(mc.metadata), min_score)
        match_cols = [c for c in mc.metadata.columns if c.startswith("match_")]
        for j, (r, k) in enumerate(owners):
            found[(r, k)] = (tuple(g[j] for g in got),
                             {c: mc.metadata[c].iloc[j] for c in match_cols})
    out = []
    for r, (motifs, live) in enumerate(per):
        M = motifs.shape[0]
        # rounds written by this region's call (all its basis vectors share one)
        S_all = (len(found[(r, int(live[0]))][0][0]) if live.size
                 else 1 if greedy else int(max_submotifs))
        names, scores, align_h, align_rc = _unmatched(M, S_all)
        for k in live:
            (nm, sc, ah, ar), _ = found[(r, int(k))]
            names[k], scores[k], align_h[k], align_rc[k] = nm, sc, ah, ar
        S = _rounds_used(names) if greedy else S_all
        names, scores, align_h, align_rc = (a[:, :S] for a in (names, scores, align_h, align_rc))
        cols: dict[str, list[Any]] = {}
        for k in live:
            for c, v in found[(r, int(k))][1].items():
                if _round_of(c) < S:
                    cols.setdefault(c, []).append(v)
        mc_r = None
        if keep_compendium and live.size:
            mc_r = build_basis_compendium(np.transpose(motifs[live], (0, 2, 1)),
                                          names=[f"B{k}" for k in live])
            for c, vals in cols.items():
                mc_r.metadata[c] = vals
        out.append(_make_annotation(names, scores, align_h, align_rc, reference, min_score,
                                    max_submotifs, label_unsigned, srcs[r], mc_r))
    return out


def save_basis_compendium(annotation: BasisAnnotation, path: str) -> str | None:
    """Write the basis MotifCompendium (with its match columns) to ``path``.

    The object can be reopened with ``MotifCompendium.load`` -- e.g. to draw
    logos or an HTML motif collection of the basis vectors.  A ``label`` column
    holds the final per-basis label (``""`` when unmatched).
    """
    mc = annotation.compendium
    if mc is None:
        return None
    mc.metadata["label"] = [annotation.labels[int(str(n)[1:])] for n in mc.metadata["name"]]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with _mc_quiet(), warnings.catch_warnings():
        # pandas warns that object columns are pickled into the HDF5 store
        warnings.simplefilter("ignore")
        mc.save(path)
    return path
