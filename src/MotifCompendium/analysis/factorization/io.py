"""Reading the per-cCRE SHAP HDF5 files and writing model outputs.

Input layout (one file per cCRE, ``format_version = 1``)::

    /                                  attrs: ccre_id, chrom, core_start,
    |                                         core_end, core_width, channels,
    |                                         region_label, array_name, scope, ...
    |-- profile_raw_shap/
    |     |-- experiments   (N_profile,)            variable-length strings
    |     +-- shap_scores   (N_profile, 4, core_width)   float32
    +-- counts_raw_shap/
          |-- experiments   (N_counts,)
          +-- shap_scores   (N_counts, 4, core_width)

``profile_raw_shap`` and ``counts_raw_shap`` are modelled separately.

Stacked layout (many cCREs in one file, ``format = "ss_nmf_stacked"``), i.e. the
``(R, N, 4, L)`` input, zero-padded to the largest ``N`` and ``L``::

    /                       attrs: format, format_version (+ shared attrs)
    |-- ccre_id, chrom      (R,) strings
    |-- core_start, core_end, core_width   (R,) ints
    +-- <head>/
          |-- shap_scores    (R, N_max, 4, L_max)  float32
          |-- n_experiments  (R,)                  real rows per cCRE
          +-- experiments    (R, N_max)            strings ("" in the padding)

``n_experiments`` and ``core_width`` may be omitted when every cCRE fills the
whole array.  :func:`write_stacked` builds one from per-cCRE files; regions are
read back one at a time with ``read_shap(path, head, index=r)``.

A *model address* is a path to a ``<ccre>.model.h5`` bundle, or
``results.h5::<head>/<ccre>`` for a bundle stored as a group of a combined
results file (``run --combined-output``).
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import h5py
import numpy as np

__all__ = [
    "HEADS",
    "ModelBundle",
    "ShapData",
    "read_model_h5",
    "write_annotation_h5",
    "resolve_head",
    "discover_h5",
    "read_shap",
    "apply_row_scaling",
    "ROW_SCALINGS",
    "write_results_h5",
    "write_json",
    "write_csv",
    "STACKED_FORMAT",
    "is_stacked",
    "stacked_size",
    "write_stacked",
    "split_address",
    "model_addresses",
]

STACKED_FORMAT = "ss_nmf_stacked"

HEADS = ("profile_raw_shap", "counts_raw_shap")
_HEAD_ALIASES = {
    "profile": "profile_raw_shap",
    "profile_raw_shap": "profile_raw_shap",
    "counts": "counts_raw_shap",
    "counts_raw_shap": "counts_raw_shap",
}
ROW_SCALINGS = ("none", "l2", "l1", "max_abs", "global_rms")


def resolve_head(name: str) -> str:
    """Accept ``profile``/``counts`` shorthands for the HDF5 head names."""
    key = str(name).strip().lower()
    if key not in _HEAD_ALIASES:
        raise ValueError(
            f"unknown head {name!r}; expected one of {HEADS} (or profile/counts)"
        )
    return _HEAD_ALIASES[key]


@dataclass
class ShapData:
    """SHAP attributions for one cCRE and one head (profile or counts)."""

    X: np.ndarray  # (N, 4, L) float64
    experiments: np.ndarray  # (N,) str
    head: str
    ccre_id: str
    attrs: dict[str, Any] = field(default_factory=dict)
    path: str = ""

    @property
    def n_examples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.X.shape[1])

    @property
    def length(self) -> int:
        return int(self.X.shape[2])

    def flatten(self) -> np.ndarray:
        """``(N, 4, L)`` -> ``(N, 4*L)`` in channel-major (C) order."""
        return np.ascontiguousarray(
            self.X.reshape(self.n_examples, -1), dtype=np.float64
        )

    def unflatten(self, F: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`flatten`, also valid for basis matrices ``(M, 4*L)``."""
        F = np.asarray(F)
        return F.reshape(F.shape[0], self.n_channels, self.length)


def _decode(values: Iterable[Any]) -> np.ndarray:
    out = []
    for v in values:
        if isinstance(v, bytes):
            out.append(v.decode("utf-8"))
        else:
            out.append(str(v))
    return np.asarray(out, dtype=object)


def _clean_attr(v: Any) -> Any:
    if isinstance(v, bytes):
        return v.decode("utf-8")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return [_clean_attr(x) for x in v.tolist()]
    return v


def discover_h5(paths: Sequence[str]) -> list[str]:
    """Expand directories and globs into a sorted list of ``.h5`` files."""
    found: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            found.extend(sorted(glob.glob(os.path.join(p, "*.h5"))))
        elif any(ch in p for ch in "*?["):
            found.extend(sorted(glob.glob(p)))
        elif os.path.isfile(p):
            found.append(p)
        else:
            raise FileNotFoundError(p)
    # de-duplicate, keep order
    seen: set[str] = set()
    out = []
    for f in found:
        rp = os.path.realpath(f)
        if rp not in seen:
            seen.add(rp)
            out.append(f)
    if not out:
        raise FileNotFoundError(f"no .h5 files found under {list(paths)}")
    return out


def is_stacked(path: str) -> bool:
    """True for a stacked ``(R, N, 4, L)`` input file."""
    try:
        with h5py.File(path, "r") as f:
            return _clean_attr(f.attrs.get("format", "")) == STACKED_FORMAT
    except OSError:
        return False


def stacked_size(path: str) -> int:
    """Number of cCREs ``R`` in a stacked file."""
    with h5py.File(path, "r") as f:
        return int(f["ccre_id"].shape[0])


def read_shap(path: str, head: str, index: int | None = None) -> ShapData:
    """Load one ``(N, 4, L)`` attribution array plus its metadata.

    For a stacked file, ``index`` picks the cCRE (padding is cut off using
    ``n_experiments`` / ``core_width``).
    """
    head = resolve_head(head)
    if index is not None or is_stacked(path):
        if index is None:
            raise ValueError(f"{path} is a stacked file: pass the cCRE index")
        return _read_stacked(path, head, int(index))
    with h5py.File(path, "r") as f:
        if head not in f:
            raise KeyError(f"{path} has no head {head!r} (found: {list(f.keys())})")
        g = f[head]
        X = np.asarray(g["shap_scores"][:], dtype=np.float64)
        exps = _decode(g["experiments"][:])
        attrs = {k: _clean_attr(v) for k, v in f.attrs.items()}
        attrs.update({f"{head}/{k}": _clean_attr(v) for k, v in g.attrs.items()})
        ccre = str(attrs.get("ccre_id", os.path.splitext(os.path.basename(path))[0]))
    if X.ndim != 3:
        raise ValueError(f"{path}:{head}/shap_scores must be 3-D, got {X.shape}")
    if X.shape[0] != exps.shape[0]:
        raise ValueError(
            f"{path}:{head} has {X.shape[0]} score rows but {exps.shape[0]} experiments"
        )
    # absolute, so a model bundle written from any working directory can still
    # point a downstream tool (e.g. the dynseq viewer) back at its input
    return ShapData(
        X=X,
        experiments=exps,
        head=head,
        ccre_id=ccre,
        attrs=attrs,
        path=os.path.abspath(path),
    )


_STACKED_ROOT = ("ccre_id", "chrom", "core_start", "core_end", "core_width")


def _read_stacked(path: str, head: str, r: int) -> ShapData:
    with h5py.File(path, "r") as f:
        if head not in f:
            raise KeyError(f"{path} has no head {head!r} (found: {list(f.keys())})")
        g = f[head]
        ds = g["shap_scores"]
        if ds.ndim != 4 or ds.shape[2] != 4:
            raise ValueError(
                f"{path}:{head}/shap_scores must be (R, N, 4, L), got {ds.shape}"
            )
        R = ds.shape[0]
        if not 0 <= r < R:
            raise IndexError(f"cCRE index {r} out of range for {path} (R = {R})")
        n = int(g["n_experiments"][r]) if "n_experiments" in g else ds.shape[1]
        L = int(f["core_width"][r]) if "core_width" in f else ds.shape[3]
        if L <= 0:
            L = ds.shape[3]
        X = np.asarray(ds[r, :n, :, :L], dtype=np.float64)
        exps = (
            _decode(g["experiments"][r, :n])
            if "experiments" in g
            else np.asarray([f"exp{i}" for i in range(n)], dtype=object)
        )
        attrs = {
            k: _clean_attr(v)
            for k, v in f.attrs.items()
            if k not in ("format", "format_version")
        }
        for k in _STACKED_ROOT:
            if k in f:
                v = f[k][r]
                attrs[k] = v.decode() if isinstance(v, bytes) else _clean_attr(v)
        attrs.update({f"{head}/{k}": _clean_attr(v) for k, v in g.attrs.items()})
    attrs.setdefault("core_width", L)
    ccre = str(attrs.get("ccre_id", f"region{r}"))
    attrs["source_index"] = r
    return ShapData(
        X=X,
        experiments=exps,
        head=head,
        ccre_id=ccre,
        attrs=attrs,
        path=os.path.abspath(path),
    )


def write_stacked(
    out_path: str,
    inputs: Sequence[str],
    heads: Sequence[str] = None,
    compression: str | None = "gzip",
) -> int:
    """Stack per-cCRE files into one ``(R, N, 4, L)`` file; returns ``R``."""
    files = discover_h5(list(inputs))
    heads = [resolve_head(h) for h in (heads or HEADS)]
    meta: dict[str, list[Any]] = {k: [] for k in _STACKED_ROOT}
    shapes: dict[str, list[tuple[int, int]]] = {h: [] for h in heads}
    for p in files:
        with h5py.File(p, "r") as f:
            a = {k: _clean_attr(v) for k, v in f.attrs.items()}
            meta["ccre_id"].append(
                str(a.get("ccre_id", os.path.splitext(os.path.basename(p))[0]))
            )
            for k in ("chrom", "core_start", "core_end"):
                meta[k].append(a.get(k, "" if k == "chrom" else -1))
            for h in heads:
                shapes[h].append(
                    tuple(f[h]["shap_scores"].shape[::2]) if h in f else (0, 0)
                )
            cw = a.get("core_width", -1)
            if cw is None or int(cw) <= 0:
                inferred = [shapes[h][-1][1] for h in heads if shapes[h][-1][1] > 0]
                cw = inferred[0] if inferred else -1
            meta["core_width"].append(int(cw))
    R = len(files)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with h5py.File(out_path, "w") as out:
        out.attrs["format"] = STACKED_FORMAT
        out.attrs["format_version"] = 1
        _str_dset(out, "ccre_id", meta["ccre_id"])
        _str_dset(out, "chrom", meta["chrom"])
        for k in ("core_start", "core_end", "core_width"):
            out.create_dataset(k, data=np.asarray(meta[k], dtype=np.int64))
        for h in heads:
            n_max = max((n for n, _ in shapes[h]), default=0)
            l_max = max((l for _, l in shapes[h]), default=0)
            if n_max == 0 or l_max == 0:
                continue
            g = out.create_group(h)
            ds = g.create_dataset(
                "shap_scores",
                shape=(R, n_max, 4, l_max),
                dtype=np.float32,
                chunks=(1, max(n_max, 1), 4, max(l_max, 1)),
                compression=compression,
            )
            ex = g.create_dataset(
                "experiments", shape=(R, n_max), dtype=h5py.special_dtype(vlen=str)
            )
            n_exp = np.zeros(R, dtype=np.int64)
            for r, p in enumerate(files):
                with h5py.File(p, "r") as f:
                    if h not in f:
                        continue
                    X = f[h]["shap_scores"][:]
                    n_exp[r] = X.shape[0]
                    block = np.zeros((n_max, 4, l_max), dtype=np.float32)
                    block[: X.shape[0], :, : X.shape[2]] = X
                    ds[r] = block
                    names = [str(v) for v in _decode(f[h]["experiments"][:])]
                    ex[r] = names + [""] * (n_max - len(names))
            g.create_dataset("n_experiments", data=n_exp)
    return R


def apply_row_scaling(
    X: np.ndarray, method: str = "l2"
) -> tuple[np.ndarray, np.ndarray]:
    """Rescale rows before fitting; returns ``(X_scaled, scales)``.

    Why this matters: the weights are constrained to sum to one, so a convex
    combination of a *fixed* basis cannot follow large per-example magnitude
    differences -- in this data the per-experiment attribution norms span ~2
    orders of magnitude.  Without row scaling, basis vectors get spent encoding
    magnitude rather than shape.  ``X_scaled[i] = X[i] / scales[i]``, so the
    original units are recovered by multiplying back by ``scales``.

    Methods
    -------
    ``none``        no scaling (fit the raw magnitudes; ``scales = 1``)
    ``l2``          unit L2 norm per row (default; shape-only comparison)
    ``l1``          unit L1 norm per row
    ``max_abs``     unit max-|value| per row
    ``global_rms``  single global factor (root-mean-square of all entries); keeps
                    relative magnitudes between rows, only fixes the units
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    N = X.shape[0]
    if method == "none":
        return X.copy(), np.ones(N)
    if method == "global_rms":
        rms = float(np.sqrt(np.mean(X * X))) if X.size else 1.0
        rms = rms if rms > 0 else 1.0
        return X / rms, np.full(N, rms)
    if method == "l2":
        s = np.linalg.norm(X, axis=1)
    elif method == "l1":
        s = np.abs(X).sum(axis=1)
    elif method == "max_abs":
        s = np.abs(X).max(axis=1)
    else:
        raise ValueError(f"row_scaling must be one of {ROW_SCALINGS}, got {method!r}")
    s = np.where(s > 0, s, 1.0)
    return X / s[:, None], s


# --------------------------------------------------------------------------- #
# writers
# --------------------------------------------------------------------------- #
def _str_dset(g: h5py.Group, name: str, values: Iterable[Any]) -> None:
    data = np.asarray([str(v) for v in values], dtype=object)
    g.create_dataset(name, data=data, dtype=h5py.special_dtype(vlen=str))


def write_results_h5(
    path: str, payload: dict[str, Any], group: str | None = None
) -> None:
    """Write one result bundle.

    ``payload`` keys: ``arrays`` (name -> ndarray), ``strings`` (name -> list of
    str), ``attrs`` (name -> scalar/str) and optional ``heads`` (nested dicts
    with the same shape).  With ``group`` the bundle is added as that group of
    a (combined) file opened for appending.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if group is None:
        with h5py.File(path, "w") as f:
            _write_payload(f, payload)
        return
    with h5py.File(path, "a") as f:
        if group in f:
            del f[group]
        _write_payload(f.create_group(group), payload)


def _write_payload(g: h5py.Group, payload: dict[str, Any]) -> None:
    for name, arr in payload.get("arrays", {}).items():
        g.create_dataset(
            name, data=np.asarray(arr), compression="gzip", compression_opts=4
        )
    for name, values in payload.get("strings", {}).items():
        _str_dset(g, name, values)
    for name, value in payload.get("attrs", {}).items():
        g.attrs[name] = value if value is not None else "null"
    for name, sub in payload.get("subgroups", {}).items():
        _write_payload(g.create_group(name), sub)


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)

    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=default)


def write_csv(
    path: str, rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None
) -> None:
    import csv

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        with open(path, "w") as fh:
            fh.write("" if columns is None else ",".join(columns) + "\n")
        return
    # every key of every row, first seen first: rows can differ (a greedy
    # basis annotation has one set of match columns per round it needed)
    cols = (
        list(columns)
        if columns is not None
        else list(dict.fromkeys(k for r in rows for k in r))
    )
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in cols})


# --------------------------------------------------------------------------- #
# reading back a fitted bundle
# --------------------------------------------------------------------------- #
def split_address(address: str) -> tuple[str, str | None]:
    """``"results.h5::head/ccre"`` -> ``("results.h5", "head/ccre")``."""
    path, sep, group = str(address).partition("::")
    return path, (group or None) if sep else None


def model_addresses(path: str) -> list[str]:
    """Every bundle in a combined results file, as ``path::head/ccre``."""
    out = []
    with h5py.File(path, "r") as f:
        for head in f:
            if not isinstance(f[head], h5py.Group):
                continue
            for ccre in f[head]:
                if isinstance(f[head][ccre], h5py.Group) and "weights" in f[head][ccre]:
                    out.append(f"{path}::{head}/{ccre}")
    return out


@dataclass
class ModelBundle:
    """A ``<ccre>.model.h5`` written by :func:`MotifCompendium.analysis.factorization.pipeline.save_run`."""

    path: str
    ccre_id: str
    head: str
    weights: np.ndarray  # (N, M)
    basis: np.ndarray  # (M, 4, L)
    row_scales: np.ndarray  # (N,)
    experiments: np.ndarray  # (N,) str
    memberships: dict[str, dict[str, Any]]  # space -> labels/label_names/...
    attrs: dict[str, Any] = field(default_factory=dict)
    #: per-basis motif labels from `MotifCompendium.analysis.factorization.annotation` ("" = unmatched); None
    #: when the bundle was never annotated
    basis_labels: list[str] | None = None
    annotation: dict[str, Any] | None = None

    @property
    def n_examples(self) -> int:
        return int(self.weights.shape[0])

    @property
    def n_components(self) -> int:
        return int(self.weights.shape[1])

    def attr(self, name: str, default: Any = None) -> Any:
        """Look up an attribute, transparently trying the ``input/`` copies."""
        for key in (name, f"input/{name}"):
            if key in self.attrs:
                return self.attrs[key]
        return default

    @property
    def source_index(self) -> int | None:
        """Index of the cCRE in a stacked source file (None for per-cCRE files)."""
        v = self.attr("source_index")
        return None if v is None or v == "null" else int(v)

    def region(self) -> tuple[str, int, int]:
        """``(chrom, start, end)`` of the modelled window, 0-based half-open."""
        chrom = self.attr("chrom")
        start = self.attr("core_start")
        end = self.attr("core_end")
        if chrom is None or start is None or end is None:
            raise KeyError(f"{self.path} has no chrom/core_start/core_end attributes")
        return str(chrom), int(start), int(end)

    def membership(self, space: str = "weights") -> dict[str, Any]:
        space = {"reconstruction": "uniform"}.get(space, space)  # the old name
        if space not in self.memberships:
            raise KeyError(
                f"no membership_{space} in {self.path} "
                f"(have: {sorted(self.memberships)})"
            )
        return self.memberships[space]

    def resolve_source_h5(self, override: str | None = None) -> str:
        """Locate the input SHAP file this model was fitted from.

        Tries ``override``, then the recorded ``source_h5`` as written, then the
        same basename next to the model file -- the recorded path may have been
        relative to a different working directory.
        """
        candidates = []
        if override:
            candidates.append(override)
        recorded = self.attrs.get("source_h5")
        if recorded:
            candidates.append(str(recorded))
            candidates.append(
                os.path.join(
                    os.path.dirname(os.path.abspath(self.path)),
                    os.path.basename(str(recorded)),
                )
            )
        for cand in candidates:
            if cand and os.path.isfile(cand):
                return cand
        raise FileNotFoundError(
            "could not find the input SHAP file for "
            f"{os.path.basename(self.path)} (tried: {candidates or ['<nothing>']}); "
            "pass it explicitly with --input"
        )


def read_model_h5(path: str) -> ModelBundle:
    """Load a fitted model bundle written by the pipeline (path or address)."""
    file_path, group = split_address(path)
    with h5py.File(file_path, "r") as root:
        f = root[group] if group else root
        attrs = {k: _clean_attr(v) for k, v in f.attrs.items()}
        weights = np.asarray(f["weights"][:], dtype=np.float64)
        basis = np.asarray(f["basis"][:], dtype=np.float64)
        row_scales = np.asarray(f["row_scales"][:], dtype=np.float64)
        experiments = _decode(f["experiments"][:])
        memberships: dict[str, dict[str, Any]] = {}
        for key in f:
            if not key.startswith("membership_"):
                continue
            g = f[key]
            space = key[len("membership_") :]
            # "uniform" was called "reconstruction" before 2026-10-15
            space = {"reconstruction": "uniform"}.get(space, space)
            memberships[space] = {
                "labels": np.asarray(g["labels"][:], dtype=np.int64),
                "label_names": _decode(g["label_names"][:]),
                "reference_names": [str(x) for x in _decode(g["reference_names"][:])],
                "references": np.asarray(g["references"][:], dtype=np.float64),
                "distance_to_assigned": np.asarray(
                    g["distance_to_assigned"][:], dtype=np.float64
                ),
                "attrs": {k: _clean_attr(v) for k, v in g.attrs.items()},
            }
        annotation = _read_annotation(f)
    return ModelBundle(
        path=str(path),
        ccre_id=str(attrs.get("ccre_id", os.path.basename(path).split(".")[0])),
        # "group" is the pre-rename spelling, kept so older bundles still load
        head=str(attrs.get("head", attrs.get("group", ""))),
        weights=weights,
        basis=basis,
        row_scales=row_scales,
        experiments=experiments,
        memberships=memberships,
        attrs=attrs,
        basis_labels=None if annotation is None else list(annotation["labels"]),
        annotation=annotation,
    )


def _read_annotation(f: h5py.File) -> dict[str, Any] | None:
    if "annotation" not in f:
        return None
    g = f["annotation"]
    attrs = {k: _clean_attr(v) for k, v in g.attrs.items()}
    labels = [str(x) for x in _decode(g["labels"][:])]
    S = int(attrs.get("n_submotif_slots", 1))
    names = _decode(g["match_names"][:]).reshape(len(labels), S)
    return {
        "labels": labels,
        "match_names": names,
        "match_scores": np.asarray(g["match_scores"][:], dtype=np.float64),
        "match_alignment_h": np.asarray(g["match_alignment_h"][:], dtype=np.int64),
        "match_alignment_rc": np.asarray(g["match_alignment_rc"][:]).astype(bool),
        "attrs": attrs,
    }


def write_annotation_h5(
    path: str, payload: dict[str, Any], basis_names: Sequence[str]
) -> None:
    """Add (or replace) the basis annotation of an existing model bundle."""
    file_path, group = split_address(path)
    with h5py.File(file_path, "a") as root:
        f = root[group] if group else root
        for key in ("annotation", "basis_labels", "basis_names"):
            if key in f:
                del f[key]
        _write_payload(f.create_group("annotation"), payload)
        _str_dset(f, "basis_labels", payload["strings"]["labels"])
        _str_dset(f, "basis_names", basis_names)
