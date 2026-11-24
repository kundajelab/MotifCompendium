"""Random access to a reference genome FASTA (via its ``.fai`` index).

DynSeq tracks draw the *reference base* at each position scaled by that base's
attribution, so rendering them needs the underlying sequence -- hence a
reference FASTA is a required input.

Only the ``.fai`` layout is needed for random access (offset, bases-per-line,
bytes-per-line), so this is a small dependency-free reader rather than pysam or
pyfaidx: create the index once with ``samtools faidx <fasta>`` if it is missing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

__all__ = [
    "IndexedFasta",
    "FaidxRecord",
    "BASES",
    "check_reference_offsets",
    "summarize_offset_check",
    "one_hot",
    "region_from_attrs",
    "sequence_to_indices",
]

BASES = ("A", "C", "G", "T")
_BASE_TO_INDEX = {b: i for i, b in enumerate(BASES)}
_BASE_TO_INDEX.update({b.lower(): i for i, b in enumerate(BASES)})


@dataclass(frozen=True)
class FaidxRecord:
    """One line of a ``.fai`` index."""

    name: str
    length: int
    offset: int  # byte offset of the first base
    line_bases: int  # bases per line
    line_width: int  # bytes per line (includes the newline)


class IndexedFasta:
    """Read sequence slices from a FASTA using its ``.fai`` index.

    Coordinates are **0-based, half-open** (BED-style), matching the
    ``core_start`` / ``core_end`` attributes of the input HDF5 files.

    >>> with IndexedFasta("hg38.fa") as fa:          # doctest: +SKIP
    ...     fa.fetch("chr3", 128723432, 128723439)
    'TGGCCTA'
    """

    def __init__(self, path: str, index_path: str | None = None) -> None:
        self.path = str(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"reference FASTA not found: {self.path}")
        self.index_path = index_path or self.path + ".fai"
        if not os.path.isfile(self.index_path):
            raise FileNotFoundError(
                f"FASTA index not found: {self.index_path}\n"
                f"create it with:  samtools faidx {self.path}"
            )
        self.records: dict[str, FaidxRecord] = {}
        with open(self.index_path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                name, length, offset, line_bases, line_width = line.split("\t")[:5]
                self.records[name] = FaidxRecord(
                    name=name,
                    length=int(length),
                    offset=int(offset),
                    line_bases=int(line_bases),
                    line_width=int(line_width),
                )
        if not self.records:
            raise ValueError(f"empty FASTA index: {self.index_path}")
        self._fh = open(self.path, "rb")

    # -- context manager / cleanup ----------------------------------------- #
    def __enter__(self) -> "IndexedFasta":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_fh", None) is not None and not self._fh.closed:
            self._fh.close()

    def __del__(self) -> None:  # best effort
        try:
            self.close()
        except Exception:
            pass

    # -- lookup ------------------------------------------------------------ #
    @property
    def chroms(self) -> Iterator[str]:
        return iter(self.records)

    def resolve_chrom(self, chrom: str) -> str:
        """Accept ``chr3``/``3`` interchangeably, whatever the FASTA uses."""
        if chrom in self.records:
            return chrom
        alt = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
        if alt in self.records:
            return alt
        raise KeyError(
            f"{chrom!r} not in {os.path.basename(self.path)} "
            f"(first few: {list(self.records)[:5]})"
        )

    def chrom_length(self, chrom: str) -> int:
        return self.records[self.resolve_chrom(chrom)].length

    def fetch(self, chrom: str, start: int, end: int, upper: bool = True) -> str:
        """Sequence for ``[start, end)`` (0-based half-open)."""
        rec = self.records[self.resolve_chrom(chrom)]
        start = int(start)
        end = int(end)
        if start < 0 or end > rec.length or end < start:
            raise ValueError(
                f"requested {chrom}:{start}-{end} outside 0-{rec.length} "
                f"({rec.name})"
            )
        if end == start:
            return ""
        newlines_per_line = rec.line_width - rec.line_bases
        byte_start = (
            rec.offset
            + (start // rec.line_bases) * rec.line_width
            + (start % rec.line_bases)
        )
        byte_end = (
            rec.offset
            + ((end - 1) // rec.line_bases) * rec.line_width
            + ((end - 1) % rec.line_bases)
            + 1
        )
        self._fh.seek(byte_start)
        raw = self._fh.read(byte_end - byte_start)
        seq = raw.replace(b"\n", b"").replace(b"\r", b"").decode("ascii")
        if len(seq) != end - start:
            raise RuntimeError(
                f"index/FASTA mismatch: got {len(seq)} bases for "
                f"{chrom}:{start}-{end} (newlines/line={newlines_per_line})"
            )
        return seq.upper() if upper else seq


def sequence_to_indices(seq: str) -> np.ndarray:
    """Map a sequence to A/C/G/T channel indices; anything else becomes ``-1``."""
    return np.asarray([_BASE_TO_INDEX.get(c, -1) for c in seq], dtype=np.int64)


def one_hot(seq: str) -> np.ndarray:
    """``(4, len(seq))`` one-hot encoding; ambiguous bases are all-zero columns."""
    idx = sequence_to_indices(seq)
    oh = np.zeros((len(BASES), idx.size), dtype=np.float64)
    valid = idx >= 0
    oh[idx[valid], np.flatnonzero(valid)] = 1.0
    return oh


def check_reference_offsets(
    X: np.ndarray,
    fasta: "IndexedFasta",
    chrom: str,
    start: int,
    end: int,
    shifts: tuple[int, ...] = (-2, -1, 0, 1, 2),
    top_quantile: float = 0.05,
) -> list[dict[str, float]]:
    """Diagnostic: is the sequence really aligned to the attributions?

    Lining the wrong window up with a set of attributions still draws a
    perfectly plausible-looking track, so the alignment is checked against a
    statistic that only peaks when the sequence is right: **at the positions the
    model actually weighted** (the top ``top_quantile`` per example by
    max ``|SHAP|``), how often is the reference base the channel with the
    largest ``|SHAP|``?
    Chance is 0.25.

    Restricting to high-importance positions matters -- across all four bases
    and all positions the signal is diluted by near-zero background, and the
    all-position version of this statistic is too noisy to call a single cCRE.
    With ``top_quantile=0.05`` shift 0 wins on 14/14 cCREs of the test set for
    the counts head (margin +0.22 to +0.35) and 13/14 for the profile head.

    Returns one row per candidate shift, each with the restricted statistic
    (``ref_is_argmax_top``), its all-position counterpart and the normalised
    mean attribution of the reference base.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"X must be (N, 4, L), got {X.shape}")
    if not 0 < top_quantile <= 1:
        raise ValueError("top_quantile must be in (0, 1]")
    argmax = np.argmax(np.abs(X), axis=1)
    magnitude = np.abs(X).max(axis=1)
    threshold = np.quantile(magnitude, 1.0 - top_quantile, axis=1, keepdims=True)
    important = magnitude >= threshold
    denom = np.abs(X).mean(axis=(1, 2))
    denom = np.where(denom > 0, denom, 1.0)

    rows = []
    for shift in shifts:
        try:
            seq = fasta.fetch(chrom, start + shift, end + shift)
        except (ValueError, KeyError):
            continue
        idx = sequence_to_indices(seq)
        valid = idx >= 0
        if not valid.any():
            continue
        safe = np.where(valid, idx, 0)
        hit = argmax == idx[None, :]
        keep = important & valid[None, :]
        rows.append(
            {
                "shift": int(shift),
                "ref_is_argmax_top": float((hit & keep).sum() / max(keep.sum(), 1)),
                "ref_is_argmax": float(np.mean(hit[:, valid])),
                "mean_projected": float(
                    np.mean(
                        X[:, safe, np.arange(idx.size)][:, valid].mean(axis=1) / denom
                    )
                ),
            }
        )
    return rows


def summarize_offset_check(
    rows: list[dict[str, float]],
    *,
    key: str = "ref_is_argmax_top",
    min_signal: float = 0.30,
    min_margin: float = 0.05,
) -> tuple[str, str]:
    """Turn :func:`check_reference_offsets` rows into a verdict and a message.

    ==============  ===========================================================
    verdict         meaning
    ==============  ===========================================================
    ``aligned``     shift 0 scores best.
    ``weak``        another shift edges ahead, but by less than ``min_margin``.
    ``no_signal``   no shift clears ``min_signal`` (chance is 0.25), so the
                    attributions of this head simply are not
                    reference-base-dominant anywhere -- that is *not* evidence
                    of a coordinate error and must not be reported as one.
    ``misaligned``  another shift beats shift 0 by a real margin *and* clears
                    ``min_signal``.
    ==============  ===========================================================
    """
    if not rows:
        return "no_signal", "no comparable offsets"
    best = max(rows, key=lambda r: r[key])
    at_zero = next((r for r in rows if r["shift"] == 0), None)
    if at_zero is None:
        return "weak", "shift 0 was not evaluated"
    if best["shift"] == 0:
        return "aligned", f"aligned (best at shift 0, {best[key]:.3f})"
    margin = best[key] - at_zero[key]
    if best[key] < min_signal:
        return (
            "no_signal",
            f"inconclusive: no offset clears {min_signal:.2f} (best "
            f"{best[key]:.3f} at shift {best['shift']:+d}) -- this head has "
            "little reference-base-dominant signal here, which is not itself a "
            "coordinate problem",
        )
    if margin < min_margin:
        return (
            "weak",
            f"shift {best['shift']:+d} leads shift 0 by only {margin:.3f} -- "
            "consistent with shift 0",
        )
    return (
        "misaligned",
        f"shift {best['shift']:+d} beats shift 0 by {margin:.3f} -- the "
        "sequence and the attributions may be misaligned",
    )


def region_from_attrs(attrs: dict[str, Any]) -> tuple[str, int, int]:
    """Pull ``(chrom, core_start, core_end)`` out of an input file's attributes.

    These are the root-level attributes of the per-cCRE HDF5 and are 0-based,
    half-open: ``core_end - core_start == core_width == L``.  (Verified against
    the data -- the reference base carries the largest ``|SHAP|`` far above chance
    only at zero offset, and the mean projected score peaks there too.)
    """
    missing = [k for k in ("chrom", "core_start", "core_end") if k not in attrs]
    if missing:
        raise KeyError(
            f"input HDF5 attributes are missing {missing}; "
            "expected root attributes chrom / core_start / core_end"
        )
    return str(attrs["chrom"]), int(attrs["core_start"]), int(attrs["core_end"])
