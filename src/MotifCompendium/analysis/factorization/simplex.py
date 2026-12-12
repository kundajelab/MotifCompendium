"""Projections and reference points for the probability simplex.

The factorization model in :mod:`MotifCompendium.analysis.factorization.factorization` constrains every row
of the weight matrix ``A`` to the probability simplex

    Delta_M = {a in R^M : a_k >= 0, sum_k a_k = 1}

so the two primitives needed throughout are (i) a fast batched Euclidean
projection onto ``Delta_M`` and (ii) enumeration of the "corner / edge / face"
reference points used for membership assignment.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

__all__ = [
    "project_to_simplex",
    "simplex_subset_references",
    "subset_labels",
]


def project_to_simplex(V: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Euclidean projection of each row of ``V`` onto the probability simplex.

    Implements the exact sort-based algorithm of Duchi et al. (2008): for a row
    ``v`` the projection is ``max(v - theta, 0)`` where ``theta`` is the unique
    value making the entries sum to one.  Fully vectorised over rows, and over
    any leading batch dimensions; works on NumPy and CuPy arrays alike.

    Parameters
    ----------
    V : ndarray, shape (..., m)
        Rows to project (the last axis).  A 1-D input of shape ``(m,)`` is one
        row.
    out : ndarray, optional
        Optional output buffer with the same shape/dtype as ``V``.

    Returns
    -------
    ndarray
        Projection of ``V``, same shape as the input.
    """
    from .backend import array_module

    xp = array_module(V)
    V = xp.asarray(V)
    if V.ndim == 0:
        raise ValueError("expected at least a 1-D array")
    m = V.shape[-1]
    if m == 0:
        raise ValueError("cannot project onto a 0-dimensional simplex")
    if m == 1:
        return xp.ones(V.shape, dtype=V.dtype)

    # Shift-invariant: subtracting max when |max| is large prevents float
    # cancellation in (cumsum - 1) without losing mantissa precision on small
    # near-simplex entries when |max| <= 2.
    vmax = xp.max(V, axis=-1, keepdims=True)
    zero = xp.asarray(0.0, dtype=V.dtype)
    two = xp.asarray(2.0, dtype=V.dtype)
    shift = xp.where(xp.abs(vmax) > two, vmax, zero)
    V_shift = V - shift
    U = -xp.sort(-V_shift, axis=-1)  # descending sort
    one = xp.asarray(1.0, dtype=V_shift.dtype)
    cssv = xp.cumsum(U, axis=-1) - one
    ind = xp.arange(1, m + 1, dtype=V_shift.dtype)
    cond = U - cssv / ind > zero
    # rho = index (1-based) of the last True; cond[..., 0] is always True
    # because U[..., 0] - (U[..., 0] - 1) = 1 > 0.
    rho = m - xp.argmax(cond[..., ::-1], axis=-1)
    theta = (
        xp.take_along_axis(cssv, (rho - 1)[..., None], axis=-1)[..., 0]
        / rho.astype(V_shift.dtype)
    )
    res = xp.maximum(V_shift - theta[..., None], zero, out=out)
    # Guard against tiny numerical drift in the sum-to-one constraint.
    res /= res.sum(axis=-1, keepdims=True)
    return res


def simplex_subset_references(M: int) -> np.ndarray:
    """Uniform-mixture reference weights, one per non-empty subset of the basis.

    For every non-empty subset ``S`` of ``{0, ..., M-1}`` the reference weight
    vector puts mass ``1/|S|`` on each member of ``S`` and zero elsewhere.  These
    are the barycentres of the vertices, edges, faces, ... of ``Delta_M``, so for
    ``M = 3`` the references are

        (1,0,0), (0,1,0), (0,0,1),
        (.5,.5,0), (.5,0,.5), (0,.5,.5),
        (1/3,1/3,1/3)

    Returns
    -------
    ndarray, shape (2**M - 1, M)
        Reference weights, ordered by increasing subset size and then
        lexicographically within a size.  Every row sums to one.
    """
    if M < 1:
        raise ValueError("M must be >= 1")
    rows = []
    for size in range(1, M + 1):
        for subset in combinations(range(M), size):
            row = np.zeros(M, dtype=np.float64)
            row[list(subset)] = 1.0 / size
            rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def subset_labels(M: int, prefix: str = "B") -> list[str]:
    """Human-readable labels aligned with :func:`simplex_subset_references`."""
    if M < 1:
        raise ValueError("M must be >= 1")
    labels = []
    for size in range(1, M + 1):
        for subset in combinations(range(M), size):
            labels.append("+".join(f"{prefix}{k}" for k in subset))
    return labels
