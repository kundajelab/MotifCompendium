"""Batched solver: many independent ss-NMF problems fitted at once, CPU or GPU.

Every kernel here takes arrays with leading batch dimensions, so one call
advances ``R`` regions x ``S`` restarts together; with no batch dimensions the
same kernels solve a single problem, and that is how the single-region API in
:mod:`MotifCompendium.analysis.factorization.factorization` / :mod:`MotifCompendium.analysis.factorization.model_selection` runs too.  The
array module is NumPy or CuPy (:mod:`MotifCompendium.analysis.factorization.backend`).

Layout inside :func:`fit_batch`::

    X       (R, 1, N, D)   data, shared by the S restarts of a region
    A       (R, S, N, M)   simplex weights
    B       (R, S, M, D)   basis
    sq      (R, 1)         ||X||_F^2 per region

Regions of different sizes are zero-padded to a common ``(N, D)``; this does not
change any region's solution:

* **padded positions (columns).**  Column ``j`` of the objective is
  ``||x_j - A b_j||^2`` with ``x_j = 0``; both B-steps return ``b_j = 0`` for a
  zero column (NNLS: the gradient there is ``A^T A b_j``, zero from a zero start;
  least squares: ``A^T A b_j = A^T x_j = 0``), so padded columns of ``B`` stay
  exactly zero, add nothing to the error, and leave ``||X||^2`` unchanged.  That
  needs the initial basis to be zero there too, so initialisation runs on each
  region's *unpadded* matrix (which also keeps its random draws identical).
* **padded experiments (rows).**  A zero row with simplex weights would pull the
  basis towards zero, so padded rows are held at ``A_i = 0`` (off the simplex) by
  a row mask applied after every projection; they then contribute nothing to
  ``A^T A``, ``A^T X``, ``X B^T`` or the error.

Every per-element decision of the sequential algorithm -- FISTA's adaptive
restarts, the monotone best-iterate guard, convergence, dead-component respawn,
warm starts across ``M``, the choice among restarts -- is reproduced per element
with masks, so a region fitted inside a batch takes the same path as one fitted
alone; results agree to rounding (BLAS sums padded and unpadded arrays in a
different order).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .backend import Backend, effective_tolerances, get_backend
from .simplex import project_to_simplex

__all__ = [
    "a_step",
    "b_step_nonneg",
    "b_step_lstsq",
    "expansion_error",
    "fit_batch",
    "fit_problems",
    "sweep_many",
    "plan_batches",
    "region_bytes",
]

_F64 = np.float64


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _sum2(x, xp):
    """Sum over the last two axes, accumulated in float64.

    On CuPy the cast comes first: ``sum(dtype=float64)`` of a float32 array
    sends CuPy 14 to a CUB reduction that fails to JIT-compile under CUDA 12.6.
    """
    if xp is not np and x.dtype != xp.float64:
        x = x.astype(xp.float64)
    return x.sum(axis=(-2, -1), dtype=xp.float64)


def _on_gpu(xp) -> bool:
    return xp is not np


#: on a GPU, check "everyone converged?" only every this many inner
#: iterations: each check is a device->host sync, and finished elements are
#: frozen by masks, so the extra iterations change nothing
GPU_SYNC_EVERY = 10


def _lam_max(G, xp):
    """Largest eigenvalue of each symmetric ``(..., M, M)`` matrix."""
    if G.shape[-1] == 1:
        return G[..., 0, 0].astype(xp.float64)
    return xp.linalg.eigvalsh(G)[..., -1].astype(xp.float64)


def _pinv_sym(G, xp):
    """Pseudo-inverse of symmetric PSD ``(..., M, M)`` matrices (batched).

    Same cut-off as ``lstsq(rcond=None)``: eigenvalues below
    ``M * eps * max(eigenvalue)`` are treated as zero, so a rank-deficient
    ``A^T A`` gives the minimum-norm solution.
    """
    w, V = xp.linalg.eigh(G)
    eps = np.finfo(np.dtype(G.dtype)).eps
    cut = G.shape[-1] * eps * xp.max(xp.abs(w), axis=-1, keepdims=True)
    inv = xp.where(w > cut, 1.0 / xp.where(w > cut, w, 1.0), 0.0)
    return (V * inv[..., None, :]) @ xp.swapaxes(V, -1, -2)


def _bcast(mask, ndim_extra):
    return mask.reshape(mask.shape + (1,) * ndim_extra)


# --------------------------------------------------------------------------- #
# A-step: simplex-constrained least squares, projected FISTA
# --------------------------------------------------------------------------- #
def a_step(
    Rm,
    G,
    sq,
    A0=None,
    rowmask=None,
    *,
    max_iter: int = 500,
    tol: float = 1e-9,
    monotone: bool = True,
    xp=np,
):
    """``min_A ||X - A B||^2`` with rows of ``A`` on the simplex, batched.

    ``Rm = X B^T`` ``(..., N, M)``, ``G = B B^T`` ``(..., M, M)``, ``sq = ||X||^2``
    ``(...)``.  ``rowmask`` ``(..., N, 1)`` (1 = real row, 0 = padding) keeps padded
    rows at zero.  Returns ``(A, objective, n_iter, converged)``, the last three
    with the batch shape.  Per element this is exactly the sequential FISTA with
    adaptive restart, including the monotone best-iterate guard.
    """
    M = Rm.shape[-1]
    if _on_gpu(xp) and Rm.ndim == 4 and 1 < M <= _gpu_max_m():
        return _a_step_fused(
            Rm, G, sq, A0, rowmask, max_iter=max_iter, tol=tol, monotone=monotone, xp=xp
        )
    batch = Rm.shape[:-2]
    dt = Rm.dtype
    sq = xp.asarray(sq, dtype=xp.float64)

    def masked(A):
        return A if rowmask is None else A * rowmask

    def obj(Am):
        return sq - 2.0 * _sum2(Am * Rm, xp) + _sum2((Am @ G) * Am, xp)

    if M == 1:
        A = masked(xp.ones(Rm.shape, dtype=dt))
        return (
            A,
            xp.maximum(obj(A), 0.0),
            xp.zeros(batch, dtype=xp.int64),
            xp.ones(batch, dtype=bool),
        )

    A = masked(
        xp.full(Rm.shape, 1.0 / M, dtype=dt) if A0 is None else project_to_simplex(A0)
    )
    lam = _lam_max(G, xp)
    bad = ~xp.isfinite(lam) | (lam <= 0)
    step = xp.where(bad, 0.0, 1.0 / xp.where(bad, 1.0, lam))
    st = _bcast(step, 2).astype(dt)

    f_cur = obj(A)
    f_best = f_cur.copy()
    A_best = A.copy()
    Y = A.copy()
    t = xp.ones(batch, dtype=xp.float64)
    n_iter = xp.zeros(batch, dtype=xp.int64)
    converged = xp.zeros(batch, dtype=bool)
    scale = xp.maximum(xp.abs(f_cur), 1e-30)
    active = ~bad

    gpu = _on_gpu(xp)
    for it in range(1, max_iter + 1):
        if (not gpu or it % GPU_SYNC_EVERY == 1) and not bool(active.any()):
            break
        A_new = masked(project_to_simplex(Y - st * (Y @ G - Rm)))
        f_new = obj(A_new)
        rs = f_new > f_cur  # adaptive restart: drop momentum
        if bool((rs & active).any()):
            A_alt = masked(project_to_simplex(A - st * (A @ G - Rm)))
            rs3 = _bcast(rs, 2)
            A_new = xp.where(rs3, A_alt, A_new)
            f_new = xp.where(rs, obj(A_alt), f_new)
        t_new = 0.5 * (1.0 + xp.sqrt(1.0 + 4.0 * t * t))
        coef = _bcast((t - 1.0) / t_new, 2).astype(dt)
        Y_next = xp.where(_bcast(rs, 2), A_new, A_new + coef * (A_new - A))
        t_next = xp.where(rs, 1.0, t_new)
        rel = (f_cur - f_new) / scale

        a3 = _bcast(active, 2)
        A = xp.where(a3, A_new, A)
        Y = xp.where(a3, Y_next, Y)
        t = xp.where(active, t_next, t)
        better = active & (f_new < f_best)
        A_best = xp.where(_bcast(better, 2), A_new, A_best)
        f_best = xp.where(better, f_new, f_best)
        f_cur = xp.where(active, f_new, f_cur)
        n_iter = xp.where(active, it, n_iter)
        conv = active & (rel >= 0.0) & (rel < tol)
        converged = converged | conv
        active = active & ~conv

    use_best = (~(f_cur < f_best)) if monotone else xp.zeros(batch, dtype=bool)
    A_out = xp.where(_bcast(use_best, 2), A_best, A)
    f_sel = xp.where(use_best, f_best, f_cur)
    f_out = xp.where(bad, xp.maximum(obj(A), 0.0), f_sel)
    return A_out, f_out, n_iter, converged | bad


def _gpu_max_m() -> int:
    from .gpu_kernels import MAX_M

    return MAX_M


def _a_step_fused(Rm, G, sq, A0, rowmask, *, max_iter, tol, monotone, xp):
    """:func:`a_step` on the GPU: one thread block per element runs the whole
    FISTA loop (:func:`MotifCompendium.analysis.factorization.gpu_kernels.astep_loop`); same per-element logic.
    """
    from .gpu_kernels import astep_loop, proj_step

    R_, S_, N, M = Rm.shape
    E = R_ * S_
    dt = Rm.dtype
    Rf = xp.ascontiguousarray(Rm).reshape(E, N, M)
    Gf = xp.ascontiguousarray(xp.broadcast_to(G, (R_, S_, M, M))).reshape(E, M, M)
    mask = None if rowmask is None else rowmask.reshape(R_, N)
    sqf = xp.ascontiguousarray(
        xp.broadcast_to(xp.asarray(sq, dtype=xp.float64), (R_, S_))
    ).reshape(E)
    start = (
        xp.full((E, N, M), 1.0 / M, dtype=dt)
        if A0 is None
        else xp.ascontiguousarray(A0, dtype=dt).reshape(E, N, M)
    )
    A, _ = proj_step(
        start, Gf, Rf, xp.zeros(E, dtype=xp.float64), mask, S_, do_step=False
    )
    lam = _lam_max(Gf, xp)
    bad = ~xp.isfinite(lam) | (lam <= 0)
    step = xp.where(bad, 0.0, 1.0 / xp.where(bad, 1.0, lam))
    A, f, n_iter, conv = astep_loop(
        A,
        Rf,
        Gf,
        sqf,
        step,
        bad,
        mask,
        S_,
        max_iter=max_iter,
        tol=tol,
        monotone=monotone,
    )
    shape = (R_, S_)
    return (
        A.reshape(R_, S_, N, M),
        f.reshape(shape),
        n_iter.reshape(shape),
        conv.reshape(shape),
    )


def _b_step_nonneg_fused(G, C, B, *, scale, max_iter, tol, xp):
    """:func:`b_step_nonneg` on the GPU: one block per element runs the whole
    NNLS FISTA loop (:func:`MotifCompendium.analysis.factorization.gpu_kernels.nnls_loop`).
    """
    from .gpu_kernels import nnls_loop

    R_, S_, M, D = C.shape
    E = R_ * S_
    Gf = xp.ascontiguousarray(G).reshape(E, M, M)
    Cf = xp.ascontiguousarray(C).reshape(E, M, D)
    scf = xp.ascontiguousarray(scale, dtype=xp.float64).reshape(E)
    lam = _lam_max(Gf, xp)
    bad = ~xp.isfinite(lam) | (lam <= 0)
    half_step = xp.where(bad, 0.0, 1.0 / xp.where(bad, 1.0, lam)) * 0.5
    B = nnls_loop(
        xp.ascontiguousarray(B).reshape(E, M, D),
        Gf,
        Cf,
        half_step,
        bad,
        scale=scf,
        max_iter=max_iter,
        tol=tol,
    )
    return B.reshape(R_, S_, M, D)


# --------------------------------------------------------------------------- #
# B-steps
# --------------------------------------------------------------------------- #
def b_step_nonneg(
    A,
    X,
    B0=None,
    *,
    ridge: float = 0.0,
    sq=None,
    max_iter: int = 500,
    tol: float = 1e-11,
    xp=np,
):
    """``min_B ||X - A B||^2`` s.t. ``B >= 0``, batched projected FISTA.

    ``A`` ``(..., N, M)``, ``X`` ``(..., N, D)`` (broadcast against ``A``'s batch
    dims), ``B0`` ``(..., M, D)``; without ``B0`` the start is the clipped
    least-squares solution.  Per element this is the sequential solver exactly.
    """
    At = xp.swapaxes(A, -1, -2)
    G = At @ A
    C = At @ X
    if ridge > 0:
        M = G.shape[-1]
        tr = xp.trace(G, axis1=-2, axis2=-1)
        G = G + _bcast(ridge * tr / max(M, 1), 2) * xp.eye(M, dtype=G.dtype)
    batch = G.shape[:-2]
    dt = C.dtype
    sq_arr = _sum2(X * X, xp) if sq is None else xp.asarray(sq, dtype=xp.float64)
    scale = xp.maximum(xp.broadcast_to(sq_arr, batch), 1e-30)
    B = xp.maximum(B0 if B0 is not None else _pinv_sym(G, xp) @ C, 0.0).astype(dt)
    B = xp.broadcast_to(B, C.shape).copy() if B.shape != C.shape else B
    if _on_gpu(xp) and C.ndim == 4 and G.shape[-1] <= _gpu_max_m():
        return _b_step_nonneg_fused(
            G, C, B, scale=scale, max_iter=max_iter, tol=tol, xp=xp
        )
    lam = _lam_max(G, xp)
    bad = ~xp.isfinite(lam) | (lam <= 0)
    half_step = _bcast(
        xp.where(bad, 0.0, 1.0 / xp.where(bad, 1.0, lam)) * 0.5, 2
    ).astype(dt)

    def f(Bm):
        return _sum2((G @ Bm) * Bm, xp) - 2.0 * _sum2(C * Bm, xp)

    f_cur = f(B)
    Y = B.copy()
    t = xp.ones(batch, dtype=xp.float64)
    active = ~bad
    gpu = _on_gpu(xp)
    for it in range(max_iter):
        if (not gpu or it % GPU_SYNC_EVERY == 0) and not bool(active.any()):
            break
        B_new = xp.maximum(Y - half_step * (2.0 * (G @ Y - C)), 0.0)
        f_new = f(B_new)
        rs = f_new > f_cur
        if bool((rs & active).any()):
            B_alt = xp.maximum(B - half_step * (2.0 * (G @ B - C)), 0.0)
            B_new = xp.where(_bcast(rs, 2), B_alt, B_new)
            f_new = xp.where(rs, f(B_alt), f_new)
        t_new = 0.5 * (1.0 + xp.sqrt(1.0 + 4.0 * t * t))
        coef = _bcast((t - 1.0) / t_new, 2).astype(dt)
        Y_next = xp.where(_bcast(rs, 2), B_new, B_new + coef * (B_new - B))
        t_next = xp.where(rs, 1.0, t_new)
        rel = (f_cur - f_new) / scale
        a3 = _bcast(active, 2)
        B = xp.where(a3, B_new, B)
        Y = xp.where(a3, Y_next, Y)
        t = xp.where(active, t_next, t)
        f_cur = xp.where(active, f_new, f_cur)
        active = active & ~((rel >= 0.0) & (rel < tol))
    B = xp.maximum(B, 0.0)
    return xp.where(_bcast(bad, 2), 0.0, B)


def b_step_lstsq(A, X, ridge: float = 0.0, *, xp=np):
    """Unconstrained B-step ``B = pinv(A^T A) A^T X`` (optionally ridge-damped).

    Returns ``(B, A^T X)``.
    """
    At = xp.swapaxes(A, -1, -2)
    AtA = At @ A
    AtX = At @ X
    if ridge > 0:
        M = AtA.shape[-1]
        tr = xp.trace(AtA, axis1=-2, axis2=-1)
        AtA = AtA + _bcast(ridge * tr / max(M, 1), 2) * xp.eye(M, dtype=AtA.dtype)
    return _pinv_sym(AtA, xp) @ AtX, AtX


def expansion_error(A, B, X, sq, *, xp=np):
    """``||X - A B||^2`` by the ``O(N M^2)`` expansion; also returns ``X B^T``, ``B B^T``."""
    Bt = xp.swapaxes(B, -1, -2)
    Rm = X @ Bt
    G = B @ Bt
    err = (
        xp.asarray(sq, dtype=xp.float64)
        - 2.0 * _sum2(A * Rm, xp)
        + _sum2((A @ G) * A, xp)
    )
    return xp.maximum(err, 0.0), Rm, G


# --------------------------------------------------------------------------- #
# dead-component respawn
# --------------------------------------------------------------------------- #
def _respawn(X, A, B, rowmask, n_valid, eligible, xp, min_mass: float = 1e-8):
    """Move zero-weight basis vectors onto the worst-fit rows (per element).

    ``X`` ``(R, 1, N, D)``, ``A`` ``(R, S, N, M)``, ``B`` ``(R, S, M, D)``,
    ``rowmask`` ``(R, 1, N, 1)`` or None, ``n_valid`` ``(R, 1)``,
    ``eligible`` ``(R, S)``.  Returns ``(A, B, changed)``.
    """
    R, S, N, M = A.shape
    mass = A.sum(axis=-2)  # (R, S, M)
    thresh = min_mass * xp.maximum(n_valid, 1).astype(xp.float64)
    dead = mass <= thresh[..., None]
    n_dead = dead.sum(axis=-1)
    doit = eligible & (n_dead > 0) & (n_dead < M)
    if not bool(doit.any()):
        return A, B, doit
    # literal residual row errors, one restart at a time to bound memory
    X0 = X[:, 0]
    row_err = xp.stack(
        [
            xp.einsum("rnd,rnd->rn", X0 - A[:, s] @ B[:, s], X0 - A[:, s] @ B[:, s])
            for s in range(S)
        ],
        axis=1,
    )  # (R, S, N)
    if rowmask is not None:
        row_err = xp.where(rowmask[..., 0] > 0, row_err, -xp.inf)
    order = xp.argsort(-row_err, axis=-1)  # worst first
    rank = xp.cumsum(dead, axis=-1) - 1  # rank among dead
    A = A.copy()
    B = B.copy()
    r_idx = xp.arange(R)[:, None]
    rows = xp.arange(N)
    eye = xp.eye(M, dtype=A.dtype)
    for k in range(M):
        sel = doit & dead[..., k] & (rank[..., k] < n_valid)
        if not bool(sel.any()):
            continue
        i_k = xp.take_along_axis(
            order, xp.maximum(rank[..., k], 0)[..., None], axis=-1
        )[..., 0]
        x_row = X0[r_idx, i_k]  # (R, S, D), exact gather
        B[:, :, k, :] = xp.where(sel[..., None], x_row, B[:, :, k, :])
        hit = sel[..., None] & (rows == i_k[..., None])  # (R, S, N)
        A = xp.where(hit[..., None], eye[k], A)
    return A, B, doit


# --------------------------------------------------------------------------- #
# outer loop for a fixed M
# --------------------------------------------------------------------------- #
def fit_batch(
    X,
    B0,
    *,
    sq,
    rowmask=None,
    n_valid=None,
    max_iter: int = 300,
    tol: float = 1e-8,
    inner_max_iter: int = 300,
    inner_tol: float = 1e-10,
    nnls_tol: float = 1e-11,
    reinit_unused: bool = True,
    nonneg_basis: bool = True,
    ridge: float = 0.0,
    compact_every: int = 10,
    compact_frac: float = 0.5,
    xp=np,
) -> dict[str, Any]:
    """Block-coordinate descent for ``R`` regions x ``S`` restarts, one ``M``.

    ``X`` ``(R, N, D)``, ``B0`` ``(R, S, M, D)`` initial bases, ``sq`` ``(R,)``
    ``||X||^2`` (float64), ``rowmask`` ``(R, N)`` booleans for padded batches
    (None = no padding), ``n_valid`` ``(R,)`` real rows per region.

    Returns arrays on the backend: ``A`` / ``B`` (best iterate per element),
    ``error`` (literal residual of that iterate, float64), ``n_iter``,
    ``converged`` and ``history`` (``(R, S, max_iter)``, NaN after the last
    iteration).  Regions whose restarts have all finished are compacted out of
    the working set every ``compact_every`` iterations once at most
    ``compact_frac`` of it is still running.
    """
    R, N, D = X.shape
    S, M = B0.shape[1], B0.shape[2]
    dt = X.dtype
    X4 = X[:, None]  # (R, 1, N, D)
    rm4 = None if rowmask is None else rowmask.astype(dt)[:, None, :, None]
    nv = (
        xp.full((R,), N, dtype=xp.int64)
        if n_valid is None
        else xp.asarray(n_valid, dtype=xp.int64)
    )[
        :, None
    ]  # (R, 1)
    sq2 = xp.asarray(sq, dtype=xp.float64)[:, None]  # (R, 1)
    scale = xp.maximum(sq2, 1e-30)

    out = {
        "A": xp.zeros((R, S, N, M), dtype=dt),
        "B": xp.zeros((R, S, M, D), dtype=dt),
        "n_iter": xp.zeros((R, S), dtype=xp.int64),
        "converged": xp.zeros((R, S), dtype=bool),
        "history": xp.full((R, S, max_iter), xp.nan, dtype=xp.float64),
    }

    idx = xp.arange(R)
    Xw, rmw, nvw, sqw, scw = X4, rm4, nv, sq2, scale
    B = B0.astype(dt)
    A = xp.full((R, S, N, M), 1.0 / M, dtype=dt)
    if rmw is not None:
        A = A * rmw
    prev = xp.full((R, S), xp.inf, dtype=xp.float64)
    best_err = xp.full((R, S), xp.inf, dtype=xp.float64)
    best_A, best_B = A.copy(), B.copy()
    hist = xp.full((R, S, max_iter), xp.nan, dtype=xp.float64)
    n_iter = xp.zeros((R, S), dtype=xp.int64)
    converged = xp.zeros((R, S), dtype=bool)
    done = xp.zeros((R, S), dtype=bool)
    half = max(max_iter // 2, 1)
    cache = None

    def flush(keep):
        """Write finished rows of the working set to `out`; keep the rest."""
        nonlocal Xw, rmw, nvw, sqw, scw, A, B, prev, best_err, best_A, best_B
        nonlocal hist, n_iter, converged, done, idx, cache
        gone = ~keep
        if bool(gone.any()):
            g = idx[gone]
            out["A"][g] = best_A[gone]
            out["B"][g] = best_B[gone]
            out["n_iter"][g] = n_iter[gone]
            out["converged"][g] = converged[gone]
            out["history"][g] = hist[gone]
        Xw, nvw, sqw, scw = Xw[keep], nvw[keep], sqw[keep], scw[keep]
        rmw = None if rmw is None else rmw[keep]
        A, B, prev, best_err = A[keep], B[keep], prev[keep], best_err[keep]
        best_A, best_B, hist = best_A[keep], best_B[keep], hist[keep]
        n_iter, converged, done, idx = (
            n_iter[keep],
            converged[keep],
            done[keep],
            idx[keep],
        )
        cache = None if cache is None else (cache[0][keep], cache[1][keep])

    for it in range(1, max_iter + 1):
        active = ~done
        if not bool(active.any()):
            break
        if cache is None:
            Bt = xp.swapaxes(B, -1, -2)
            G, Rm = B @ Bt, Xw @ Bt
        else:
            Rm, G = cache
        A_new, _, _, _ = a_step(
            Rm, G, sqw, A, rmw, max_iter=inner_max_iter, tol=inner_tol, xp=xp
        )
        if nonneg_basis:
            B_new = b_step_nonneg(
                A_new, Xw, B, ridge=ridge, sq=sqw, tol=nnls_tol, xp=xp
            )
            err, R2, G2 = expansion_error(A_new, B_new, Xw, sqw, xp=xp)
        elif ridge > 0:
            B_new, _ = b_step_lstsq(A_new, Xw, ridge, xp=xp)
            err, R2, G2 = expansion_error(A_new, B_new, Xw, sqw, xp=xp)
        else:
            B_new, AtX = b_step_lstsq(A_new, Xw, xp=xp)
            err = xp.maximum(sqw - _sum2(B_new * AtX, xp), 0.0)
            R2 = G2 = None
        obj = (
            err
            + (ridge * _sum2(A_new * A_new, xp) / max(M, 1))
            * _sum2(B_new * B_new, xp)
            if ridge > 0
            else err
        )
        a4 = _bcast(active, 2)
        A = xp.where(a4, A_new, A)
        B = xp.where(a4, B_new, B)
        hist[:, :, it - 1] = xp.where(active, err, xp.nan)
        better = active & (obj < best_err)
        best_A = xp.where(_bcast(better, 2), A, best_A)
        best_B = xp.where(_bcast(better, 2), B, best_B)
        best_err = xp.where(better, obj, best_err)

        changed = xp.zeros_like(active)
        if reinit_unused and it <= half:
            A, B, changed = _respawn(Xw, A, B, rmw, nvw, active, xp)
        keep_going = active & ~changed
        rel = (prev - obj) / scw
        conv = keep_going & (xp.abs(rel) < tol)
        prev = xp.where(keep_going, obj, prev)
        prev = xp.where(changed, xp.inf, prev)
        n_iter = xp.where(active, it, n_iter)
        converged = converged | conv
        done = done | conv
        cache = None if (R2 is None or bool(changed.any())) else (R2, G2)

        if compact_every and it % compact_every == 0 and idx.shape[0] > 1:
            keep = ~done.all(axis=1)
            if int(keep.sum()) <= compact_frac * idx.shape[0]:
                flush(keep)
    flush(xp.zeros(idx.shape[0], dtype=bool))

    # reported error: the literal residual of the best iterate, once per fit
    err = xp.zeros((R, S), dtype=xp.float64)
    for s in range(S):
        resid = X - out["A"][:, s] @ out["B"][:, s]
        err[:, s] = xp.einsum("rnd,rnd->r", resid, resid).astype(xp.float64)
    out["error"] = err
    return out


# --------------------------------------------------------------------------- #
# batching plan
# --------------------------------------------------------------------------- #
def region_bytes(
    N: int, D: int, M: int, S: int, itemsize: int = 8, max_iter: int = 300
) -> int:
    """Approximate working memory of one region in :func:`fit_batch`.

    ``X`` and residual temporaries (``~3 N D``), and per restart the weights,
    momentum, best iterate, gradients and products (``~10 N M``) and the basis
    counterparts (``~9 M D``), plus the float64 iteration history.
    """
    return int(itemsize * (3 * N * D + S * (10 * N * M + 9 * M * D)) + 8 * S * max_iter)


def plan_batches(
    shapes: Sequence[tuple[int, int]],
    *,
    max_regions: int | None = None,
    budget_bytes: int | None = None,
    bytes_fn: Callable[[int, int], int] | None = None,
    max_pad_ratio: float = 1.25,
) -> list[list[int]]:
    """Group regions of similar ``(N, D)`` so padding wastes little.

    Regions are taken in order of size; a batch grows while its padded volume
    ``n * max(N) * max(D)`` stays within ``max_pad_ratio`` of the true volume,
    it holds at most ``max_regions`` regions, and (with ``budget_bytes`` and
    ``bytes_fn``) its padded working memory fits the budget.
    """
    order = sorted(range(len(shapes)), key=lambda i: (shapes[i][0], shapes[i][1]))
    batches: list[list[int]] = []
    cur: list[int] = []
    true_vol = 0
    n_max = d_max = 0
    for i in order:
        n, d = shapes[i]
        cand_n, cand_d = max(n_max, n), max(d_max, d)
        cand_true = true_vol + n * d
        cand_pad = (len(cur) + 1) * cand_n * cand_d
        fits = not cur or (
            (max_regions is None or len(cur) < max_regions)
            and cand_pad <= max_pad_ratio * cand_true
            and (
                budget_bytes is None
                or bytes_fn is None
                or (len(cur) + 1) * bytes_fn(cand_n, cand_d) <= budget_bytes
            )
        )
        if fits:
            cur.append(i)
            true_vol, n_max, d_max = cand_true, cand_n, cand_d
        else:
            batches.append(cur)
            cur, true_vol, n_max, d_max = [i], n * d, n, d
    if cur:
        batches.append(cur)
    return batches


# --------------------------------------------------------------------------- #
# public drivers
# --------------------------------------------------------------------------- #
@dataclass
class _Padded:
    X: Any  # (R, N, D) on the backend
    rowmask: Any  # (R, N) bool or None
    n_valid: Any  # (R,)
    sq: Any  # (R,) float64
    shapes: list[tuple[int, int]]


def _pad(Xs: Sequence[np.ndarray], backend: Backend) -> _Padded:
    xp = backend.xp
    shapes = [tuple(int(v) for v in X.shape) for X in Xs]
    N = max(s[0] for s in shapes)
    D = max(s[1] for s in shapes)
    host = np.zeros((len(Xs), N, D), dtype=backend.dtype)
    mask = np.zeros((len(Xs), N), dtype=bool)
    for r, X in enumerate(Xs):
        host[r, : X.shape[0], : X.shape[1]] = X
        mask[r, : X.shape[0]] = True
    # ||X||^2 exactly as the sequential code computes it (float64, unpadded)
    sq = np.asarray([float(np.dot(X.ravel(), X.ravel())) for X in Xs], dtype=_F64)
    with backend.context():
        return _Padded(
            X=backend.asarray(host),
            rowmask=None if mask.all() else backend.asarray(mask, dtype=bool),
            n_valid=backend.asarray(np.asarray([s[0] for s in shapes]), dtype=np.int64),
            sq=backend.asarray(sq, dtype=_F64),
            shapes=shapes,
        )


def _subset(p: _Padded, rows: list[int], backend: Backend) -> _Padded:
    if len(rows) == len(p.shapes):
        return p
    xp = backend.xp
    sel = backend.asarray(np.asarray(rows), dtype=np.int64)
    return _Padded(
        X=p.X[sel],
        rowmask=None if p.rowmask is None else p.rowmask[sel],
        n_valid=p.n_valid[sel],
        sq=p.sq[sel],
        shapes=[p.shapes[r] for r in rows],
    )


def _seed(base_seed: int, restart: int) -> int:
    return int((int(base_seed) + 7919 * restart) % (2**32))


def _fit_padded(
    p: _Padded,
    B0_list: Sequence[Sequence[np.ndarray]],
    backend: Backend,
    fit_kw: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Run :func:`fit_batch` on padded problems, with per-region initial bases."""
    xp = backend.xp
    R = len(p.shapes)
    S = len(B0_list[0])
    M = B0_list[0][0].shape[0]
    D = int(p.X.shape[2])
    B0 = np.zeros((R, S, M, D), dtype=backend.dtype)
    for r, per_restart in enumerate(B0_list):
        for s, Bs in enumerate(per_restart):
            B0[r, s, :, : Bs.shape[1]] = Bs
    with backend.context():
        res = fit_batch(
            p.X,
            backend.asarray(B0),
            sq=p.sq,
            rowmask=p.rowmask,
            n_valid=p.n_valid,
            xp=xp,
            **fit_kw,
        )
        return {k: backend.to_host(v) for k, v in res.items()}


def _fit_kwargs(
    backend: Backend,
    *,
    max_iter,
    tol,
    inner_max_iter,
    inner_tol,
    reinit_unused,
    nonneg_basis,
    ridge,
) -> dict[str, Any]:
    tols = effective_tolerances(
        backend.dtype, tol=tol, inner_tol=inner_tol, nnls_tol=1e-11
    )
    return dict(
        max_iter=int(max_iter),
        tol=tols["tol"],
        inner_max_iter=int(inner_max_iter),
        inner_tol=tols["inner_tol"],
        nnls_tol=tols["nnls_tol"],
        reinit_unused=bool(reinit_unused),
        nonneg_basis=bool(nonneg_basis),
        ridge=float(ridge),
    )


def _results(raw, p: _Padded, M: int, seeds: list[int], init: str, rows=None):
    """Best restart per region -> FactorizationResult (unpadded, float64)."""
    from .factorization import FactorizationResult

    out = []
    for r, (N_r, D_r) in enumerate(p.shapes):
        errs = raw["error"][r]
        # first restart within 1e-12 ||X||^2 of the best: restarts that reach
        # the same optimum (often with the basis vectors in another order) tie
        # to the last bits, and which one wins must not depend on summation
        # order (CPU vs GPU, alone vs in a padded batch)
        tie = 1e-12 * max(float(raw["sq"][r]), 1e-300)
        s = int(np.flatnonzero(errs <= errs.min() + tie)[0])
        n_it = int(raw["n_iter"][r, s])
        out.append(
            FactorizationResult(
                weights=np.ascontiguousarray(raw["A"][r, s, :N_r, :], dtype=_F64),
                components=np.ascontiguousarray(raw["B"][r, s, :, :D_r], dtype=_F64),
                error=float(errs[s]),
                sq_norm_X=float(raw["sq"][r]),
                n_iter=n_it,
                converged=bool(raw["converged"][r, s]),
                init=init,
                seed=int(seeds[s]),
                history=[float(v) for v in raw["history"][r, s, :n_it]],
            )
        )
        out[-1]._restart_errors = [float(e) for e in errs]  # type: ignore[attr-defined]
    return out


def fit_problems(
    Xs: Sequence[np.ndarray],
    M: int,
    *,
    B_inits: Sequence[np.ndarray | None] | None = None,
    init: str = "furthest_sum",
    n_restarts: int = 1,
    max_iter: int = 300,
    tol: float = 1e-8,
    inner_max_iter: int = 300,
    inner_tol: float = 1e-10,
    reinit_unused: bool = True,
    nonneg_basis: bool = True,
    ridge: float = 0.0,
    random_state: int | None = None,
    backend: Backend | None = None,
):
    """Fit independent problems (any shapes) at one ``M``; best restart each.

    Exactly ``SimplexFactorization(M, ...).fit(X, B_init)`` per problem, in one
    padded batch.  Returns a list of :class:`FactorizationResult`.
    """
    from .factorization import init_basis

    backend = backend or get_backend()
    Xs = [np.ascontiguousarray(X, dtype=_F64) for X in Xs]
    S = max(int(n_restarts), 1)
    base = np.random.SeedSequence().entropy if random_state is None else random_state
    seeds = [_seed(base, s) for s in range(S)]
    B_inits = list(B_inits) if B_inits is not None else [None] * len(Xs)
    B0_list = []
    for X, B_init in zip(Xs, B_inits):
        per = []
        for s in range(S):
            rng = np.random.default_rng(seeds[s])
            B0 = (
                np.array(B_init, dtype=_F64, copy=True)
                if (B_init is not None and s == 0)
                else init_basis(X, M, init, rng)
            )
            per.append(np.maximum(B0, 0.0) if nonneg_basis else B0)
        B0_list.append(per)
    p = _pad(Xs, backend)
    fit_kw = _fit_kwargs(
        backend,
        max_iter=max_iter,
        tol=tol,
        inner_max_iter=inner_max_iter,
        inner_tol=inner_tol,
        reinit_unused=reinit_unused,
        nonneg_basis=nonneg_basis,
        ridge=ridge,
    )
    raw = _fit_padded(p, B0_list, backend, fit_kw)
    raw["sq"] = backend.to_host(p.sq)
    return _results(raw, p, M, seeds, init)


def sweep_many(
    Xs: Sequence[np.ndarray],
    M_values: Sequence[Sequence[int]],
    *,
    warm_start: bool = True,
    init: str = "furthest_sum",
    n_restarts: int = 1,
    max_iter: int = 300,
    tol: float = 1e-8,
    inner_max_iter: int = 300,
    inner_tol: float = 1e-10,
    reinit_unused: bool = True,
    nonneg_basis: bool = True,
    ridge: float = 0.0,
    random_state: int | None = None,
    backend: Backend | None = None,
    verbose: bool = False,
):
    """The ``M`` sweep of :func:`MotifCompendium.analysis.factorization.model_selection.sweep_components` for
    many regions at once, in lockstep over ``M``.

    All regions given here form **one** padded batch (bucketing is the caller's
    job, see :func:`plan_batches`).  At each ``M``, the regions whose own
    candidate list contains it are fitted together with all their restarts;
    each region's first restart is warm-started from its own ``M - 1`` winner
    plus its worst-reconstructed row, exactly as in the sequential sweep.
    Returns one list of :class:`SweepEntry` per region.
    """
    from .factorization import init_basis
    from .model_selection import SweepEntry

    backend = backend or get_backend()
    Xs = [np.ascontiguousarray(X, dtype=_F64) for X in Xs]
    Ms = [sorted({int(m) for m in mv}) for mv in M_values]
    for mv in Ms:
        if not mv or mv[0] < 1:
            raise ValueError("M_values must be non-empty positive integers")
    S = max(int(n_restarts), 1)
    base = np.random.SeedSequence().entropy if random_state is None else random_state
    seeds = [_seed(base, s) for s in range(S)]
    fit_kw = _fit_kwargs(
        backend,
        max_iter=max_iter,
        tol=tol,
        inner_max_iter=inner_max_iter,
        inner_tol=inner_tol,
        reinit_unused=reinit_unused,
        nonneg_basis=nonneg_basis,
        ridge=ridge,
    )
    padded = _pad(Xs, backend)
    sq_host = backend.to_host(padded.sq)
    entries: list[list[Any]] = [[] for _ in Xs]
    prev: list[Any] = [None] * len(Xs)

    for M in sorted({m for mv in Ms for m in mv}):
        rows = [r for r, mv in enumerate(Ms) if M in mv]
        B0_list = []
        for r in rows:
            X = Xs[r]
            per = []
            for s in range(S):
                rng = np.random.default_rng(seeds[s])
                pr = prev[r]
                if (
                    s == 0
                    and warm_start
                    and pr is not None
                    and pr.components.shape[0] == M - 1
                ):
                    resid = X - pr.reconstruct()
                    worst = int(np.argmax(np.einsum("ij,ij->i", resid, resid)))
                    B0 = np.vstack([pr.components, X[worst][None, :]])
                else:
                    B0 = init_basis(X, M, init, rng)
                per.append(np.maximum(B0, 0.0) if nonneg_basis else B0)
            B0_list.append(per)
        p = _subset(padded, rows, backend)
        raw = _fit_padded(p, B0_list, backend, fit_kw)
        raw["sq"] = sq_host[rows]
        for r, res in zip(rows, _results(raw, p, M, seeds, init)):
            if verbose and len(Xs) == 1:
                for s, e in enumerate(res._restart_errors):  # type: ignore[attr-defined]
                    print(
                        f"    restart {s}: error={e:.6g} r2={1 - e / max(res.sq_norm_X, 1e-300):.4f}"
                    )
            entry = SweepEntry(
                n_components=M,
                error=res.error,
                r2=res.r2,
                effective_n_components=res.effective_n_components(),
                n_iter=res.n_iter,
                converged=res.converged,
                result=res,
            )
            entries[r].append(entry)
            prev[r] = res
            if verbose and len(Xs) == 1:
                print(
                    f"  M={M:3d}  error={res.error:.6g}  r2={res.r2:.4f}  "
                    f"eff_M={entry.effective_n_components}"
                )
    return entries
