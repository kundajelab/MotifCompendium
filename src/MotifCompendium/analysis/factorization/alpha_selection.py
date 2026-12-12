"""Choosing α on principled grounds rather than by eye.

α is an *exchange rate*: it says how much squared error one basis vector is
worth.  There is therefore no optimal α in the abstract -- only an α that
implements a particular answer to "how many basis vectors are real?".  This
module makes that explicit in three steps:

1. :func:`bi_cross_validate_components` answers the statistical question
   out-of-sample, using **bi-cross-validation** (Owen & Perry 2009): a block of
   experiments x positions is held out, the model is fitted on the rest, and the
   held-out block is predicted from parts that never saw it.

   Plain row-wise cross-validation does **not** work for a factor model like
   this one and must not be used to pick ``M``.  If a held-out experiment gets
   its own weights re-estimated against the fitted basis, it is simply being
   projected onto the convex hull of that basis -- and adding basis vectors can
   only enlarge the hull, so held-out error decreases monotonically in ``M`` and
   always prefers the largest model.  (Measured on this data: it does exactly
   that.)  Bi-cross-validation avoids the leak by estimating a test row's
   weights from *training positions* only, and the basis over *test positions*
   from *training rows* only, so nothing on the predicted block was fitted to
   it and over-large ``M`` is genuinely punished.

2. :func:`alpha_interval` inverts the penalty exactly.  ``M`` minimises
   ``error + α M`` iff

       max_{m > M} (err(M) - err(m)) / (m - M)  <=  α
                                               <=  min_{m < M} (err(m) - err(M)) / (M - m)

   i.e. α must be at least the best error-per-component still available above
   ``M`` and at most the cheapest one already spent below it.  The interval is
   non-empty exactly when ``M`` lies on the lower convex hull of the error curve.

3. :func:`recommend_alpha` combines the two: bi-cross-validate to get ``M``,
   apply the 1-SE parsimony rule, then report the α interval that selects it and
   a point estimate inside it (the geometric mean, which is the midpoint on the
   scale α actually lives on).  Everything is reported in the relative units the
   model takes, i.e. as a fraction of ``||X||_F^2``.

For reference it also reports the AIC/BIC-flavoured penalties implied by an iid
Gaussian noise model, ``α_AIC = 2 σ² p`` and ``α_BIC = σ² ln(ND) p`` with
``p = D + N`` parameters per added component.  Treat those as order-of-magnitude
context only: attribution residuals are strongly correlated across neighbouring
positions, so the effective parameter count is far below ``p`` and these
penalties are correspondingly too aggressive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from .factorization import SimplexFactorization, solve_weights
from .model_selection import SweepEntry, sweep_components

__all__ = [
    "AlphaRecommendation",
    "NoUsableFolds",
    "_block_basis",
    "alpha_interval",
    "bi_cross_validate_components",
    "recommend_alpha",
]


class NoUsableFolds(ValueError):
    """Bi-CV has no block to hold out: every fold would leave at most ``M``
    training experiments (e.g. a cCRE with 2 experiments)."""


def alpha_interval(
    entries: Sequence[SweepEntry] | Sequence[tuple[int, float]], M_target: int
) -> tuple[float, float]:
    """Exact ``(lo, hi)`` range of α for which ``M_target`` minimises the objective.

    ``hi`` is ``inf`` when ``M_target`` is the smallest candidate and ``lo`` is
    ``0`` when it is the largest.  If ``lo > hi`` the target never wins for any
    α (it is not on the lower convex hull of the error curve).
    """
    pairs = [
        (
            (e.n_components, e.error)
            if isinstance(e, SweepEntry)
            else (int(e[0]), float(e[1]))
        )
        for e in entries
    ]
    if not pairs:
        raise ValueError("no sweep entries")
    errs = dict(pairs)
    if M_target not in errs:
        raise KeyError(f"M={M_target} not in the sweep ({sorted(errs)})")
    e_t = errs[M_target]
    lo = 0.0
    hi = math.inf
    for m, e in pairs:
        if m > M_target:
            lo = max(lo, (e_t - e) / (m - M_target))
        elif m < M_target:
            hi = min(hi, (e - e_t) / (M_target - m))
    return lo, hi


def _block_basis(A: np.ndarray, X: np.ndarray, nonneg: bool = True) -> np.ndarray:
    """B-step for a held-out column block, matching the model's constraint."""
    from .factorization import solve_basis, solve_basis_nonneg

    return solve_basis_nonneg(A, X) if nonneg else solve_basis(A, X)


def _position_blocks(
    n_features: int, n_channels: int, n_folds: int, rng: np.random.Generator
) -> list[np.ndarray]:
    """Split feature columns into folds of whole positions (all channels together).

    The channels of one position -- 8 in the model's sign-split encoding -- are
    tightly coupled, and splitting them across train/test would leak the
    answer, so positions are the unit.  ``n_channels`` must be the number of
    channels the columns were flattened from (channel-major, ``c * L + j``):
    with too few, each position is cut into pieces that can land in different
    folds.
    """
    if n_channels < 1 or n_features % n_channels:
        raise ValueError(
            f"{n_features} feature columns do not split into {n_channels} channels"
        )
    length = n_features // n_channels
    order = rng.permutation(length)
    out = []
    for chunk in np.array_split(order, n_folds):
        cols = np.concatenate([chunk + c * length for c in range(n_channels)])
        out.append(np.sort(cols))
    return out


def bi_cross_validate_components(
    X: np.ndarray,
    M_values: Iterable[int],
    *,
    n_channels: int = 8,
    n_row_folds: int = 4,
    n_col_folds: int = 4,
    random_state: int = 0,
    verbose: bool = False,
    backend: Any = None,
    **fit_kwargs: Any,
) -> list[dict[str, float]]:
    """Bi-cross-validated error per ``M`` (Owen & Perry style).

    For each (row fold, position fold) the held-out block is
    ``X[test_rows][:, test_cols]`` and is predicted as ``W B``, where

    * ``B_tr`` and the training weights come from fitting the factorization on
      ``X[train_rows][:, train_cols]``;
    * ``W`` solves the simplex-constrained least squares for the test rows using
      **training positions only**;
    * ``B`` over the test positions is the B-step solution from the **training
      rows only**.  It uses the *same* B-step as the model under evaluation --
      non-negative least squares unless ``nonneg_basis=False`` is passed
      through -- so the held-out block is never granted more freedom than the
      model itself has.

    Every entry of ``X`` lands in exactly one held-out block, so the totals are
    comparable across ``M``.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    N, D = X.shape
    M_values = sorted({int(m) for m in M_values})
    # mirror the model's own B-step constraint on the held-out columns
    nonneg_basis = bool(fit_kwargs.get("nonneg_basis", True))
    rng = np.random.default_rng(random_state)
    n_row_folds = int(min(max(n_row_folds, 2), N))
    row_folds = np.array_split(rng.permutation(N), n_row_folds)
    col_folds = _position_blocks(D, n_channels, max(int(n_col_folds), 2), rng)
    all_rows = np.arange(N)
    all_cols = np.arange(D)
    sq_norm_X = float(np.dot(X.ravel(), X.ravel()))

    rows = []
    from .batched import fit_problems

    min_rows_tr = min(
        (N - len(rf) for rf in row_folds if len(rf) > 0), default=0
    )
    for M in M_values:
        total = 0.0
        n_blocks = 0
        block_mse: list[float] = []
        block_entries = 0
        # every (row fold, position fold) training block for this M is an
        # independent fit: do them all in one padded batch. Skip M as a whole
        # unless every row fold leaves > M training rows, so cv_error always
        # sums over 100% of X.
        blocks = []
        if min_rows_tr > M:
            for rf in row_folds:
                rows_te = np.asarray(rf)
                rows_tr = np.setdiff1d(all_rows, rows_te)
                if rows_te.size == 0:
                    continue
                for cf in col_folds:
                    cols_te = np.asarray(cf)
                    cols_tr = np.setdiff1d(all_cols, cols_te)
                    if cols_tr.size == 0 or cols_te.size == 0:
                        continue
                    blocks.append((rows_tr, rows_te, cols_tr, cols_te))
        fits = (
            fit_problems(
                [X[np.ix_(r_tr, c_tr)] for r_tr, _, c_tr, _ in blocks],
                M,
                random_state=random_state,
                backend=backend,
                **fit_kwargs,
            )
            if blocks
            else []
        )
        for (rows_tr, rows_te, cols_tr, cols_te), fit in zip(blocks, fits):
            A_tr, B_tr = fit.weights, fit.components
            # basis over the held-out positions, from training rows only
            B_te = _block_basis(A_tr, X[np.ix_(rows_tr, cols_te)], nonneg=nonneg_basis)
            # test-row weights from training positions only
            W, _ = solve_weights(
                X[np.ix_(rows_te, cols_tr)], B_tr, max_iter=500, tol=1e-12
            )
            resid = X[np.ix_(rows_te, cols_te)] - W @ B_te
            sse = float(np.dot(resid.ravel(), resid.ravel()))
            total += sse
            block_mse.append(sse / resid.size)
            block_entries += resid.size
            n_blocks += 1
        # standard error of the held-out error, from the spread across blocks
        se_total = 0.0
        if len(block_mse) > 1:
            se_mse = float(np.std(block_mse, ddof=1) / math.sqrt(len(block_mse)))
            se_total = se_mse * block_entries
        rows.append(
            {
                "n_components": M,
                # no block held out at this M (every row fold leaves <= M
                # training rows): nothing was predicted, so no error and no R^2
                "cv_error": total if n_blocks else float("nan"),
                "cv_se": se_total,
                "cv_r2": (
                    (1.0 - total / sq_norm_X if sq_norm_X > 0 else 1.0)
                    if n_blocks
                    else float("nan")
                ),
                "n_blocks": n_blocks,
            }
        )
        if verbose:
            print(
                f"  BCV M={M:3d}  held-out error={total:.6g}  "
                f"r2={rows[-1]['cv_r2']:.4f}"
            )
    return rows


@dataclass
class AlphaRecommendation:
    """An α derived from out-of-sample evidence, plus the context behind it."""

    M_cv: int  # M minimising held-out error
    M_1se: int  # smallest M within 1 SE of that minimum
    alpha_lo: float  # smallest alpha that still selects M_1se
    alpha_hi: float  # largest alpha that still selects M_1se (may be inf)
    alpha: float  # point estimate inside the interval
    alpha_abs: float  # alpha * ||X||_F^2, for reference
    sq_norm_X: float
    cv_table: list[dict[str, float]] = field(repr=False, default_factory=list)
    entries: list[SweepEntry] = field(repr=False, default_factory=list)
    alpha_aic: float = float("nan")  # relative, for reference only
    alpha_bic: float = float("nan")  # relative, for reference only
    interval_empty: bool = False

    def table(self) -> list[dict[str, Any]]:
        by_M = {e.n_components: e for e in self.entries}
        out = []
        for row in self.cv_table:
            M = int(row["n_components"])
            entry = by_M.get(M)
            out.append(
                {
                    "n_components": M,
                    "error": None if entry is None else entry.error,
                    "r2": None if entry is None else entry.r2,
                    "cv_error": row["cv_error"],
                    "cv_r2": row["cv_r2"],
                    "cv_se": row.get("cv_se", float("nan")),
                    "n_blocks": row.get("n_blocks"),
                    "selected_by_cv": M == self.M_cv,
                    "selected_by_1se": M == self.M_1se,
                }
            )
        return out


def _point_estimate(lo: float, hi: float) -> float:
    """Geometric mean of the interval -- the midpoint on a log scale."""
    if lo > 0 and math.isfinite(hi):
        return math.sqrt(lo * hi)
    if lo > 0:  # unbounded above: the smallest α that works
        return lo
    if math.isfinite(hi):  # unbounded below
        return hi / 2.0
    return 0.0


def recommend_alpha(
    X: np.ndarray,
    *,
    M_values: Iterable[int] | None = None,
    max_components: int = 10,
    n_folds: int = 4,
    n_col_folds: int = 4,
    n_channels: int = 8,
    random_state: int = 0,
    verbose: bool = False,
    cv_fit_kwargs: dict[str, Any] | None = None,
    backend: Any = None,
    **fit_kwargs: Any,
) -> AlphaRecommendation:
    """Bi-cross-validate ``M``, then report the α that selects it.

    Returns the α interval consistent with the **1-SE** cross-validated ``M``
    (the parsimonious choice) and a point estimate inside it, in both absolute
    in the ``||X||_F^2``-relative units the model takes.  ``M_cv`` (the outright
    minimiser) is reported alongside.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    N, D = X.shape
    if M_values is None:
        M_values = range(1, max(1, min(int(max_components), N)) + 1)
    M_values = sorted({int(m) for m in M_values})
    sq_norm_X = float(np.dot(X.ravel(), X.ravel()))

    entries = sweep_components(
        X,
        M_values,
        random_state=random_state,
        verbose=verbose,
        backend=backend,
        **fit_kwargs,
    )
    cv_kwargs = dict(fit_kwargs)
    cv_kwargs.update(cv_fit_kwargs or {})
    cv_kwargs.pop("random_state", None)
    cv_rows = bi_cross_validate_components(
        X,
        M_values,
        n_channels=n_channels,
        n_row_folds=n_folds,
        n_col_folds=n_col_folds,
        random_state=random_state,
        verbose=verbose,
        backend=backend,
        **cv_kwargs,
    )
    usable = [r for r in cv_rows if r["n_blocks"] > 0]
    if not usable:
        raise NoUsableFolds(
            f"bi-cross-validation needs more than M training experiments in every "
            f"row fold; with N = {N} there is no usable fold"
        )
    best = min(usable, key=lambda r: r["cv_error"])
    M_cv = int(best["n_components"])
    # 1-SE rule: the smallest M whose held-out error is within one standard
    # error of the best -- the standard parsimony tie-break when the CV curve
    # flattens out rather than turning up sharply
    threshold = best["cv_error"] + best.get("cv_se", 0.0)
    M_1se = int(min(r["n_components"] for r in usable if r["cv_error"] <= threshold))

    lo_abs, hi_abs = alpha_interval(entries, M_1se)
    empty = lo_abs > hi_abs
    alpha_abs = (
        _point_estimate(lo_abs, hi_abs)
        if not empty
        else _point_estimate(lo_abs, lo_abs)
    )
    # everything is reported in the relative units the model actually takes
    scale = sq_norm_X if sq_norm_X > 0 else float("nan")
    lo, hi = lo_abs / scale, hi_abs / scale
    alpha = alpha_abs / scale

    # AIC/BIC-flavoured references under an iid Gaussian residual model
    held_out_ss = next(r["cv_error"] for r in cv_rows if r["n_components"] == M_1se)
    sigma2 = held_out_ss / max(N * D, 1)
    p = D + N  # one basis vector + one weight per experiment
    alpha_aic = 2.0 * sigma2 * p / scale
    alpha_bic = sigma2 * math.log(max(N * D, 2)) * p / scale

    return AlphaRecommendation(
        M_cv=M_cv,
        M_1se=M_1se,
        alpha_lo=lo,
        alpha_hi=hi,
        alpha=alpha,
        alpha_abs=alpha_abs,
        sq_norm_X=sq_norm_X,
        cv_table=cv_rows,
        entries=list(entries),
        alpha_aic=alpha_aic,
        alpha_bic=alpha_bic,
        interval_empty=empty,
    )
