"""Choosing the number of basis vectors under the ``+ alpha*||X||^2 * M`` penalty.

The full problem is

    min_{M, A, B}  ||X - A B||_F^2 + alpha * M
    s.t.           A_ik >= 0, sum_k A_ik = 1

``M`` is discrete, so it is handled by an outer sweep: fit the inner
simplex-constrained factorization for each candidate ``M``, then pick the ``M``
minimising the penalised objective.  Because the penalty only shifts the curve
by a constant times ``M``, a single sweep can be re-scored for any ``alpha``
values for free (:func:`choose_by_penalty`, :func:`alpha_path`).

Optionally (:func:`apply_similarity_rule`), when two basis vectors of the
chosen solution are too similar (cosine >= ``min_similarity``), the
selection steps down to the sweep's ``M - 1`` solution -- the optimal fit with
one fewer basis vector -- and repeats until every pair is below the threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .factorization import FactorizationResult, SimplexFactorization

#: Default penalty per basis vector, as a fraction of ``||X||_F^2``.
#:
#: A basis vector must explain more than 5% of the total signal to be kept,
#: which lands ``M`` in the handful-of-archetypes range where the membership
#: labels stay readable.  Note this is *more* parsimonious than pure
#: out-of-sample fit would choose: bi-cross-validation with the 1-SE rule puts
#: alpha near 0.03 (median over the test set) at the default
#: ``--max-components 8`` budget, and ~0.002-0.014 for cCREs with many
#: experiments, whose held-out error barely stops improving with more components
#: (see the ss-NMF Q&A, "What is the mathematically optimal alpha?").  Lower it
#: towards ~0.01-0.03 to chase reconstruction accuracy, and re-derive it for a
#: new dataset with ``python -m MotifCompendium.analysis.factorization.cli alpha``.
DEFAULT_ALPHA = 0.05

#: Default similarity threshold (cosine) of the pipeline: step ``M`` down while
#: two basis vectors are at least this similar, and merge membership clusters
#: whose centroids are more similar than this.  The selection functions here
#: take ``None`` (off) unless given one.
DEFAULT_MIN_SIMILARITY = 0.95

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_MIN_SIMILARITY",
    "SweepEntry",
    "SelectionResult",
    "resolve_alpha",
    "max_pairwise_cosine",
    "apply_similarity_rule",
    "sweep_components",
    "choose_by_penalty",
    "alpha_path",
    "select_n_components",
    "select_many",
]


@dataclass
class SweepEntry:
    """One fitted model in the ``M`` sweep."""

    n_components: int
    error: float  # ||X - A B||_F^2
    r2: float  # 1 - error / ||X||_F^2
    effective_n_components: int
    n_iter: int
    converged: bool
    result: FactorizationResult = field(repr=False)

    def penalized(self, alpha: float) -> float:
        return self.error + alpha * self.n_components

    @property
    def max_pairwise_cos(self) -> float:
        """Cosine similarity of the two most similar basis vectors."""
        return max_pairwise_cosine(self.result.components)


@dataclass
class SelectionResult:
    """Outcome of the outer ``M`` search."""

    best: SweepEntry
    entries: list[SweepEntry]
    alpha: float  # penalty per basis vector, as a fraction of ||X||^2
    alpha_abs: float  # alpha * ||X||^2 -- what actually enters the objective
    sq_norm_X: float
    #: the entry the penalty alone picks; ``best`` differs from it only when
    #: ``min_similarity`` stepped ``M`` down
    alpha_choice: SweepEntry | None = None
    min_similarity: float | None = None

    @property
    def n_components(self) -> int:
        return self.best.n_components

    @property
    def n_components_alpha(self) -> int:
        return (self.alpha_choice or self.best).n_components

    @property
    def objective(self) -> float:
        return self.best.penalized(self.alpha_abs)

    def table(self) -> list[dict[str, Any]]:
        """Sweep summary, one row per candidate ``M`` (JSON/CSV friendly)."""
        rows = []
        alpha_M = self.n_components_alpha
        for e in self.entries:
            rows.append(
                {
                    "n_components": e.n_components,
                    "error": e.error,
                    "r2": e.r2,
                    "penalty": self.alpha_abs * e.n_components,
                    "objective": e.penalized(self.alpha_abs),
                    "effective_n_components": e.effective_n_components,
                    "n_iter": e.n_iter,
                    "converged": e.converged,
                    "max_pairwise_cos": e.max_pairwise_cos,
                    "alpha_choice": e.n_components == alpha_M,
                    "selected": e.n_components == self.best.n_components,
                }
            )
        return rows


def max_pairwise_cosine(components: np.ndarray) -> float:
    """Largest cosine similarity between two rows of ``components`` (0 for fewer
    than two; an all-zero row has similarity 0 to everything)."""
    B = np.asarray(components, dtype=np.float64)
    if B.ndim != 2 or B.shape[0] < 2:
        return 0.0
    norms = np.linalg.norm(B, axis=1)
    U = B / np.where(norms > 0, norms, 1.0)[:, None]
    C = U @ U.T
    np.fill_diagonal(C, -np.inf)
    return float(C.max())


def check_min_similarity(min_similarity: float | None) -> None:
    if min_similarity is None:
        return
    t = float(min_similarity)
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"min_similarity must be in [0, 1] (a cosine), got {t!r}")


def apply_similarity_rule(
    entries: Sequence[SweepEntry], chosen: SweepEntry, min_similarity: float | None
) -> SweepEntry:
    """Step ``M`` down past look-alike basis vectors.

    Starting from ``chosen`` (the penalty's choice): while any two of its basis
    vectors have cosine similarity ``>= min_similarity``, move to the
    sweep's solution with the next smaller ``M`` -- the optimal fit for that
    ``M`` -- and stop at the first whose pairs are all below.  Nothing is
    refitted or merged.  ``None`` returns ``chosen``.  If every fitted ``M``
    fails (an explicit ``M_values`` list without small ``M``), the smallest is
    returned.
    """
    if min_similarity is None:
        return chosen
    t = float(min_similarity)
    below = sorted(
        (e for e in entries if e.n_components <= chosen.n_components),
        key=lambda e: -e.n_components,
    )
    for e in below:
        if e.max_pairwise_cos < t:
            return e
    return min(entries, key=lambda e: e.n_components)


def resolve_alpha(sq_norm_X: float, alpha: float) -> float:
    """Absolute penalty per basis vector, from the relative ``alpha``.

    ``alpha`` is expressed as a fraction of the total sum of squares
    ``||X||_F^2``: a basis vector is only kept if it explains more than
    ``alpha`` of the total signal.  It is relative because an absolute penalty
    in units of squared error does not transfer between cCREs -- under ``l2``
    row scaling ``||X||_F^2 = N``, so the same absolute value means something
    very different for 12 experiments than for 1305.
    """
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError(f"alpha must be a finite value >= 0, got {alpha!r}")
    return alpha * float(sq_norm_X)


def sweep_components(
    X: np.ndarray,
    M_values: Iterable[int],
    *,
    warm_start: bool = True,
    verbose: bool = False,
    backend: Any = None,
    **fit_kwargs: Any,
) -> list[SweepEntry]:
    """Fit the factorization for each candidate ``M`` (ascending).

    With ``warm_start`` the fit for ``M`` is additionally seeded with the winning
    basis for ``M - 1`` plus one extra vector placed on the worst-reconstructed
    example, and the better of {warm start, fresh inits} is kept.  (One region
    of :func:`MotifCompendium.analysis.factorization.batched.sweep_many`.)
    """
    from .batched import sweep_many

    X = np.ascontiguousarray(X, dtype=np.float64)
    (entries,) = sweep_many(
        [X],
        [list(M_values)],
        warm_start=warm_start,
        verbose=verbose,
        backend=backend,
        **fit_kwargs,
    )
    return entries


def choose_by_penalty(entries: Sequence[SweepEntry], alpha_abs: float) -> SweepEntry:
    """Pick the entry minimising ``error + alpha_abs * M`` (ties -> smaller ``M``)."""
    if not entries:
        raise ValueError("no entries to choose from")
    ordered = sorted(entries, key=lambda e: e.n_components)
    best = min(ordered, key=lambda e: (e.penalized(alpha_abs), e.n_components))
    return best


def alpha_path(
    entries: Sequence[SweepEntry],
    alphas: Iterable[float],
    sq_norm_X: float,
    min_similarity: float | None = None,
) -> list[dict[str, Any]]:
    """Selected ``M`` as a function of (relative) ``alpha`` -- free after a sweep
    (after :func:`apply_similarity_rule`, when ``min_similarity`` is set)."""
    out = []
    for alpha in alphas:
        alpha_abs = resolve_alpha(sq_norm_X, alpha)
        best = apply_similarity_rule(
            entries, choose_by_penalty(entries, alpha_abs), min_similarity
        )
        out.append(
            {
                "alpha": float(alpha),
                "alpha_abs": alpha_abs,
                "n_components": best.n_components,
                "error": best.error,
                "r2": best.r2,
                "objective": best.penalized(alpha_abs),
            }
        )
    return out


def _default_M_values(N: int, max_components: int) -> list[int]:
    return list(range(1, max(1, min(int(max_components), N)) + 1))


def select_n_components(
    X: np.ndarray,
    *,
    M_values: Iterable[int] | None = None,
    max_components: int = 10,
    alpha: float = DEFAULT_ALPHA,
    min_similarity: float | None = None,
    warm_start: bool = True,
    verbose: bool = False,
    backend: Any = None,
    **fit_kwargs: Any,
) -> SelectionResult:
    """Full outer problem: sweep ``M``, then minimise ``error + alpha*||X||^2 * M``
    (then :func:`apply_similarity_rule`, when ``min_similarity`` is set).

    ``alpha`` is relative to ``||X||_F^2`` (see :func:`resolve_alpha`); there is
    no absolute variant.
    """
    check_min_similarity(min_similarity)
    X = np.ascontiguousarray(X, dtype=np.float64)
    if M_values is None:
        M_values = _default_M_values(X.shape[0], max_components)
    entries = sweep_components(
        X,
        M_values,
        warm_start=warm_start,
        verbose=verbose,
        backend=backend,
        **fit_kwargs,
    )
    return _select(X, entries, alpha, min_similarity)


def _select(
    X: np.ndarray,
    entries: list[SweepEntry],
    alpha: float,
    min_similarity: float | None = None,
) -> SelectionResult:
    sq_norm_X = float(np.dot(X.ravel(), X.ravel()))
    alpha_abs = resolve_alpha(sq_norm_X, alpha)
    chosen = choose_by_penalty(entries, alpha_abs)
    return SelectionResult(
        best=apply_similarity_rule(entries, chosen, min_similarity),
        entries=entries,
        alpha=float(alpha),
        alpha_abs=alpha_abs,
        sq_norm_X=sq_norm_X,
        alpha_choice=chosen,
        min_similarity=(None if min_similarity is None else float(min_similarity)),
    )


def select_many(
    Xs: Sequence[np.ndarray],
    *,
    M_values: Iterable[int] | None = None,
    max_components: int = 10,
    alpha: float = DEFAULT_ALPHA,
    min_similarity: float | None = None,
    warm_start: bool = True,
    backend: Any = None,
    batch_size: int | None = None,
    budget_bytes: int | None = None,
    max_pad_ratio: float | None = None,
    progress: Callable[[int, int], None] | None = None,
    **fit_kwargs: Any,
) -> list[SelectionResult]:
    """:func:`select_n_components` for many regions, fitted in padded batches.

    Regions are bucketed by shape (:func:`MotifCompendium.analysis.factorization.batched.plan_batches`) so that
    padding stays within ``max_pad_ratio`` of the real data, each batch holds at
    most ``batch_size`` regions and, on a GPU, fits ``budget_bytes`` (default:
    60% of the free device memory).  ``max_pad_ratio`` defaults to 1.25 on the
    CPU, where padded arithmetic costs time, and 4 on a GPU, where the
    per-iteration launch overhead of each batch dominates and fewer, larger
    batches win.  Results are returned in input order and agree with fitting
    each region alone up to rounding.
    """
    from .backend import get_backend
    from .batched import plan_batches, region_bytes, sweep_many

    check_min_similarity(min_similarity)
    backend = backend or get_backend()
    Xs = [np.ascontiguousarray(X, dtype=np.float64) for X in Xs]
    if not Xs:
        return []
    Ms = [
        (
            list(M_values)
            if M_values is not None
            else _default_M_values(X.shape[0], max_components)
        )
        for X in Xs
    ]
    S = max(int(fit_kwargs.get("n_restarts", 1)), 1)
    M_top = max(max(m) for m in Ms)
    itemsize = int(np.dtype(backend.dtype).itemsize)
    max_iter = int(fit_kwargs.get("max_iter", 300))
    if budget_bytes is None and backend.is_gpu:
        budget_bytes = int(0.6 * (backend.free_bytes() or 0))
    if max_pad_ratio is None:
        max_pad_ratio = 4.0 if backend.is_gpu else 1.25
    batches = plan_batches(
        [X.shape for X in Xs],
        max_regions=batch_size,
        budget_bytes=budget_bytes,
        bytes_fn=lambda n, d: region_bytes(n, d, M_top, S, itemsize, max_iter),
        max_pad_ratio=max_pad_ratio,
    )
    results: list[SelectionResult | None] = [None] * len(Xs)
    done = 0
    for batch in batches:
        entries = sweep_many(
            [Xs[i] for i in batch],
            [Ms[i] for i in batch],
            warm_start=warm_start,
            backend=backend,
            **fit_kwargs,
        )
        for i, ent in zip(batch, entries):
            results[i] = _select(Xs[i], ent, alpha, min_similarity)
        done += len(batch)
        if progress is not None:
            progress(done, len(Xs))
    return results  # type: ignore[return-value]
