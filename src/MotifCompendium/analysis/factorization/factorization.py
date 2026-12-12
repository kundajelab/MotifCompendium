"""Simplex-constrained matrix factorization (PCA/SVD-like, convex weights).

Model
-----
Given ``X`` of shape ``(N, D)`` (here ``D = 4 * L``: the flattened ``(4, L)``
attribution matrices) we solve, for a fixed number of basis vectors ``M``,

    min_{A, B}  ||X - A B||_F^2
    s.t.        A_ik >= 0,  sum_k A_ik = 1

with ``A`` of shape ``(N, M)`` (per-example weights on the simplex) and ``B`` of
shape ``(M, D)`` (unconstrained learned basis vectors; the attributions are
signed so ``B`` must be free to be signed too).  The number of basis vectors
itself is selected by minimising ``||X - A B||_F^2 + alpha * M``; that outer
search lives in :mod:`MotifCompendium.analysis.factorization.model_selection`.

Each example is approximated by a point inside the convex hull of the ``M``
basis vectors, and the weights ``A`` are directly interpretable as mixture
proportions (the "PCA score" analogue, but non-negative and summing to one).
This is *simplex-structured matrix factorization* (``X^T = (B^T)(A^T)`` with the
simplex on the columns of ``A^T``), further specialised by ``B >= 0``.  It is
not archetypal analysis, which would additionally require the basis to lie in
the convex hull of the data.

Algorithm
---------
Block coordinate descent, alternating

* **A-step** -- ``N`` independent simplex-constrained least-squares problems,
  solved jointly with projected-gradient FISTA (adaptive restart) using the
  exact Euclidean simplex projection.  Never accepted unless it decreases the
  objective, so the outer loop is monotone.
* **B-step** -- an unconstrained least-squares problem with the closed-form
  (minimum-norm) solution ``B = pinv(A) X``, computed through the ``M x M``
  normal equations.

Both steps only ever touch ``X`` through ``||X||_F^2``, ``X B^T`` and ``A^T X``,
so the cost is linear in ``D``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .simplex import project_to_simplex

__all__ = [
    "FactorizationResult",
    "SimplexFactorization",
    "reconstruction_error",
    "init_basis",
    "solve_weights",
    "solve_basis",
]

_INIT_METHODS = ("furthest_sum", "kmeans", "random_rows", "svd")


# --------------------------------------------------------------------------- #
# objective helpers
# --------------------------------------------------------------------------- #
def reconstruction_error(
    A: np.ndarray,
    B: np.ndarray,
    *,
    X: np.ndarray | None = None,
    sq_norm_X: float | None = None,
    R: np.ndarray | None = None,
    G: np.ndarray | None = None,
) -> float:
    """``||X - A B||_F^2`` computed in ``O(N M^2)`` from cached quantities.

    Pass either ``X`` or the precomputed triple (``sq_norm_X``, ``R = X B^T``,
    ``G = B B^T``).  Uses the expansion
    ``||X||^2 - 2 <A, X B^T> + <A G, A>``.
    """
    if R is None or G is None or sq_norm_X is None:
        if X is None:
            raise ValueError("provide X, or all of sq_norm_X, R and G")
        sq_norm_X = float(np.dot(X.ravel(), X.ravel()))
        R = X @ B.T
        G = B @ B.T
    err = sq_norm_X - 2.0 * float(np.sum(A * R)) + float(np.sum((A @ G) * A))
    return max(err, 0.0)


def _sq_norm(X: np.ndarray) -> float:
    flat = X.reshape(-1)
    return float(np.dot(flat, flat))


# --------------------------------------------------------------------------- #
# initialisation
# --------------------------------------------------------------------------- #
def _furthest_sum(X: np.ndarray, M: int, rng: np.random.Generator) -> np.ndarray:
    """FurthestSum seeding (Morup & Hansen 2012): indices spread over the hull."""
    N = X.shape[0]
    sq = np.einsum("ij,ij->i", X, X)

    def dists(idx: int) -> np.ndarray:
        # Euclidean distance from every row to row `idx`.
        d2 = sq + sq[idx] - 2.0 * (X @ X[idx])
        return np.sqrt(np.maximum(d2, 0.0))

    start = int(rng.integers(N))
    chosen = [int(np.argmax(dists(start)))]  # furthest point from a random seed
    acc = dists(chosen[0])
    while len(chosen) < M:
        acc_masked = acc.copy()
        acc_masked[chosen] = -np.inf
        nxt = int(np.argmax(acc_masked))
        if not np.isfinite(acc_masked[nxt]):  # fewer distinct rows than M
            remaining = [i for i in range(N) if i not in chosen]
            if not remaining:
                break
            nxt = int(rng.choice(remaining))
        chosen.append(nxt)
        acc = acc + dists(nxt)
    while len(chosen) < M:  # N < M: repeat rows
        chosen.append(int(rng.integers(N)))
    return np.asarray(chosen[:M], dtype=int)


def init_basis(
    X: np.ndarray,
    M: int,
    method: str = "furthest_sum",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Build an initial basis ``B`` of shape ``(M, D)``.

    ``furthest_sum`` / ``kmeans`` / ``random_rows`` all place the basis on (or
    near) data points, which starts the search inside a sensible convex hull;
    ``svd`` uses the mean plus scaled leading right singular vectors.
    """
    if method not in _INIT_METHODS:
        raise ValueError(f"init must be one of {_INIT_METHODS}, got {method!r}")
    rng = np.random.default_rng() if rng is None else rng
    N, D = X.shape
    if M < 1:
        raise ValueError("M must be >= 1")

    if method == "furthest_sum":
        return X[_furthest_sum(X, M, rng)].astype(np.float64, copy=True)

    if method == "random_rows":
        replace = N < M
        idx = rng.choice(N, size=M, replace=replace)
        B = X[idx].astype(np.float64, copy=True)
        if M > 1:  # jitter so duplicate rows do not collapse the basis
            scale = 1e-3 * (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
            B += scale * rng.standard_normal(B.shape)
        return B

    if method == "kmeans":
        from sklearn.cluster import KMeans

        k = min(M, N)
        km = KMeans(n_clusters=k, n_init=4, random_state=int(rng.integers(2**31 - 1)))
        km.fit(X)
        B = km.cluster_centers_.astype(np.float64, copy=True)
        if k < M:
            extra = X[rng.choice(N, size=M - k, replace=True)]
            B = np.vstack([B, extra])
        return B

    # method == "svd"
    mean = X.mean(axis=0)
    Xc = X - mean
    k = min(M - 1, min(Xc.shape) - 1) if M > 1 else 0
    B = np.tile(mean, (M, 1)).astype(np.float64)
    if k > 0:
        # Economical: right singular vectors via the smaller Gram matrix.
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        for j in range(k):
            B[j + 1] = mean + S[j] / np.sqrt(max(N - 1, 1)) * Vt[j] * np.sqrt(M)
    if M > 1 and k == 0:
        B += 1e-3 * rng.standard_normal(B.shape)
    return B


# --------------------------------------------------------------------------- #
# A-step and B-step
# --------------------------------------------------------------------------- #
def solve_weights(
    X: np.ndarray | None = None,
    B: np.ndarray | None = None,
    *,
    R: np.ndarray | None = None,
    G: np.ndarray | None = None,
    sq_norm_X: float | None = None,
    A_init: np.ndarray | None = None,
    max_iter: int = 500,
    tol: float = 1e-9,
    monotone: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve ``min_A ||X - A B||_F^2`` s.t. rows of ``A`` on the simplex.

    Projected-gradient FISTA with adaptive restart.  ``R = X B^T`` and
    ``G = B B^T`` may be supplied to avoid recomputation.  Returns ``(A, info)``
    where ``info`` holds the final objective and iteration count.  (This is
    :func:`MotifCompendium.analysis.factorization.batched.a_step` with no batch dimensions.)
    """
    from .batched import a_step

    if R is None or G is None:
        if X is None or B is None:
            raise ValueError("provide X and B, or R and G")
        R = X @ B.T
        G = B @ B.T
    if sq_norm_X is None:
        sq_norm_X = _sq_norm(X) if X is not None else 0.0
    A0 = None if A_init is None else np.ascontiguousarray(A_init, dtype=np.float64)
    A, f, n_iter, conv = a_step(
        np.asarray(R, dtype=np.float64),
        np.asarray(G, dtype=np.float64),
        np.float64(sq_norm_X),
        A0,
        max_iter=max_iter,
        tol=tol,
        monotone=monotone,
    )
    return A, {"objective": float(f), "n_iter": int(n_iter), "converged": bool(conv)}


def solve_basis(
    A: np.ndarray, X: np.ndarray, ridge: float = 0.0, return_atx: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Closed-form B-step: minimum-norm solution of ``min_B ||X - A B||_F^2``.

    Solved through the ``M x M`` normal equations ``(A^T A) B = A^T X`` with
    ``lstsq`` (so a rank-deficient ``A`` -- e.g. an unused basis vector -- yields
    the least-norm solution instead of blowing up).  ``ridge > 0`` adds
    ``ridge * ||A^T A||`` to the diagonal for extra damping.

    With ``return_atx`` the ``A^T X`` product is returned as well, which lets the
    caller evaluate the objective in ``O(M D)`` instead of recomputing ``X B^T``
    (see :func:`_error_from_atx`).
    """
    AtA = A.T @ A
    AtX = A.T @ X
    if ridge > 0:
        AtA = AtA + ridge * float(np.trace(AtA)) / max(AtA.shape[0], 1) * np.eye(
            AtA.shape[0]
        )
    B, *_ = np.linalg.lstsq(AtA, AtX, rcond=None)
    return (B, AtX) if return_atx else B


def solve_basis_nonneg(
    A: np.ndarray,
    X: np.ndarray,
    B_init: np.ndarray | None = None,
    ridge: float = 0.0,
    max_iter: int = 500,
    tol: float = 1e-11,
) -> np.ndarray:
    """B-step with ``B >= 0``: ``min_B ||X - A B||_F^2`` s.t. ``B >= 0``.

    The 8-channel encoding makes every entry of ``X`` non-negative, so a signed
    basis is not needed and a non-negative one is what the data supports.  The
    problem separates by column, and each column is the same tiny non-negative
    quadratic program

        min_{b >= 0}  b^T G b - 2 c^T b,   G = A^T A (M x M),  c = (A^T X)_j

    so all ``D`` columns are solved at once with projected-gradient FISTA
    (adaptive restart) over the whole matrix -- ``O(M^2 D)`` per iteration after
    one ``O(N M D)`` product, i.e. no more expensive than the unconstrained
    step.  The objective differs from ``||X - A B||_F^2`` only by the constant
    ``||X||_F^2``, so monotone progress here is monotone progress there.
    (This is :func:`MotifCompendium.analysis.factorization.batched.b_step_nonneg` with no batch dimensions.)
    """
    from .batched import b_step_nonneg

    B0 = None if B_init is None else np.asarray(B_init, dtype=np.float64)
    return b_step_nonneg(
        np.asarray(A, dtype=np.float64),
        np.asarray(X, dtype=np.float64),
        B0,
        ridge=ridge,
        max_iter=max_iter,
        tol=tol,
    )


def _error_from_atx(sq_norm_X: float, B: np.ndarray, AtX: np.ndarray) -> float:
    """``||X - A B||_F^2`` when ``B`` is the exact least-squares solution.

    Then ``A^T (X - A B) = 0``, so both cross terms collapse to
    ``<B, A^T X>`` and the error is ``||X||^2 - <B, A^T X>`` -- an ``O(M D)``
    evaluation instead of another ``O(N M D)`` product.  Only valid for
    ``ridge == 0``.
    """
    return max(sq_norm_X - float(np.sum(B * AtX)), 0.0)


# --------------------------------------------------------------------------- #
# estimator
# --------------------------------------------------------------------------- #
@dataclass
class FactorizationResult:
    """Fitted factorization for one value of ``M``."""

    weights: np.ndarray  # (N, M) rows on the simplex
    components: np.ndarray  # (M, D) learned basis vectors
    error: float  # ||X - A B||_F^2
    sq_norm_X: float  # ||X||_F^2
    n_iter: int
    converged: bool
    init: str
    seed: int
    history: list[float] = field(default_factory=list)

    @property
    def n_components(self) -> int:
        return int(self.components.shape[0])

    @property
    def r2(self) -> float:
        """Fraction of the total (uncentred) sum of squares explained."""
        if self.sq_norm_X <= 0:
            return 1.0
        return 1.0 - self.error / self.sq_norm_X

    def component_mass(self) -> np.ndarray:
        """Total weight carried by each basis vector (``A.sum(axis=0)``)."""
        return self.weights.sum(axis=0)

    def effective_n_components(self, min_mass_frac: float = 1e-3) -> int:
        """Basis vectors that actually carry weight (mass fraction > threshold)."""
        mass = self.component_mass()
        total = mass.sum()
        if total <= 0:
            return 0
        return int(np.sum(mass / total > min_mass_frac))

    def reconstruct(self) -> np.ndarray:
        return self.weights @ self.components


class SimplexFactorization:
    """Fit ``X ~ A B`` with rows of ``A`` on the probability simplex.

    Parameters
    ----------
    n_components : int
        Number of basis vectors ``M``.
    max_iter, tol :
        Outer block-coordinate-descent budget and relative-improvement
        tolerance on ``||X - A B||_F^2``.
    inner_max_iter, inner_tol :
        Budget for the FISTA A-step.
    init : {'furthest_sum', 'kmeans', 'random_rows', 'svd'}
        Basis initialisation (see :func:`init_basis`).
    n_restarts : int
        Independent restarts; the fit with the lowest objective wins.
    reinit_unused : bool
        During the first half of the iterations, respawn a basis vector that has
        collapsed to (numerically) zero weight onto the worst-reconstructed
        example.  Helps escape the local minima that otherwise waste capacity.
    nonneg_basis : bool
        Constrain ``B >= 0`` (the default).  Under the 8-channel encoding every
        entry of ``X`` is non-negative, so a signed basis has nothing to
        represent; with ``A >= 0`` as well the reconstruction ``A B`` is then
        non-negative too, like the data.  Set ``False`` for signed inputs.
    ridge : float
        Optional relative damping in the B-step.
    random_state : int or None
        Seed for reproducibility.
    """

    def __init__(
        self,
        n_components: int,
        *,
        max_iter: int = 300,
        tol: float = 1e-8,
        inner_max_iter: int = 300,
        inner_tol: float = 1e-10,
        init: str = "furthest_sum",
        n_restarts: int = 1,
        reinit_unused: bool = True,
        nonneg_basis: bool = True,
        ridge: float = 0.0,
        random_state: int | None = None,
        verbose: bool = False,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        self.n_components = int(n_components)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.inner_max_iter = int(inner_max_iter)
        self.inner_tol = float(inner_tol)
        self.init = init
        self.n_restarts = max(int(n_restarts), 1)
        self.reinit_unused = bool(reinit_unused)
        self.nonneg_basis = bool(nonneg_basis)
        self.ridge = float(ridge)
        self.random_state = random_state
        self.verbose = bool(verbose)

    # -- public API -------------------------------------------------------- #
    def fit(
        self, X: np.ndarray, B_init: np.ndarray | None = None, backend: Any = None
    ) -> "SimplexFactorization":
        """Fit, keeping the best of ``n_restarts`` restarts.

        Runs the batched solver (:func:`MotifCompendium.analysis.factorization.batched.fit_problems`) on this one
        problem; ``backend`` (:func:`MotifCompendium.analysis.factorization.backend.get_backend`) can put it on a
        GPU.
        """
        from .batched import fit_problems

        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        (best,) = fit_problems(
            [X],
            self.n_components,
            B_inits=[B_init],
            init=self.init,
            n_restarts=self.n_restarts,
            max_iter=self.max_iter,
            tol=self.tol,
            inner_max_iter=self.inner_max_iter,
            inner_tol=self.inner_tol,
            reinit_unused=self.reinit_unused,
            nonneg_basis=self.nonneg_basis,
            ridge=self.ridge,
            random_state=self.random_state,
            backend=backend,
        )
        if self.verbose:
            for restart, err in enumerate(best._restart_errors):  # type: ignore[attr-defined]
                print(
                    f"    restart {restart}: error={err:.6g} "
                    f"r2={1 - err / max(best.sq_norm_X, 1e-300):.4f}"
                )
        self.result_ = best
        self.components_ = best.components
        self.weights_ = best.weights
        self.reconstruction_error_ = best.error
        self.sq_norm_X_ = best.sq_norm_X
        self.n_iter_ = best.n_iter
        self.history_ = best.history
        return self

    def fit_transform(
        self, X: np.ndarray, B_init: np.ndarray | None = None
    ) -> np.ndarray:
        return self.fit(X, B_init=B_init).weights_

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Simplex weights for new rows under the already-fitted basis."""
        if not hasattr(self, "components_"):
            raise RuntimeError("call fit() before transform()")
        X = np.ascontiguousarray(X, dtype=np.float64)
        A, _ = solve_weights(
            X,
            self.components_,
            sq_norm_X=_sq_norm(X),
            max_iter=max(self.inner_max_iter, 500),
            tol=self.inner_tol,
        )
        return A

    # -- internals --------------------------------------------------------- #
    @staticmethod
    def _respawn_dead_components(
        X: np.ndarray, A: np.ndarray, B: np.ndarray, min_mass: float = 1e-8
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Move zero-weight basis vectors onto the worst-fit examples."""
        from .batched import _respawn

        A2, B2, changed = _respawn(
            X[None, None],
            A[None, None],
            B[None, None],
            None,
            np.asarray([[X.shape[0]]]),
            np.asarray([[True]]),
            np,
            min_mass=min_mass,
        )
        return A2[0, 0], B2[0, 0], bool(changed[0, 0])
