"""Cluster assignment from the simplex weights.

Once the basis ``B`` (``M x D``) and the weights ``A`` (``N x M``) are fitted,
every example gets a *membership*: a non-empty subset of the basis vectors.

``subsets`` (the default)
    The membership is chosen per example the way ``M`` is chosen for the whole
    matrix.  For every subset ``S``, ``loss_i(S)`` is the best fit of example
    ``i`` using only the basis vectors in ``S`` (simplex weights re-fitted on
    ``S``; the squared distance from ``x_i`` to that face of the basis simplex),
    and the membership minimises::

        loss_i(S) + alpha * ||x_i||^2 * |S|

    with the same relative ``alpha`` as the ``M`` selection: a basis vector is
    part of an example's membership only if it explains more than ``alpha`` of
    that example's signal.  "B0+B1" then means "needs both", in any proportion.

The other two spaces snap each example to the nearest *reference*
mixture.  The references are the uniform mixtures over every non-empty subset of
the ``M`` basis vectors -- the barycentres of the vertices, edges, faces, ... of
the simplex -- so for ``M = 3`` they are

    (1,0,0) (0,1,0) (0,0,1) (.5,.5,0) (.5,0,.5) (0,.5,.5) (1/3,1/3,1/3)

i.e. ``2**M - 1`` references, hence at most ``min(N, 2**M - 1)`` and at least one
non-empty head.

Two distance spaces are supported and both are exact:

``weights``
    distance between ``A[i]`` and the reference vector ``r``.
``uniform``
    distance between the flattened example ``X[i]`` and the reference's
    reconstruction ``r @ B``.  Computed as
    ``||x||^2 - 2 (X B^T) r + r^T (B B^T) r``, so it costs ``O(N M^2)`` and never
    materialises the ``(n_refs, D)`` reference reconstructions.  Note this equals
    the weight-space distance in the metric induced by the basis Gram matrix
    plus a per-example constant, so it accounts for correlated/unequally scaled
    basis vectors while weight space treats them as orthonormal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .simplex import simplex_subset_references, subset_labels

__all__ = [
    "MembershipResult",
    "reference_set",
    "assign_membership",
    "face_losses",
    "subset_choice",
    "CLEANUPS",
    "kmeans_reassign",
    "merge_similar_clusters",
    "cleanup_membership",
]

#: optional clean-ups of the ``subsets`` memberships (see :func:`cleanup_membership`)
CLEANUPS = ("none", "kmeans", "merge", "kmeans+merge")

_SPACES = ("weights", "uniform", "subsets")
_METRICS = ("euclidean", "l1", "cosine")


@dataclass
class MembershipResult:
    """Assignment of ``N`` examples to reference mixtures."""

    labels: np.ndarray  # (N,) index into `references`
    label_names: np.ndarray  # (N,) e.g. "B0+B2"
    distances: np.ndarray  # (N, n_refs) distance to every reference
    references: np.ndarray  # (n_refs, M) reference weights
    reference_names: list[str]
    space: str
    metric: str
    subset_sizes: np.ndarray = field(repr=False, default=None)  # (n_refs,)
    #: with a clean-up: the memberships before it, and which one ran
    initial_labels: np.ndarray | None = field(repr=False, default=None)
    cleanup: str = "none"

    @property
    def n_clusters(self) -> int:
        """Number of references that actually won at least one example."""
        return int(np.unique(self.labels).size)

    @property
    def distance_to_assigned(self) -> np.ndarray:
        return self.distances[np.arange(self.labels.size), self.labels]

    def cluster_table(self) -> list[dict[str, Any]]:
        """Per-occupied-cluster summary (JSON/CSV friendly)."""
        rows = []
        d = self.distance_to_assigned
        for ref_idx in np.unique(self.labels):
            sel = self.labels == ref_idx
            rows.append(
                {
                    "reference_index": int(ref_idx),
                    "membership": self.reference_names[int(ref_idx)],
                    "subset_size": (
                        int(self.subset_sizes[int(ref_idx)])
                        if self.subset_sizes is not None
                        else int(np.count_nonzero(self.references[int(ref_idx)]))
                    ),
                    "n_members": int(sel.sum()),
                    "frac_members": float(sel.mean()),
                    "mean_distance": float(d[sel].mean()),
                    "max_distance": float(d[sel].max()),
                }
            )
        rows.sort(key=lambda r: (-r["n_members"], r["reference_index"]))
        return rows


def reference_set(
    M: int, max_subset_size: int | None = None
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Reference weights, labels and subset sizes for ``M`` basis vectors.

    ``max_subset_size`` caps the number of basis vectors allowed to be mixed in a
    reference, which keeps the reference set tractable for large ``M``
    (``2**M - 1`` grows fast); ``None`` keeps all subsets.
    """
    refs = simplex_subset_references(M)
    names = subset_labels(M)
    sizes = np.count_nonzero(refs, axis=1)
    if max_subset_size is not None:
        if max_subset_size < 1:
            raise ValueError("max_subset_size must be >= 1")
        keep = sizes <= int(max_subset_size)
        refs = refs[keep]
        names = [n for n, k in zip(names, keep) if k]
        sizes = sizes[keep]
    return refs, names, sizes


def _pairwise_weight_distance(
    A: np.ndarray, refs: np.ndarray, metric: str
) -> np.ndarray:
    if metric == "euclidean":
        d2 = (
            np.einsum("ij,ij->i", A, A)[:, None]
            - 2.0 * (A @ refs.T)
            + np.einsum("ij,ij->i", refs, refs)[None, :]
        )
        return np.sqrt(np.maximum(d2, 0.0))
    if metric == "l1":
        return np.abs(A[:, None, :] - refs[None, :, :]).sum(axis=2)
    if metric == "cosine":
        an = np.linalg.norm(A, axis=1, keepdims=True)
        rn = np.linalg.norm(refs, axis=1, keepdims=True)
        num = A @ refs.T
        den = np.maximum(an * rn.T, 1e-30)
        return 1.0 - num / den
    raise ValueError(f"metric must be one of {_METRICS}, got {metric!r}")


def _pairwise_reconstruction_distance(
    X: np.ndarray, B: np.ndarray, refs: np.ndarray, metric: str
) -> np.ndarray:
    """Distance from each row of ``X`` to each reference reconstruction ``r @ B``."""
    G = B @ B.T
    XBt = X @ B.T  # (N, M)
    ref_sq = np.einsum("ij,jk,ik->i", refs, G, refs)  # ||r B||^2, (n_refs,)
    if metric == "euclidean":
        x_sq = np.einsum("ij,ij->i", X, X)
        d2 = x_sq[:, None] - 2.0 * (XBt @ refs.T) + ref_sq[None, :]
        return np.sqrt(np.maximum(d2, 0.0))
    if metric == "cosine":
        x_norm = np.linalg.norm(X, axis=1)
        num = XBt @ refs.T
        den = np.maximum(
            x_norm[:, None] * np.sqrt(np.maximum(ref_sq, 0.0))[None, :], 1e-30
        )
        return 1.0 - num / den
    if metric == "l1":
        # No low-rank shortcut for L1: materialise the reference reconstructions.
        recon = refs @ B  # (n_refs, D)
        out = np.empty((X.shape[0], recon.shape[0]), dtype=np.float64)
        for j in range(recon.shape[0]):
            out[:, j] = np.abs(X - recon[j]).sum(axis=1)
        return out
    raise ValueError(f"metric must be one of {_METRICS}, got {metric!r}")


def _to_numpy(a):
    return a.get() if type(a).__module__.startswith("cupy") else np.asarray(a)


def _face_fits(G, Q_host, x_sq, S: np.ndarray, a0, max_iter: int, tol: float):
    """``loss[i, s] = min_{a on the simplex} ||x_i - a B_S||^2`` for the faces ``S``.

    ``G = X B^T`` (n, M) and ``x_sq`` (n,) may be NumPy or CuPy arrays;
    ``Q_host = B B^T`` (M, M) and the faces ``S`` (n_S, k) are NumPy.  FISTA
    with exact simplex projection, batched over rows and faces; ``a0``
    (n, n_S, k) is the start, and a start is never returned worse than it came
    in.
    """
    from .backend import array_module
    from .simplex import project_to_simplex

    xp = array_module(G)
    n, k = G.shape[0], S.shape[1]
    Qk_host = Q_host[S[:, :, None], S[:, None, :]]  # (n_S, k, k)
    Qk = xp.asarray(Qk_host)
    gk = G[:, xp.asarray(S)]  # (n, n_S, k)

    def f(a):
        quad = xp.einsum("nsk,skl,nsl->ns", a, Qk, a)
        return x_sq[:, None] - 2.0 * xp.einsum("nsk,nsk->ns", a, gk) + quad

    if k == 1:
        return xp.maximum(f(xp.ones((n, S.shape[0], 1))), 0.0)
    lip = 2.0 * np.linalg.eigvalsh(Qk_host)[:, -1]
    step = xp.asarray(1.0 / np.maximum(lip, 1e-300))[None, :, None]
    a, y = a0, a0.copy()
    t = xp.ones((n, S.shape[0], 1), dtype=xp.float64)
    for _ in range(max_iter):
        grad = 2.0 * (xp.einsum("skl,nsl->nsk", Qk, y) - gk)
        a_new = project_to_simplex(y - step * grad)
        rs = xp.einsum("nsk,nsk->ns", y - a_new, a_new - a) > 0
        if not bool(rs.any()) and float(xp.max(xp.abs(a_new - y))) <= tol:
            a = a_new
            break
        rs3 = rs[..., None]
        t_new = 0.5 * (1.0 + xp.sqrt(1.0 + 4.0 * t * t))
        beta = (t - 1.0) / t_new
        a_next = xp.where(rs3, a, a_new)
        y = xp.where(rs3, a, a_new + beta * (a_new - a))
        t = xp.where(rs3, 1.0, t_new)
        a = a_next
    return xp.maximum(xp.minimum(f(a), f(a0)), 0.0)


def _face_start(weights, S: np.ndarray, n: int, xp):
    """Fitted weights restricted to each face and renormalised (else uniform)."""
    k = S.shape[1]
    if weights is None:
        return xp.full((n, S.shape[0], k), 1.0 / k)
    a0 = weights[:, xp.asarray(S)]
    tot = a0.sum(axis=-1, keepdims=True)
    return xp.where(tot > 0, a0 / xp.where(tot > 0, tot, 1.0), 1.0 / k)


def _gram(X, components):
    from .backend import array_module

    xp = array_module(X)
    X = xp.ascontiguousarray(xp.asarray(X, dtype=xp.float64))
    B = xp.ascontiguousarray(xp.asarray(components, dtype=xp.float64))
    return xp, X, B, X @ B.T, _to_numpy(B @ B.T), xp.einsum("ij,ij->i", X, X)


def face_losses(
    X: np.ndarray,
    components: np.ndarray,
    refs: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    max_iter: int = 1000,
    tol: float = 1e-12,
) -> np.ndarray:
    """Squared distance from every example to every face of the basis simplex.

    ``loss[i, s] = min_{a on the simplex} ||x_i - a B_S||^2``, where ``B_S`` are
    the basis vectors marked by ``refs[s]``.  Solved in Gram form -- only
    ``X B^T`` and ``B B^T`` are needed -- by FISTA with exact simplex
    projection, batched over examples and over all subsets of one size.  The
    fitted ``weights`` (restricted to ``S`` and renormalised) are the starting
    point, and a start is never returned worse than it came in, so the loss
    for the full set never exceeds the factorization's own.  Every face is
    solved; :func:`subset_choice` skips the ones that cannot win.
    """
    xp, X, B, G, Q, x_sq = _gram(X, components)
    W = None if weights is None else xp.asarray(weights, dtype=xp.float64)
    supp = np.asarray(refs) > 0
    sizes = supp.sum(axis=1)
    loss = np.empty((X.shape[0], supp.shape[0]), dtype=np.float64)
    for k in np.unique(sizes):
        idx = np.flatnonzero(sizes == k)
        S = np.stack([np.flatnonzero(supp[j]) for j in idx])
        L = _face_fits(G, Q, x_sq, S, _face_start(W, S, X.shape[0], xp), max_iter, tol)
        loss[:, idx] = _to_numpy(L)
    return loss


def subset_choice(
    X: np.ndarray,
    components: np.ndarray,
    refs: np.ndarray,
    penalty: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    prune: bool = True,
    max_iter: int = 1000,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """``argmin_S loss_i(S) + penalty_i |S|`` over the faces in ``refs``, exactly.

    Faces are evaluated smallest first.  Adding basis vectors never increases
    the loss, so every face scores at least ``loss_i(all) + penalty_i |S|``;
    once that bound reaches row ``i``'s best score, no face of that size or
    larger can win (ties go to fewer basis vectors), and the row stops.  The
    answer is the one :func:`face_losses` + :func:`_penalised_choice` gives.

    Returns the chosen reference index per row and the losses, ``NaN`` where a
    face was skipped.  ``X``, ``components`` and ``weights`` may be CuPy arrays.
    """
    xp, X, B, G, Q, x_sq = _gram(X, components)
    W = None if weights is None else xp.asarray(weights, dtype=xp.float64)
    N, M = X.shape[0], B.shape[0]
    supp = np.asarray(refs) > 0
    sizes = supp.sum(axis=1)
    pen = np.asarray(penalty, dtype=np.float64)
    loss = np.full((N, supp.shape[0]), np.nan)
    best = np.full(N, np.inf)
    choice = np.full(N, -1, dtype=np.int64)
    alive = np.ones(N, dtype=bool)
    if prune:
        # the lower bound: the best fit with every basis vector (a small slack
        # keeps it a bound when that fit is not solved to the last digit)
        everything = np.arange(M)[None, :]
        full = _to_numpy(
            _face_fits(
                G, Q, x_sq, everything, _face_start(W, everything, N, xp), max_iter, tol
            )
        )[:, 0]
        bound = np.maximum(full - 1e-9 * _to_numpy(x_sq), 0.0)
    for k in np.unique(sizes):
        if prune:
            alive &= bound + pen * k < best
        rows = np.flatnonzero(alive)
        if rows.size == 0:
            break
        idx = np.flatnonzero(sizes == k)
        S = np.stack([np.flatnonzero(supp[j]) for j in idx])
        r = xp.asarray(rows)
        Wr = None if W is None else W[r]
        L = _to_numpy(
            _face_fits(
                G[r], Q, x_sq[r], S, _face_start(Wr, S, rows.size, xp), max_iter, tol
            )
        )
        loss[np.ix_(rows, idx)] = L
        obj = L + pen[rows, None] * k
        j = np.argmin(obj, axis=1)  # ties within a size: reference order
        val = obj[np.arange(rows.size), j]
        better = val < best[rows]  # ties across sizes: the smaller set
        best[rows[better]] = val[better]
        choice[rows[better]] = idx[j[better]]
    return choice, loss


def _penalised_choice(
    loss: np.ndarray, sizes: np.ndarray, penalty: np.ndarray
) -> np.ndarray:
    """argmin_S loss[i, S] + penalty[i] * |S|; ties go to fewer basis vectors."""
    obj = loss + penalty[:, None] * sizes[None, :]
    best = obj.min(axis=1, keepdims=True)
    return np.argmin(
        np.where(obj <= best, sizes[None, :], np.iinfo(np.int64).max), axis=1
    )


def assign_membership(
    weights: np.ndarray,
    *,
    X: np.ndarray | None = None,
    components: np.ndarray | None = None,
    space: str = "weights",
    metric: str = "euclidean",
    max_subset_size: int | None = None,
    alpha: float | None = None,
) -> MembershipResult:
    """Assign every example to its closest reference mixture.

    Parameters
    ----------
    weights : ndarray, shape (N, M)
        Fitted simplex weights (rows sum to one).
    X, components :
        Required for ``space='uniform'``: the flattened data ``(N, D)``
        and the learned basis ``(M, D)``.
    space : {'weights', 'uniform', 'subsets'}
        How memberships are chosen (see module docstring).
    metric : {'euclidean', 'l1', 'cosine'}
        For ``weights`` / ``uniform``; ``subsets`` is always Euclidean.
    max_subset_size : int, optional
        Cap on how many basis vectors a reference may mix.
    alpha : float
        For ``space='subsets'``: penalty per basis vector, as a fraction of each
        example's ``||x_i||^2`` (the run's ``alpha``).

    Returns
    -------
    MembershipResult
    """
    A = np.ascontiguousarray(weights, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError(f"weights must be 2-D, got shape {A.shape}")
    M = A.shape[1]
    if space not in _SPACES:
        raise ValueError(f"space must be one of {_SPACES}, got {space!r}")

    refs, names, sizes = reference_set(M, max_subset_size=max_subset_size)

    if space == "weights":
        dist = _pairwise_weight_distance(A, refs, metric)
    elif space == "subsets":
        if X is None or components is None:
            raise ValueError("space='subsets' needs both X and components")
        if alpha is None or not np.isfinite(alpha) or alpha < 0:
            raise ValueError(
                "space='subsets' needs alpha >= 0 (penalty per basis vector)"
            )
        X = np.ascontiguousarray(X, dtype=np.float64)
        B = np.ascontiguousarray(components, dtype=np.float64)
        if B.shape[0] != M:
            raise ValueError(
                f"components has {B.shape[0]} rows but weights has {M} columns"
            )
        labels, loss = subset_choice(
            X, B, refs, float(alpha) * np.einsum("ij,ij->i", X, X), weights=A
        )
        return MembershipResult(
            labels=labels.astype(np.int64),
            label_names=np.asarray([names[i] for i in labels], dtype=object),
            distances=np.sqrt(loss),  # distance to each face; NaN if skipped
            references=refs,
            reference_names=names,
            space=space,
            metric="euclidean",
            subset_sizes=sizes,
        )
    else:
        if X is None or components is None:
            raise ValueError("space='uniform' needs both X and components")
        X = np.ascontiguousarray(X, dtype=np.float64)
        B = np.ascontiguousarray(components, dtype=np.float64)
        if B.shape[0] != M:
            raise ValueError(
                f"components has {B.shape[0]} rows but weights has {M} columns"
            )
        dist = _pairwise_reconstruction_distance(X, B, refs, metric)

    labels = np.argmin(dist, axis=1).astype(np.int64)
    label_names = np.asarray([names[i] for i in labels], dtype=object)
    return MembershipResult(
        labels=labels,
        label_names=label_names,
        distances=dist,
        references=refs,
        reference_names=names,
        space=space,
        metric=metric,
        subset_sizes=sizes,
    )


# --------------------------------------------------------------------------- #
# clean-ups of the subset memberships
# --------------------------------------------------------------------------- #
def _cosine_to(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Cosine similarity of every row of ``X`` to every row of ``C``."""
    xn = np.linalg.norm(X, axis=1)
    cn = np.linalg.norm(C, axis=1)
    return (X @ C.T) / np.maximum(xn[:, None] * cn[None, :], 1e-300)


def _centroids(X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Mean row of each group (``groups`` contiguous 0..k-1)."""
    k = int(groups.max()) + 1
    C = np.zeros((k, X.shape[1]))
    np.add.at(C, groups, X)
    return C / np.bincount(groups, minlength=k)[:, None]


def _remap(groups: np.ndarray) -> np.ndarray:
    return np.unique(groups, return_inverse=True)[1]


def kmeans_reassign(
    X: np.ndarray,
    groups: np.ndarray,
    *,
    assignment_threshold: float = 0.0,
    max_iterations: int = 100,
    tol: float = 1e-9,
) -> tuple[np.ndarray, int]:
    """Nearest-centroid reassignment, started from ``groups`` (k = its groups).

    Mirrors MotifCompendium's ``k_centroids`` clustering with an initial
    clustering: each iteration takes every group's mean row as its centroid and
    moves an example to its most similar centroid (cosine) only if that beats
    its current centroid by at least ``assignment_threshold``.  It stops when
    nothing moves, when the groups repeat (a cycle) or the score -- the summed
    similarity of every example to its centroid -- stops improving by ``tol``,
    and returns the best-scoring grouping.  Groups left empty are dropped.
    Returns the groups (contiguous) and the iterations run.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    g = _remap(np.asarray(groups))
    best, best_score, prev, seen = g, -np.inf, -np.inf, set()
    rows = np.arange(X.shape[0])
    it = 0
    for it in range(1, int(max_iterations) + 1):
        S = _cosine_to(X, _centroids(X, g))  # (N, k)
        hyp = S.argmax(axis=1)
        move = S[rows, hyp] - S[rows, g] >= assignment_threshold
        new = np.where(move, hyp, g)
        score = float(S[rows, new].sum())
        if score > best_score:
            best, best_score = new, score
        if np.array_equal(new, g):
            break
        nxt = _remap(new)
        key = nxt.tobytes()
        if key in seen or score <= prev + tol:
            break
        seen.add(key)
        prev, g = score, nxt
    return _remap(best), it


def merge_similar_clusters(
    X: np.ndarray, groups: np.ndarray, min_similarity: float
) -> np.ndarray:
    """Merge groups whose centroids have cosine similarity > ``min_similarity``:
    the most similar pair first, centroids recomputed, until no pair is above."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    g = _remap(np.asarray(groups))
    while int(g.max()) >= 1:
        C = _centroids(X, g)
        S = _cosine_to(C, C)
        np.fill_diagonal(S, -np.inf)
        j, k = np.unravel_index(int(np.argmax(S)), S.shape)
        if S[j, k] <= min_similarity:
            break
        g = _remap(np.where(g == max(j, k), min(j, k), g))
    return g


def _name_groups(
    X: np.ndarray,
    B: np.ndarray,
    groups: np.ndarray,
    refs: np.ndarray,
    sizes: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Membership (reference index) of every group: the subset rule applied to
    the group's centroid -- the basis vectors that each explain more than
    ``alpha`` of its average example."""
    C = _centroids(X, groups)
    choice, _ = subset_choice(C, B, refs, float(alpha) * np.einsum("ij,ij->i", C, C))
    return choice


def _fill_assigned(X, B, refs, labels, distances):
    """Distances to the assigned faces that were skipped (NaN), e.g. after a
    clean-up moved an example to a face its own search had ruled out."""
    dist = distances.copy()
    rows_all = np.arange(labels.size)
    missing = np.isnan(dist[rows_all, labels])
    if missing.any():
        xp, X, B, G, Q, x_sq = _gram(X, B)
        for j in np.unique(labels[missing]):
            rows = np.flatnonzero(missing & (labels == j))
            S = np.flatnonzero(np.asarray(refs[j]) > 0)[None, :]
            r = xp.asarray(rows)
            L = _face_fits(
                G[r], Q, x_sq[r], S, _face_start(None, S, rows.size, xp), 1000, 1e-12
            )
            dist[rows, j] = np.sqrt(_to_numpy(L)[:, 0])
    return dist


def cleanup_membership(
    result: MembershipResult,
    *,
    X: np.ndarray,
    components: np.ndarray,
    alpha: float,
    method: str = "none",
    min_similarity: float | None = None,
    assignment_threshold: float = 0.0,
) -> MembershipResult:
    """Clean up ``subsets`` memberships across examples.

    ``kmeans``
        :func:`kmeans_reassign`, started from the memberships.
    ``merge``
        :func:`merge_similar_clusters` at ``min_similarity``.
    ``kmeans+merge``
        both, in that order.

    Each resulting group is then named by the subset rule applied to its
    centroid (:func:`_name_groups`); groups that get the same name are one
    membership.  Distances stay those to each face, so ``distance_to_assigned``
    is how far an example is from its group's membership.
    """
    if method not in CLEANUPS:
        raise ValueError(f"cleanup must be one of {CLEANUPS}, got {method!r}")
    if method == "none":
        return result
    if result.space != "subsets":
        raise ValueError("membership clean-up starts from 'subsets' memberships")
    if "merge" in method and min_similarity is None:
        raise ValueError("merging clusters needs min_similarity")
    X = np.ascontiguousarray(X, dtype=np.float64)
    groups = _remap(result.labels)
    if "kmeans" in method:
        groups, _ = kmeans_reassign(
            X, groups, assignment_threshold=assignment_threshold
        )
    if "merge" in method:
        groups = merge_similar_clusters(X, groups, float(min_similarity))
    names = _name_groups(
        X,
        np.asarray(components, dtype=np.float64),
        groups,
        result.references,
        result.subset_sizes,
        alpha,
    )
    labels = names[groups].astype(np.int64)
    return MembershipResult(
        labels=labels,
        label_names=np.asarray(
            [result.reference_names[i] for i in labels], dtype=object
        ),
        distances=_fill_assigned(
            X, components, result.references, labels, result.distances
        ),
        references=result.references,
        reference_names=result.reference_names,
        space=result.space,
        metric=result.metric,
        subset_sizes=result.subset_sizes,
        initial_labels=result.labels,
        cleanup=method,
    )
