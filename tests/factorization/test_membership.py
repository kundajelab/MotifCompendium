import numpy as np
import pytest

from MotifCompendium.analysis.factorization.membership import assign_membership, reference_set
from MotifCompendium.analysis.factorization.simplex import simplex_subset_references


def test_examples_sitting_on_a_reference_get_that_label():
    refs = simplex_subset_references(3)
    mem = assign_membership(refs, space="weights")
    assert list(mem.labels) == list(range(refs.shape[0]))
    np.testing.assert_allclose(mem.distance_to_assigned, 0.0, atol=1e-12)
    assert mem.n_clusters == refs.shape[0]
    assert mem.label_names[0] == "B0"
    assert mem.reference_names[-1] == "B0+B1+B2"


def test_vertex_and_edge_assignment_is_intuitive():
    A = np.array([[0.9, 0.05, 0.05], [0.45, 0.45, 0.1], [0.34, 0.33, 0.33]])
    mem = assign_membership(A, space="weights")
    assert list(mem.label_names) == ["B0", "B0+B1", "B0+B1+B2"]


def test_n_clusters_within_bounds(rng):
    for M in (1, 2, 3, 4):
        for N in (1, 3, 40):
            A = rng.dirichlet(np.ones(M), size=N)
            mem = assign_membership(A, space="weights")
            assert 1 <= mem.n_clusters <= min(N, 2**M - 1)
            assert mem.distances.shape == (N, 2**M - 1)


def test_reconstruction_distance_matches_brute_force(rng):
    B = rng.standard_normal((4, 30))
    X = rng.standard_normal((15, 30))
    A = rng.dirichlet(np.ones(4), size=15)
    mem = assign_membership(A, X=X, components=B, space="uniform")
    refs = simplex_subset_references(4)
    brute = np.linalg.norm(X[:, None, :] - (refs @ B)[None, :, :], axis=2)
    np.testing.assert_allclose(mem.distances, brute, atol=1e-8)
    np.testing.assert_array_equal(mem.labels, np.argmin(brute, axis=1))


@pytest.mark.parametrize("metric", ["euclidean", "l1", "cosine"])
def test_reconstruction_metrics_match_brute_force(rng, metric):
    B = rng.standard_normal((3, 12))
    X = rng.standard_normal((8, 12))
    A = rng.dirichlet(np.ones(3), size=8)
    mem = assign_membership(A, X=X, components=B, space="uniform", metric=metric)
    refs = simplex_subset_references(3)
    recon = refs @ B
    if metric == "euclidean":
        brute = np.linalg.norm(X[:, None, :] - recon[None, :, :], axis=2)
    elif metric == "l1":
        brute = np.abs(X[:, None, :] - recon[None, :, :]).sum(axis=2)
    else:
        num = X @ recon.T
        den = np.linalg.norm(X, axis=1)[:, None] * np.linalg.norm(recon, axis=1)[None, :]
        brute = 1.0 - num / den
    np.testing.assert_allclose(mem.distances, brute, atol=1e-8)


@pytest.mark.parametrize("metric", ["euclidean", "l1", "cosine"])
def test_weight_metrics_match_brute_force(rng, metric):
    A = rng.dirichlet(np.ones(4), size=10)
    mem = assign_membership(A, space="weights", metric=metric)
    refs = simplex_subset_references(4)
    if metric == "euclidean":
        brute = np.linalg.norm(A[:, None, :] - refs[None, :, :], axis=2)
    elif metric == "l1":
        brute = np.abs(A[:, None, :] - refs[None, :, :]).sum(axis=2)
    else:
        num = A @ refs.T
        den = np.linalg.norm(A, axis=1)[:, None] * np.linalg.norm(refs, axis=1)[None, :]
        brute = 1.0 - num / den
    np.testing.assert_allclose(mem.distances, brute, atol=1e-8)


def test_orthonormal_basis_makes_both_spaces_agree(rng):
    """With an orthonormal basis, reconstruction distance is (up to a constant)
    the weight distance, so the two assignments coincide."""
    Q = np.linalg.qr(rng.standard_normal((25, 4)))[0].T      # (4, 25), orthonormal rows
    A = rng.dirichlet(np.ones(4), size=50)
    X = A @ Q
    w = assign_membership(A, space="weights")
    r = assign_membership(A, X=X, components=Q, space="uniform")
    np.testing.assert_array_equal(w.labels, r.labels)


def test_max_subset_size_restricts_references():
    refs, names, sizes = reference_set(4, max_subset_size=2)
    assert refs.shape == (4 + 6, 4)
    assert sizes.max() == 2
    assert all("+" not in n for n in names[:4])
    A = np.full((3, 4), 0.25)
    mem = assign_membership(A, space="weights", max_subset_size=2)
    assert mem.distances.shape == (3, 10)
    assert mem.n_clusters == 1


def test_cluster_table_counts_add_up(rng):
    A = rng.dirichlet(np.ones(3), size=37)
    mem = assign_membership(A, space="weights")
    rows = mem.cluster_table()
    assert sum(r["n_members"] for r in rows) == 37
    assert len(rows) == mem.n_clusters
    assert all(0 < r["frac_members"] <= 1 for r in rows)
    assert all(r["mean_distance"] <= r["max_distance"] + 1e-12 for r in rows)


def test_errors_on_bad_arguments(rng):
    A = rng.dirichlet(np.ones(3), size=5)
    with pytest.raises(ValueError):
        assign_membership(A, space="uniform")
    with pytest.raises(ValueError):
        assign_membership(A, space="nope")
    with pytest.raises(ValueError):
        assign_membership(A, space="weights", metric="nope")
    with pytest.raises(ValueError):
        assign_membership(A, X=rng.standard_normal((5, 6)),
                          components=rng.standard_normal((2, 6)), space="uniform")


# --------------------------------------------------------------------------- #
# subset memberships (chosen per example like M) and their clean-ups
# --------------------------------------------------------------------------- #
from MotifCompendium.analysis.factorization.factorization import solve_weights  # noqa: E402
from MotifCompendium.analysis.factorization.membership import (  # noqa: E402
    _penalised_choice,
    cleanup_membership,
    face_losses,
    subset_choice,
    kmeans_reassign,
    merge_similar_clusters,
)


def _two_basis(rng, D=60):
    B = np.abs(rng.standard_normal((2, D)))
    B[0, D // 2:] *= 0.05                        # B0 lives in the first half,
    B[1, : D // 2] *= 0.05                       # B1 in the second
    return B


def test_face_losses_match_solving_each_subset(rng):
    B = np.abs(rng.standard_normal((4, 30)))
    A = rng.dirichlet(np.full(4, 0.5), size=25)
    X = A @ B + 0.05 * np.abs(rng.standard_normal((25, 30)))
    refs, _, _ = reference_set(4)
    L = face_losses(X, B, refs, weights=A)
    sq = float((X ** 2).sum())
    for j, r in enumerate(refs):
        BS = B[r > 0]
        W, _ = solve_weights(X, BS, sq_norm_X=sq, max_iter=5000, tol=1e-14)
        np.testing.assert_allclose(L[:, j], ((X - W @ BS) ** 2).sum(1), rtol=1e-8, atol=1e-10)


def test_a_basis_vector_joins_the_membership_only_above_alpha(rng):
    """Two basis vectors: B1 is in an example's membership exactly when dropping
    it costs more than alpha of that example's signal."""
    B = _two_basis(rng)
    w = np.linspace(0.5, 1.0, 26)
    A = np.column_stack([w, 1 - w])
    X = A @ B                                    # exact mixtures: B0 alone fits w = 1
    alpha = 0.05
    mem = assign_membership(A, X=X, components=B, space="subsets", alpha=alpha)
    L = face_losses(X, B, reference_set(2)[0], weights=A)    # columns: B0, B1, B0+B1
    keeps_B1 = L[:, 0] - L[:, 2] > alpha * (X ** 2).sum(1)
    assert list(mem.label_names) == ["B0+B1" if k else "B0" for k in keeps_B1]
    assert keeps_B1[0] and not keeps_B1[-1]                  # both labels occur
    np.testing.assert_allclose(mem.distance_to_assigned, np.sqrt(L[np.arange(len(X)), mem.labels]))
    with pytest.raises(ValueError, match="alpha"):
        assign_membership(A, X=X, components=B, space="subsets")


def test_kmeans_moves_a_misassigned_example_and_respects_the_threshold():
    X = np.array([[1.0, 0, 0], [0.98, 0.1, 0], [0.97, 0.12, 0.05], [0, 1.0, 0], [0.05, 0.99, 0]])
    start = np.array([0, 0, 1, 1, 1])                        # example 2 sits with the wrong group
    groups, it = kmeans_reassign(X, start)
    assert list(groups) == [0, 0, 0, 1, 1] and it >= 2
    held, _ = kmeans_reassign(X, start, assignment_threshold=2.0)   # cosine gains never reach 2
    assert list(held) == list(start)


def test_merge_combines_only_clusters_above_min_similarity():
    X = np.array([[1.0, 0, 0], [1.0, 0.05, 0], [0.98, 0.15, 0], [0, 0, 1.0], [0, 0.05, 1.0]])
    groups = np.array([0, 0, 1, 2, 2])                       # groups 0 and 1 are near-copies
    assert list(merge_similar_clusters(X, groups, 0.95)) == [0, 0, 0, 1, 1]
    assert list(merge_similar_clusters(X, groups, 0.9999)) == [0, 0, 1, 2, 2]


def test_cleanup_names_groups_by_their_centroid(rng):
    B = _two_basis(rng)
    A = np.array([[1.0, 0], [0.97, 0.03], [0.55, 0.45], [0.5, 0.5], [0, 1.0]])
    X = A @ B
    mem = assign_membership(A, X=X, components=B, space="subsets", alpha=0.05)
    out = cleanup_membership(mem, X=X, components=B, alpha=0.05, method="kmeans+merge",
                             min_similarity=0.99)
    assert out.cleanup == "kmeans+merge" and list(out.initial_labels) == list(mem.labels)
    assert list(out.label_names) == ["B0", "B0", "B0+B1", "B0+B1", "B1"]
    assert cleanup_membership(mem, X=X, components=B, alpha=0.05) is mem   # "none"
    with pytest.raises(ValueError, match="min_similarity"):
        cleanup_membership(mem, X=X, components=B, alpha=0.05, method="merge")
    w = assign_membership(A, space="weights")
    with pytest.raises(ValueError, match="subsets"):
        cleanup_membership(w, X=X, components=B, alpha=0.05, method="kmeans")


def _sparse_mixtures(rng, M=9, N=60, D=120):
    """Unit-norm basis vectors; every example uses 1-3 of them."""
    B = np.abs(rng.standard_normal((M, D))) * (rng.random((M, D)) < 0.3)
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    A = np.zeros((N, M))
    for i in range(N):
        k = rng.integers(1, 4)
        A[i, rng.choice(M, k, replace=False)] = rng.dirichlet(np.ones(k))
    X = A @ B + 0.01 * np.abs(rng.standard_normal((N, D)))
    return X, A, B


@pytest.mark.parametrize("max_subset_size", [None, 2])
def test_skipping_sets_that_cannot_win_changes_nothing(rng, max_subset_size):
    X, A, B = _sparse_mixtures(rng)
    refs, _, sizes = reference_set(B.shape[0], max_subset_size=max_subset_size)
    pen = 0.05 * (X ** 2).sum(1)
    full = face_losses(X, B, refs, weights=A)
    choice, loss = subset_choice(X, B, refs, pen, weights=A)
    assert np.array_equal(choice, _penalised_choice(full, sizes, pen))
    ran = ~np.isnan(loss)
    assert ran.mean() < (0.5 if max_subset_size is None else 1.0)   # sets were skipped
    assert ran[np.arange(len(X)), choice].all()          # never the chosen one
    np.testing.assert_allclose(loss[ran], full[ran], rtol=0, atol=1e-12)
    every, _ = subset_choice(X, B, refs, pen, weights=A, prune=False)
    assert np.array_equal(every, choice)


def test_cleanup_fills_the_distance_of_a_skipped_assigned_set(rng):
    X, A, B = _sparse_mixtures(rng)
    mem = assign_membership(A, X=X, components=B, space="subsets", alpha=0.05)
    assert np.isnan(mem.distances).any()
    out = cleanup_membership(mem, X=X, components=B, alpha=0.05, method="merge",
                             min_similarity=0.5)
    d = out.distance_to_assigned
    assert np.isfinite(d).all()
    full = face_losses(X, B, mem.references)
    np.testing.assert_allclose(d, np.sqrt(full[np.arange(len(X)), out.labels]), atol=1e-6)



def test_subset_choice_takes_cupy_arrays(rng):
    """The solver is array-module generic; on a GPU it must give the CPU answer."""
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no GPU")
    except Exception:
        pytest.skip("CuPy not available")
    from MotifCompendium.analysis.factorization.backend import get_backend

    get_backend("cuda:0")                                # CuPy set up as the solver uses it
    X, A, B = _sparse_mixtures(rng)
    refs, _, _ = reference_set(B.shape[0])
    pen = 0.05 * (X ** 2).sum(1)
    cpu, lc = subset_choice(X, B, refs, pen, weights=A)
    gpu, lg = subset_choice(cupy.asarray(X), cupy.asarray(B), refs, pen, weights=cupy.asarray(A))
    assert np.array_equal(cpu, gpu)
    np.testing.assert_array_equal(np.isnan(lc), np.isnan(lg))
    np.testing.assert_allclose(lg[~np.isnan(lg)], lc[~np.isnan(lc)], rtol=0, atol=1e-10)
