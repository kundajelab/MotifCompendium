import numpy as np
import pytest

from MotifCompendium.analysis.factorization.simplex import (
    project_to_simplex,
    simplex_subset_references,
    subset_labels,
)


def _reference_projection(v):
    """Slow but obviously-correct projection via bisection on the shift theta."""
    lo, hi = v.min() - 1.0, v.max()
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        s = np.maximum(v - mid, 0.0).sum()
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    return np.maximum(v - theta, 0.0)


def test_projection_is_on_simplex(rng):
    V = rng.standard_normal((200, 7)) * 5.0
    P = project_to_simplex(V)
    assert P.shape == V.shape
    assert (P >= -1e-12).all()
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)


def test_projection_matches_bisection_reference(rng):
    for m in (2, 3, 5, 9):
        V = rng.standard_normal((50, m)) * rng.uniform(0.1, 10.0)
        P = project_to_simplex(V)
        for i in range(V.shape[0]):
            np.testing.assert_allclose(P[i], _reference_projection(V[i]), atol=1e-9)


def test_projection_is_idempotent_on_the_simplex(rng):
    A = rng.dirichlet(np.ones(4), size=30)
    np.testing.assert_allclose(project_to_simplex(A), A, atol=1e-12)


def test_projection_is_the_closest_point(rng):
    """No random simplex point beats the projection in Euclidean distance."""
    v = rng.standard_normal(6) * 3.0
    p = project_to_simplex(v)
    cand = rng.dirichlet(np.ones(6), size=5000)
    d_p = np.linalg.norm(v - p)
    d_c = np.linalg.norm(cand - v, axis=1).min()
    assert d_p <= d_c + 1e-9


def test_projection_1d_and_m1():
    out = project_to_simplex(np.array([3.0, -1.0, 0.5]))
    assert out.ndim == 1
    np.testing.assert_allclose(out.sum(), 1.0)
    np.testing.assert_allclose(project_to_simplex(np.array([[7.0], [-3.0]])), [[1.0], [1.0]])


def test_reference_set_for_M3_matches_specification():
    refs = simplex_subset_references(3)
    assert refs.shape == (7, 3)
    expected = {
        (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5),
        (1 / 3, 1 / 3, 1 / 3),
    }
    got = {tuple(np.round(r, 12)) for r in refs}
    assert {tuple(np.round(e, 12)) for e in expected} == got
    np.testing.assert_allclose(refs.sum(axis=1), 1.0)


@pytest.mark.parametrize("M", [1, 2, 3, 4, 6])
def test_reference_count_is_2M_minus_1(M):
    refs = simplex_subset_references(M)
    assert refs.shape == (2**M - 1, M)
    np.testing.assert_allclose(refs.sum(axis=1), 1.0)
    assert len(subset_labels(M)) == refs.shape[0]
    assert subset_labels(3)[:3] == ["B0", "B1", "B2"]


def test_reference_rows_are_unique():
    refs = simplex_subset_references(5)
    assert len({tuple(np.round(r, 12)) for r in refs}) == refs.shape[0]
