import numpy as np
import pytest

from MotifCompendium.analysis.factorization.membership import reference_set
from MotifCompendium.analysis.factorization.naming import (
    basis_name,
    basis_names,
    display_map,
    membership_name,
    membership_names,
    reference_subsets,
)


def test_basis_names_with_and_without_labels():
    assert basis_names(3) == ["B0", "B1", "B2"]
    assert basis_names(3, ["CTCF", "", "GATA"]) == ["B0 (CTCF)", "B1", "B2 (GATA)"]
    # missing / None labels fall back to the bare id
    assert basis_name(1, ["CTCF", None]) == "B1"
    assert basis_name(4, ["CTCF"]) == "B4"


def test_membership_name_formats():
    labels = ["CTCF", "GATA", ""]
    assert membership_name(3, (0, 1), None) == "B0+B1"
    assert membership_name(3, (0, 1), labels) == "C3 (CTCF+GATA) = B0 (CTCF) + B1 (GATA)"
    assert membership_name(3, (0, 1), labels, style="short") == "C3 (CTCF+GATA)"
    # an unlabelled basis vector stands in for its own label
    assert membership_name(5, (0, 2), labels) == "C5 (CTCF+B2) = B0 (CTCF) + B2"
    assert membership_name(0, (0,), labels) == "C0 (CTCF) = B0 (CTCF)"
    with pytest.raises(ValueError):
        membership_name(0, (0,), labels, style="long")


def test_names_align_with_the_reference_set():
    refs, canonical, _ = reference_set(3)
    assert reference_subsets(refs)[3] == (0, 1)
    # without labels the display names are the canonical ids
    assert membership_names(refs) == canonical
    labels = ["A", "B", "C"]
    shown = membership_names(refs, labels, style="short")
    assert shown[:4] == ["C0 (A)", "C1 (B)", "C2 (C)", "C3 (A+B)"]
    assert shown[-1] == "C6 (A+B+C)"
    mapping = display_map(canonical, refs, labels)
    assert mapping["B0+B2"] == "C4 (A+C) = B0 (A) + B2 (C)"
    assert len(set(mapping.values())) == len(canonical)


def test_c_index_follows_a_truncated_reference_set():
    """With --max-subset-size the C-index is the index in the reduced set,
    i.e. the reference_index written to clusters.csv."""
    refs, canonical, _ = reference_set(4, max_subset_size=2)
    shown = membership_names(refs, ["w", "x", "y", "z"], style="short")
    assert len(shown) == 4 + 6
    assert shown[4] == "C4 (w+x)"
    assert shown[-1] == "C9 (y+z)"
    assert all(np.count_nonzero(r) <= 2 for r in refs)


def test_wrap_membership_name():
    from MotifCompendium.analysis.factorization.naming import wrap_membership_name

    full = "C3 (CTCF+GATA) = B0 (CTCF) + B1 (GATA)"
    assert wrap_membership_name(full) == "C3 (CTCF+GATA)\n= B0 (CTCF) + B1 (GATA)"
    assert wrap_membership_name("B0+B2") == "B0+B2"
