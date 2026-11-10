"""Per-round annotation (method="per_round"): a fixed number of rounds and the greedy max_composite_size=-1.

Adapted from next_version's tests/test_assign_label_submotifs.py (its
MotifCompendium.assign_label_from_motifs is method="per_round" here). Planted test: reference motifs are
written into otherwise-empty motifs at known positions, so the labels every round should find are known
exactly.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import MotifCompendium
import MotifCompendium.analysis.annotation as analysis_annotation

NAMES = ["CTCF", "GATA", "SP", "NFKB"]
W, L = 10, 80


def _references(seed=3):
    """Four distinct, high-information 10-bp motifs, shape (4, W, 4)."""
    rg = np.random.default_rng(seed)
    refs = np.full((len(NAMES), W, 4), 0.02)
    for m in range(len(NAMES)):
        refs[m, np.arange(W), rg.integers(0, 4, size=W)] = 0.94
    return refs


def _compendium(refs, layouts):
    """One motif per layout: a list of (reference index, start) sites (a negative index -k: reference k - 1
    reverse complemented; a site may run past the end)."""
    stack = np.zeros((len(layouts), L, 4))
    for n, sites in enumerate(layouts):
        for m, start in sites:
            site = refs[m] if m >= 0 else refs[-m - 1][::-1, ::-1]
            stack[n, start : start + W] += site[: L - start]
    meta = pd.DataFrame({"name": [f"motif{n}" for n in range(len(layouts))]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return MotifCompendium.build(stack, metadata=meta, safe=False)


def _annotate(mc, refs, max_rounds, min_score=0.5, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        analysis_annotation.annotate_from_labeled_motifs(
            mc, refs, NAMES,
            annotation_type="single" if max_rounds == 1 else "all",
            min_match_similarity=min_score, max_composite_size=max_rounds,
            save_images=kwargs.pop("save_images", False), method="per_round", **kwargs,
        )


def _label(mc, refs, max_rounds, min_score=0.5):
    _annotate(mc, refs, max_rounds, min_score)
    rounds = sorted(int(c[len("match_name"):]) for c in mc.columns() if c.startswith("match_name"))
    names = [[mc[f"match_name{i}"].iloc[n] for i in rounds] for n in range(len(mc))]
    scores = np.array([[mc[f"match_score{i}"].iloc[n] for i in rounds] for n in range(len(mc))])
    return rounds, names, scores


LAYOUTS = [
    [(0, 5)],                         # one site
    [(1, 5), (2, 40)],                # two sites
    [(0, 3), (1, 30), (3, 60)],       # three sites
]


# Adapted from next_version's tests/test_assign_label_submotifs.py
def test_greedy_finds_every_site_and_stops():
    refs = _references()
    rounds, names, scores = _label(_compendium(refs, LAYOUTS), refs, -1)
    # as many rounds as the most composite motif has sites, no empty extra round
    assert rounds == [0, 1, 2]
    found = [{x for x in row if x} for row in names]
    assert found == [{"CTCF"}, {"GATA", "SP"}, {"CTCF", "GATA", "NFKB"}]
    # each motif's matches come first, then empty labels and zero scores
    for row, sc in zip(names, scores):
        k = sum(bool(x) for x in row)
        assert all(row[:k]) and not any(row[k:])
        assert np.all(sc[:k] > 0) and np.all(sc[k:] == 0)


def test_greedy_agrees_with_enough_fixed_rounds():
    refs = _references()
    _, g_names, g_scores = _label(_compendium(refs, LAYOUTS), refs, -1)
    rounds, f_names, f_scores = _label(_compendium(refs, LAYOUTS), refs, 3)
    assert rounds == [0, 1, 2]
    assert g_names == f_names
    np.testing.assert_allclose(g_scores, f_scores, rtol=1e-6, atol=1e-7)


def test_fixed_rounds_keep_their_columns_even_when_empty():
    refs = _references()
    rounds, names, _ = _label(_compendium(refs, LAYOUTS), refs, 5)
    assert rounds == [0, 1, 2, 3, 4]
    assert not any(row[3] or row[4] for row in names)


def test_greedy_with_no_match_still_writes_round_zero():
    refs = _references()
    rounds, names, scores = _label(_compendium(refs, LAYOUTS), refs, -1, min_score=1.5)
    assert rounds == [0]
    assert not any(row[0] for row in names) and np.all(scores == 0)


def test_greedy_cap_warns(monkeypatch):
    refs = _references()
    monkeypatch.setattr(analysis_annotation, "GREEDY_MAX_SUBMOTIFS", 2)
    mc = _compendium(refs, LAYOUTS)
    with pytest.warns(RuntimeWarning, match="GREEDY_MAX_SUBMOTIFS"):
        analysis_annotation.annotate_from_labeled_motifs(
            mc, refs, NAMES, min_match_similarity=0.5, max_composite_size=-1, save_images=False,
            method="per_round",
        )
    assert "match_name1" in mc.columns() and "match_name2" not in mc.columns()


def test_invalid_rounds():
    refs = _references()
    mc = _compendium(refs, LAYOUTS)
    for bad in (0, -2, 1.5):
        with pytest.raises(ValueError):
            analysis_annotation.annotate_from_labeled_motifs(
                mc, refs, NAMES, min_match_similarity=0.5, max_composite_size=bad, save_images=False,
                method="per_round",
            )


def _rounds(mc, refs, max_rounds, min_score=0.5, **kwargs):
    _annotate(mc, refs, max_rounds, min_score, **kwargs)
    return sorted(int(c[len("match_name"):]) for c in mc.columns() if c.startswith("match_name"))


def test_rerun_with_fewer_rounds_drops_the_rest():
    # keep_other_rounds=False: a rerun with fewer rounds leaves no columns of the earlier call's extra rounds
    refs = _references()
    mc = _compendium(refs, LAYOUTS)
    assert _rounds(mc, refs, 3) == [0, 1, 2]
    assert _rounds(mc, refs, 1, keep_other_rounds=False) == [0]
    assert not any(c.startswith("match_") and c.endswith(("1", "2")) for c in mc.columns())


def test_rerun_keeps_other_rounds_by_default():
    # keep_other_rounds defaults to True: a rerun with fewer rounds leaves the earlier extra rounds
    refs = _references()
    mc = _compendium(refs, LAYOUTS)
    _rounds(mc, refs, 3)
    assert _rounds(mc, refs, 1) == [0, 1, 2]


def test_rerun_keep_other_rounds_redoes_round_zero_only():
    # Round 0 again (min_score 0: every motif named), rounds 1, 2 of the first call kept
    refs = _references()
    mc = _compendium(refs, LAYOUTS)
    _rounds(mc, refs, 3)
    first = mc.metadata.copy()
    assert _rounds(mc, refs, 1, min_score=0, keep_other_rounds=True) == [0, 1, 2]
    for col in ("match_name1", "match_score1", "match_name2", "match_score2"):
        assert first[col].equals(mc.metadata[col]), col
    fresh = _compendium(refs, LAYOUTS)
    _rounds(fresh, refs, 1, min_score=0)
    for col in ("match_name0", "match_score0"):
        assert fresh.metadata[col].equals(mc.metadata[col]), col


# The port's own checks
def test_options_need_their_method():
    refs = _references()
    mc = _compendium(refs, LAYOUTS)
    for kwargs in (dict(save_all_matches=True), dict(max_composite_size=-1), dict(keep_other_rounds=False),
                   dict(reference_logos={"logo (fwd)": [""] * 4, "logo (rev)": [""] * 4})):
        with pytest.raises(ValueError):
            analysis_annotation.annotate_from_labeled_motifs(
                mc, refs, NAMES, save_images=False, method="composite", **kwargs)
    for kwargs in (dict(annotation_type="homocomposite"), dict(multi_match=2), dict(method="rounds")):
        with pytest.raises(ValueError):
            analysis_annotation.annotate_from_labeled_motifs(
                mc, refs, NAMES, save_images=False, **{"method": "per_round", **kwargs})


def test_one_round_is_the_single_match():
    """Round 0 is the best single match: the label and similarity of annotation_type="single".

    (Without exact ties: two equally good references are ordered by index here and by v1's
    _top_k_per_row() there.)"""
    refs = _references()
    layouts = [[(0, 5)], [(1, 20)], [(-3, 50)], [(3, 33)], [(2, 60)]]
    mc = _compendium(refs, layouts)
    for unsigned in (True, False):
        _annotate(mc, refs, 1, label_unsigned=unsigned)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            analysis_annotation.annotate_from_labeled_motifs(
                mc, refs, NAMES, annotation_type="single", min_match_similarity=0.5, label_unsigned=unsigned,
                save_images=False, method="composite")
        assert mc["match_name0"].tolist() == mc["match_motifs_0"].tolist()
        np.testing.assert_allclose(mc["match_score0"], mc["match_similarity_0"], rtol=0, atol=1e-12)


def test_alignments_are_in_the_motif_positions():
    """A shorter reference, forward or reverse complemented: alignment_h is where it starts in the motif."""
    refs = _references()
    mc = _compendium(refs, [[(0, 5)], [(-1, 30)], [(2, 12), (-4, 55)]])
    _annotate(mc, refs, 2)
    assert mc["match_name0"].tolist()[:2] == ["CTCF", "CTCF"]
    assert mc["match_alignment_h0"].tolist()[:2] == [5, 30]
    assert mc["match_alignment_rc0"].tolist()[:2] == [False, True]
    found = {(mc[f"match_name{i}"][2], int(mc[f"match_alignment_h{i}"][2]), bool(mc[f"match_alignment_rc{i}"][2]))
             for i in range(2)}
    assert found == {("SP", 12, False), ("NFKB", 55, True)}


def test_stale_rounds_are_deleted():
    """keep_other_rounds=False deletes every column of the further rounds, logos included."""
    refs = _references()
    mc = _compendium(refs, LAYOUTS)
    logos = {"logo (fwd)": [f"fwd {x}" for x in NAMES], "logo (rev)": [f"rev {x}" for x in NAMES]}
    _annotate(mc, refs, 3, save_images=True, reference_logos=logos)
    assert "match_score2" in mc.columns() and "match_logo2" in mc.images()
    _annotate(mc, refs, 1, keep_other_rounds=False)
    assert [x for x in mc.images() if x.startswith("match_")] == ["match_logo0"]
    assert [c for c in mc.columns() if c.startswith("match_")] == [
        "match_score0", "match_name0", "match_alignment_h0", "match_alignment_rc0"]


def test_save_all_matches():
    refs = _references()
    refs_twice = np.concatenate([refs, refs])  # Every site matches two references
    mc = _compendium(refs, [[(0, 5)], [(1, 20)]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        analysis_annotation.annotate_from_labeled_motifs(
            mc, refs_twice, NAMES + [f"{x}_copy" for x in NAMES], min_match_similarity=0.8,
            max_composite_size=1, annotation_type="single", save_images=False, method="per_round",
            save_all_matches=True)
    assert [list(x) for x in mc["match_name0"]] == [["CTCF", "CTCF_copy"], ["GATA", "GATA_copy"]]
    assert all(len(s) == 2 and s[0] == s[1] for s in mc["match_score0"])


def test_reference_logos():
    """Matched reference motifs take the reference's logo in the orientation they matched in."""
    refs = _references()
    mc = _compendium(refs, [[(0, 5)], [(-2, 30)], [(0, L - 4)]])  # The last: 4 of 10 bp, no match at 0.9
    logos = {"logo (fwd)": [f"fwd {x}" for x in NAMES], "logo (rev)": [f"rev {x}" for x in NAMES]}
    _annotate(mc, refs, 1, min_score=0.9, save_images=True, reference_logos=logos)
    assert mc.get_images("match_logo0") == ["fwd CTCF", "rev GATA", None]


def test_from_compendium_uses_reference_logos():
    refs = _references()
    mc = _compendium(refs, [[(0, 5)], [(-2, 30)]])
    reference_mc = MotifCompendium.build(refs, pd.DataFrame({"name": NAMES}), safe=False)
    fwd, rev = [f"fwd {x}" for x in NAMES], [f"rev {x}" for x in NAMES]
    if hasattr(reference_mc, "set_images"):
        reference_mc.set_images("logo (fwd)", fwd)
        reference_mc.set_images("logo (rev)", rev)
    else:
        reference_mc._images["logo (fwd)"], reference_mc._images["logo (rev)"] = fwd, rev
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        analysis_annotation.annotate_from_compendium(
            mc, reference_mc, annotation_type="single", min_match_similarity=0.5, method="per_round")
    assert mc["match_name0"].tolist() == ["CTCF", "GATA"]
    assert mc.get_images("match_logo0") == ["fwd CTCF", "rev GATA"]
    with pytest.raises(ValueError):
        analysis_annotation.annotate_from_compendium(mc, reference_mc, use_reference_logos=True, method="composite")


def test_from_pfm_file(tmp_path):
    refs = _references()
    meme = tmp_path / "refs.meme.txt"
    with open(meme, "w") as f:
        f.write("MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n")
        for name, m in zip(NAMES, refs):
            f.write(f"MOTIF {name}\nletter-probability matrix: alength= 4 w= {W}\n")
            f.write("\n".join(" ".join(f"{v:.6f}" for v in row) for row in m) + "\n\n")
    for method, col in (("per_round", "match_name0"), ("composite", "match_motifs_0")):
        mc = _compendium(refs, [[(0, 5)], [(3, 40)]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            analysis_annotation.annotate_from_pfm_file(
                mc, str(meme), annotation_type="single", min_match_similarity=0.5, save_images=False,
                method=method)
        assert mc[col].tolist() == ["CTCF", "NFKB"]
