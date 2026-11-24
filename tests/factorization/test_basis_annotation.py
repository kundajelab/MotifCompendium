"""Basis annotation through MotifCompendium.

The planted tests put known reference motifs into otherwise-empty basis
vectors, so the expected label of every basis vector is known exactly.
"""

import csv
import os

import h5py
import numpy as np
import pytest

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from MotifCompendium.analysis.factorization.annotation import (  # noqa: E402
    DEFAULT_MAX_SUBMOTIFS,
    annotate_basis,
    annotate_many,
    basis_motifs,
    build_basis_compendium,
    check_projected,
    detect_reference_kind,
    load_reference,
    projection_from_scores,
    projection_from_sequence,
    save_basis_compendium,
)
from MotifCompendium.analysis.factorization.channels import shap_4_to_8, shap_8_to_4_signed  # noqa: E402
from MotifCompendium.analysis.factorization.io import read_model_h5, read_shap  # noqa: E402
from MotifCompendium.analysis.factorization.pipeline import RunConfig, annotate_saved_run, run_one, save_run  # noqa: E402

NAMES = ("CTCF", "GATA", "SP")
W, L = 10, 60


def _pwms(seed=3):
    """Three distinct, high-information 10-bp PWMs, shape (3, W, 4)."""
    rg = np.random.default_rng(seed)
    out = np.full((len(NAMES), W, 4), 0.02)
    for m in range(len(NAMES)):
        out[m, np.arange(W), rg.integers(0, 4, size=W)] = 0.94
    return out


def write_meme(path, pwms, names=NAMES):
    with open(path, "w") as fh:
        fh.write("MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n")
        fh.write("Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n")
        for i, (pwm, name) in enumerate(zip(pwms, names)):
            fh.write(f"MOTIF {name}\n")
            fh.write(f"letter-probability matrix: alength= 4 w= {len(pwm)} nsites= 20 E= 0\n")
            for row in pwm:
                fh.write(" ".join(f"{v:.4f}" for v in row) + "\n")
            fh.write("\n")
    return str(path)


def write_pfm(path, pwms, names=NAMES, blank_lines=False):
    with open(path, "w") as fh:
        for pwm, name in zip(pwms, names):
            fh.write(f">{name}\n")
            for row in pwm:
                fh.write(" ".join(f"{v:.4f}" for v in row) + "\n")
            if blank_lines:
                fh.write("\n")
    return str(path)


def write_modisco(path, pwms, seed=5):
    """Minimal TF-MoDISco layout: pos_patterns/pattern_i/seqlets/{contrib_scores,start}."""
    rg = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        g = f.create_group("pos_patterns")
        for i, pwm in enumerate(pwms):
            s = g.create_group(f"pattern_{i}").create_group("seqlets")
            seqlets = pwm[None] * rg.uniform(0.8, 1.2, size=(12, 1, 1))
            s.create_dataset("contrib_scores", data=seqlets)
            s.create_dataset("start", data=rg.integers(150, 250, size=12))
            s.create_dataset("n_seqlets", data=[12])
    return str(path)




def _consensus(pwm):
    return "".join("ACGT"[i] for i in pwm.argmax(axis=1))


def _revcomp(seq):
    return seq[::-1].translate(str.maketrans("ACGT", "TGCA"))


@pytest.fixture
def pwms():
    return _pwms()


@pytest.fixture
def planted(pwms):
    """A cCRE sequence with CTCF at 12 and SP (reverse strand) at 35, and a
    hypothetical (3, 8, L) basis: B0 scores the CTCF PWM over all four bases at
    its site, B1 the reverse complement of SP at its site, B2 is zero."""
    rg = np.random.default_rng(9)
    seq = list(rg.choice(list("ACGT"), size=L))
    seq[12 : 12 + W] = _consensus(pwms[0])
    seq[35 : 35 + W] = _revcomp(_consensus(pwms[2]))
    seq = "".join(seq)
    B4 = np.zeros((3, 4, L))
    B4[0, :, 12 : 12 + W] = pwms[0].T
    B4[1, :, 35 : 35 + W] = pwms[2][::-1, ::-1].T
    return shap_4_to_8(B4), projection_from_sequence(seq), seq


def test_detect_reference_kind(tmp_path, pwms):
    assert detect_reference_kind(write_meme(tmp_path / "ref.txt", pwms)) == "meme"
    assert detect_reference_kind(write_pfm(tmp_path / "PFM.txt", pwms)) == "pfm"
    assert detect_reference_kind(write_modisco(tmp_path / "m.h5", pwms)) == "modisco"
    mc = build_basis_compendium(np.transpose(pwms, (0, 2, 1)), names=list(NAMES))
    mc.save(str(tmp_path / "ref.mc"))
    assert detect_reference_kind(str(tmp_path / "ref.mc")) == "mc"
    other = tmp_path / "notes.txt"
    other.write_text("hello\n")
    with pytest.raises(ValueError):
        detect_reference_kind(str(other))
    with pytest.raises(FileNotFoundError):
        detect_reference_kind(str(tmp_path / "missing.meme"))


def test_basis_motifs_folds_channels_and_projects(planted):
    basis, proj, _ = planted
    full = basis_motifs(basis)
    assert full.shape == (3, L, 4)
    np.testing.assert_allclose(full, np.transpose(shap_8_to_4_signed(basis), (0, 2, 1)))
    m = basis_motifs(basis, projection=proj)
    np.testing.assert_allclose(m, full * proj.T[None])
    assert (np.count_nonzero(m, axis=2) <= 1).all()          # one base per position
    with pytest.raises(ValueError):
        basis_motifs(basis, projection=proj[:, :-1])


def test_projection_from_scores_reads_the_scored_base(planted):
    _, proj, seq = planted
    rg = np.random.default_rng(1)
    X = rg.standard_normal((5, 4, L)) * proj[None]            # projected scores
    X[:, :, :3] = 0.0                                         # no signal anywhere
    implied = projection_from_scores(X)
    np.testing.assert_array_equal(implied[:, 3:], proj[:, 3:])
    assert implied[:, :3].sum() == 0
    assert check_projected(X) == 0.0
    with pytest.raises(ValueError, match="hypothetical"):
        check_projected(rg.standard_normal((5, 4, L)))


def test_annotation_requires_a_projection(tmp_path, pwms, planted):
    basis, _, _ = planted
    ref = load_reference(write_meme(tmp_path / "r.meme", pwms))
    with pytest.raises(ValueError, match="projected"):
        annotate_basis(basis, ref, projection=None)


@pytest.mark.parametrize(
    "fmt", ["meme", "pfm_upper", "pfm_under_meme_dir", "pfm_blank_lines"]
)
def test_planted_motifs_get_their_labels(tmp_path, pwms, planted, fmt):
    """Text references load whatever they are called (the format is read from
    the contents), with or without blank lines, and a PFM file keeps its last
    motif."""
    basis, proj, _ = planted
    if fmt == "meme":
        path = write_meme(tmp_path / "motifs.txt", pwms)
    elif fmt == "pfm_upper":
        path = write_pfm(tmp_path / "PFM.txt", pwms)
    elif fmt == "pfm_blank_lines":
        path = write_pfm(tmp_path / "motifs.pfm", pwms, blank_lines=True)
    else:
        d = tmp_path / "meme-chip"
        d.mkdir()
        path = write_pfm(d / "jaspar.pfm", pwms)
    ref = load_reference(path)
    assert ref.n_motifs == 3
    ann = annotate_basis(basis, ref, projection=proj, min_score=0.8)
    assert ann.labels == ["CTCF", "SP", ""]
    assert ann.n_labeled == 2 and ann.projected_from == "fasta"
    assert ann.match_scores[0, 0] > 0.9 and ann.match_scores[1, 0] > 0.9
    assert bool(ann.match_alignment_rc[1, 0]) != bool(ann.match_alignment_rc[0, 0])
    assert ann.match_scores[2, 0] == 0.0


def test_projection_is_what_makes_the_match(tmp_path, pwms):
    """Hypothetical scores flat across the four bases carry no motif; the site
    is only visible through the reference sequence, i.e. after projection.
    (Unprojected, the flat site has zero information content: it has nothing to
    match and must come out unlabelled.)"""
    ref = load_reference(write_meme(tmp_path / "r.meme", pwms))
    rg = np.random.default_rng(4)
    seq = list(rg.choice(list("ACGT"), size=L))
    seq[20 : 20 + W] = _consensus(pwms[0])
    seq = "".join(seq)
    B4 = np.zeros((1, 4, L))
    B4[0, :, 20 : 20 + W] = 1.0
    B = shap_4_to_8(B4)
    flat = annotate_basis(B, ref, projection=np.ones((4, L)), min_score=0.8)
    proj = annotate_basis(B, ref, projection=projection_from_sequence(seq), min_score=0.8)
    assert flat.labels == [""]
    assert proj.labels == ["CTCF"] and proj.match_scores[0, 0] > 0.95


def test_min_score_leaves_weak_matches_unlabelled(tmp_path, pwms, planted):
    basis, proj, _ = planted
    ref = load_reference(write_meme(tmp_path / "r.meme", pwms))
    B = basis.copy()
    rg = np.random.default_rng(0)
    # bury the CTCF site in diffuse signal carrying most of the energy
    B[0] += shap_4_to_8(rg.uniform(0, 0.6, size=(1, 4, L)))[0]
    loose = annotate_basis(B, ref, projection=proj, min_score=0.0, max_submotifs=1)
    strict = annotate_basis(B, ref, projection=proj, min_score=0.9, max_submotifs=1)
    assert loose.labels[0] == "CTCF" and loose.match_scores[0, 0] < 0.9
    assert strict.labels[0] == "" and strict.labels[1] == "SP"


def test_composite_basis_gets_two_labels(tmp_path, pwms):
    ref = load_reference(write_meme(tmp_path / "r.meme", pwms))
    rg = np.random.default_rng(6)
    seq = list(rg.choice(list("ACGT"), size=L))
    seq[5 : 5 + W] = _consensus(pwms[0])
    seq[40 : 40 + W] = _consensus(pwms[1])
    seq = "".join(seq)
    B4 = np.zeros((1, 4, L))
    B4[0, :, 5 : 5 + W] = pwms[0].T
    B4[0, :, 40 : 40 + W] = pwms[1].T
    ann = annotate_basis(shap_4_to_8(B4), ref, projection=projection_from_sequence(seq),
                         min_score=0.5, max_submotifs=2)
    assert ann.match_names.shape == (1, 2)
    assert set(ann.labels[0].split(" & ")) == {"CTCF", "GATA"}


def _three_sites(pwms, seed=6):
    """One basis vector carrying CTCF, GATA and SP, and its projection."""
    rg = np.random.default_rng(seed)
    seq = list(rg.choice(list("ACGT"), size=L))
    B4 = np.zeros((1, 4, L))
    for m, start in enumerate((2, 24, 46)):
        seq[start : start + W] = _consensus(pwms[m])
        B4[0, :, start : start + W] = pwms[m].T
    return shap_4_to_8(B4), projection_from_sequence("".join(seq))


def test_default_takes_up_to_three_labels(tmp_path, pwms):
    ref = load_reference(write_meme(tmp_path / "r.meme", pwms))
    B, proj = _three_sites(pwms)
    assert DEFAULT_MAX_SUBMOTIFS == 3
    ann = annotate_basis(B, ref, projection=proj, min_score=0.5)
    assert ann.match_names.shape == (1, 3) and ann.max_submotifs == 3
    assert set(ann.labels[0].split(" & ")) == set(NAMES)
    one = annotate_basis(B, ref, projection=proj, min_score=0.5, max_submotifs=1)
    assert one.match_names.shape == (1, 1) and one.labels[0] in NAMES
    # fixed rounds keep their columns even where nothing matched
    five = annotate_basis(B, ref, projection=proj, min_score=0.5, max_submotifs=5)
    assert five.match_names.shape == (1, 5) and not any(five.match_names[0, 3:])
    assert five.labels == ann.labels


def test_greedy_matches_until_no_match_is_left(tmp_path, pwms, planted):
    ref = load_reference(write_meme(tmp_path / "r.meme", pwms))
    B3, proj3 = _three_sites(pwms)
    basis, proj, _ = planted
    greedy = annotate_basis(B3, ref, projection=proj3, min_score=0.5, max_submotifs=-1)
    assert greedy.match_names.shape == (1, 3) and greedy.max_submotifs == -1
    assert set(greedy.labels[0].split(" & ")) == set(NAMES)
    one_site = annotate_basis(basis, ref, projection=proj, min_score=0.5, max_submotifs=-1)
    assert one_site.match_names.shape == (3, 1)     # no empty extra round
    assert one_site.labels == ["CTCF", "SP", ""]
    # labelled together, each cCRE keeps the rounds it needs, as when alone
    many = annotate_many([basis, B3], [proj, proj3], ref, min_score=0.5, max_submotifs=-1)
    for got, alone in zip(many, (one_site, greedy)):
        assert got.labels == alone.labels
        assert got.match_names.shape == alone.match_names.shape
        np.testing.assert_allclose(got.match_scores, alone.match_scores, rtol=1e-6)
        assert [c for c in got.compendium.metadata.columns if c.startswith("match_")] == \
            [c for c in alone.compendium.metadata.columns if c.startswith("match_")]


def test_greedy_round_cap_warning_is_not_silenced(tmp_path, pwms, monkeypatch):
    import MotifCompendium.analysis.annotation as mc_annotation

    ref = load_reference(write_meme(tmp_path / "r.meme", pwms))
    B3, proj3 = _three_sites(pwms)
    monkeypatch.setattr(mc_annotation, "GREEDY_MAX_SUBMOTIFS", 2)
    with pytest.warns(RuntimeWarning, match="greedy matching stopped"):
        ann = annotate_basis(B3, ref, projection=proj3, min_score=0.5, max_submotifs=-1)
    assert ann.match_names.shape == (1, 2)


def test_annotate_many_matches_annotate_basis(tmp_path, pwms, planted):
    ref = load_reference(write_meme(tmp_path / "r.meme", pwms))
    B3, proj3 = _three_sites(pwms)
    basis, proj, _ = planted
    many = annotate_many([basis, B3], [proj, proj3], ref, min_score=0.5)
    for got, (b, p) in zip(many, ((basis, proj), (B3, proj3))):
        alone = annotate_basis(b, ref, projection=p, min_score=0.5)
        assert got.labels == alone.labels and got.match_names.shape == alone.match_names.shape
        np.testing.assert_allclose(got.match_scores, alone.match_scores, rtol=1e-6)


def test_composite_labels_do_not_depend_on_the_other_regions(tmp_path, pwms):
    """A CTCF site cut off by the region's end: alone, its visible part is
    subtracted and nothing is left. Zero-padded next to a longer region, the
    overhang lands in the padding, part of the site is left behind, and it was
    labelled CTCF a second time."""
    ref = load_reference(write_meme(tmp_path / "r.meme", pwms))
    rg = np.random.default_rng(6)
    seq = list(rg.choice(list("ACGT"), size=L))
    B4 = np.zeros((1, 4, L))
    s0 = L - W + 6                                    # 6 of CTCF's 10 bp past the end
    seq[s0:] = _consensus(pwms[0])[: L - s0]
    B4[0, :, s0:] = pwms[0][: L - s0].T
    A, PA = shap_4_to_8(B4), projection_from_sequence("".join(seq))
    rg2 = np.random.default_rng(1)
    B2 = np.zeros((1, 4, 2 * L))
    B2[0, :, 30 : 30 + W] = pwms[2].T
    long_region = (shap_4_to_8(B2), projection_from_sequence("".join(rg2.choice(list("ACGT"), size=2 * L))))
    alone = annotate_basis(A, ref, projection=PA, min_score=0.4, max_submotifs=3)
    assert alone.labels == ["CTCF"]
    many = annotate_many([A, long_region[0]], [PA, long_region[1]], ref, min_score=0.4,
                         max_submotifs=3)
    other = annotate_basis(*long_region[:1], ref, projection=long_region[1], min_score=0.4,
                           max_submotifs=3)
    for got, want in zip(many, (alone, other)):
        assert got.labels == want.labels
        np.testing.assert_allclose(got.match_scores, want.match_scores, rtol=1e-6)


def test_max_submotifs_is_positive_or_greedy(tmp_path, pwms, planted):
    ref = load_reference(write_meme(tmp_path / "r.meme", pwms))
    basis, proj, _ = planted
    for bad in (0, -2):
        with pytest.raises(ValueError, match="max_submotifs"):
            annotate_basis(basis, ref, projection=proj, max_submotifs=bad)
        cfg = RunConfig(annotate=str(tmp_path / "r.meme"), annotate_max_submotifs=bad,
                        shap_type="projected")
        with pytest.raises(ValueError, match="max_submotifs"):   # before any fitting
            cfg.check_annotation_inputs()
    RunConfig(annotate=str(tmp_path / "r.meme"), annotate_max_submotifs=-1,
              shap_type="projected").check_annotation_inputs()


def test_mc_and_modisco_references(tmp_path, pwms, planted):
    basis, proj, _ = planted
    mc = build_basis_compendium(np.transpose(pwms, (0, 2, 1)), names=list(NAMES))
    mc.metadata["readable_name"] = [f"{n}-like" for n in NAMES]
    mc.save(str(tmp_path / "ref.mc"))
    ref = load_reference(str(tmp_path / "ref.mc"), label_col="readable_name")
    ann = annotate_basis(basis, ref, projection=proj, min_score=0.8)
    assert ann.labels == ["CTCF-like", "SP-like", ""]
    with pytest.raises(KeyError):
        load_reference(str(tmp_path / "ref.mc"), label_col="nope")

    mref = load_reference(write_modisco(tmp_path / "counts-model.v1.h5", pwms))
    assert mref.kind == "modisco" and mref.n_motifs == 3
    ann = annotate_basis(basis, mref, projection=proj, min_score=0.8)
    # MotifCompendium names modisco patterns <model>-pos.pattern_<i>
    assert ann.labels[0].endswith("pos.pattern_0")
    assert ann.labels[1].endswith("pos.pattern_2")
    assert ann.labels[2] == ""


def test_saved_basis_compendium_reloads(tmp_path, pwms, planted):
    import MotifCompendium

    basis, proj, _ = planted
    ref = load_reference(write_meme(tmp_path / "r.meme", pwms))
    ann = annotate_basis(basis, ref, projection=proj, min_score=0.8)
    path = save_basis_compendium(ann, str(tmp_path / "x.basis.mc"))
    import warnings

    with warnings.catch_warnings():
        # MotifCompendium's own validation notes alignment asymmetries of
        # one-hot (projected) motifs as RuntimeWarnings
        warnings.simplefilter("ignore", RuntimeWarning)
        back = MotifCompendium.load(path)
    # the all-zero basis vector is not a motif and is left out
    assert list(back.metadata["name"]) == ["B0", "B1"]
    assert list(back.metadata["label"]) == ["CTCF", "SP"]


# --------------------------------------------------------------------------- #
# pipeline integration
# --------------------------------------------------------------------------- #
@pytest.fixture
def meme_ref(tmp_path, pwms):
    return write_meme(tmp_path / "reference.meme", pwms)


@pytest.fixture
def projected_h5(synth_h5, synth_fasta, tmp_path):
    """`synth_h5` with every head's scores projected onto its reference bases."""
    from MotifCompendium.analysis.factorization.genome import IndexedFasta, one_hot

    out = str(tmp_path / "projected" / "EHTEST000001.h5")
    os.makedirs(os.path.dirname(out))
    with h5py.File(synth_h5) as src, h5py.File(out, "w") as dst:
        for k, v in src.attrs.items():
            dst.attrs[k] = v
        with IndexedFasta(synth_fasta) as fa:
            oh = one_hot(fa.fetch("chr1", int(src.attrs["core_start"]), int(src.attrs["core_end"])))
        for head in src:
            g = dst.create_group(head)
            for k, v in src[head].attrs.items():
                g.attrs[k] = v
            g.create_dataset("shap_scores", data=(src[head]["shap_scores"][:] * oh[None]).astype(np.float32))
            g.create_dataset("experiments", data=src[head]["experiments"][:],
                             dtype=h5py.special_dtype(vlen=str))
    return out


@pytest.fixture
def annotated(synth_h5, synth_fasta, meme_ref):
    d = read_shap(synth_h5, "counts")
    # min_score 0 and one round: every basis vector takes its best match, so
    # every name is annotated and the display paths are all exercised
    cfg = RunConfig(max_components=3, n_restarts=1, annotate=meme_ref,
                    annotate_min_score=0.0, annotate_max_submotifs=1, fasta=synth_fasta)
    return run_one(d, cfg)


def test_run_one_annotates_and_names(annotated):
    out = annotated
    M = out.weights.shape[1]
    assert out.annotation is not None and out.annotation.n_components == M
    assert out.annotation.projected_from == "fasta"
    assert out.metrics["annotation_projected_from"] == "fasta"
    assert out.metrics["shap_type"] == "hypothetical"
    assert all(lab in NAMES for lab in out.basis_labels)
    assert out.basis_names() == [f"B{k} ({out.basis_labels[k]})" for k in range(M)]
    shown = out.membership_display()
    assert shown["B0"] == f"C0 ({out.basis_labels[0]}) = B0 ({out.basis_labels[0]})"
    assert out.metrics["n_basis_labeled"] == M
    assert out.metrics["basis_names"] == "; ".join(out.basis_names())


def test_hypothetical_annotation_needs_a_fasta(synth_h5, meme_ref, tmp_path):
    from MotifCompendium.analysis.factorization.pipeline import run_many

    cfg = RunConfig(max_components=2, n_restarts=1, annotate=meme_ref)
    with pytest.raises(ValueError, match="--fasta"):
        run_one(read_shap(synth_h5, "counts"), cfg)
    with pytest.raises(ValueError, match="--fasta"):   # before any fitting
        run_many([synth_h5], heads=["counts"], config=cfg, progress=False)


def test_projected_input_needs_no_fasta(projected_h5, synth_fasta, meme_ref, tmp_path):
    from MotifCompendium.analysis.factorization.genome import IndexedFasta, one_hot

    d = read_shap(projected_h5, "counts")
    cfg = RunConfig(shap_type="projected", max_components=3, n_restarts=1,
                    annotate=meme_ref, annotate_min_score=0.0)
    out = run_one(d, cfg)
    assert out.annotation.projected_from == "scores"
    assert out.metrics["shap_type"] == "projected"
    # the projection read off the scores is the reference sequence
    with IndexedFasta(synth_fasta) as fa:
        oh = one_hot(fa.fetch("chr1", 1000, 1025))
    np.testing.assert_array_equal(projection_from_scores(d.X), oh)
    # a basis fitted on projected scores is projected already: matching it with
    # or without the FASTA gives the same labels
    from MotifCompendium.analysis.factorization.annotation import annotate_basis as ab

    B = out.components.reshape(out.weights.shape[1], 8, -1)
    again = ab(B, load_reference(meme_ref), projection=oh, min_score=0.0)
    assert again.labels == out.annotation.labels
    np.testing.assert_allclose(again.match_scores, out.annotation.match_scores)


def test_hypothetical_scores_passed_as_projected_are_rejected(synth_h5, meme_ref):
    with pytest.raises(ValueError, match="hypothetical"):
        run_one(read_shap(synth_h5, "counts"),
                RunConfig(shap_type="projected", max_components=2, n_restarts=1))


def test_save_run_writes_annotation_outputs(annotated, tmp_path):
    paths = save_run(annotated, str(tmp_path / "res"))
    for key in ("basis_annotation_csv", "basis_mc"):
        assert os.path.isfile(paths[key])
    b = read_model_h5(paths["h5"])
    assert b.basis_labels == annotated.basis_labels
    assert b.annotation["match_names"].shape == (annotated.weights.shape[1], 1)
    assert b.annotation["attrs"]["projected_from"] == "fasta"
    assert b.attrs["config/shap_type"] == "hypothetical"
    with h5py.File(paths["h5"]) as f:
        names = [x.decode() if isinstance(x, bytes) else x for x in f["basis_names"][:]]
    assert names == annotated.basis_names()
    rows = list(csv.DictReader(open(paths["membership_csv"])))
    shown = annotated.membership_display()
    assert all(r["membership_annotated"] == shown[r["membership"]] for r in rows)
    rows = list(csv.DictReader(open(paths["clusters_csv"])))
    assert all(r["membership_annotated"].startswith("C") for r in rows)


def test_unannotated_outputs_are_unchanged(synth_h5, tmp_path):
    out = run_one(read_shap(synth_h5, "counts"), RunConfig(max_components=3, n_restarts=1))
    assert out.annotation is None and out.basis_labels is None
    assert out.basis_names()[0] == "B0"
    paths = save_run(out, str(tmp_path / "res"))
    assert "basis_mc" not in paths
    assert read_model_h5(paths["h5"]).basis_labels is None
    assert "membership_annotated" not in open(paths["membership_csv"]).readline()
    assert "n_basis_labeled" not in out.metrics


def test_annotate_saved_run_in_place(synth_h5, synth_fasta, meme_ref, tmp_path):
    out = run_one(read_shap(synth_h5, "counts"), RunConfig(max_components=3, n_restarts=1))
    paths = save_run(out, str(tmp_path / "res"))
    ref = load_reference(meme_ref)
    with pytest.raises(ValueError, match="--fasta"):
        annotate_saved_run(paths["h5"], ref, min_score=0.0)
    for _ in range(2):  # re-annotating replaces, not duplicates
        res = annotate_saved_run(paths["h5"], ref, min_score=0.0, fasta=synth_fasta)
    b = read_model_h5(paths["h5"])
    assert b.basis_labels == res["annotation"].labels
    assert os.path.isfile(res["paths"]["basis_annotation_csv"])
    header = open(paths["membership_csv"]).readline().strip().split(",")
    assert header.count("membership_annotated") == 1
    assert header.index("membership_annotated") == header.index("membership") + 1


def test_annotate_saved_projected_run_reads_its_scores(projected_h5, meme_ref, tmp_path):
    out = run_one(read_shap(projected_h5, "counts"),
                  RunConfig(shap_type="projected", max_components=2, n_restarts=1))
    paths = save_run(out, str(tmp_path / "res"))
    res = annotate_saved_run(paths["h5"], load_reference(meme_ref), min_score=0.0)
    assert res["annotation"].projected_from == "scores"


def test_figures_render_with_annotation(annotated, tmp_path):
    from MotifCompendium.analysis.factorization.plots import plot_run

    figs = plot_run(annotated, str(tmp_path / "figs"))
    assert all(os.path.getsize(p) > 3000 for p in figs.values())
    plt.close("all")


def test_dynseq_uses_annotated_names(annotated, tmp_path, synth_fasta, monkeypatch):
    import MotifCompendium.analysis.factorization.dynseq as dyn

    paths = save_run(annotated, str(tmp_path / "res"))
    seen = {}
    real = dyn.plot_dynseq_tracks

    def spy(X, seq, **kw):
        seen.update(kw)
        return real(X, seq, **kw)

    monkeypatch.setattr(dyn, "plot_dynseq_tracks", spy)
    for aggregate in (False, True):
        p = dyn.dynseq_from_model(paths["h5"], synth_fasta, aggregate=aggregate,
                                  out_path=str(tmp_path / f"d{aggregate}.png"))
        assert os.path.getsize(p) > 3000
        assert all(str(m).startswith("C") and " = " in str(m) for m in seen["memberships"])
        assert seen["basis_names"] == annotated.basis_names()
        assert all(" = " not in v for v in seen["legend_labels"].values())
        if aggregate:
            assert all(str(n).startswith("C") and " = " not in str(n) for n in seen["names"])
    plt.close("all")


def test_run_many_with_annotation(synth_h5, synth_fasta, meme_ref, tmp_path):
    from MotifCompendium.analysis.factorization.pipeline import run_many

    cfg = RunConfig(max_components=2, n_restarts=1, annotate=meme_ref,
                    annotate_min_score=0.0, fasta=synth_fasta)
    outs = run_many([synth_h5], heads=["counts"], config=cfg,
                    outdir=str(tmp_path / "res"), progress=False)
    assert outs[0].annotation.projected_from == "fasta"
    rows = list(csv.DictReader(open(tmp_path / "res" / "summary.csv")))
    assert rows[0]["basis_names"].startswith("B0 (")
    import json

    meta = json.load(open(tmp_path / "res" / "run_config.json"))
    assert "reference.meme" in meta["annotation_reference"]


def test_cli_inputs_and_annotate(synth_h5, projected_h5, synth_fasta, meme_ref, tmp_path, capsys):
    from MotifCompendium.analysis.factorization.cli import build_parser, main

    p = build_parser()
    with pytest.raises(SystemExit):           # exactly one kind of input
        p.parse_args(["run", "--hypothetical-shap", synth_h5, "--projected-shap", projected_h5])
    with pytest.raises(SystemExit):
        p.parse_args(["run"])
    assert p.parse_args(["run", "-i", synth_h5]).hyp_inputs == [synth_h5]   # old spelling

    res = str(tmp_path / "res")
    assert main(["run", "--projected-shap", projected_h5, "-o", res, "-H", "counts",
                 "--max-components", "2", "--n-restarts", "1", "--quiet",
                 "--annotate", meme_ref, "--annotate-min-score", "0"]) == 0
    assert read_model_h5(os.path.join(res, "counts_raw_shap", "EHTEST000001.model.h5")
                         ).annotation["attrs"]["projected_from"] == "scores"
    # hypothetical SHAP + --annotate without --fasta: refused up front
    assert main(["run", "--hypothetical-shap", synth_h5, "-o", str(tmp_path / "r2"),
                 "-H", "counts", "--quiet", "--annotate", meme_ref]) == 2
    assert not os.path.exists(tmp_path / "r2")

    hyp = str(tmp_path / "hyp")
    out = run_one(read_shap(synth_h5, "counts"), RunConfig(max_components=3, n_restarts=1))
    save_run(out, hyp)
    table = str(tmp_path / "all.csv")
    assert main(["annotate", "-m", hyp, "-r", meme_ref, "-f", synth_fasta,
                 "--min-score", "0", "--out-csv", table]) == 0
    rows = list(csv.DictReader(open(table)))
    assert len(rows) == out.weights.shape[1]
    assert "basis vectors labelled" in capsys.readouterr().out
