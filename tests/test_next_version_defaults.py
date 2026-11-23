"""Behaviour that follows next_version (docs/source/porting_from_next_version.md).

v1point1's defaults are next_version's current behaviour where next_version changed what v1point1
had carried over from it (each test computes next_version's result from its definition).
"""

import warnings

import h5py
import numpy as np
import pandas as pd
import pytest

import MotifCompendium
import MotifCompendium.analysis.clustering as analysis_clustering
import MotifCompendium.analysis.export as analysis_export
import MotifCompendium.analysis.filtering as analysis_filtering
import MotifCompendium.utils.clustering as utils_clustering
import MotifCompendium.utils.motif as utils_motif

METRICS = [
    "motif_entropy", "weighted_base_entropy", "weighted_position_entropy", "posbase_entropy_score",
    "copair_entropy_score", "copair_composition", "dinuc_entropy_score", "dinuc_composition", "dinuc_score",
]


def _compendium(n=12, length=24, seed=0):
    rg = np.random.default_rng(seed)
    motifs = rg.random((n, length, 4)) * (rg.random((n, length, 1)) > 0.4)
    motifs[1] = 0  # all zero
    motifs[2, :] = 0
    motifs[2, 5:9] = rg.random((4, 4))  # zero flanks
    motifs[3] *= -1  # negative
    meta = pd.DataFrame({"name": [f"m{i}" for i in range(n)], "w": rg.integers(1, 9, size=n),
                         "group": [i % 2 for i in range(n)]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mc = MotifCompendium.build(motifs, meta, safe=False)
    mc["posneg"] = utils_motif.motif_posneg_sum(motifs)
    return mc


def test_calculate_filters_not_ic_scaled():
    mc = _compendium()
    analysis_filtering.calculate_filters(mc)
    for col in ["possum_negsum_ratio", "posmax_negmax_ratio", "maxmean_ratio", "truncated"]:
        assert col in mc.columns()  # next_version's default metric list
    prepared = utils_motif.l1_norm_motif(np.abs(mc.motifs))
    ok = np.sum(prepared, axis=(1, 2)) > 0
    expected = analysis_filtering._full_motif_entropy(prepared[ok])
    assert np.array_equal(mc["motif_entropy"].to_numpy()[ok].astype(float), expected)
    assert np.isnan(mc["motif_entropy"].to_numpy()[~ok].astype(float)).all()
    # The public metric functions prepare motifs the same way
    assert np.allclose(analysis_filtering.calculate_full_motif_entropy(mc.motifs[ok]), expected)
    with pytest.raises(TypeError):
        analysis_filtering.calculate_filters(mc, ic_scale=True)


def test_calculate_filters_trim():
    mc = _compendium()
    analysis_filtering.calculate_filters(mc, metric_list=["motif_entropy", "truncated"], trim_importance=0)
    prepared = utils_motif.l1_norm_motif(np.abs(mc.motifs[2]))
    trimmed = utils_motif.l1_norm_motif(utils_motif.trim_motif(prepared, 0))
    assert mc["motif_entropy"].iloc[2] == pytest.approx(analysis_filtering._full_motif_entropy(trimmed[None])[0])
    assert mc["truncated"].iloc[2] == analysis_filtering.calculate_truncated(trimmed)
    # The public metric functions take trim_importance too
    assert analysis_filtering.calculate_full_motif_entropy(mc.motifs[2], trim_importance=0) == pytest.approx(
        mc["motif_entropy"].iloc[2]
    )
    mc = _compendium()
    analysis_filtering.calculate_filters(mc, metric_list=["posneg_inverted", "maxmean_ratio"], trim_length=8)
    assert len(mc) == 12
    with pytest.raises(ValueError):
        analysis_filtering.calculate_filters(_compendium(), trim_importance=0, trim_length=8)


def test_summary_table_round_trip(tmp_path):
    mc = _compendium()
    a = str(tmp_path / "a.html")
    mc.summary_table_html(a, columns=["name", "w"], editable=True, column_desc_dict={"w": "A weight <1>"})
    html = open(a).read()
    assert '"col_desc": {"w": "A weight <1>"}' in html  # in the embedded JSON metadata
    assert "passesColumnFilter" in html  # n[min,max] and r[regex] column filters
    # Edit the embedded rows as the "Save Edits" button does, and read them back
    edited = html.replace('"name": "m4"', '"name": "renamed"', 1)
    b = str(tmp_path / "b.html")
    open(b, "w").write(edited)
    mc.update_from_summary_table(b)
    assert mc["name"].iloc[4] == "renamed" and mc["name"].iloc[5] == "m5"


def test_combine_source_col():
    mc = _compendium()
    combined = MotifCompendium.combine([mc[:5], mc[5:]], safe=False)
    assert combined.columns() == mc.columns()  # no names: no source column
    again = MotifCompendium.combine([combined, mc], safe=False)  # no KeyError
    assert len(again) == 2 * len(mc)
    named = MotifCompendium.combine([mc[:5], mc[5:]], ["a", "b"], safe=False)
    assert list(named["source_compendium"]) == ["a"] * 5 + ["b"] * 7
    renamed = MotifCompendium.combine([mc[:5], mc[5:]], ["a", "b"], safe=False, source_col="src")
    assert "src" in renamed.columns() and "source_compendium" not in renamed.columns()


def test_build_from_pfm_posneg(tmp_path):
    pfm = tmp_path / "set.meme"
    pfm.write_text(
        "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
        "MOTIF A\nletter-probability matrix: alength= 4 w= 2\n0.7 0.1 0.1 0.1\n0.1 0.1 0.1 0.7\n\n"
        "MOTIF B\nletter-probability matrix: alength= 4 w= 2\n0.1 0.7 0.1 0.1\n0.1 0.1 0.7 0.1\n"
    )
    v1 = MotifCompendium.build_from_pfm({"s": str(pfm)}, safe=False)
    nv = MotifCompendium.build_from_pfm({"s": str(pfm)}, safe=False, prefix_names=True, file_col="source")
    assert v1.columns() == ["name", "posneg", "file"] and list(v1["name"]) == ["A", "B"]
    assert nv.columns() == ["name", "posneg", "source"]
    assert list(nv["name"]) == ["s-A", "s-B"] and list(nv["posneg"]) == ["pos", "pos"]
    assert np.array_equal(v1.motifs, nv.motifs) and np.array_equal(v1.similarity, nv.similarity)


def _modisco(path):
    rg = np.random.default_rng(1)
    with h5py.File(path, "w") as f:
        g = f.create_group("pos_patterns").create_group("pattern_0")
        seqlets = rg.random((5, 10, 4)).astype(np.float32)
        g.create_dataset("contrib_scores", data=seqlets.mean(axis=0, dtype=np.float64))
        s = g.create_group("seqlets")
        s.create_dataset("contrib_scores", data=seqlets)
        s.create_dataset("n_seqlets", data=[5])
        s.create_dataset("start", data=[150, 180, 190, 195, 196])
        s.create_dataset("end", data=[160, 190, 200, 205, 206])
        s.create_dataset("is_revcomp", data=[False] * 5)


def test_build_from_modisco_median_summit_distance(tmp_path):
    path = str(tmp_path / "m.h5")
    _modisco(path)
    mc = MotifCompendium.build_from_modisco({"x": path}, safe=False)
    peak = np.argmax(np.abs(mc.motifs[0]).sum(axis=1))
    distances = np.abs(np.array([150, 180, 190, 195, 196]) + peak - 200)
    assert mc["avgdist_summit"].iloc[0] == pytest.approx(np.median(distances))
    with h5py.File(path) as f:
        stored = f["pos_patterns/pattern_0/contrib_scores"][()]
    assert np.array_equal(mc.motifs[0], stored.astype(np.float32))  # in the seqlets' dtype


def test_medoid_reference_and_clustered_export(tmp_path):
    mc = _compendium()
    mc = mc[np.sum(np.abs(mc.motifs), axis=(1, 2)) > 0]
    mc["c"] = [i % 3 for i in range(len(mc))]
    medoid = mc.cluster_averages("c", weight_col="w")
    assert np.array_equal(medoid.motifs, mc.cluster_averages("c", weight_col="w", reference="medoid").motifs)
    path = str(tmp_path / "medoid.h5")
    analysis_export.cluster_average_and_export_modisco(mc, "c", path, weight_col="w")
    with h5py.File(path) as f:
        exported = {f"{g}/{p}": f[g][p]["contrib_scores"][()] for g in f for p in f[g]}
    for i, c in enumerate(medoid["source_cluster"]):
        group = "pos_patterns" if utils_motif.motif_posneg_sum(medoid.motifs[i]) == "pos" else "neg_patterns"
        assert np.array_equal(exported[f"{group}/{c}"], medoid.motifs[i])


def test_cluster_default_chain():
    """next_version's default cluster() chain is chain()'s default; cluster() runs one algorithm."""
    mc = _compendium()
    mc = mc[np.sum(np.abs(mc.motifs), axis=(1, 2)) > 0]
    a, b, c = mc.copy(), mc.copy(), mc.copy()
    analysis_clustering.chain(a, similarity_threshold=0.5)
    analysis_clustering.chain(b, ["cpm_leiden", "k_centroids"], similarity_threshold=0.5)
    assert a["cluster"].equals(b["cluster"])
    # The chain's steps: CPM Leiden, then K-centroids from its (unsorted) clustering
    c.cluster("cpm_leiden", 0.5, "step", largest_clusters_first=False)
    c.cluster("k_centroids", 0.5, "step", init_clustering_col="step")
    assert a["cluster"].equals(c["step"])
    # cluster()'s default is CPM Leiden alone
    c.cluster(similarity_threshold=0.5)
    c.cluster("cpm_leiden", 0.5, "cpm")
    assert c["cluster"].equals(c["cpm"])
    with pytest.raises(TypeError, match="chain"):
        c.cluster(["cpm_leiden", "k_centroids"], 0.5)


def test_cluster_averages_concat_split_and_quality_stats():
    rng = np.random.default_rng(0)
    motifs = np.abs(rng.normal(size=(4, 12, 4)))
    motifs[1] = motifs[0] * 1.01  # same cluster
    motifs[2] = motifs[0] * 0.99
    meta = pd.DataFrame({"name": ["a", "b", "c", "d"], "refs": ["Z,X", "", "Y", "W"], "cluster": [0, 0, 0, 1]})
    mc = MotifCompendium.build(motifs, meta)
    avg = mc.cluster_averages("cluster", [("refs", "concat", "refs")], compute_quality_stats=True)
    assert avg["refs"].tolist() == ["X,Y,Z", "W"]
    quality, stats_metadata, stats_motifs = mc.clustering_quality("cluster", with_stats=True)
    for col in stats_metadata.columns:
        assert col in avg.columns()
    for col in stats_motifs.columns:
        assert col in avg.images()
    assert avg["min_internal_motif-motif_similarity_score"].tolist() == pytest.approx(np.diag(quality.to_numpy()))
    assert avg["max_external_centroid-centroid_similarity_cluster"].tolist() == ["cluster#1", "cluster#0"]


def test_motif_strings_not_ic_scaled():
    mc = _compendium()
    mc.add_motif_strings(name="nv")
    mc.add_motif_strings(name="nv2", importance=True, ic_scale=False)
    assert mc["nv"].equals(mc["nv2"])
    assert mc["nv"].iloc[1] == "None<br/>None"  # all-zero motif (next_version)
    motif = np.zeros((10, 4))
    motif[[3, 4, 6], [0, 2, 3]] = 1.0  # A G - T
    assert utils_motif.motif_to_string(motif) == ("AG-T", "A-CT")
    assert utils_motif.motif_to_string(np.zeros((10, 4))) == (None, None)


def test_remove_motif_component_clips():
    rng = np.random.default_rng(3)
    main = np.abs(rng.normal(size=(5, 10, 4)))
    remove = np.abs(rng.normal(size=(5, 10, 4)))
    rc, h = np.zeros(5, dtype=bool), np.zeros(5, dtype=int)
    residual, removed = utils_motif.remove_motif_component(main, remove, rc, h)
    component = utils_motif.motif_component(main, remove, rc, h)
    assert isinstance(residual, np.ndarray) and residual.shape == main.shape
    assert np.array_equal(residual, np.clip(main - component, 0, None))  # positive motifs
    assert np.array_equal(removed, component)
    neg = -main
    assert np.all(utils_motif.remove_motif_component(neg, remove, rc, h)[0] <= 0)


def test_clustering_functions():
    rng = np.random.default_rng(4)
    x = rng.random((8, 8))
    sim = (x + x.T) / 2
    np.fill_diagonal(sim, 1)
    assert isinstance(utils_clustering.cc_clustering(sim > 0.5), np.ndarray)
    # spectral clusters the thresholded similarities
    a = utils_clustering.cluster(sim, 0.6, algorithm="spectral", k=2)
    b = utils_clustering.spectral_clustering_k(np.where(sim >= 0.6, sim, 0), k=2)
    assert list(a) == list(b)


def test_getitem_index_and_nullable_mask():
    mc = _compendium()
    sub = mc[pd.Index([3, 1])]
    assert list(sub["name"]) == ["m3", "m1"]
    with pytest.raises(KeyError):
        mc[pd.Index([100])]
    mask = (mc["w"] > 3).astype("boolean")
    assert len(mc[mask]) == int((mc["w"] > 3).sum())


def test_meme_names(tmp_path):
    meme = tmp_path / "x.meme"
    meme.write_text(
        "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
        "MOTIF ID1 Alt Name\nletter-probability matrix: alength= 4 w= 1\n0.7 0.1 0.1 0.1\n"
    )
    mc = MotifCompendium.build_from_pfm({"s": str(meme)}, safe=False)
    assert list(mc["name"]) == ["ID1.Name"]


def test_meme_nsites(tmp_path):
    rng = np.random.default_rng(1)
    mc = MotifCompendium.build(rng.random((3, 8, 4)), pd.DataFrame({"name": ["a", "b", "c"], "num_seqlets": [5, np.nan, 3]}), safe=False)
    path = str(tmp_path / "x.meme")
    analysis_export.export_meme(mc, "name", path)
    lines = [line for line in open(path) if line.startswith("letter-probability matrix")]
    assert [line.split("nsites= ")[1].strip() if "nsites" in line else None for line in lines] == ["5", None, "3"]
