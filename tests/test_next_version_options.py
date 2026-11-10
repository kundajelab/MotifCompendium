"""Keyword-only options that reproduce next_version behaviour (docs/source/porting_from_next_version.md).

Each test checks that the default is v1's and that the option gives next_version's result,
computed here from its definition (the comparisons against next_version itself are in the
port notes).
"""

import os
import warnings

import h5py
import numpy as np
import pandas as pd
import pytest

import MotifCompendium
import MotifCompendium.analysis.export as analysis_export
import MotifCompendium.analysis.filtering as analysis_filtering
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


def test_calculate_filters_no_ic_scale():
    mc = _compendium()
    analysis_filtering.calculate_filters(mc, metric_list=METRICS + ["truncated"], ic_scale=False)
    prepared = utils_motif.l1_norm_motif(np.abs(mc.motifs))
    ok = np.sum(prepared, axis=(1, 2)) > 0
    expected = analysis_filtering._full_motif_entropy(prepared[ok])
    assert np.array_equal(mc["motif_entropy"].to_numpy()[ok].astype(float), expected)
    assert np.isnan(mc["motif_entropy"].to_numpy()[~ok].astype(float)).all()
    # Differs from the default (IC-scaled) metrics
    mc_ic = _compendium()
    analysis_filtering.calculate_filters(mc_ic, metric_list=METRICS)
    assert not np.allclose(mc_ic["motif_entropy"].to_numpy()[ok], expected)


def test_calculate_filters_trim():
    mc = _compendium()
    analysis_filtering.calculate_filters(mc, metric_list=["motif_entropy", "truncated"], ic_scale=False, trim_importance=0)
    prepared = utils_motif.l1_norm_motif(np.abs(mc.motifs[2]))
    trimmed = utils_motif.l1_norm_motif(utils_motif.trim_motif(prepared, 0))
    assert mc["motif_entropy"].iloc[2] == pytest.approx(analysis_filtering._full_motif_entropy(trimmed[None])[0])
    assert mc["truncated"].iloc[2] == analysis_filtering.calculate_truncated(trimmed)
    mc = _compendium()
    analysis_filtering.calculate_filters(mc, metric_list=["posneg_inverted", "maxmean_ratio"], ic_scale=False, trim_length=8)
    assert len(mc) == 12
    with pytest.raises(ValueError):
        analysis_filtering.calculate_filters(_compendium(), ic_scale=False, trim_importance=0, trim_length=8)


def test_summary_table_column_descriptions(tmp_path):
    mc = _compendium()
    a, b = str(tmp_path / "a.html"), str(tmp_path / "b.html")
    mc.summary_table_html(a, columns=["name", "w"])
    mc.summary_table_html(b, columns=["name", "w"], column_desc_dict={"w": "A weight <1>"})
    html_a, html_b = open(a).read(), open(b).read()
    assert "title=" not in html_a
    assert 'title="A weight &lt;1&gt;"' in html_b
    assert html_a == html_b.replace(' title="A weight &lt;1&gt;"', "")


def test_combine_source_col():
    mc = _compendium()
    assert "source_compendium" in MotifCompendium.combine([mc[:5], mc[5:]], safe=False).columns()
    combined = MotifCompendium.combine([mc[:5], mc[5:]], safe=False, source_col=None)
    assert combined.columns() == mc.columns()
    again = MotifCompendium.combine([combined, mc], safe=False, source_col=None)  # no KeyError
    assert len(again) == 2 * len(mc)
    with pytest.raises(ValueError):
        MotifCompendium.combine([mc, mc], ["a", "b"], safe=False, source_col=None)


def test_build_from_pfm_next_version_metadata(tmp_path):
    pfm = tmp_path / "set.meme"
    pfm.write_text(
        "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
        "MOTIF A\nletter-probability matrix: alength= 4 w= 2\n0.7 0.1 0.1 0.1\n0.1 0.1 0.1 0.7\n\n"
        "MOTIF B\nletter-probability matrix: alength= 4 w= 2\n0.1 0.7 0.1 0.1\n0.1 0.1 0.7 0.1\n"
    )
    v1 = MotifCompendium.build_from_pfm({"s": str(pfm)}, safe=False)
    nv = MotifCompendium.build_from_pfm({"s": str(pfm)}, safe=False, prefix_names=True, add_posneg=True, file_col="source")
    assert v1.columns() == ["name", "file"] and list(v1["name"]) == ["A", "B"]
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


def test_build_from_modisco_next_version_options(tmp_path):
    path = str(tmp_path / "m.h5")
    _modisco(path)
    v1 = MotifCompendium.build_from_modisco({"x": path}, safe=False)
    nv = MotifCompendium.build_from_modisco({"x": path}, safe=False, summit_distance="median", match_seqlet_dtype=True)
    peak = np.argmax(np.abs(v1.motifs[0]).sum(axis=1))
    distances = np.abs(np.array([150, 180, 190, 195, 196]) + peak - 200)
    assert v1["avgdist_summit"].iloc[0] == pytest.approx(distances.mean())
    assert nv["avgdist_summit"].iloc[0] == pytest.approx(np.median(distances))
    with h5py.File(path) as f:
        stored = f["pos_patterns/pattern_0/contrib_scores"][()]
    assert np.array_equal(v1.motifs[0], stored)
    assert np.array_equal(nv.motifs[0], stored.astype(np.float32))


def test_cluster_on_reference_and_clustered_export(tmp_path):
    mc = _compendium()
    mc = mc[np.sum(np.abs(mc.motifs), axis=(1, 2)) > 0]
    mc["c"] = [i % 3 for i in range(len(mc))]
    first = mc.cluster_averages("c", weight_col="w")
    medoid = mc.cluster_averages("c", weight_col="w", reference="medoid")
    for reference, avg in [("first", first), ("medoid", medoid)]:
        path = str(tmp_path / f"{reference}.h5")
        analysis_export.cluster_average_and_export_modisco(mc, "c", path, weight_col="w", reference=reference)
        with h5py.File(path) as f:
            exported = {f"{g}/{p}": f[g][p]["contrib_scores"][()] for g in f for p in f[g]}
        for i, c in enumerate(avg["source_cluster"]):
            group = "pos_patterns" if utils_motif.motif_posneg_sum(avg.motifs[i]) == "pos" else "neg_patterns"
            assert np.array_equal(exported[f"{group}/{c}"], avg.motifs[i])
    a, b = mc.copy(), mc.copy()
    a.cluster(algorithm="cc", similarity_threshold=0.5, cluster_on="c", cluster_on_weight="w", save_name="k")
    b.cluster(algorithm="cc", similarity_threshold=0.5, cluster_on="c", cluster_on_weight="w", save_name="k", cluster_on_reference="first")
    assert a["k"].equals(b["k"])
    with pytest.raises(ValueError):
        mc.copy().cluster(algorithm="cc", cluster_on_reference="center")


def test_motif_strings_no_ic_scale():
    mc = _compendium()
    mc.add_motif_strings(name="v1")
    mc.add_motif_strings(name="nv", importance=True, ic_scale=False)
    assert mc["nv"].iloc[1] == "None<br/>None"  # all-zero motif (next_version)
    assert mc["v1"].iloc[1] != "None<br/>None"
    motif = np.zeros((10, 4))
    motif[[3, 4, 6], [0, 2, 3]] = 1.0  # A G - T
    assert utils_motif.motif_to_string(motif, ic_scale=False) == ("AG-T", "A-CT")
    assert utils_motif.motif_to_string(np.zeros((10, 4)), ic_scale=False) == (None, None)


def test_cluster_averages_concat_split():
    rng = np.random.default_rng(0)
    motifs = np.abs(rng.normal(size=(3, 12, 4)))
    motifs[1] = motifs[0] * 1.01  # same cluster
    motifs[2] = motifs[0] * 0.99
    meta = pd.DataFrame({"name": ["a", "b", "c"], "refs": ["Z,X", "", "Y"], "cluster": [0, 0, 0]})
    mc = MotifCompendium.build(motifs, meta)
    default = mc.cluster_averages("cluster", [("refs", "concat", "refs")])
    split = mc.cluster_averages("cluster", [("refs", "concat", "refs")], concat_split=True)
    assert default["refs"].tolist() == [",Y,Z,X"]
    assert split["refs"].tolist() == ["X,Y,Z"]
