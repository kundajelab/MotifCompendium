"""MotifCompendium.cluster() (one algorithm) and the recipes of analysis.clustering.

Each recipe is checked against the MotifCompendium.cluster() calls it is made of. The
memberships of next_version's multi-step cluster() calls, which the recipes replace, are compared
with next_version's in tests/test_cluster_within_weight.py.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import MotifCompendium
import MotifCompendium.analysis.clustering as analysis_clustering
import MotifCompendium.utils.clustering as utils_clustering


def _partition(labels):
    """labels renumbered by first occurrence (equal for equal partitions)."""
    first = {}
    return [first.setdefault(x, len(first)) for x in labels]


def _compendium(n=40, length=10, seed=0):
    rg = np.random.default_rng(seed)
    base = rg.random((5, length, 4)) * (rg.random((5, length, 1)) > 0.4)
    motifs = base[rg.integers(0, 5, size=n)] + 0.6 * rg.random((n, length, 4))
    meta = pd.DataFrame(
        {
            "name": [f"m{i}" for i in range(n)],
            "group": rg.integers(0, 3, size=n),
            "w": rg.integers(1, 1000, size=n),
            "w2": rg.random(n),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mc = MotifCompendium.build(motifs, meta, safe=False)
    mc.cluster("cpm_leiden", 0.9, "fine")
    return mc


def _largest_first(labels):
    """Clusters renumbered by size, as largest_clusters_first."""
    labels = pd.Series(labels)
    order = {c: i for i, c in enumerate(labels.value_counts().index)}
    return labels.map(order).tolist()


# ---------------------------------------------------------------- MotifCompendium.cluster()
def test_cluster_rejects_next_version_multistep_arguments():
    mc = _compendium()
    with pytest.raises(TypeError, match=r"analysis\.clustering\.chain"):
        mc.cluster(["cpm_leiden", "k_centroids"], 0.8)
    with pytest.raises(TypeError, match=r"chain"):
        mc.cluster("cpm_leiden", 0.8, algorithm_kwargs=[{}])
    with pytest.raises(TypeError, match=r"clustering\.cluster_on\(mc, on, \.\.\.\)"):
        mc.cluster("cpm_leiden", 0.8, cluster_on="fine")
    with pytest.raises(TypeError, match=r"cluster_on\(mc, on, cluster_within="):
        mc.cluster("cpm_leiden", 0.8, cluster_within_on=("group", "fine"))
    with pytest.raises(TypeError, match=r"weight_col="):
        mc.cluster("cpm_leiden", 0.8, cluster_within="group", cluster_on_weight="w")
    with pytest.raises(TypeError, match=r"chain"):
        utils_clustering.cluster(mc.similarity, 0.8, ["cc", "k_medoids"])
    with pytest.raises(TypeError, match=r"chain"):
        utils_clustering.cluster(mc.similarity, 0.8, "cc", algorithm_kwargs=[{}])


def test_cluster_one_algorithm():
    mc = _compendium()
    mc.cluster("cpm_leiden", 0.8, "a", seeds=[1, 2])
    expected = utils_clustering.cluster(mc.similarity, 0.8, "cpm_leiden", seeds=[1, 2])
    assert mc["a"].tolist() == _largest_first(expected)
    # algorithm_kwargs: merged over **kwargs; its weight_col and similarity_threshold entries
    mc.cluster(
        "k_mean_distance",
        0.5,
        "b",
        init_clustering_col="fine",
        algorithm_kwargs={"weight_col": "w2", "assignment_threshold": 0.01},
        assignment_threshold=0.5,
    )
    mc.cluster(
        "k_mean_distance",
        0.5,
        "c",
        init_clustering_col="fine",
        weight_col="w2",
        assignment_threshold=0.01,
    )
    assert mc["b"].tolist() == mc["c"].tolist()
    mc.cluster("cc", 0.2, "d", algorithm_kwargs={"similarity_threshold": 0.85})
    mc.cluster("cc", 0.85, "e")
    assert mc["d"].tolist() == mc["e"].tolist()


def test_kmeans_family_is_in_utils():
    for name in [
        "k_centroids_clustering",
        "k_medoids_clustering",
        "k_mean_distance_clustering",
        "k_median_distance_clustering",
    ]:
        assert callable(getattr(utils_clustering, name))
        assert not hasattr(analysis_clustering, name)
    assert analysis_clustering.__all__ == ["chain", "cluster_on", "recursive"]


# ---------------------------------------------------------------- chain()
@pytest.mark.parametrize("within", [None, "group"])
def test_chain_is_its_steps(within):
    mc = _compendium()
    algorithm_kwargs = [
        {"similarity_threshold": 0.7, "seeds": [3]},
        None,
        {"weight_col": "w2", "assignment_threshold": 0.05},
    ]
    analysis_clustering.chain(
        mc,
        ["cpm_leiden", "dcc", "k_centroids"],
        0.85,
        "chain",
        cluster_within=within,
        init_clustering_col="fine",
        weight_col="w",
        algorithm_kwargs=algorithm_kwargs,
    )
    # Each step: one cluster() call, initialized with the step before (unsorted until the last)
    kw = dict(cluster_within=within, weight_col="w")
    mc.cluster("cpm_leiden", 0.7, "steps", init_clustering_col="fine", seeds=[3],
               largest_clusters_first=False, **kw)
    mc.cluster("dcc", 0.85, "steps", init_clustering_col="steps",
               largest_clusters_first=False, **kw)
    mc.cluster("k_centroids", 0.85, "steps", init_clustering_col="steps",
               algorithm_kwargs={"weight_col": "w2"}, assignment_threshold=0.05, **kw)
    assert mc["chain"].tolist() == mc["steps"].tolist()
    # **kwargs go to every step
    analysis_clustering.chain(mc, similarity_threshold=0.8, save_name="a",
                              cluster_within=within, n_iterations=-1)
    mc.cluster("cpm_leiden", 0.8, "b", cluster_within=within, n_iterations=-1,
               largest_clusters_first=False)
    mc.cluster("k_centroids", 0.8, "b", cluster_within=within, init_clustering_col="b",
               n_iterations=-1)
    assert mc["a"].tolist() == mc["b"].tolist()


def test_chain_default_and_arguments():
    mc = _compendium()
    analysis_clustering.chain(mc, similarity_threshold=0.8, save_name="a")
    mc.cluster("cpm_leiden", 0.8, "b", largest_clusters_first=False)
    mc.cluster("k_centroids", 0.8, "b", init_clustering_col="b")
    assert mc["a"].tolist() == mc["b"].tolist()
    analysis_clustering.chain(mc, "cc", 0.8, "c")  # One algorithm: cluster()
    mc.cluster("cc", 0.8, "d")
    assert mc["c"].tolist() == mc["d"].tolist()
    with pytest.raises(ValueError, match="at least one"):
        analysis_clustering.chain(mc, [])
    with pytest.raises(ValueError, match="match algorithm length"):
        analysis_clustering.chain(mc, ["cc", "k_centroids"], algorithm_kwargs=[{}])
    with pytest.raises(TypeError, match="one dict"):
        analysis_clustering.chain(mc, algorithm_kwargs={"k_centroids": {}})


# ---------------------------------------------------------------- cluster_on()
@pytest.mark.parametrize("weight_col", [None, "w"])
def test_cluster_on_is_the_averages_clustering(weight_col):
    mc = _compendium()
    analysis_clustering.cluster_on(
        mc, "fine", "cpm_leiden", 0.7, "super", weight_col=weight_col, seeds=[5]
    )
    # Every cluster of fine in one supercluster
    for c in set(mc["fine"]):
        assert len(set(mc[mc["fine"] == c]["super"])) == 1
    # The averages' clustering (weighted, carrying the summed weights), mapped back
    aggregations = [] if weight_col is None else [(weight_col, "sum", weight_col)]
    mc_avg = mc.cluster_averages("fine", aggregations, weight_col=weight_col)
    mc_avg.cluster("cpm_leiden", 0.7, "x", weight_col=weight_col, seeds=[5],
                   largest_clusters_first=False)
    cluster_map = dict(zip(mc_avg["source_cluster"], mc_avg["x"]))
    assert mc["super"].tolist() == _largest_first([cluster_map[c] for c in mc["fine"]])


def test_cluster_on_chain_and_within():
    mc = _compendium()
    analysis_clustering.cluster_on(
        mc, "fine", similarity_threshold=0.7, save_name="super", cluster_within="group",
        weight_col="w",
    )
    seen = set()
    for g in sorted(set(mc["group"])):
        sub = mc[mc["group"] == g]
        assert seen.isdisjoint(sub["super"])  # No supercluster across groups
        seen |= set(sub["super"])
        for c in set(sub["fine"]):
            assert len(set(sub[sub["fine"] == c]["super"])) == 1
        # The group's averages clustered with the default chain
        sub_avg = sub.cluster_averages("fine", [("w", "sum", "w")], weight_col="w")
        analysis_clustering.chain(sub_avg, similarity_threshold=0.7, save_name="x",
                                  weight_col="w", largest_clusters_first=False)
        cluster_map = dict(zip(sub_avg["source_cluster"], sub_avg["x"]))
        assert _partition(sub["super"]) == _partition([cluster_map[c] for c in sub["fine"]])
    with pytest.raises(KeyError):
        analysis_clustering.cluster_on(mc, "missing")
    with pytest.raises(KeyError):
        analysis_clustering.cluster_on(mc, "fine", weight_col="missing")


# ---------------------------------------------------------------- recursive()
def _loop(mc, algorithm, threshold, col, within, weight_col, kwargs, max_iterations,
          reassign=True, reassign_within=True, convergence="membership"):
    """The pipelines' loop: cluster on the averages, reassign, until unchanged."""
    def state():
        return mc[col].to_numpy() if convergence == "membership" else mc[col].nunique()

    previous = state()
    for _ in range(max_iterations):
        analysis_clustering.cluster_on(mc, col, algorithm, threshold, col,
                                       cluster_within=within, weight_col=weight_col,
                                       **kwargs)
        if reassign:
            mc.cluster("k_centroids", save_name=col, init_clustering_col=col,
                       cluster_within=within if reassign_within else None,
                       weight_col=weight_col, assignment_threshold=0.1)
        current = state()
        if np.array_equal(previous, current):
            return True
        previous = current
    return False


@pytest.mark.parametrize("within", [None, "group"])
def test_recursive_is_its_loop(within):
    mc = _compendium(n=60)
    messages = []
    common = dict(cluster_within=within, weight_col="w",
                  reassign_kwargs={"assignment_threshold": 0.1})
    analysis_clustering.recursive(mc, "cpm_leiden", 0.8, "rec", initialize=True,
                                  max_iterations=2, seeds=[100], log=messages.append,
                                  **common)
    converged = analysis_clustering.recursive(mc, "dcc", 0.85, "rec", density=0.9,
                                              log=messages.append, **common)
    # The same, step by step
    mc.cluster("cpm_leiden", 0.8, "steps", cluster_within=within, seeds=[100])
    mc.cluster("k_centroids", save_name="steps", init_clustering_col="steps",
               cluster_within=within, weight_col="w", assignment_threshold=0.1)
    assert messages[0].startswith("rec: initial clustering: ")
    _loop(mc, "cpm_leiden", 0.8, "steps", within, "w", {"seeds": [100]}, 2)
    assert converged == _loop(mc, "dcc", 0.85, "steps", within, "w", {"density": 0.9}, 50)
    assert mc["rec"].tolist() == mc["steps"].tolist()
    assert all(m.startswith("rec: ") and m.endswith(" clusters") for m in messages)


def test_recursive_variants():
    mc = _compendium(n=60)
    # No reassignment, convergence on the number of clusters (the JASPAR pipeline)
    mc.cluster("cpm_leiden", 0.8, "a", cluster_within="group")
    mc.cluster("cpm_leiden", 0.8, "b", cluster_within="group")
    analysis_clustering.recursive(mc, "cpm_leiden", 0.8, "a", cluster_within="group",
                                  reassign_algorithm=None, convergence="n_clusters")
    _loop(mc, "cpm_leiden", 0.8, "b", "group", None, {}, 50, reassign=False,
          convergence="n_clusters")
    assert mc["a"].tolist() == mc["b"].tolist()
    # The reassignment over all motifs (the basic pipeline's clean-up)
    analysis_clustering.recursive(mc, "dcc", 0.9, "a", cluster_within="group", weight_col="w",
                                  reassign_kwargs={"assignment_threshold": 0.1},
                                  reassign_within=False)
    _loop(mc, "dcc", 0.9, "b", "group", "w", {}, 50, reassign_within=False)
    assert mc["a"].tolist() == mc["b"].tolist()
    # Only the initialization
    assert not analysis_clustering.recursive(mc, "cc", 0.8, "c", initialize=True,
                                             max_iterations=0, weight_col="w")
    mc.cluster("cc", 0.8, "d")
    mc.cluster("k_centroids", save_name="d", init_clustering_col="d", weight_col="w")
    assert mc["c"].tolist() == mc["d"].tolist()


def test_recursive_arguments():
    mc = _compendium()
    with pytest.raises(KeyError, match="initialize=True"):
        analysis_clustering.recursive(mc, save_name="missing")
    with pytest.raises(ValueError, match="max_iterations"):
        analysis_clustering.recursive(mc, save_name="fine", max_iterations=-1)
    with pytest.raises(ValueError, match="convergence"):
        analysis_clustering.recursive(mc, save_name="fine", convergence="labels")
