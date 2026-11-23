"""next_version's cluster(cluster_within=..., cluster_on_weight=...) and its other multi-step calls.

In next_version, cluster_on_weight acts as weight_col: with cluster_within, each cluster_within
group is clustered with its motifs' weights (next_version af2c29c). In v1 these calls are the
recipes of MotifCompendium.analysis.clustering (chain(), cluster_on(), with weight_col), and
cluster() raises on the next_version arguments. The memberships are compared with next_version's
on the tutorial compendium when next_version (NEXT_VERSION_ROOT, or the default path below) and
the tutorial data are available, each version run in its own process.
"""

import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import MotifCompendium
import MotifCompendium.analysis.clustering as analysis_clustering
import MotifCompendium.utils.clustering as utils_clustering

_NV_ROOT = os.environ.get(
    "NEXT_VERSION_ROOT", "/oak/stanford/groups/akundaje/cmyun/software/motifcompendium"
)
_TUTORIAL_CACHE = os.path.expanduser("~/.cache/MotifCompendium/data/tutorial_data/0")

# Run by each version: the tutorial compendium's memberships for these calls (next_version's
#   cluster() arguments; v1 runs them as its recipes)
_SCRIPT = """
import json, sys, warnings
import numpy as np
import MotifCompendium
MotifCompendium.set_compute_options(max_cpus=2)
try:
    import MotifCompendium.analysis.clustering as ac
    V1 = hasattr(ac, "chain")
except ImportError:
    V1 = False
d = sys.argv[1]
mc = MotifCompendium.build_from_modisco(
    {"cardiomyocyte": d + "/cardiomyocyte_modisco.h5", "endothelial": d + "/endothelial_modisco.h5"}
)
calls = {
    "c95": dict(similarity_threshold=0.95),
    "within_w": dict(similarity_threshold=0.75, cluster_within="model", cluster_on_weight="num_seqlets"),
    "within": dict(similarity_threshold=0.75, cluster_within="model"),
    "within_w_cc": dict(
        algorithm=["cc", "k_centroids"], similarity_threshold=0.6, cluster_within="model",
        cluster_on_weight="num_seqlets",
    ),
    "within_cc": dict(algorithm=["cc", "k_centroids"], similarity_threshold=0.6, cluster_within="model"),
    "within_on_w": dict(
        similarity_threshold=0.85, cluster_within_on=("model", "c95"), cluster_on_weight="num_seqlets"
    ),
    "on_w": dict(similarity_threshold=0.85, cluster_on="c95", cluster_on_weight="num_seqlets"),
    "on_cpm": dict(algorithm="cpm_leiden", similarity_threshold=0.8, cluster_on="c95"),
}


def run(name, kwargs):
    if not V1:
        mc.cluster(save_name=name, **kwargs)
        return
    kwargs = dict(kwargs)
    if "cluster_on_weight" in kwargs:
        kwargs["weight_col"] = kwargs.pop("cluster_on_weight")
    if "cluster_within_on" in kwargs:
        kwargs["cluster_within"], kwargs["cluster_on"] = kwargs.pop("cluster_within_on")
    algorithm = kwargs.pop("algorithm", ("cpm_leiden", "k_centroids"))  # next_version's default
    if "cluster_on" in kwargs:
        ac.cluster_on(mc, kwargs.pop("cluster_on"), algorithm, save_name=name, **kwargs)
    else:
        ac.chain(mc, algorithm, save_name=name, **kwargs)




def recursive(name, within):
    # The atlas pipelines' clustering: recursive() in v1, its loops in next_version
    reassign = dict(assignment_threshold=0.1, n_iterations=-1)
    if V1:
        common = dict(cluster_within=within, weight_col="num_seqlets", reassign_kwargs=reassign)
        ac.recursive(mc, "cpm_leiden", 0.8, name, initialize=True, max_iterations=3,
                     n_iterations=-1, seeds=[100, 200], **common)
        ac.recursive(mc, "dcc", 0.85, name, max_iterations=50, density=1.0, seed=100, **common)
        return
    within_kw = {} if within is None else {"cluster_within": within}
    on = {"cluster_on": name} if within is None else {"cluster_within_on": (within, name)}

    def reassign_step():
        mc.cluster(algorithm="k_centroids", save_name=name, init_clustering_col=name,
                   weight_col="num_seqlets", **reassign, **within_kw)

    mc.cluster(algorithm="cpm_leiden", similarity_threshold=0.8, save_name=name,
               n_iterations=-1, seeds=[100, 200], **within_kw)
    reassign_step()
    membership = mc[name]
    for alg, thr, n, akw in [("cpm_leiden", 0.8, 3, {"n_iterations": -1, "seeds": [100, 200]}),
                             ("dcc", 0.85, 50, {"density": 1.0, "seed": 100})]:
        for i in range(n):
            mc.cluster(algorithm=alg, similarity_threshold=thr, save_name=name,
                       cluster_on_weight="num_seqlets", **on, **akw)
            reassign_step()
            new_membership = mc[name]
            if np.array_equal(membership, new_membership):
                break
            membership = new_membership


out = {"name": [str(x) for x in mc["name"]], "warnings": {}}
for name, kwargs in calls.items():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run(name, kwargs)
    out[name] = [int(x) for x in mc[name]]
    out["warnings"][name] = [x.category.__name__ for x in w if "cluster_on_weight" in str(x.message)]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for name, within in [("recursive", None), ("recursive_within", "model")]:
        recursive(name, within)
        out[name] = [int(x) for x in mc[name]]
json.dump(out, open(sys.argv[2], "w"))
"""


def _partition(labels):
    """labels renumbered by first occurrence (equal for equal partitions)."""
    first = {}
    return [first.setdefault(x, len(first)) for x in labels]


def _compendium(n=40, length=10, seed=0):
    rg = np.random.default_rng(seed)
    base = rg.random((4, length, 4)) * (rg.random((4, length, 1)) > 0.4)
    motifs = base[rg.integers(0, 4, size=n)] + 0.6 * rg.random((n, length, 4))
    meta = pd.DataFrame(
        {
            "name": [f"m{i}" for i in range(n)],
            "group": rg.integers(0, 3, size=n),
            "w": rg.integers(1, 1000, size=n),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MotifCompendium.build(motifs, meta, safe=False)


@pytest.mark.parametrize("threshold", [0.6, 0.75, 0.9])
def test_cluster_within_cluster_on_weight(threshold):
    mc = _compendium()
    # next_version's cluster(cluster_within=, cluster_on_weight=) is chain(cluster_within=, weight_col=)
    analysis_clustering.chain(
        mc,
        similarity_threshold=threshold,
        save_name="weight_col",
        cluster_within="group",
        weight_col="w",
    )
    with pytest.raises(TypeError, match="weight_col"):
        mc.cluster(
            similarity_threshold=threshold, cluster_within="group", cluster_on_weight="w"
        )
    # Each group clustered with its motifs' weights (next_version's definition): CPM Leiden,
    #   then K-centroids from its clustering
    for group in sorted(set(mc["group"])):
        sub = mc[mc["group"] == group]
        cpm = utils_clustering.cluster(sub.similarity, threshold, "cpm_leiden")
        expected = utils_clustering.cluster(
            sub.similarity,
            threshold,
            "k_centroids",
            motifs=sub.motifs,
            alignment_rc_matrix=sub.alignment_rc,
            alignment_h_matrix=sub.alignment_h,
            init_membership=np.asarray(cpm),
            weights=sub["w"].to_numpy(),
        )
        assert _partition(sub["weight_col"]) == _partition(expected)
        others = mc[mc["group"] != group]["weight_col"]
        assert set(sub["weight_col"]).isdisjoint(others)  # No cluster across groups


def test_cluster_within_on_weight_next_version(tmp_path):
    files = ["cardiomyocyte_modisco.h5", "endothelial_modisco.h5"]
    if not all(os.path.isfile(os.path.join(_TUTORIAL_CACHE, f)) for f in files):
        pytest.skip(f"tutorial data not cached in {_TUTORIAL_CACHE}")
    if not os.path.isfile(os.path.join(_NV_ROOT, "MotifCompendium", "MotifCompendium.py")):
        pytest.skip(f"next_version not found ({_NV_ROOT}; set NEXT_VERSION_ROOT)")
    script = tmp_path / "memberships.py"
    script.write_text(_SCRIPT)
    v1_root = os.path.dirname(os.path.dirname(os.path.abspath(MotifCompendium.__file__)))
    results = {}
    for version, root in [("v1", v1_root), ("next_version", _NV_ROOT)]:
        env = dict(os.environ, PYTHONPATH=root, CUDA_VISIBLE_DEVICES="")
        out = tmp_path / f"{version}.json"
        subprocess.run(
            [sys.executable, str(script), _TUTORIAL_CACHE, str(out)],
            env=env,
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        results[version] = json.loads(out.read_text())
    v1, nv = results["v1"], results["next_version"]
    assert v1["name"] == nv["name"]
    calls = ["c95", "within_w", "within", "within_w_cc", "within_cc", "within_on_w", "on_w", "on_cpm"]
    for call in calls + ["recursive", "recursive_within"]:
        assert v1[call] == nv[call], call
    # The weights change these memberships, so the comparison covers them
    assert _partition(v1["within_w"]) != _partition(v1["within"])
    assert _partition(v1["within_w_cc"]) != _partition(v1["within_cc"])
    # next_version warns that cluster_on_weight will be deprecated; v1 does not
    assert v1["warnings"]["within_w"] == []
