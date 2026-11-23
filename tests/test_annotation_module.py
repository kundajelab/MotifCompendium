"""MotifCompendium.analysis.annotation as a module: the Bellman-Ford composites and ZNF
alignment (formerly MotifCompendium.utils.composite) and no debug output."""

import importlib

import numpy as np
import pandas as pd
import pytest

import MotifCompendium
import MotifCompendium.analysis.annotation as analysis_annotation

# Public names of the former MotifCompendium.utils.composite
COMPOSITE_NAMES = [
    "run_modified_bellman_ford_composite",
    "subunit_trim_spans",
    "ZNF_MIN_MBF_SCORE",
    "run_modified_bellman_ford_alignment",
    "compute_aligned_similarity",
    "calculate_modified_bellman_ford",
    "calculate_modified_smith_waterman_znf",
    "get_alignment_modified_bellman_ford",
    "visualize_motif",
    "visualize_motifs_n",
]


def test_composite_in_annotation():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("MotifCompendium.utils.composite")
    assert all(hasattr(analysis_annotation, n) for n in analysis_annotation.__all__)
    assert set(COMPOSITE_NAMES) <= set(analysis_annotation.__all__)
    for name in ("annotate_from_compendium", "annotate_from_pfm_file"):
        assert name in analysis_annotation.__all__
    assert analysis_annotation.ZNF_MIN_MBF_SCORE == 0.65
    # The array backend: CuPy on a GPU, else NumPy
    assert analysis_annotation.cp.module() is np or analysis_annotation.cp.module().__name__ == "cupy"


def test_no_debug_output(capsys):
    gata = np.zeros((5, 4))
    gata[np.arange(5), [2, 0, 3, 0, 0]] = 1
    fox = np.zeros((7, 4))
    fox[np.arange(7), [3, 2, 3, 3, 3, 0, 1]] = 1
    motifs = np.zeros((3, 30, 4))
    motifs[0, 5:10] = gata
    motifs[1, 5:10] = gata
    motifs[1, 15:20] = gata
    motifs[2, 5:10] = gata
    motifs[2, 15:22] = fox
    references = np.zeros((2, 30, 4))
    references[0, 5:10] = gata
    references[1, 15:22] = fox
    metadata = pd.DataFrame({"name": ["Single GATA", "Double GATA", "GATA + FOX"]})
    mc = MotifCompendium.build(motifs, metadata, safe=False)
    capsys.readouterr()
    # Every composite annotation path, and the per-round method
    for annotation_type in ("single", "homocomposite", "heterocomposite", "all"):
        analysis_annotation.annotate_from_labeled_motifs(
            mc,
            references,
            ["GATA", "FOX"],
            f"c_{annotation_type}",
            annotation_type,
            method="composite",
            save_images=False,
        )
    for annotation_type in ("heterocomposite", "all"):
        analysis_annotation.annotate_with_direct_motifs(
            mc,
            references[1:],
            ["FOX"],
            references[:1],
            ["GATA"],
            f"d_{annotation_type}",
            annotation_type,
            save_images=False,
        )
    analysis_annotation.annotate_from_labeled_motifs(
        mc, references, ["GATA", "FOX"], "r", save_images=False
    )
    assert mc["c_all_motifs_0"].tolist() == ["GATA", "GATA + GATA", "FOX + GATA"]
    # The Bellman-Ford composite and ZNF alignment
    out = analysis_annotation.run_modified_bellman_ford_composite(
        motifs[2], np.stack([np.pad(gata, ((0, 2), (0, 0))), fox])
    )  # GATA + FOX
    assert sorted(out[3].tolist()) == [0, 1]
    analysis_annotation.run_modified_bellman_ford_alignment(
        target_motif=motifs[1, 5:20],
        reference_motif=np.concatenate([gata[:3], gata[:3]]),
    )
    assert capsys.readouterr().out == ""


def test_import_does_not_touch_cupy():
    """Importing the annotation module neither imports CuPy nor initializes CUDA (chosen on first use)."""
    import subprocess
    import sys

    code = "import sys, MotifCompendium.analysis.annotation; print('cupy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
