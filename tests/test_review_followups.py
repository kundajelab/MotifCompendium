"""Review follow-up (2026-12-12): RC alignments in each reference's own frame (mixed-length PFM files)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import MotifCompendium  # noqa: E402
import MotifCompendium.utils.analysis as utils_analysis  # noqa: E402
import MotifCompendium.utils.motif as utils_motif  # noqa: E402


def _one_hot(seq):
    cmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    arr = np.full((len(seq), 4), 1e-4)
    for i, ch in enumerate(seq):
        arr[i, cmap[ch]] = 1.0
    return arr / arr.sum(axis=1, keepdims=True)


def test_pfm_mixed_length_reverse_strand_offsets(tmp_path):
    seqs = {"M6": "ACGTCC", "M10": "GATTACACCA", "M14": "TTGACGGCATAGCA"}
    pfms = {name: _one_hot(seq) for name, seq in seqs.items()}
    pfm_path = tmp_path / "mixed.pfm"
    with open(pfm_path, "w") as f:
        for name, m in pfms.items():
            f.write(f">{name}\n" + "".join(" ".join(f"{v:.6f}" for v in row) + "\n" for row in m))
    cases = [("M6", True, 15), ("M10", True, 4), ("M14", True, 9), ("M10", False, 7), ("M6", False, 20)]
    targets = []
    for name, rc, start in cases:
        motif = utils_motif.reverse_complement(pfms[name]) if rc else pfms[name]
        target = np.zeros((30, 4))
        target[start : start + len(motif)] = motif
        targets.append(target)
    mc = MotifCompendium.build(
        np.stack(targets), pd.DataFrame({"name": [f"t{i}" for i in range(len(cases))]}), safe=False
    )
    utils_analysis.assign_label_from_pfms(mc, str(pfm_path), save_col_prefix="pfm", save_images=False)
    for i, (name, rc, start) in enumerate(cases):
        assert str(mc["pfm_name0"].iloc[i]).endswith(name), i
        assert bool(mc["pfm_alignment_rc0"].iloc[i]) is rc, i
        assert int(mc["pfm_alignment_h0"].iloc[i]) == start, i


def test_empty_reference_gives_no_match_columns():
    """No reference motifs at all (e.g. a reference subset that matched no names) gives no-match columns, not an
    IndexError from the per-reference RC offsets (as motifcompendium-v1 55c953c)."""
    targets = np.stack([np.eye(4)[[0, 1, 2, 3, 0, 1]] * 1.0] * 2)
    mc = MotifCompendium.build(targets, pd.DataFrame({"name": ["t0", "t1"]}), safe=False)
    mc.assign_label_from_motifs(np.zeros((0, 6, 4)), [], min_score=0.5, save_col_prefix="empty", save_images=False)
    assert [str(x) for x in mc["empty_name0"]] == ["", ""]
    assert [int(x) for x in mc["empty_alignment_h0"]] == [0, 0]
