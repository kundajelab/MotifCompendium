"""
Benchmark the modified Bellman-Ford DP core.

Run:
    python tests/bench_composite_mbf.py [path/to/reference/composite.py]

Times the DP core alone (inputs pre-computed, so the GPU similarity step is excluded)
and the full end-to-end call. With a reference given (the original API, 4886214: one
skip_penalty_f, penalties added as numbers <= 0, cwm/b1h_ppm_ic), reports the speedup.
"""

import os
import sys
import time

import numpy as np

from test_composite_mbf import NEUTRAL, PENALTY_NAMES, api, load_module, make_case, negated, prepare


def make_workload(mod, n_cases=40, M=3, seed=11):
    rng = np.random.default_rng(seed)
    workload = []
    for _ in range(n_cases):
        F = int(rng.integers(4, 11))
        L = int(rng.integers(30, 61))
        motif, fingers = make_case(rng, F, M, L)
        workload.append((motif, fingers) + prepare(mod, motif, fingers, M))
    return workload


ZERO_PENALTIES = {name: 0.0 for name in PENALTY_NAMES}


def legacy_penalties():
    """NEUTRAL in the original API: one skip_penalty_f, every penalty negated (added)."""
    old = negated(NEUTRAL)
    return dict(sim_threshold=0.0, overlap_penalty_f1=old["overlap_penalty_f1"],
                overlap_penalty_f2=old["overlap_penalty_f2"], skip_penalty_f=old["skip_penalty_f1"],
                skip_penalty_l1=old["skip_penalty_l1"], skip_penalty_l2=old["skip_penalty_l2"])


def time_core(fn, workload, legacy, overrides=None):
    if legacy:
        kwargs = dict(legacy_penalties(), alignment_type="local", initial_score=0.0)
    else:
        kwargs = dict(NEUTRAL, alignment_type="local", return_matrices=False)
    kwargs.update(overrides or {})
    start = time.perf_counter()
    for fingers_n, motif_norm, sim_for, sim_rev, importance in (w[2:] for w in workload):
        fn(matrix_f=fingers_n, matrix_l=motif_norm, sim_for=sim_for, sim_rev=sim_rev,
           scale_factor=importance, **kwargs)
    return time.perf_counter() - start


def time_end_to_end(mod, workload, legacy):
    start = time.perf_counter()
    for motif, fingers, *_ in workload:
        if legacy:
            mod.run_modified_smith_waterman_znf(cwm=motif, b1h_ppm_ic=fingers, finger_length=3, **legacy_penalties())
        else:
            mod.run_modified_bellman_ford_alignment(target_motif=motif, reference_motif=fingers, finger_length=3,
                                                    **NEUTRAL)
    return time.perf_counter() - start


if __name__ == "__main__":
    new = load_module(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "MotifCompendium", "analysis",
                     "annotation.py"),
        "composite_new")
    workload = make_workload(new)
    n = len(workload)

    t_new_core = time_core(new.calculate_modified_smith_waterman_znf, workload, legacy=False)
    t_new_gen = time_core(new.calculate_modified_bellman_ford, workload, legacy=False)
    t_new_zero = time_core(new.calculate_modified_bellman_ford, workload, legacy=False, overrides=ZERO_PENALTIES)
    t_new_e2e = time_end_to_end(new, workload, legacy=False)
    print(f"new  frozen core      {t_new_core:7.3f}s  ({1000 * t_new_core / n:6.1f} ms/case)")
    print(f"new  generalized core {t_new_gen:7.3f}s  ({1000 * t_new_gen / n:6.1f} ms/case)")
    print(f"new  generalized, all penalties zero {t_new_zero:7.3f}s  ({1000 * t_new_zero / n:6.1f} ms/case)")
    print(f"new  end to end       {t_new_e2e:7.3f}s  ({1000 * t_new_e2e / n:6.1f} ms/case)")

    if len(sys.argv) > 1:
        import MotifCompendium.utils.config as utils_config
        if not hasattr(utils_config, "get_ic_scale"):  # The reference (next_version) uses its own names
            utils_config.get_ic_scale = utils_config.get_ic_scaled_similarity
            utils_config.set_ic_scale = utils_config.set_ic_scaled_similarity
        ref = load_module(sys.argv[1], "composite_ref")
        t_ref_core = time_core(api(ref, "calculate_modified_bellman_ford"), workload, legacy=True)
        t_ref_e2e = time_end_to_end(ref, workload, legacy=True)
        print(f"ref  core             {t_ref_core:7.3f}s  ({1000 * t_ref_core / n:6.1f} ms/case)")
        print(f"ref  end to end       {t_ref_e2e:7.3f}s  ({1000 * t_ref_e2e / n:6.1f} ms/case)")
        print(f"\nspeedup: core {t_ref_core / t_new_core:.2f}x, end to end {t_ref_e2e / t_new_e2e:.2f}x")
