"""
The ISM cooperativity test: the joint effect of two motifs against the sum of their individual effects, at the
arrangement (orientation, spacing) where the joint effect is largest.

That arrangement is chosen from every tested one (4 orientations x n_spaces spacings) on the same background
sequences the test then uses. A Wilcoxon signed-rank p-value from its textbook null distribution assumes the
arrangement was fixed in advance; after choosing the largest of hundreds it is too small. Here the signed-rank
statistic keeps its definition, and its null distribution comes from sign flips of whole backgrounds: under the null
(no cooperativity at any arrangement), each background's excesses over the independent sum, at all arrangements
together, are symmetric about 0, as the signed-rank test already assumes at one arrangement. Flipping the sign of a
background's whole row keeps that null, and each flip repeats the selection and the statistic, so the p-value
accounts for the selection.

A tri-composite (three subunits: A core, B flank, C subflank) is tested only at its discovered arrangement (tri_test):
nothing is selected, so each split's null is the same sign-flip test on one column. It must beat the best pair plus
the remaining single for every split (AB+C, AC+B, BC+A): an intersection-union test, whose p-value is the largest of
the three.

Lightweight (numpy, scipy). Two identical copies: software pipeline/encode/utils_ism_stats.py (used by
pipeline_encode_composite_ism.py and by the recomputation of finished runs, pipeline_encode_composite_ism_pvalues.py)
and motifcompendium/encode/src/composite/ism_stats.py (used by ism_composite_models.py, ism_composite_motifs.py, the
ISM scripts run on Sherlock). Change both together.
"""
import numpy as np
from scipy.stats import rankdata, wilcoxon

P_VALUE_METHOD = "wilcoxon_signflip_selection"  # results.tsv joint_vs_sum_p_value_method
TRI_P_VALUE_METHOD = "signflip_fixed_iut"  # the same of a tri run (tri/results.tsv)
N_FLIPS = 10000  # p-values down to 1 / (N_FLIPS + 1)
SEED = 0

# The tri test's splits: the joint effect of A, B and C against a pair's joint effect plus the remaining single's
TRI_SPLITS = {"AB_C": ("AB", "C"), "AC_B": ("AC", "B"), "BC_A": ("BC", "A")}


def _numpy(x):
    """A NumPy array of x (a torch tensor on any device, or anything np.asarray takes)."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def excess_matrix(spacing_reduced, solo_reduced, keys):
    """
    Per background j and tested arrangement k: the excess d_j(k) = e_j(A,B; k) - e_j(A) - e_j(B) of the joint effect
    over the sum of the individual ones (e: the predicted log-count change from the unedited background, averaged
    over folds), from the mean-reduced predictions of the ISM (predictions_mean.h5: spacing_reduced; predictions_solo_
    mean.h5: solo_reduced; each [key][stage]['counts_foldmean'], per background).

    Returns (excess, columns): excess of shape (N, len(keys) * n_spaces), its columns the arrangements in keys order,
    spacing positions in order: column = keys.index(orientation) * n_spaces + position.
    """
    def counts(stages, stage):  # (N, n_spaces) for y_after of a spacing key, (N, 1) otherwise
        x = _numpy(stages[stage]["counts_foldmean"])
        return x.reshape(x.shape[0], -1)

    independent = sum(counts(solo_reduced[m], "y_after")[:, 0] - counts(solo_reduced[m], "y_before")[:, 0] for m in ("A", "B"))
    blocks, columns = [], []
    for key in keys:
        joint = counts(spacing_reduced[key], "y_after") - counts(spacing_reduced[key], "y_before")[:, :1]  # (N, n_spaces)
        blocks.append(joint - independent[:, None])
        columns += [(key, position) for position in range(joint.shape[1])]
    return np.concatenate(blocks, axis=1), columns


def wilcoxon_selection_adjusted(excess, best, n_flips=N_FLIPS, seed=SEED, batch=1000):
    """
    One-sided signed-rank test of excess[:, best] > 0, where best is the arrangement with the largest mean excess
    (equivalently the largest mean joint effect: the independent sum does not depend on the arrangement), chosen on
    the same backgrounds.

    Statistic T: the standardized positive-rank sum, (W+ - n(n+1)/4) / sqrt(n(n+1)(2n+1)/24), over the n nonzero
    differences (zeros dropped, as scipy's zero_method="wilcox"; standardized so that arrangements with different n
    compare). Null: B = n_flips draws of one random sign per background, applied to its whole row; per draw the
    arrangement with the largest mean flipped excess is selected again and T computed there. p = (1 + #{T_b >= T}) /
    (1 + B), never below 1 / (B + 1).

    Returns a dict: p_value (selection-adjusted), p_value_naive (scipy's Wilcoxon at best alone, the earlier test),
    statistic (T), n_flips.
    """
    D = _numpy(excess)
    n_backgrounds, _ = D.shape
    nonzero = D != 0
    # Ranks of |d| per arrangement among its nonzero differences (ties: average ranks)
    ranks = rankdata(np.abs(D), axis=0)
    ranks = np.where(nonzero, ranks - (~nonzero).sum(axis=0), 0.0)
    n = nonzero.sum(axis=0)
    mean = n * (n + 1) / 4.0
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    sd = np.where(sd > 0, sd, np.nan)
    signs = np.sign(D)

    statistic = (ranks[signs[:, best] > 0, best].sum() - mean[best]) / sd[best]
    p_value_naive = float(wilcoxon(D[:, best], alternative="greater").pvalue) if n[best] > 0 else 1.0
    if not np.isfinite(statistic):
        return {"p_value": 1.0, "p_value_naive": p_value_naive, "statistic": float("nan"), "n_flips": int(n_flips)}

    rng = np.random.default_rng(seed)
    at_least = 0
    for start in range(0, n_flips, batch):
        b = min(batch, n_flips - start)
        flips = rng.choice(np.array([-1.0, 1.0]), size=(b, n_backgrounds))
        chosen = np.argmax(flips @ D, axis=1)  # the largest mean flipped excess
        positive = flips * signs[:, chosen].T > 0  # (b, N)
        w_plus = (ranks[:, chosen].T * positive).sum(axis=1)
        t = (w_plus - mean[chosen]) / sd[chosen]
        at_least += int(np.count_nonzero(t >= statistic - 1e-12))
    return {
        "p_value": (1 + at_least) / (1 + n_flips),
        "p_value_naive": p_value_naive,
        "statistic": float(statistic),
        "n_flips": int(n_flips),
    }


def tri_excess(tri_reduced):
    """
    Per split XY_Z of TRI_SPLITS and background j: the excess d_j = e_j(ABC) - e_j(XY) - e_j(Z) of the joint effect of
    the three subunits over the pair's joint effect plus the remaining single's (e: the predicted log-count change from
    the unedited background, averaged over folds), from the tri test's mean-reduced predictions (tri/
    predictions_tri_mean.h5: tri_reduced[subset][stage]['counts_foldmean'], per background, for the subsets ABC, AB, AC,
    BC, A, B, C). Returns {split: d, shape (N,)}.
    """
    def effect(subset):
        stages = tri_reduced[subset]
        after, before = (_numpy(stages[stage]["counts_foldmean"]).reshape(-1) for stage in ("y_after", "y_before"))
        return after - before

    return {split: effect("ABC") - effect(pair) - effect(single) for split, (pair, single) in TRI_SPLITS.items()}


def tri_test(tri_reduced, n_flips=N_FLIPS, seed=SEED):
    """
    The cooperativity test of a tri-composite at its one (discovered) arrangement: per split, the one-sided signed-rank
    test of d > 0 (tri_excess) with wilcoxon_selection_adjusted's sign-flip null on that one column (nothing to select,
    so it is the plain sign-flip test of the fixed arrangement), with the same n_flips and seed as a di run. The
    tri-composite is cooperative only if every split is (its joint effect beats each pair plus the remaining single):
    an intersection-union test, p = the largest split p-value (level alpha without a multiplicity correction), and its
    effect the smallest mean excess.

    Returns a dict: per split S, excess_S (mean over backgrounds), p_value_S, p_value_naive_S (scipy's Wilcoxon) and
    statistic_S; p_value (max over S), p_value_naive (max over S), effect (min over S of excess_S), n_flips.
    """
    out = {}
    for split, d in tri_excess(tri_reduced).items():
        test = wilcoxon_selection_adjusted(d[:, None], 0, n_flips=n_flips, seed=seed)
        out[f"excess_{split}"] = float(d.mean())
        out[f"p_value_{split}"] = test["p_value"]
        out[f"p_value_naive_{split}"] = test["p_value_naive"]
        out[f"statistic_{split}"] = test["statistic"]
    out["p_value"] = max(out[f"p_value_{split}"] for split in TRI_SPLITS)
    out["p_value_naive"] = max(out[f"p_value_naive_{split}"] for split in TRI_SPLITS)
    out["effect"] = min(out[f"excess_{split}"] for split in TRI_SPLITS)
    out["n_flips"] = int(n_flips)
    return out
