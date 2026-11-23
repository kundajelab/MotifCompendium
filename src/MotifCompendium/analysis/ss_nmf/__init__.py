"""ss-NMF: simplex-constrained factorization of per-cCRE SHAP attributions.

Solves ``min_{M,A,B} ||X - A B||_F^2 + alpha * M`` subject to ``A >= 0`` and
rows of ``A`` summing to one, then heads examples by snapping their weight
vectors to uniform-mixture reference points on the simplex.

The command-line pipeline is ``python -m MotifCompendium.analysis.ss_nmf.cli``
(driver: ``pipeline/ss_nmf/ss_nmf.sh``). The ss-NMF pages of the documentation
describe the model, the solver and the design questions.

Note:
    Provenance: this subpackage is the ``ss_nmf`` package of the ss-nmf
    repository (https://github.com/kundajelab/ss-nmf, commit 9f18582), folded
    into MotifCompendium, where it is maintained from now on. The ss-nmf code
    was released under the MIT License (Copyright (c) 2026 Kundaje Lab), the
    license MotifCompendium uses. Its MotifCompendium calls were ported to this
    package's API (:mod:`MotifCompendium.analysis.annotation`).
"""

from .alpha_selection import (
    AlphaRecommendation,
    alpha_interval,
    bi_cross_validate_components,
    recommend_alpha,
)
from .factorization import (
    FactorizationResult,
    SimplexFactorization,
    init_basis,
    reconstruction_error,
    solve_basis,
    solve_weights,
)
from .io import HEADS, ROW_SCALINGS, ShapData, apply_row_scaling, discover_h5, read_shap
from .membership import MembershipResult, assign_membership, reference_set
from .model_selection import (
    SelectionResult,
    SweepEntry,
    choose_by_penalty,
    alpha_path,
    resolve_alpha,
    select_n_components,
    sweep_components,
)
from .pipeline import RunConfig, RunOutput, run_many, run_one, save_run, summarize
from .simplex import project_to_simplex, simplex_subset_references, subset_labels

__all__ = [
    "AlphaRecommendation",
    "alpha_interval",
    "bi_cross_validate_components",
    "recommend_alpha",
    "FactorizationResult",
    "SimplexFactorization",
    "init_basis",
    "reconstruction_error",
    "solve_basis",
    "solve_weights",
    "HEADS",
    "ROW_SCALINGS",
    "ShapData",
    "apply_row_scaling",
    "discover_h5",
    "read_shap",
    "MembershipResult",
    "assign_membership",
    "reference_set",
    "SelectionResult",
    "SweepEntry",
    "choose_by_penalty",
    "alpha_path",
    "resolve_alpha",
    "select_n_components",
    "sweep_components",
    "RunConfig",
    "RunOutput",
    "run_many",
    "run_one",
    "save_run",
    "summarize",
    "project_to_simplex",
    "simplex_subset_references",
    "subset_labels",
]
