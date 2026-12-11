"""Smoke tests for the diagnostic figures.

These exist because the plotting code reads attributes off the fitted objects
(`SelectionResult.alpha_abs`, `RunOutput.data.head`, ...) and so breaks whenever
those are renamed -- a break the rest of the suite would not catch, since the
pipeline itself never imports `plots`.
"""

import os

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from MotifCompendium.analysis.factorization.io import read_shap  # noqa: E402
from MotifCompendium.analysis.factorization.pipeline import RunConfig, run_one  # noqa: E402
from MotifCompendium.analysis.factorization.plots import (  # noqa: E402
    plot_basis,
    plot_basis_heatmap,
    plot_memberships,
    plot_run,
    plot_selection,
    plot_summary,
    plot_weights,
)


@pytest.fixture
def fitted(synth_h5):
    d = read_shap(synth_h5, "counts")
    return run_one(d, RunConfig(max_components=3, n_restarts=1))


@pytest.mark.parametrize(
    "fn", [plot_selection, plot_memberships, plot_weights, plot_basis, plot_basis_heatmap]
)
def test_each_diagnostic_figure_renders(fitted, tmp_path, fn):
    out = fn(fitted, str(tmp_path / f"{fn.__name__}.png"))
    assert os.path.getsize(out) > 3000
    plt.close("all")


def test_plot_run_writes_the_whole_set(fitted, tmp_path):
    paths = plot_run(fitted, str(tmp_path / "figs"))
    assert set(paths) == {"selection", "membership", "weights", "basis", "basis_heatmap"}
    assert all(os.path.getsize(p) > 3000 for p in paths.values())
    plt.close("all")


def test_plot_summary_takes_summary_rows(fitted, tmp_path):
    rows = [dict(fitted.metrics)]
    out = plot_summary(rows, str(tmp_path / "s"))
    assert os.path.getsize(out) > 3000
    plt.close("all")


def test_selection_figure_reports_the_absolute_penalty(fitted, tmp_path):
    """The subtitle needs alpha and alpha_abs to exist on the result."""
    sel = fitted.selection
    assert sel.alpha_abs == pytest.approx(sel.alpha * sel.sq_norm_X)
    assert os.path.getsize(plot_selection(fitted, str(tmp_path / "sel.png"))) > 3000
    plt.close("all")
