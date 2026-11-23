"""The logo plotting API: trim tuples, plot_motif(s)/plot_motif_stack(s), add_logos/add_logo_stacks."""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

import MotifCompendium
import MotifCompendium.analysis.annotation as analysis_annotation
import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.motif as utils_motif
import MotifCompendium.utils.plotting as utils_plotting
import MotifCompendium.utils.visualization as utils_visualization

BARE_TRIMS = [True, False, 0, 0.1, 1, 30, "trim", ["trim", True]]
WRONG_TUPLES = [
    (), ("trim",), ("trim", 2), ("trim", -0.1), ("trim", float("nan")), ("trim", "x"),
    ("trim", True, 1), ("length", 0), ("length", -3), ("length", 1.5), ("length", True),
    ("length", None), ("foo", 1), ("TRIM", True),
]


@pytest.fixture(autouse=True)
def _fast_plotting():
    """Fast plotting, one CPU (restored after each test)."""
    fast, cpus = utils_config.get_fast_plotting(), utils_config.get_max_cpus()
    MotifCompendium.set_compute_options(fast_plotting=True, max_cpus=1)
    yield
    MotifCompendium.set_compute_options(fast_plotting=fast, max_cpus=cpus)


def _motifs(n=6, length=16, seed=0):
    rg = np.random.default_rng(seed)
    motifs = rg.random((n, length, 4)) * (rg.random((n, length, 1)) > 0.3)
    motifs[:, :3] = 0  # zero flanks
    motifs[1, -4:] = 0
    motifs[2] *= -1  # negative
    return motifs


def _compendium(motifs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mc = MotifCompendium.build(motifs, pd.DataFrame({"name": [f"m{i}" for i in range(len(motifs))]}), safe=False)
    return mc


# validate_trim / validate_logo_plotting_kws
def test_validate_trim_forms():
    assert utils_plotting.validate_trim(None) is None
    assert utils_plotting.validate_trim(("trim", False)) is None
    assert utils_plotting.validate_trim(("trim", np.bool_(False))) is None
    assert utils_plotting.validate_trim(("trim", True)) == ("trim", True)
    assert utils_plotting.validate_trim(("trim", np.bool_(True))) == ("trim", True)
    for value in (0, 0.0, 0.1, 1, np.float64(0.5)):
        assert utils_plotting.validate_trim(("trim", value)) == ("trim", value)
    assert utils_plotting.validate_trim(("length", 12)) == ("length", 12)
    out = utils_plotting.validate_trim(("length", np.int64(7)))
    assert out == ("length", 7) and type(out[1]) is int


@pytest.mark.parametrize("trim", BARE_TRIMS)
def test_validate_trim_bare_value(trim):
    with pytest.raises(TypeError, match=r"\('trim', <bool or number in \[0, 1\]>\) or \('length', <int>\)"):
        utils_plotting.validate_trim(trim)


@pytest.mark.parametrize("trim", WRONG_TUPLES)
def test_validate_trim_wrong_tuple(trim):
    with pytest.raises(ValueError, match="trim must be None"):
        utils_plotting.validate_trim(trim)


def test_validate_logo_plotting_kws():
    kws = utils_plotting.validate_logo_plotting_kws(
        {"trim": ("trim", False), "ic_scale": True, "bgcolor": "palegreen"}
    )
    assert kws == {"trim": None, "ic_scale": True, "bgcolor": "palegreen"}
    assert utils_plotting.validate_logo_plotting_kws({}) == {}
    with pytest.raises(ValueError, match=r"'trim': \('length', 12\)"):
        utils_plotting.validate_logo_plotting_kws({"trim": None, "length": 12})
    with pytest.raises(ValueError, match="unknown keys"):
        utils_plotting.validate_logo_plotting_kws({"trimm": ("trim", True)})
    with pytest.raises(TypeError, match=r"logo_plotting_kws\['trim'\]"):
        utils_plotting.validate_logo_plotting_kws({"trim": True})
    with pytest.raises(TypeError):
        utils_plotting.validate_logo_plotting_kws({"ic_scale": 1})
    with pytest.raises(TypeError):
        utils_plotting.validate_logo_plotting_kws({"bgcolor": 0})
    with pytest.raises(TypeError):
        utils_plotting.validate_logo_plotting_kws([("trim", ("trim", True))])


# LogoPlottingInput
def test_logo_plotting_input_trim():
    motif = _motifs()[1]
    L = motif.shape[0]

    def df(trim, **kw):
        lpi = utils_plotting.LogoPlottingInput(motif, trim=trim, **kw)
        lpi.set_bounds(-2, L + 1)
        return lpi.get_motif_df()

    untrimmed = df(None, pos=1)
    assert list(untrimmed.index) == list(range(-2, L + 2))  # repositioned and reindexed
    pd.testing.assert_frame_equal(df(("trim", False), pos=1), untrimmed)
    expected = {
        ("trim", True): utils_motif.trim_motif(motif, 1 / L),
        ("trim", 0): utils_motif.trim_motif(motif, 0),
        ("trim", 0.1): utils_motif.trim_motif(motif, 0.1),
        ("length", 6): utils_motif.resize_motif(motif, 6),
        ("length", 20): utils_motif.resize_motif(motif, 20),
    }
    for trim, trimmed in expected.items():
        got = df(trim, pos=1)  # not repositioned
        assert np.array_equal(got.to_numpy(), trimmed), trim
        assert list(got.index) == list(range(len(trimmed)))
    # IC scaled before trimming, the reverse complement of the forward trim
    got = df(("trim", True), ic_scale=True, revcomp=True)
    ic = utils_motif.ic_scale(motif)
    assert np.allclose(got.to_numpy(), utils_motif.reverse_complement(utils_motif.trim_motif(ic, 1 / L)))
    with pytest.raises(TypeError):
        utils_plotting.LogoPlottingInput(motif, trim=True)
    with pytest.raises(ValueError):
        utils_plotting.LogoPlottingInput(motif, trim=("length", 0))
    assert "length" not in inspect.signature(utils_plotting.LogoPlottingInput).parameters


# Signatures: the same order and keyword-only arguments
def test_plot_signatures():
    def split(func):
        params = inspect.signature(func).parameters.values()
        positional = [p.name for p in params if p.kind is p.POSITIONAL_OR_KEYWORD]
        keyword = [p.name for p in params if p.kind is p.KEYWORD_ONLY]
        return positional, keyword

    assert split(utils_plotting.plot_motif) == (["motif", "trim", "encode", "show", "save_loc"], ["ic_scale", "bgcolor"])
    assert split(utils_plotting.plot_motifs) == (["motifs", "trim", "encode", "save_locs"], ["ic_scale", "bgcolor"])
    assert split(utils_plotting.plot_motif_stack) == (
        ["motif_stack", "alignment_rc", "alignment_h", "trim", "encode", "show", "save_loc", "parallel"],
        ["ic_scale", "bgcolor"],
    )
    assert split(utils_plotting.plot_motif_stacks) == (
        ["motifs_stack_list", "alignment_rc_list", "alignment_h_list", "trim", "encode", "save_locs"],
        ["ic_scale", "bgcolor"],
    )
    for func in (utils_plotting.plot_motif, utils_plotting.plot_motifs, utils_plotting.plot_motif_stack,
                 utils_plotting.plot_motif_stacks):
        assert inspect.signature(func).parameters["trim"].default is None
    assert split(MotifCompendium.MotifCompendium.add_logos) == (["self", "motifs", "image_name"], ["logo_plotting_kws"])
    assert split(MotifCompendium.MotifCompendium.add_logo_stacks) == (
        ["self", "motifs_stack_list", "image_name", "alignment_rc_list", "alignment_h_list"], ["logo_plotting_kws"]
    )
    assert split(MotifCompendium.MotifCompendium.summary_table_excel) == (["self", "xlsx_out", "columns"],
                                                                         ["logo_plotting_kws", "column_desc_dict"])
    for method in ("summary_table_html", "summary_table_excel"):
        default = inspect.signature(getattr(MotifCompendium.MotifCompendium, method)).parameters["logo_plotting_kws"]
        assert default.default == {"trim": ("trim", True)}
    defaults = {"annotate_from_compendium": ("trim", True), "annotate_from_pfm_file": ("trim", 0),
                "annotate_from_labeled_motifs": ("trim", 0), "annotate_with_direct_motifs": ("trim", 0)}
    for name, trim in defaults.items():
        default = inspect.signature(getattr(analysis_annotation, name)).parameters["logo_plotting_kws"].default
        assert default == {"trim": trim}, name


# plot_motif / plot_motifs / plot_motif_stack / plot_motif_stacks
@pytest.mark.parametrize("trim", [None, ("trim", True), ("trim", 0), ("trim", 0.2), ("length", 8)])
def test_plot_functions_agree(trim):
    motifs = _motifs()
    singles = [utils_plotting.plot_motif(m, trim, True) for m in motifs]
    assert utils_plotting.plot_motifs(motifs, trim, True) == singles
    lpis = [utils_plotting.LogoPlottingInput(m, trim=trim) for m in motifs]
    assert [x.utf8_plot for x in utils_plotting.plot_many_motif_logos(lpis)] == singles
    stacks = [motifs[:3], motifs[3:]]
    rcs = [np.array([False, True, False]), np.array([True, False, False])]
    hs = [np.array([0, 2, -1]), np.array([1, 0, 0])]
    stack_logos = [utils_plotting.plot_motif_stack(s, rc, h, trim, True) for s, rc, h in zip(stacks, rcs, hs)]
    assert utils_plotting.plot_motif_stacks(stacks, rcs, hs, trim, True) == stack_logos
    assert all(isinstance(x, str) and x for x in singles + stack_logos)


def test_plot_functions_reject_bare_trim():
    motifs = _motifs()
    calls = [
        lambda t: utils_plotting.plot_motif(motifs[0], t),
        lambda t: utils_plotting.plot_motifs(motifs, t),
        lambda t: utils_plotting.plot_motif_stack(motifs, trim=t),
        lambda t: utils_plotting.plot_motif_stack(np.zeros((2, 8, 4)), trim=t),  # Also for an all-zero stack
        lambda t: utils_plotting.plot_motif_stacks([motifs], trim=t),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="trim must be"):
            call(True)
        with pytest.raises(ValueError, match="trim must be"):
            call(("length", 0))
    with pytest.raises(TypeError):
        utils_plotting.plot_motif(motifs[0], length=8)


def test_bgcolor():
    motifs = _motifs()
    white = utils_plotting.plot_motif(motifs[0], encode=True)
    assert utils_plotting.plot_motif(motifs[0], encode=True, bgcolor="white") == white
    green = utils_plotting.plot_motif(motifs[0], encode=True, bgcolor="palegreen")
    assert green != white
    assert utils_plotting.plot_motifs(motifs[:1], encode=True, bgcolor="palegreen") == [green]
    stack_white = utils_plotting.plot_motif_stack(motifs[:2], encode=True)
    stack_green = utils_plotting.plot_motif_stack(motifs[:2], encode=True, bgcolor="palegreen")
    assert stack_green != stack_white
    assert utils_plotting.plot_motif_stacks([motifs[:2]], encode=True, bgcolor="palegreen") == [stack_green]
    with pytest.raises(TypeError):
        utils_plotting.plot_motif_stack(motifs[:2], bgcolor=None)


# add_logos / add_logo_stacks
def test_add_logos_uses_plot_motifs(monkeypatch):
    motifs = _motifs()
    motifs[4] = motifs[0]  # a duplicate: plotted once
    mc = _compendium(motifs)
    calls = []
    plot_motifs = utils_plotting.plot_motifs

    def recording(*args, **kwargs):
        calls.append((args, kwargs))
        return plot_motifs(*args, **kwargs)

    monkeypatch.setattr(utils_plotting, "plot_motifs", recording)
    kws = {"trim": ("length", 9), "ic_scale": True, "bgcolor": "palegreen"}
    mc.add_logos(motifs, "logo", logo_plotting_kws=kws)
    assert len(calls) == 1
    (plotted,), kwargs = calls[0]
    assert len(plotted) == len(motifs) - 1
    assert kwargs == {"encode": True, **kws}
    logos = mc.get_images("logo")
    assert logos[4] == logos[0]
    assert logos == plot_motifs(motifs, ("length", 9), True, ic_scale=True, bgcolor="palegreen")


def test_add_logos_rejects_old_kws():
    motifs = _motifs()
    mc = _compendium(motifs)
    for kws, error in [({"trim": True}, TypeError), ({"trim": 0}, TypeError), ({"length": 8}, ValueError),
                       ({"trim": None, "length": 8}, ValueError), ({"trim": ("trim", 3)}, ValueError)]:
        with pytest.raises(error):
            mc.add_logos(motifs, "logo", logo_plotting_kws=kws)
        assert "logo" not in mc.images()
    with pytest.raises(TypeError):
        mc.add_logos(motifs, "logo", ("trim", True))  # logo_plotting_kws is keyword-only


def test_add_logo_stacks():
    motifs = _motifs()
    mc = _compendium(motifs)
    stacks = [motifs[[i, (i + 1) % len(motifs)]] for i in range(len(motifs))]
    rcs = [np.array([False, bool(i % 2)]) for i in range(len(motifs))]
    hs = [np.array([0, i % 3]) for i in range(len(motifs))]
    kws = {"trim": ("trim", True), "ic_scale": True, "bgcolor": "palegreen"}
    mc.add_logo_stacks(stacks, "stacks", rcs, hs, logo_plotting_kws=kws)
    expected = utils_plotting.plot_motif_stacks(stacks, rcs, hs, ("trim", True), True, ic_scale=True,
                                                bgcolor="palegreen")
    assert mc.get_images("stacks") == expected
    mc.add_logo_stacks(stacks, "plain")
    assert mc.get_images("plain") == utils_plotting.plot_motif_stacks(stacks, encode=True)
    with pytest.raises(TypeError):
        mc.add_logo_stacks(stacks, "x", rcs, hs, True)  # The former positional trim
    with pytest.raises(TypeError):
        mc.add_logo_stacks(stacks, "x", logo_plotting_kws={"trim": 0.1})
    with pytest.raises(ValueError):
        mc.add_logo_stacks(stacks, "x", logo_plotting_kws={"length": 10})
    assert "x" not in mc.images()


def test_summary_tables_default_trim(tmp_path, monkeypatch):
    motifs = _motifs()
    mc = _compendium(motifs)
    mc.summary_table_html(str(tmp_path / "a.html"), ["name"])
    assert mc.get_images("logo (fwd)") == utils_plotting.plot_motifs(motifs, ("trim", True), True)
    # Only the logos of summary_table_excel (not its .xlsx writer)
    monkeypatch.setattr(utils_visualization, "df_to_xlsx", lambda *args, **kwargs: None)
    mc = _compendium(motifs)
    mc.summary_table_excel(str(tmp_path / "a.xlsx"), ["name"], logo_plotting_kws={"trim": ("trim", 0)})
    assert mc.get_images("logo (rev)") == utils_plotting.plot_motifs(
        utils_motif.reverse_complement(motifs), ("trim", 0), True
    )
    with pytest.raises(TypeError):
        _compendium(motifs).summary_table_html(str(tmp_path / "b.html"), ["name"], logo_plotting_kws={"trim": True})


def test_annotation_checks_logo_kws_first(monkeypatch):
    motifs = _motifs()
    mc = _compendium(motifs)

    def no_annotation(*args, **kwargs):
        raise AssertionError("annotated before checking logo_plotting_kws")

    monkeypatch.setattr(analysis_annotation, "_annotate_per_round", no_annotation)
    monkeypatch.setattr(analysis_annotation, "_annotate_single", no_annotation)
    for method in ("per_round", "composite"):
        with pytest.raises(TypeError, match="trim"):
            analysis_annotation.annotate_from_labeled_motifs(
                mc, motifs, [f"r{i}" for i in range(len(motifs))], annotation_type="single", method=method,
                logo_plotting_kws={"trim": True},
            )
    with pytest.raises(ValueError, match="length"):
        analysis_annotation.annotate_with_direct_motifs(
            mc, motifs[:3], ["a", "b", "c"], motifs[3:], ["d", "e", "f"], logo_plotting_kws={"length": 10},
        )


def test_annotation_save_all_matches_stacks():
    """Per round, save_all_matches: the matches of each motif plotted as a stack with logo_plotting_kws."""
    motifs = np.abs(_motifs(n=8))
    mc = _compendium(motifs[:4])
    labels = [f"r{i}" for i in range(8)]
    analysis_annotation.annotate_from_labeled_motifs(
        mc, motifs, labels, "m", "single", min_match_similarity=0.0, method="per_round", save_all_matches=True,
        logo_plotting_kws={"trim": ("length", 10)},
    )
    logos = mc.get_images("m_logo0")
    assert len(logos) == 4 and all(isinstance(x, str) for x in logos)
    mc2 = _compendium(motifs[:4])
    analysis_annotation.annotate_from_labeled_motifs(
        mc2, motifs, labels, "m", "single", min_match_similarity=0.0, method="per_round", save_all_matches=True,
        logo_plotting_kws={"trim": None},
    )
    assert mc2.get_images("m_logo0") != logos
