"""The Excel summary table: df_to_xlsx/read_xlsx, summary_table_excel and update_from_excel.

update_from_excel is checked against update_from_summary_table: the same edits made in the .xlsx
file (with openpyxl) and in the HTML table (in its embedded rows, as the "Save Edits" button
writes them) give the same metadata.
"""

import base64
import json
import os
import re
import warnings

import numpy as np
import openpyxl
import pandas as pd
import pytest

import MotifCompendium
import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.plotting as utils_plotting
import MotifCompendium.utils.visualization as utils_visualization

_TUTORIAL_CACHE = os.path.expanduser("~/.cache/MotifCompendium/data/tutorial_data/0")
_RC = re.compile(r'<script[^>]*class="rc"[^>]*>\s*(\[[\s\S]*?\])\s*<\/script>')


@pytest.fixture(autouse=True)
def _fast_plotting():
    """Fast plotting, one CPU (restored after each test)."""
    fast, cpus = utils_config.get_fast_plotting(), utils_config.get_max_cpus()
    MotifCompendium.set_compute_options(fast_plotting=True, max_cpus=1)
    yield
    MotifCompendium.set_compute_options(fast_plotting=fast, max_cpus=cpus)


def _compendium(n=8, length=12, seed=0):
    rg = np.random.default_rng(seed)
    motifs = rg.random((n, length, 4)) * (rg.random((n, length, 1)) > 0.3)
    meta = pd.DataFrame(
        {
            "name": [f"m{i}" for i in range(n)],
            "count": rg.integers(1, 100, size=n),
            "score": rg.random(n),
            "flag": [i % 2 == 0 for i in range(n)],
            "label": ["a", "b", np.nan, "d", "e", "f", "g", "h"][:n],
            "group": [i % 3 for i in range(n)],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MotifCompendium.build(motifs, meta, safe=False)


def _sheet(path):
    return openpyxl.load_workbook(path)["motif summary"]


def _header(ws):
    return [c.value for c in ws[1]]


def _edit_xlsx(path, out, edits):
    """edits: {(motif position, column): value}, written into the cells with openpyxl."""
    wb = openpyxl.load_workbook(path)
    ws = wb["motif summary"]
    columns = {c.value: c.column for c in ws[1]}
    rows = {ws.cell(row=r, column=1).value: r for r in range(2, ws.max_row + 1)}
    for (pos, col), value in edits.items():
        ws.cell(row=rows[pos], column=columns[col]).value = value
    wb.save(out)


def _edit_html(path, out, edits):
    """edits: {(motif position, column): text}, into the embedded rows ("Save Edits")."""
    html = open(path, encoding="utf-8").read()
    rows = [row for chunk in _RC.findall(html) for row in json.loads(chunk)]
    for (pos, col), value in edits.items():
        rows[pos][col] = value
    html = _RC.sub("", html)
    chunk = json.dumps(rows).replace("</", "<\\/")
    html = html.replace(
        "</body>", f'<script type="application/json" class="rc">{chunk}</script></body>', 1
    )
    open(out, "w", encoding="utf-8").write(html)


# df_to_xlsx / read_xlsx / same_xlsx_value
def test_df_to_xlsx(tmp_path):
    logos = utils_plotting.plot_motifs(_compendium(3).motifs, None, True)
    table = pd.DataFrame(
        {
            "logo": [logos[0], None, logos[2]],
            "text": ["x", "=1+1", ""],
            "number": [1.5, np.nan, np.inf],
            "int": [1, 2, 2**60],
            "flag": [True, False, True],
            "list": [[1, 2], np.arange(3), {"a": np.float64(1.0)}],
            "nullable": pd.array([1, None, 3], dtype="Int64"),
            "control": ["a\x01b", "c", "d"],
        },
        index=[5, 6, 7],
    )
    utils_visualization.df_to_xlsx(
        table, [True] + [False] * 7, str(tmp_path / "t"), column_desc_dict={"int": "An int"}
    )
    ws = _sheet(tmp_path / "t.xlsx")  # ".xlsx" appended
    assert _header(ws) == ["index"] + list(table.columns)
    assert [c.comment.text if c.comment else None for c in ws[1]] == [None] * 4 + [
        "An int"
    ] + [None] * 4
    values = [list(row) for row in ws.iter_rows(min_row=2, values_only=True)]
    assert values == [
        [5, None, "x", 1.5, 1, True, "[1, 2]", 1, "ab"],
        [6, None, "=1+1", None, 2, False, "[0, 1, 2]", None, "c"],
        [7, None, None, None, float(f"{2**60:.16g}"), True, "{'a': 1.0}", 3, "d"],
    ]
    assert ws["C3"].data_type == "s"  # "=1+1" is text, not a formula
    assert [ws.cell(row=r, column=3).number_format for r in (2, 3, 4)] == ["@"] * 3
    assert ws["D2"].number_format == "General"
    # One image per non-empty image cell, at its cell, sized to fit
    assert [(im.anchor._from.row, im.anchor._from.col) for im in ws._images] == [
        (1, 1),
        (3, 1),
    ]
    assert ws._images[0]._data() == base64.b64decode(logos[0])
    width, height = ws._images[0].width, ws._images[0].height
    assert ws.column_dimensions["B"].width == pytest.approx(width / 7 + 1)
    assert ws.row_dimensions[2].height == pytest.approx(height * 0.75 + 1.5)
    assert ws.row_dimensions[3].height is None  # No image in that row
    # An "index" column of the table: the index column is "_index"
    utils_visualization.df_to_xlsx(
        table.rename(columns={"text": "index"}), [True] + [False] * 7, str(tmp_path / "u.xlsx")
    )
    assert _header(_sheet(tmp_path / "u.xlsx"))[:4] == ["_index", "logo", "index", "number"]
    with pytest.raises(ValueError):
        utils_visualization.df_to_xlsx(table, [False], str(tmp_path / "v.xlsx"))
    with pytest.raises(TypeError):
        utils_visualization.df_to_xlsx(table.to_numpy(), [False] * 8, str(tmp_path / "v.xlsx"))


def test_read_xlsx(tmp_path):
    table = pd.DataFrame({"a": ["x", None, "z"], "b": [1, 2.5, None]})
    utils_visualization.df_to_xlsx(table, [False, False], str(tmp_path / "t.xlsx"))
    wb = openpyxl.load_workbook(tmp_path / "t.xlsx")
    ws = wb["motif summary"]
    ws["E1"] = None
    ws["E3"] = "no header: left out"
    ws.append([None, None, None])  # Empty row: left out
    wb.create_sheet("other", 0)  # Not the first sheet: still read
    wb.save(tmp_path / "e.xlsx")
    read = utils_visualization.read_xlsx(str(tmp_path / "e.xlsx"))
    assert read.columns.tolist() == ["index", "a", "b"]
    assert read.to_numpy().tolist() == [[0, "x", 1], [1, None, 2.5], [2, "z", None]]
    assert (read.dtypes == object).all()
    wb = openpyxl.load_workbook(tmp_path / "t.xlsx")
    wb["motif summary"]["C1"] = "a"
    wb.save(tmp_path / "d.xlsx")
    with pytest.raises(ValueError, match="same name"):
        utils_visualization.read_xlsx(str(tmp_path / "d.xlsx"))
    wb = openpyxl.Workbook()
    wb.save(tmp_path / "empty.xlsx")
    with pytest.raises(ValueError, match="header"):
        utils_visualization.read_xlsx(str(tmp_path / "empty.xlsx"))


def test_same_xlsx_value():
    same = utils_visualization.same_xlsx_value
    assert same(None, np.nan) and same(None, None) and same(None, pd.NA) and same(None, "")
    assert same(None, np.inf) and not same(0, np.nan)
    assert same(1, 1.0) and same(1, np.int64(1)) and same(0.1, np.float64(0.1))
    assert same(123456789.1234568, 123456789.12345679)  # openpyxl writes 16 digits
    assert same(1.15292150460685e18, 2**60)  # A spreadsheet program saves 15
    x = float(np.float32(0.4735881))  # 16, then 15 digits: not x's 15 digits
    assert same(float(f"{float(f'{x:.16g}'):.15g}"), x) and same(float(f"{x:.15g}"), x)
    assert not same(0.1000001, 0.1)
    assert same(True, np.bool_(True)) and not same(1, True) and not same(True, 1)
    assert same("[1, 2]", np.array([1, 2])) and same("ab", "a\x01b")
    assert not same("1", 1) and not same("a", None)


# summary_table_excel
def test_summary_table_excel_tutorial(tmp_path):
    files = ["cardiomyocyte_modisco.h5", "endothelial_modisco.h5"]
    if not all(os.path.isfile(os.path.join(_TUTORIAL_CACHE, f)) for f in files):
        pytest.skip(f"tutorial data not cached in {_TUTORIAL_CACHE}")
    paths = {f.split("_")[0]: os.path.join(_TUTORIAL_CACHE, f) for f in files}
    mc = MotifCompendium.build_from_modisco(paths)
    mc.add_logos(mc.motifs, "logo (ic)", logo_plotting_kws={"ic_scale": True})
    columns = ["name", "num_seqlets", "logo (ic)", "avg_contrib", "model"]
    xlsx = str(tmp_path / "tutorial.xlsx")
    mc.summary_table_excel(xlsx, columns, column_desc_dict={"num_seqlets": "Seqlets"})
    assert mc.images() == ["logo (ic)", "logo (fwd)", "logo (rev)"]  # add_logos
    ws = _sheet(xlsx)
    header = ["index", "logo (fwd)", "logo (rev)"] + columns
    assert _header(ws) == header
    assert ws.cell(row=1, column=5).comment.text == "Seqlets"
    assert ws.max_row == len(mc) + 1 and ws.freeze_panes == "A2"
    # Values
    values = pd.DataFrame(list(ws.iter_rows(min_row=2, values_only=True)), columns=header)
    assert values["index"].tolist() == list(range(len(mc)))
    for col in ["name", "num_seqlets", "model"]:
        assert values[col].tolist() == mc[col].tolist()
    assert np.allclose(values["avg_contrib"].astype(float), mc["avg_contrib"], rtol=1e-15)
    for col in ["logo (fwd)", "logo (rev)", "logo (ic)"]:
        assert values[col].isna().all()  # Image cells hold no value
    assert {ws.cell(row=r, column=4).number_format for r in range(2, len(mc) + 2)} == {"@"}
    # Image cells: each saved image over its cell
    images = {(im.anchor._from.row, im.anchor._from.col): im._data() for im in ws._images}
    assert len(images) == 3 * len(mc)
    for c, col in [(1, "logo (fwd)"), (2, "logo (rev)"), (5, "logo (ic)")]:
        for r, logo in enumerate(mc.get_images(col), 1):
            assert images[(r, c)] == base64.b64decode(logo)
    # Read back untouched: nothing changes
    metadata = mc.metadata.copy()
    mc.update_from_excel(xlsx)
    pd.testing.assert_frame_equal(mc.metadata, metadata)


def test_summary_table_excel_checks(tmp_path):
    mc = _compendium()
    with pytest.raises(KeyError):
        mc.summary_table_excel(str(tmp_path / "a.xlsx"), ["name", "missing"])
    with pytest.raises(TypeError):
        mc.summary_table_excel(str(tmp_path / "a.xlsx"), column_desc_dict={"name": 1})
    with pytest.raises(TypeError):
        mc.summary_table_excel(str(tmp_path / "a.xlsx"), logo_plotting_kws={"trim": True})
    assert mc.images() == []  # Checked before the logos are drawn
    mc.summary_table_excel(str(tmp_path / "a"))  # All metadata columns
    assert _header(_sheet(tmp_path / "a.xlsx")) == [
        "index",
        "logo (fwd)",
        "logo (rev)",
    ] + mc.columns()


# update_from_excel
def test_update_from_excel_untouched(tmp_path):
    mc = _compendium()
    mc["big"] = [2**60 + i for i in range(len(mc))]
    mc["precise"] = np.linspace(0, 1, len(mc)) + 123456789.123456789
    mc["array"] = [np.arange(i) for i in range(len(mc))]
    mc["special"] = ["", "=SUM(A1)", "a\x01b", np.inf, -np.inf, " ", None, "x"]
    mc["nullable"] = pd.array([1, None] * 4, dtype="Int64")
    mc["float32"] = np.arange(len(mc), dtype=np.float32) / 3
    metadata = mc.metadata.copy()
    mc.summary_table_excel(str(tmp_path / "a.xlsx"))
    mc.update_from_excel(str(tmp_path / "a.xlsx"))
    pd.testing.assert_frame_equal(mc.metadata, metadata)
    assert isinstance(mc["array"].iloc[3], np.ndarray)  # Arrays stay arrays


def test_update_from_excel_matches_html(tmp_path):
    edits = {
        (3, "name"): "renamed",
        (4, "count"): None,  # Cleared
        (5, "score"): "0.25",  # A number as text, in a numeric column
        (1, "count"): "7",
        (6, "flag"): "False",  # Text in a bool column
        (2, "label"): "new",
        (0, "label"): "   ",  # Cleared
        (7, "group"): "not a number",
    }
    html_edits = {k: "" if v is None else v for k, v in edits.items()}
    columns = ["name", "count", "score", "flag", "label", "group"]
    mc_xlsx, mc_html = _compendium(), _compendium()
    mc_xlsx.summary_table_excel(str(tmp_path / "a.xlsx"), columns)
    mc_html.summary_table_html(str(tmp_path / "a.html"), columns, editable=True)
    _edit_xlsx(tmp_path / "a.xlsx", tmp_path / "b.xlsx", edits)
    _edit_html(tmp_path / "a.html", tmp_path / "b.html", html_edits)
    mc_xlsx.update_from_excel(str(tmp_path / "b.xlsx"))
    mc_html.update_from_summary_table(str(tmp_path / "b.html"))
    pd.testing.assert_frame_equal(mc_xlsx.metadata, mc_html.metadata)
    metadata = mc_xlsx.metadata
    assert metadata["name"].iloc[3] == "renamed" and metadata["name"].iloc[2] == "m2"
    assert np.isnan(metadata["count"].iloc[4]) and metadata["count"].iloc[1] == 7
    assert metadata["count"].dtype == float  # NaN in an int column
    assert metadata["score"].iloc[5] == 0.25 and metadata["score"].dtype == float
    assert metadata["flag"].iloc[6] == "False" and metadata["flag"].dtype == object
    assert metadata["label"].iloc[2] == "new" and pd.isna(metadata["label"].iloc[0])
    assert metadata["group"].iloc[7] == "not a number"
    assert metadata["group"].iloc[6] == 0  # Untouched


def test_update_from_excel_cell_types(tmp_path):
    mc = _compendium()
    mc.summary_table_excel(str(tmp_path / "a.xlsx"))
    edits = {(1, "flag"): True, (2, "count"): 3.5, (3, "score"): 2, (4, "name"): 12}
    _edit_xlsx(tmp_path / "a.xlsx", tmp_path / "b.xlsx", edits)
    mc.update_from_excel(str(tmp_path / "b.xlsx"))
    # Values keep the type the cells store them with
    assert mc["flag"].dtype == bool and mc["flag"].iloc[1]  # A bool stays bool
    assert mc["count"].dtype == float and mc["count"].iloc[2] == 3.5
    assert mc["score"].dtype == float and mc["score"].iloc[3] == 2
    assert mc["name"].iloc[4] == 12 and mc["name"].dtype == object


def test_update_from_excel_rows_and_columns(tmp_path):
    mc = _compendium()
    mc.add_logos(mc.motifs, "extra")
    mc.summary_table_excel(str(tmp_path / "a.xlsx"), ["extra", "name", "count"])
    wb = openpyxl.load_workbook(tmp_path / "a.xlsx")
    ws = wb["motif summary"]
    rows = [[c.value for c in row] for row in ws.iter_rows(min_row=2)]
    for r, row in enumerate(reversed(rows), 2):  # Rows sorted in the spreadsheet
        for c, value in enumerate(row, 1):
            ws.cell(row=r, column=c).value = value
    ws.move_range("F1:F9", cols=1)  # count moved to a new column G
    ws["F1"] = "added"
    ws["F2"] = "ignored"
    ws["E1"] = "name (renamed)"  # Ignored
    ws["E9"] = "ignored too"
    ws.cell(row=2, column=7).value = 1000  # Last motif's count
    wb.save(tmp_path / "b.xlsx")
    metadata = mc.metadata.copy()
    mc.update_from_excel(str(tmp_path / "b.xlsx"))
    metadata.loc[len(mc) - 1, "count"] = 1000
    pd.testing.assert_frame_equal(mc.metadata, metadata)
    assert mc.columns() == metadata.columns.tolist()  # No column added


def test_update_from_excel_errors(tmp_path):
    mc = _compendium()
    with pytest.raises(FileNotFoundError):
        mc.update_from_excel(str(tmp_path / "missing.xlsx"))
    mc.summary_table_excel(str(tmp_path / "a.xlsx"), ["name"])

    def edited(name, change):
        wb = openpyxl.load_workbook(tmp_path / "a.xlsx")
        change(wb["motif summary"])
        wb.save(tmp_path / name)
        return str(tmp_path / name)

    with pytest.raises(ValueError, match="Row count"):
        mc.update_from_excel(edited("deleted.xlsx", lambda ws: ws.delete_rows(3)))
    with pytest.raises(ValueError, match="once"):
        mc.update_from_excel(edited("twice.xlsx", lambda ws: ws.cell(row=3, column=1, value=0)))
    with pytest.raises(ValueError, match="once"):
        mc.update_from_excel(edited("out.xlsx", lambda ws: ws.cell(row=3, column=1, value=99)))
    with pytest.raises(ValueError, match="index"):
        mc.update_from_excel(edited("text.xlsx", lambda ws: ws.cell(row=3, column=1, value="x")))
    with pytest.raises(ValueError, match="Row count"):
        mc[:4].update_from_excel(str(tmp_path / "a.xlsx"))
    assert mc["name"].tolist() == [f"m{i}" for i in range(len(mc))]  # Unchanged
