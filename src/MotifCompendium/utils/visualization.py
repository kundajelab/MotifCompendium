import base64
import datetime
import decimal
import io
import json
import math
import numbers
import os

from jinja2 import Environment, FileSystemLoader, select_autoescape
from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.comments import Comment
from openpyxl.drawing.image import Image as XLImage
from openpyxl.utils import get_column_letter
import numpy as np
import pandas as pd

import MotifCompendium.utils.plotting as utils_plotting


####################
# PUBLIC FUNCTIONS #
####################
def motif_collection_html(
    motif_groups: dict[str, list[utils_plotting.LogoPlottingInput]], html_out: str
) -> None:
    """Creates an HTML file displaying groups of motifs.

    Creates a two panel HTML file displaying motifs grouped into sections. Motifs will be
    displayed in the order that they are listed. The HTML file is produced using jinja2
    and motif_collection_template.html.

    Args:
        motif_groups: A dictionary from group names to groups, where each group is
          specified as a list of LogoPlottingInput objects.
        html_out: The path to save the html file.
    """
    if not html_out.endswith(".html"):
        html_out += ".html"
    # Keep track of which plots come from which groups to reorder them later
    all_motifs = []
    group_to_motif_idx = dict()
    start = 0
    for group_name, group in motif_groups.items():
        end = start + len(group)
        group_to_motif_idx[group_name] = (start, end)
        start = end
        all_motifs += group
    # Plot
    all_motifs = utils_plotting.plot_many_motif_logos(all_motifs)
    # Redefine motif_groups using updated LogoPlottingInput objects
    for group_name, (start, end) in group_to_motif_idx.items():
        motif_groups[group_name] = all_motifs[start:end]
    # Create Jinja2 environment (text is HTML-escaped, so names with <, > or & show)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    env = Environment(
        loader=FileSystemLoader(current_dir), autoescape=select_autoescape(["html"])
    )
    # Load HTML template
    template = env.get_template("motif_collection_template.html")
    # Render HTML with data (group names of mixed types, e.g. NaN and str, sort as str)
    rendered_html = template.render(data=motif_groups, sorted=_sorted)
    # Write HTML to file
    with open(html_out, "w") as f:
        f.write(rendered_html)


def table_html(
    table: pd.DataFrame,
    image_column: list[bool],
    html_out: str,
    editable: bool,
    *,
    column_desc_dict: dict[str, str] | None = None,
    chunk_size: int = 1000,
) -> None:
    """Creates an HTML file displaying the values in a pd.DataFrame.

    Creates a table HTML file of the values in a pd.DataFrame. Some of the columns can
    be UTF-8 encoded images but must be specified as such with the image_column variable.
    The HTML file is produced using jinja2 and table_template.html: the rows are embedded
    as JSON and rendered by the page (paginated, with per-column filters, sorting, column
    reordering and hiding, and, if editable, in-browser edits that "Save Edits" writes into
    a new HTML file for MotifCompendium.update_from_summary_table()).

    Args:
        table: A table to display table.
        image_column: A list of booleans corresponding to each column in the table. True
          indicates that the corresponding column contains images and False indicates
          that the corresponding column contain values that will be displayed as text.
        html_out: The path to save he html file.
        editable: A boolean of whether or not the text values in the table can be edited.
        column_desc_dict: A dictionary from column name to a description, shown as the
          tooltip of that column's header.
        chunk_size: The number of rows per embedded JSON chunk.
    """
    # Check inputs
    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pd.DataFrame")
    if not html_out.endswith(".html"):
        html_out += ".html"
    if len(image_column) != len(table.columns):
        raise ValueError("image_column length must match number of DataFrame columns")
    # Add index column (on copies: the caller's table and image_column are unchanged)
    table = table.copy()
    image_column = [False] + list(image_column)
    index_col = "index"
    while index_col in table.columns:  # Don't collide with an existing "index" column
        index_col = "_" + index_col
    table.insert(0, index_col, table.index)
    # Rows as JSON (NaN/Inf as null, numpy values as Python values)
    table = table.apply(
        lambda col: col.map(lambda x: x.tolist() if isinstance(x, np.ndarray) else x)
    )
    table = table.astype(object).where(pd.notna(table), None)
    columns = table.columns.tolist()
    rows = [
        {k: _json_value(v) for k, v in row.items()}
        for row in table.to_dict(orient="records")
    ]
    meta_payload = _json(
        {
            "columns": columns,
            "image_column": image_column,
            "editable": editable,
            "col_desc": column_desc_dict or {},
        }
    )
    row_chunks = [
        _json(rows[i : i + chunk_size]) for i in range(0, len(rows), chunk_size)
    ]
    # Render the template (the JSON is written as is: it escapes "</" itself)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    env = Environment(loader=FileSystemLoader(current_dir))
    template = env.get_template("table_template.html")
    rendered_html = template.render(meta_payload=meta_payload, row_chunks=row_chunks)
    # Write HTML to file
    with open(html_out, "w", encoding="utf-8") as f:
        f.write(rendered_html)


def df_to_xlsx(
    table: pd.DataFrame,
    image_column: list[bool],
    xlsx_out: str,
    *,
    column_desc_dict: dict[str, str] | None = None,
) -> None:
    """Creates an Excel (.xlsx) file displaying the values in a pd.DataFrame.

    Creates a .xlsx file of the values in a pd.DataFrame, on a sheet named "motif
    summary": a header row, then one row per row of the table. As in table_html(), the
    table's index is added as the first column (named "index", or "_index" if the table
    has an "index" column). Some of the columns can be UTF-8 encoded images (base64 PNG
    data, as saved images are) but must be specified as such with the image_column
    variable: each image is placed over its cell (a cell without an image stays
    empty), and the image columns and rows are sized to fit their largest images. The
    other cells hold the values: NA, infinite and empty values as empty cells, lists,
    arrays and dicts as text, and text columns formatted as text (what is typed into
    them stays text). read_xlsx() reads the values back
    (MotifCompendium.update_from_excel()).

    Args:
        table: A pd.DataFrame to export to .xlsx format.
        image_column: A list of booleans corresponding to each column in the table. True
          indicates that the corresponding column contains images and False indicates
          that the corresponding column contain values that will be displayed as text.
        xlsx_out: The path to save the .xlsx file (".xlsx" is appended if missing).
        column_desc_dict: A dictionary from column name to a description, added as the
          comment (note) of that column's header cell.

    Raises:
        TypeError: If table is not a pd.DataFrame.
        ValueError: If image_column does not have one entry per column of table.
    """
    # Check inputs
    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pd.DataFrame")
    if not xlsx_out.endswith(".xlsx"):
        xlsx_out += ".xlsx"
    if len(image_column) != len(table.columns):
        raise ValueError("image_column length must match number of DataFrame columns")
    column_desc_dict = column_desc_dict or {}
    # Add index column (on copies: the caller's table and image_column are unchanged)
    table = table.copy()
    image_column = [False] + list(image_column)
    index_col = "index"
    while index_col in table.columns:  # Don't collide with an existing "index" column
        index_col = "_" + index_col
    table.insert(0, index_col, table.index)
    # Create file
    wb = Workbook()
    ws = wb.active
    ws.title = "motif summary"
    ws.freeze_panes = "A2"  # The header row stays in view
    image_widths, image_heights = {}, {}  # Largest image per column and per row (px)
    for c_idx, (col_name, is_img) in enumerate(zip(table.columns, image_column), 1):
        # Header (with the column's description as a comment)
        cell = ws.cell(row=1, column=c_idx, value=str(col_name))
        if col_name in column_desc_dict:
            cell.comment = Comment(column_desc_dict[col_name], "MotifCompendium")
        # Values
        values = table.iloc[:, c_idx - 1]
        kind = pd.api.types.infer_dtype(values.astype(object), skipna=True)
        text = (not is_img) and kind == "string"
        for r_idx, val in enumerate(values, 2):
            cell = ws.cell(row=r_idx, column=c_idx)
            if is_img:
                if isinstance(val, str) and val.strip():  # Else no image
                    image = XLImage(io.BytesIO(base64.b64decode(val)))
                    ws.add_image(image, cell.coordinate)
                    w, h = image.width, image.height
                    image_widths[c_idx] = max(image_widths.get(c_idx, 0), w)
                    image_heights[r_idx] = max(image_heights.get(r_idx, 0), h)
                continue
            cell.value = _excel_value(val)
            if isinstance(cell.value, str):
                cell.data_type = "s"  # Text starting with "=" is not a formula
            if text:
                cell.number_format = "@"
    # Fit the images: column widths in characters (7 px), row heights in points (4/3 px)
    for c_idx, width in image_widths.items():
        ws.column_dimensions[get_column_letter(c_idx)].width = width / 7 + 1
    for r_idx, height in image_heights.items():
        ws.row_dimensions[r_idx].height = min(height * 0.75 + 1.5, 409)  # Excel's max
    # Save workbook
    wb.save(xlsx_out)


def read_xlsx(xlsx_loc: str) -> pd.DataFrame:
    """Reads the values of a table written by df_to_xlsx().

    Reads the sheet named "motif summary" (or, if there is none, the first sheet) of a
    .xlsx file written by df_to_xlsx() and possibly edited since in a spreadsheet
    program: the first row as the column names and each following non-empty row as a
    row of values. The values are as openpyxl reads them: numbers, booleans, text and
    dates, None for empty cells, and formulas as the values the spreadsheet program last
    computed for them. Images are not read (their cells are empty), and columns without
    a name are left out. same_xlsx_value() compares the values with the values that
    df_to_xlsx() wrote.

    Args:
        xlsx_loc: The path of the .xlsx file.

    Returns:
        A pd.DataFrame of objects, with one column per named column of the sheet (the
        first one holds the index of the table written by df_to_xlsx()) and the rows in
        the order of the sheet (a 0..n-1 index).

    Raises:
        ValueError: If the sheet has no header row or two columns have the same name.
    """
    wb = load_workbook(xlsx_loc, read_only=True, data_only=True)
    try:
        if "motif summary" in wb.sheetnames:
            ws = wb["motif summary"]
        else:
            ws = wb.worksheets[0]
        rows = ws.iter_rows(values_only=True)
        header = next(rows, None)
        rows = [row for row in rows if any(v is not None for v in row)]
    finally:
        wb.close()
    if header is None or all(name is None for name in header):
        raise ValueError(f"{xlsx_loc} has no header row.")
    keep = [i for i, name in enumerate(header) if name is not None]
    names = [str(header[i]) for i in keep]
    if len(set(names)) != len(names):
        raise ValueError(f"{xlsx_loc} has columns with the same name.")
    data = [[row[i] if i < len(row) else None for i in keep] for row in rows]
    return pd.DataFrame(data, columns=names, dtype=object)


def same_xlsx_value(read, val) -> bool:
    """Whether a value read by read_xlsx() is val as df_to_xlsx() writes it.

    Numbers are equal to a relative precision of 1e-14, as a .xlsx file keeps them with
    15 to 17 significant digits (openpyxl writes 16, and a spreadsheet program may save
    15), so values that are not edited compare equal. Booleans are not equal to numbers.

    Args:
        read: A cell value read by read_xlsx().
        val: A table value given to df_to_xlsx().

    Returns:
        True if read is the cell value that df_to_xlsx() writes for val.
    """
    val = _excel_value(val)
    if isinstance(read, bool) or isinstance(val, bool):
        return isinstance(read, bool) and isinstance(val, bool) and read == val
    if isinstance(read, numbers.Real) and isinstance(val, numbers.Real):
        return read == val or math.isclose(read, val, rel_tol=1e-14)
    try:
        return bool(read == val)
    except (TypeError, ValueError):
        return False


#####################
# PRIVATE FUNCTIONS #
#####################
def _json_value(val):
    """val with NaN/Inf as None and numpy values as Python values, for json.dumps()."""
    if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
        return None
    if isinstance(val, dict):
        return {k: _json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_value(v) for v in val]
    if isinstance(val, np.generic):
        return _json_value(val.item())
    return val


def _json(obj) -> str:
    """obj as JSON that can be embedded in a <script> element."""
    return json.dumps(obj, allow_nan=False, ensure_ascii=True).replace("</", "<\\/")


def _sorted(keys) -> list:
    """sorted(), with keys of mixed types (e.g. NaN and str) sorted as strings."""
    try:
        return sorted(keys)
    except TypeError:
        return sorted(keys, key=str)


def _plain_value(val):
    """A table value as a plain Python object (numpy scalars and arrays converted, also
    in lists, tuples and dicts)."""
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, list):
        return [_plain_value(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_plain_value(v) for v in val)
    if isinstance(val, dict):
        return {k: _plain_value(v) for k, v in val.items()}
    return val


#: Cell values that openpyxl writes as they are (other values are written as text)
_EXCEL_TYPES = (
    str,
    bool,
    int,
    float,
    decimal.Decimal,
    datetime.date,
    datetime.time,
    datetime.timedelta,
)


def _excel_value(val):
    """A cell value that openpyxl can write: None (an empty cell) for NA, infinite and
    empty values, other values as text (such as containers) or as they are, and text
    without the characters that a .xlsx file cannot hold."""
    val = _plain_value(val)
    if not isinstance(val, str) and pd.api.types.is_scalar(val) and pd.isna(val):
        return None  # None, NaN, pd.NA, NaT
    if isinstance(val, float) and not np.isfinite(val):
        return None
    if not isinstance(val, _EXCEL_TYPES):
        val = str(val)
    if isinstance(val, str):
        val = ILLEGAL_CHARACTERS_RE.sub("", val)
        return val if val else None
    return val
