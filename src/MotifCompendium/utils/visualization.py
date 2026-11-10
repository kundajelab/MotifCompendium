import base64
import io
import json
import os

from jinja2 import Environment, FileSystemLoader, select_autoescape
from openpyxl import Workbook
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
    """A table value as a plain Python object (numpy scalars and arrays converted)."""
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    return val


def _excel_value(val):
    """A cell value that openpyxl can write: NaN as an empty cell, containers as text."""
    val = _plain_value(val)
    if isinstance(val, float) and np.isnan(val):
        return None
    if isinstance(val, (list, tuple, dict, set)):
        return str(val)
    return val
