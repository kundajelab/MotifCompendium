import os
import json

from jinja2 import Environment, FileSystemLoader
import numpy as np
import pandas as pd
import math

import MotifCompendium.utils.plotting as utils_plotting


####################
# PUBLIC FUNCTIONS #
####################
def motif_collection_html(
    motif_groups: dict[str, list[utils_plotting.LogoPlottingInput]], html_out: str
) -> None:
    """Creates an html file displaying groups of motifs.

    Creates a two panel HTML file displaying motifs grouped into sections. Motifs will
      be displayed in the order that they are listed. The HTML file is produced using
      jinja2 and motif_collection_template.html.

    Args:
        motif_groups: A dictionary from group names to groups, where each group is
          specified as a list of LogoPlottingInput objects.
        html_out: The path to save he html file.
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
    # Create Jinja2 environment
    current_dir = os.path.dirname(os.path.abspath(__file__))
    env = Environment(loader=FileSystemLoader(current_dir))
    # Load HTML template
    template = env.get_template("motif_collection_template.html")
    # Render HTML with data (group names of mixed types, e.g. NaN and str, sort as str)
    def _sorted(keys):
        try:
            return sorted(keys)
        except TypeError:
            return sorted(keys, key=str)

    rendered_html = template.render(data=motif_groups, sorted=_sorted)
    # Write HTML to file
    with open(html_out, "w") as f:
        f.write(rendered_html)


def table_html(
    table: pd.DataFrame,
    image_column: list[bool],
    html_out: str,
    editable: bool,
    column_desc_dict: dict[str, str] | None = None,
    chunk_size: int = 1000,
) -> None:
    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pd.DataFrame")
    if not html_out.endswith(".html"):
        html_out += ".html"
    
    def _sanitize(val):
        """Recursively replace NaN/Inf with None so json.dumps never sees them."""
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        if isinstance(val, dict):
            return {k: _sanitize(v) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [_sanitize(v) for v in val]
        if isinstance(val, np.generic):
            return _sanitize(val.item())
        return val

    image_column = list(image_column)
    table = table.copy()
    index_col = "index"
    while index_col in table.columns:  # Don't collide with an existing "index" column
        index_col = "_" + index_col
    table.insert(0, index_col, table.index)
    image_column.insert(0, False)
    table = table.apply(
        lambda col: col.map(lambda x: x.tolist() if isinstance(x, np.ndarray) else x)
    )
    table = table.astype(object).where(pd.notna(table), None)

    columns  = table.columns.tolist()
    array_cols = {col for col, is_img in zip(columns, image_column) if is_img}
    rows_all = [
        {k: (_sanitize(v) if k in array_cols else _sanitize(v))
        for k, v in row.items()}
        for row in table.to_dict(orient="records")
    ]

    def _json(obj) -> str:
        return json.dumps(obj, allow_nan=False, ensure_ascii=True).replace("</", "<\\/")

    meta_payload = _json({
        "columns":      columns,
        "image_column": image_column,
        "editable":     editable,
        "col_desc":     column_desc_dict or {},
    })

    row_chunks = [
        _json(rows_all[i : i + chunk_size])
        for i in range(0, len(rows_all), chunk_size)
    ]

    current_dir = os.path.dirname(os.path.abspath(__file__))
    env      = Environment(loader=FileSystemLoader(current_dir))
    template = env.get_template("table_template.html")
    rendered = template.render(meta_payload=meta_payload, row_chunks=row_chunks)

    with open(html_out, "w", encoding="utf-8") as f:
        f.write(rendered)