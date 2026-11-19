#!/usr/bin/env python3
"""The final motifs of an ENCODE MotifCompendium run that no motif database matches: an HTML report, with their
composites and ZNFs drawn as examples.py's panels.

The final compendium (C6: <run>/encode/mc/motifcompendium_encodecluster_filtered.mc, else the earlier runs'
motifcompendium_encode_filtered.mc or motifcompendium_encode.mc: examples.encode_mc_path()) is labelled
by its best match in each of the five databases (JASPAR 2026 Core, HOCOMOCO V14 Core, CIS-BP V3, Codebook Top20,
CAP-SELEX Taipale-2025; IC-scaled), as compare_motifs.py labels it (annotate_from_compendium: one submotif, unsigned).
A motif is unique at t when no database motif matches it with a similarity above t: its best over the five <= t, for
each of --thresholds (0.75, 0.80).

Of the unique motifs (at the highest threshold, so at every one):
  composites  those with a core and a flank reference subunit (composite_reference_*, as the ENCODE pipeline places
              them for its ISM), drawn as examples.py's encode-composites
  ZNFs        those with a constituent labelled by a B1H ZNF (znf_reference_name_constit_all), or whose best label
              reference's DBD (HumanTF_DBD) contains --znf-dbd (C2H2-ZF); drawn as examples.py's bpnet-znfs, each
              with its best B1H-aligned BPNet motif (aligned as pipeline_bpnet aligns them, with the imported
              MotifCompendium's defaults; examples.py's cache, --b1h-cache-dir, reused), those that have one
Their instances columns as examples.py's (the distance to the TSS: its cache, --tss-cache, extended), on its scale
(the axis to the final compendium's top motif).

Outputs (--output-dir, by default <run>/analysis/examples_unique):
  examples_unique.html  a table per threshold of its unique motifs, by instances: logo, label, instances, sources,
                        composite and ZNF classes, the best match over the databases (its logo, oriented as it
                        matched) and the best score in each; the composite and ZNF panels
  examples_unique.tsv   every final motif: its best match in each database (name, score), the best over them, unique
                        at each threshold, composite, ZNF
  unique-composites-<k>.{svg,png}, unique-znfs-<k>.{svg,png}  the panels, PAGE (10) motifs per page; their
                        tables joined in unique-composites.tsv, unique-znfs.tsv

  python examples_unique.py --run-dir <run> --ref-jaspar ... --ref-capselex ... --ref-direct <reference> \\
      --b1h <b1h.mc> [--use-gpu]
"""
import argparse
import base64
import html
import io
import logging
import os

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import MotifCompendium  # noqa: E402
import MotifCompendium.utils.motif as utils_motif  # noqa: E402

import compare_motifs  # noqa: E402
import examples  # noqa: E402

DATABASES = [  # (key, label, argument)
    ("JASPAR", "JASPAR 2026 Core", "ref_jaspar"),
    ("HOCOMOCO", "HOCOMOCO V14 Core", "ref_hocomoco"),
    ("CISBP", "CIS-BP V3", "ref_cisbp"),
    ("Codebook", "Codebook Top20", "ref_codebook"),
    ("CAPSELEX", "CAP-SELEX Taipale-2025", "ref_capselex"),
]
EMPTY = ("", "nan", "None")
PAGE = 10  # motifs per panel page


#### MATCHES ------------------------------------------------------------------------------------------------------
def database_matches(encode_path: str, refs: dict, filter_flag_col: str) -> tuple:
    """Per final motif (by name), its best match in each database (name, score, orientation), the best over them;
    and the databases (IC-scaled) for the logos of the best matches."""
    mc_encode = compare_motifs.load_compendium(encode_path, filter_flag_col)
    annotate = compare_motifs.Annotator(max_submotifs=1, min_score=0)
    loaded = {}
    for key, label, path in refs:
        mc_ref = compare_motifs.load_reference(path)
        annotate(mc_encode, "final", mc_ref, key)  # columns <key>_name0, _score0, _alignment_rc0
        loaded[key] = mc_ref
    meta = mc_encode.metadata
    table = pd.DataFrame({"name": meta["name"].to_numpy()})
    for key, _, _ in refs:
        table[f"{key}_name"] = meta[f"{key}_name0"].to_numpy()
        table[f"{key}_score"] = meta[f"{key}_score0"].astype(float).to_numpy()
        table[f"{key}_rc"] = meta[f"{key}_alignment_rc0"].astype(bool).to_numpy()
    scores = table[[f"{key}_score" for key, _, _ in refs]].to_numpy()
    best = scores.argmax(axis=1)
    keys = [key for key, _, _ in refs]
    table["best_database"] = [keys[b] for b in best]
    table["best_score"] = scores.max(axis=1)
    table["best_name"] = [table.at[i, f"{keys[b]}_name"] for i, b in enumerate(best)]
    table["best_rc"] = [table.at[i, f"{keys[b]}_rc"] for i, b in enumerate(best)]
    return table.set_index("name"), loaded


def classes(encode: pd.DataFrame, ref: pd.DataFrame, znf_dbd: str) -> pd.DataFrame:
    """Per final motif (by name): composite (its core and flank reference subunits), ZNF (a constituent labelled by a
    B1H ZNF; or its best label reference's DBD)."""
    dbd = encode["best_label_reference_name0"].map(ref.set_index("name")["HumanTF_DBD"]).astype(str)
    b1h = encode["znf_reference_name_constit_all"].astype(str)
    out = pd.DataFrame({
        "composite": examples.has_composite_reference(encode).to_numpy(),
        "composite_core": encode[f"{examples.COMPOSITE_REF}_name0"].to_numpy(),
        "composite_flank": encode[f"{examples.COMPOSITE_REF}_name1"].to_numpy(),
        "znf_b1h": np.where(b1h.isin(EMPTY), "", b1h).astype(str),
        "best_label_dbd": np.where(dbd.isin(EMPTY), "", dbd).astype(str),
    }, index=encode["name"].to_numpy())
    out["znf"] = (out["znf_b1h"] != "") | out["best_label_dbd"].str.contains(znf_dbd, regex=False)
    return out


def paged(draw, items: list, stem: str) -> list:
    """draw(items, page stem) per PAGE items: <stem>-<k>.{svg,png,tsv}; the pages' TSVs then joined in <stem>.tsv.
    Returns the pages' file names (without extension)."""
    pages = []
    for k in range(0, len(items), PAGE):
        page = f"{stem}-{k // PAGE + 1:02d}"
        draw(items[k:k + PAGE], page)
        pages.append(page)
    if pages:
        pd.concat([pd.read_csv(f"{p}.tsv", sep="\t") for p in pages]).to_csv(f"{stem}.tsv", sep="\t", index=False)
        for p in pages:
            os.remove(f"{p}.tsv")
        logging.info(f"Saved {stem}.tsv")
    return [os.path.basename(p) for p in pages]


#### HTML ---------------------------------------------------------------------------------------------------------
def logo_png(motif: np.ndarray, revcomp: bool = False) -> str:
    """MotifCompendium's logo of the motif (trimmed at examples.TRIM / L), as a base64 PNG."""
    fig = plt.figure(figsize=(2.2, 0.55))
    ax = fig.add_axes([0, 0, 1, 1])
    examples.draw_trimmed_logo(ax, motif, examples.trimmed_length(motif), revcomp=revcomp)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, transparent=True)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


CSS = """
:root { --ink: #1f1f1f; --muted: #6b6b6b; --rule: #d9d9d9; --band: #f5f5f5; --accent: #2a78d6; --surface: #ffffff; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) { --ink: #e8e8e8; --muted: #a0a0a0; --rule: #3a3a3a; --band: #202020;
    --accent: #6aa6ec; --surface: #141414; }
  :root:not([data-theme="light"]) img.logo, :root:not([data-theme="light"]) img.panel { background: #ffffff; }
}
body { font-family: Arial, Helvetica, sans-serif; color: var(--ink); background: var(--surface); margin: 24px 16px;
  font-size: 13px; line-height: 1.4; }
h1 { font-size: 20px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 28px 0 6px; }
p.note { color: var(--muted); max-width: 80ch; margin: 4px 0 12px; }
.wrap { overflow-x: auto; } table { border-collapse: collapse; }
th, td { padding: 4px 8px; border-bottom: 1px solid var(--rule); text-align: left; vertical-align: middle; }
th { position: sticky; top: 0; background: var(--surface); font-size: 12px; border-bottom: 2px solid var(--ink); }
tr:nth-child(even) td { background: var(--band); }
td.num { text-align: right; font-variant-numeric: tabular-nums; } td.sub { color: var(--muted); font-size: 11px; }
img.logo { height: 34px; display: block; } img.panel { max-width: 100%; display: block; margin: 8px 0; }
a { color: var(--accent); }
"""


def html_table(rows: pd.DataFrame, logos: dict, best_logos: dict) -> str:
    head = ["#", "Motif", "Logo", "Instances", "Sources", "Class", "Best database match", "Its logo"] + \
        [key for key, _, _ in DATABASES]
    out = ["<div class='wrap'><table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head)
           + "</tr></thead><tbody>"]
    for i, (name, r) in enumerate(rows.iterrows(), start=1):
        cls = []
        if r["composite"]:
            cls.append(f"composite: {html.escape(str(r['composite_core']))} :: "
                       f"{html.escape(str(r['composite_flank']))} (<a href='#composites'>panel</a>)")
        if r["znf"]:
            why = f"B1H {r['znf_b1h']}" if r["znf_b1h"] else f"best label DBD {r['best_label_dbd']}"
            panel = " (<a href='#znfs'>panel</a>)" if r["znf_panel"] else ""
            cls.append(f"ZNF: {html.escape(why)}{panel}")
        sources = "<br>".join(html.escape(x) for x in (r["assays"], r["models"], r["contribs"]))
        cells = [
            f"<td class='num'>{i}</td>",
            f"<td>{html.escape(str(r['readable']))}<br><span class='sub'>{html.escape(name)}</span></td>",
            f"<td><img class='logo' alt='logo of {html.escape(name)}' src='data:image/png;base64,{logos[name]}'></td>",
            f"<td class='num'>{int(r['n_instances']):,}</td>",
            f"<td class='sub'>{sources}</td>",
            f"<td>{'<br>'.join(cls) or '&ndash;'}</td>",
            f"<td>{html.escape(str(r['best_database']))}: {html.escape(str(r['best_name']))}<br>"
            f"<span class='sub'>similarity {r['best_score']:.3f}</span></td>",
            f"<td><img class='logo' alt='best match' src='data:image/png;base64,{best_logos[name]}'></td>" if
            best_logos.get(name) else "<td>&ndash;</td>",
        ] + [f"<td class='num'>{r[f'{key}_score']:.3f}</td>" for key, _, _ in DATABASES]
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def write_html(path: str, run_dir: str, thresholds: list, table: pd.DataFrame, logos: dict, best_logos: dict,
               panels: dict) -> None:
    n = len(table)
    parts = ["<!doctype html><html lang='en'><head><meta charset='utf-8'>"
             "<meta name='viewport' content='width=device-width, initial-scale=1'>"
             f"<title>Unique final motifs</title><style>{CSS}</style></head><body>",
             "<h1>Final motifs no database matches</h1>",
             f"<p class='note'>{html.escape(os.path.basename(os.path.normpath(run_dir)))}: {n:,} final motifs "
             "labelled by their best match in each of JASPAR 2026 Core, HOCOMOCO V14 Core, CIS-BP V3, Codebook "
             "Top20 and CAP-SELEX Taipale-2025 (MotifCompendium similarity, one submotif, unsigned). A motif is "
             "unique at a threshold when no database motif matches it above it. Rows by instances.</p>"]
    for t in thresholds:
        rows = table[table[f"unique_{t:g}"]].sort_values("n_instances", ascending=False)
        parts.append(f"<h2>No database match &gt; {t:.2f}: {len(rows):,} motifs</h2>")
        parts.append(html_table(rows, logos, best_logos) if len(rows) else "<p class='note'>None.</p>")
    for anchor, title, stem, (pages, count, note) in (("composites", "Composites", "unique-composites",
                                                       panels["composites"]),
                                                      ("znfs", "ZNFs", "unique-znfs", panels["znfs"])):
        parts.append(f"<h2 id='{anchor}'>{title} (unique at {max(thresholds):.2f}): {count}</h2>")
        parts.append(f"<p class='note'>{html.escape(note)}</p>")
        if pages:
            parts.append(f"<p class='note'><a href='{stem}.tsv'>TSV</a> (all pages)</p>")
        for k, page in enumerate(pages, start=1):
            parts.append(f"<p class='note'>Page {k} of {len(pages)} (<a href='{page}.svg'>SVG</a>)</p>"
                         f"<img class='panel' alt='{title} panel, page {k}' src='{page}.png' loading='lazy'>")
    parts.append("</body></html>")
    with open(path, "w") as f:
        f.write("\n".join(parts))
    logging.info(f"Saved {path}")


#### MAIN ---------------------------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="The ENCODE MotifCompendium run")
    for _, label, arg in DATABASES:
        parser.add_argument(f"--{arg.replace('_', '-')}", required=True, help=label)
    parser.add_argument("--ref-direct", required=True,
                        help="The reference motifs of the best labels and the composites' subunits (PFMs)")
    parser.add_argument("--b1h", required=True, help="The B1H ZNF motifs (one row per isoform, 3-bp fingers)")
    parser.add_argument("--output-dir", help="Default: <run-dir>/analysis/examples_unique")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.75, 0.8])
    parser.add_argument("--znf-dbd", default="C2H2-ZF", help="A ZNF's best label reference's DBD contains this")
    parser.add_argument("--tss-cache", help="Default: <run-dir>/analysis/examples/dist_to_tss_hist.npz (extended)")
    parser.add_argument("--b1h-cache-dir", help="examples.py's B1H alignments; default: <run-dir>/analysis/examples")
    parser.add_argument("--filter-flag-col", default="flag_remove")
    parser.add_argument("--processes", type=int, default=24, help="The hits scan's (the B1H alignments: <= 16)")
    parser.add_argument("--max-chunk", type=int, default=500)
    parser.add_argument("--max-cpus", type=int, default=32)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--font-path", default=examples.DEFAULT_FONT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    MotifCompendium.set_compute_options(max_chunk=args.max_chunk, max_cpus=args.max_cpus, use_gpu=args.use_gpu,
                                        ic_scaled_similarity=True, fast_plotting=False)
    output_dir = args.output_dir or os.path.join(args.run_dir, "analysis", "examples_unique")
    examples_dir = os.path.join(args.run_dir, "analysis", "examples")
    os.makedirs(output_dir, exist_ok=True)
    thresholds = sorted(args.thresholds)
    encode_path = examples.encode_mc_path(args.run_dir)
    encode = examples.read_metadata(encode_path)  # its rows: the file's
    ref = examples.read_metadata(args.ref_direct)
    tfs = dict(zip(ref["name"], ref["TF"]))

    # Best matches in each database; unique motifs; composite, ZNF
    refs = [(key, label, getattr(args, arg)) for key, label, arg in DATABASES]
    matches, databases = database_matches(encode_path, refs, args.filter_flag_col)
    table = encode.set_index("name")[["label_readable", "n_hits_total", "assay", "atlas", "head"]].rename(
        columns={"label_readable": "readable", "n_hits_total": "n_instances"})
    table = table.join(matches, how="inner").join(classes(encode, ref, args.znf_dbd))
    for t in thresholds:
        table[f"unique_{t:g}"] = table["best_score"] <= t
        logging.info(f"Unique at {t:g} (no database match > {t:g}): {int(table[f'unique_{t:g}'].sum())} of "
                     f"{len(table)}")
    for col, source, labels in (("assays", "assay", examples.ASSAYS), ("models", "atlas", examples.MODELS),
                                ("contribs", "head", examples.CONTRIBS)):
        names = dict(labels)
        table[col] = table[source].map(lambda v: ", ".join(names.get(x, x) for x in sorted(examples.split_list(v))))
    unique = table[table[f"unique_{thresholds[-1]:g}"]].sort_values("n_instances", ascending=False)

    # The panels: the unique composites and ZNFs
    examples.set_plot_style(args.font_path)
    xmax = float(encode["n_hits_total"].max())
    rows_by_name = {name: i for i, name in enumerate(encode["name"])}
    hists = examples.dist_to_tss(os.path.join(args.run_dir, "encode", "export", "hits_annotated"),
                                 list(unique.index), args.tss_cache or os.path.join(examples_dir, "dist_to_tss_hist.npz"),
                                 args.processes, False)
    panels = {}
    comp_rows = encode.iloc[[rows_by_name[n] for n in unique.index[unique["composite"]]]]
    comp_pages = paged(lambda items, stem: examples.panel_composites(items, xmax, stem),
                       examples.composite_items(comp_rows, encode_path, ref, args.ref_direct, hists, tfs)
                       if len(comp_rows) else [], os.path.join(output_dir, "unique-composites"))
    panels["composites"] = (comp_pages, len(comp_rows),
                            "By instances, each with its core and flank reference subunits as the ENCODE pipeline "
                            f"places them for its ISM (composite_reference_*); {PAGE} per page.")
    znf_names = set(unique.index[unique["znf"]])
    b1h = examples.read_metadata(args.b1h)
    znf_c1 = examples.bpnet_c0_motifs(args.run_dir, znf_names, set(b1h["TF"]))
    table["znf_panel"] = False
    n_znf, znf_pages = 0, []
    if len(znf_c1):
        znf_c1 = examples.realign_b1h(znf_c1, b1h, args.b1h, min(args.processes, 16),
                                      args.b1h_cache_dir or examples_dir, False)
        znf_c1 = znf_c1[znf_c1["smith-waterman_score"].fillna(0) > 0]
        best = znf_c1.sort_values("smith-waterman_score", ascending=False).drop_duplicates("encodecluster_name")
        best = best.assign(_n=best["encodecluster_name"].map(table["n_instances"])).sort_values("_n", ascending=False)
        if len(best):
            alignment = "recomputed (" + ", ".join(f"{k} {v:g}" for k, v in examples.alignment_defaults().items()) + ")"
            znf_pages = paged(lambda items, stem: examples.panel_znfs(items, xmax, stem),
                              examples.znf_items(best, encode, encode_path, b1h, args.b1h, hists, alignment, True),
                              os.path.join(output_dir, "unique-znfs"))
            table.loc[best["encodecluster_name"], "znf_panel"] = True
            n_znf = len(best)
    panels["znfs"] = (znf_pages, n_znf,
                      f"Of {len(znf_names)} unique ZNF motifs, those with a B1H-aligned BPNet constituent (its best "
                      "alignment, with the current alignment defaults), by instances; the others are in the tables "
                      f"only. {PAGE} per page.")
    logging.info(f"Unique at {thresholds[-1]:g}: {len(comp_rows)} composites, {len(znf_names)} ZNFs ({n_znf} drawn)")

    # The report
    motifs = examples.read_motifs(encode_path, [rows_by_name[n] for n in unique.index])
    logos = {name: logo_png(m) for name, m in zip(unique.index, motifs)}
    best_logos = {}
    for name, r in unique.iterrows():
        mc_ref = databases[r["best_database"]]
        hit = np.flatnonzero(mc_ref.metadata["name"].astype(str).to_numpy() == str(r["best_name"]))
        if len(hit):
            best_logos[name] = logo_png(np.asarray(mc_ref.motifs[int(hit[0])]), revcomp=bool(r["best_rc"]))
    write_html(os.path.join(output_dir, "examples_unique.html"), args.run_dir, thresholds,
               table.loc[unique.index], logos, best_logos, panels)
    tsv = os.path.join(output_dir, "examples_unique.tsv")
    table.drop(columns=["assay", "atlas", "head"]).sort_values("best_score").to_csv(tsv, sep="\t")
    logging.info(f"Saved {tsv}")


if __name__ == "__main__":
    main()
