#!/usr/bin/env python
"""Complete the biosample annotations of every experiment in the atlases' raw MoDISco metadata.

Every ChromBPNet (chromatlas), ProCapNet (procapatlas) and BPNet (tfatlas) experiment gets all of:
  celltype, organ                     curated labels (the chromatlas keyword rule; tissues: "tissue")
  cell_slims, organ_slims,            ENCODE biosample-ontology slims, comma-separated, spaces as dashes
  developmental_slims, system_slims
  biosample_classification            ENCODE classification (tissue, cell line, primary cell, ...)

Each field is taken from the first source that has it:
  1. the run's raw table (modisco_metadata_<atlas>_<head>.tsv; its ChromBPNet values from annotate_celltype.py); its
     values are never changed, except a curated organ that is only the biosample name (the keyword rule's fallback for
     biosamples without a keyword, e.g. "K562") and KEYWORD_FIXES;
  2. the ENCODE portal's biosample_ontology for the experiment (the TF atlas tables have no slims at all);
  3. TERM_RULES: values for ontology terms whose ENCODE slims are empty (cell lines, stem cells, metastases);
  4. ORGAN_RULES: the system and germ layer of the term's organ slims (ENCODE's dominant association);
  5. cell_slims of tissues and organoids: "tissue" / "organoid" (ENCODE gives them no cell slims);
  6. celltype: the keyword rule of annotate_celltype.py (--organ-map, its `keywords` output) on the ENCODE term name,
     named as chromatlas names biosamples (spaces and "," as "-"): its first keyword, else that name;
     organ: the keyword's organ, else the organ implied by the slims (ORGAN_LABELS);
  7. celltype of tissues: "tissue" (the keyword it replaces is in celltype_source, and the organ column keeps the
     tissue's organ). The ChromBPNet / ProCapNet pipelines cluster within celltype (ClusterArgs.cluster_within), so
     a run reading these tables clusters all tissue experiments as one group.
Values outside ENCODE's vocabulary: developmental_slims "pluripotent" (embryonic stem cells, embryonal carcinoma)
and "trophectoderm" (trophoblast); system_slims "developmental-system" (embryonic stem cells and embryonic
structures, as organ_final.tsv); organ_slims "fallopian-tube", "peritoneum" (no ENCODE organ slim fits).

Outputs (--output-dir):
  biosample_annotations.tsv               one row per experiment, with <field>_source columns
  modisco_metadata_<atlas>_<head>.tsv     the six raw tables with every field filled (TF tables gain the columns)
  encode_biosample_ontology.json          the portal pull used (--fetch to refresh it)

Usage:
  python annotate_biosamples.py --raw-dir <run>/raw --organ-map <organ_final.tsv> --output-dir <dir>
      [--encode-json <json>] [--fetch]
"""

import argparse
import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


def _load_sibling(name, file_name):
    """Import a module of this directory by its path (pipeline/encode has no package)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), file_name)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


annotate_celltype = _load_sibling("annotate_celltype", "annotate_celltype.py")
from annotate_celltype import chromatlas_name, first_keyword, keyword_map  # noqa: E402

ATLASES = ("chromatlas", "procapatlas", "tfatlas")
HEADS = ("counts", "profile")
SLIMS = ("cell_slims", "organ_slims", "developmental_slims", "system_slims")
FIELDS = ("celltype", "organ") + SLIMS + ("biosample_classification",)
PORTAL = "https://www.encodeproject.org/search/"

BLOOD = "blood,bodily-fluid"
# GM12878's ENCODE slims; the other lymphoblastoid lines lack some or all of them.
LCL = {"cell_slims": "hematopoietic-cell,B-cell,leukocyte", "organ_slims": BLOOD,
       "developmental_slims": "mesoderm", "system_slims": "immune-system"}
B_CANCER = {"cell_slims": "hematopoietic-cell,B-cell,leukocyte,cancer-cell", "organ_slims": BLOOD,
            "developmental_slims": "mesoderm", "system_slims": "immune-system"}
PLURIPOTENT = {"developmental_slims": "pluripotent", "system_slims": "developmental-system"}
EMBRYONIC = {"system_slims": "developmental-system"}
CARCINOMA = "cancer-cell,epithelial-cell"
# Metastases: annotated by the primary tumour (the cells' lineage), not the site of the biopsy.
BREAST = {"organ_slims": "breast,epithelium", "developmental_slims": "ectoderm",
          "system_slims": "integumental-system,exocrine-system"}
COLON = {"organ_slims": "colon,large-intestine,intestine,epithelium", "developmental_slims": "endoderm",
         "system_slims": "digestive-system"}
LIVER = {"organ_slims": "liver,epithelium", "developmental_slims": "endoderm",
         "system_slims": "digestive-system,endocrine-system,exocrine-system"}
LUNG = {"organ_slims": "lung,epithelium", "developmental_slims": "endoderm", "system_slims": "respiratory-system"}
PANCREAS = {"organ_slims": "pancreas,epithelium", "developmental_slims": "endoderm",
            "system_slims": "digestive-system,endocrine-system,exocrine-system"}

# (ontology term_name or regex, values, reason). Only fields that are still empty are filled.
TERM_RULES = [
    (re.compile(r"^(GM|HG|NA)\d+$"), LCL, "lymphoblastoid cell line (GM12878's ENCODE slims)"),
    ("H1", PLURIPOTENT, "embryonic stem cell"),
    ("H7", PLURIPOTENT, "embryonic stem cell"),
    ("H9", PLURIPOTENT, "embryonic stem cell"),
    ("ELF-1", PLURIPOTENT, "naive embryonic stem cell"),
    ("NT2/D1", {"developmental_slims": "pluripotent"}, "pluripotent embryonal carcinoma"),
    ("endodermal cell", EMBRYONIC, "embryonic (ESC-derived) cell"),
    ("mesendoderm", {"cell_slims": "embryonic-cell", **EMBRYONIC}, "embryonic (ESC-derived) cell"),
    ("neural crest cell", EMBRYONIC, "embryonic (ESC-derived) cell"),
    ("embryonic facial prominence", {"developmental_slims": "ectoderm,mesoderm", **EMBRYONIC},
     "embryonic structure (neural crest and mesoderm)"),
    ("trophoblast cell", {"cell_slims": "trophoblast-cell", "developmental_slims": "trophectoderm",
                          "system_slims": "reproductive-system"}, "trophoblast (placenta)"),
    ("NALM6", B_CANCER, "B-cell acute lymphoblastic leukemia"),
    ("REH cell", B_CANCER, "B-cell acute lymphoblastic leukemia"),
    ("SEM", B_CANCER, "B-cell acute lymphoblastic leukemia"),
    ("SP-49", B_CANCER, "mantle cell lymphoma"),
    ("SUDHL5", B_CANCER, "B-cell lymphoma"),
    ("SU-DHL-6", B_CANCER, "B-cell lymphoma"),
    ("DOHH2", B_CANCER, "B-cell lymphoma"),
    ("Pfeiffer", B_CANCER, "B-cell lymphoma"),
    ("LUHMES", {"cell_slims": "neural-cell", "organ_slims": "brain", "developmental_slims": "ectoderm",
                "system_slims": "central-nervous-system"}, "mesencephalic neuronal precursor line"),
    ("Calu3", {"organ_slims": "lung,epithelium", "system_slims": "respiratory-system"}, "lung adenocarcinoma"),
    (re.compile(r"Breast Carcinoma"), {"cell_slims": CARCINOMA, **BREAST}, "metastasis: breast primary"),
    (re.compile(r"Colon Carcinoma"), {"cell_slims": CARCINOMA, **COLON}, "metastasis: colon primary"),
    (re.compile(r"Liver Carcinoma"), {"cell_slims": CARCINOMA, **LIVER}, "metastasis: liver primary"),
    (re.compile(r"Lung Carcinoma"), {"cell_slims": CARCINOMA, **LUNG}, "metastasis: lung primary"),
    (re.compile(r"Pancreatic Carcinoma"), {"cell_slims": CARCINOMA, **PANCREAS}, "metastasis: pancreas primary"),
    ("neural cell", {"organ_slims": "brain,nerve"}, "neural cell (central and peripheral)"),
    ("neuron", {"organ_slims": "brain,nerve"}, "neuron (central and peripheral)"),
    ("glutamatergic neuron", {"organ_slims": "brain", "system_slims": "central-nervous-system"}, "CNS neuron"),
    ("neural progenitor cell", {"organ_slims": "brain"}, "CNS progenitor"),
    ("ecto neural progenitor cell", {"organ_slims": "brain"}, "CNS progenitor"),
    ("bile duct", {"organ_slims": "gallbladder"}, "biliary tree (organ_final.tsv: bile -> gallbladder)"),
    ("fallopian tube", {"organ_slims": "fallopian-tube"}, "no ENCODE organ slim"),
    ("peritoneum", {"organ_slims": "peritoneum", "system_slims": "digestive-system"},
     "abdominal serous membrane; no ENCODE organ slim"),
    ("adipocyte", {"system_slims": "integumental-system"}, "adipose (organ_final.tsv: adipocyte -> skin)"),
    ("chondrocyte", {"system_slims": "skeletal-system"}, "cartilage"),
    ("mesenchymal stem cell", {"system_slims": "skeletal-system"}, "skeletal stem cell"),
    ("HT1080", {"system_slims": "integumental-system"}, "fibrosarcoma (organ_final.tsv: fibroblast -> skin)"),
    ("endothelial cell", {"system_slims": "circulatory-system"}, "endothelium"),
    ("osteocyte", {"cell_slims": "connective-tissue-cell"}, "bone cell (as ENCODE's osteoblast)"),
    ("myotube", {"cell_slims": "skeletal-muscle-cell"}, "no ENCODE cell slim"),
    ("myocyte", {"cell_slims": "skeletal-muscle-cell"}, "no ENCODE cell slim"),
    ("skeletal muscle cell", {"cell_slims": "skeletal-muscle-cell"}, "no ENCODE cell slim"),
    ("islet precursor cell", {"cell_slims": "progenitor-cell"}, "pancreatic progenitor"),
    (re.compile(r"T cell|dendritic cell"), {"organ_slims": BLOOD},
     "blood immune cell (as ENCODE's other T cells)"),
]

# Organ slim -> (system_slims, developmental_slims), used for terms whose system or germ layer is empty.
# ENCODE's dominant association over all biosample types; None: no rule (generic organ slim).
ORGAN_RULES = {
    "adipose-tissue": ("integumental-system", "mesoderm"),
    "adrenal-gland": ("endocrine-system", "ectoderm,mesoderm"),
    "blood": ("immune-system", "mesoderm"),
    "bodily-fluid": ("immune-system", "mesoderm"),
    "bone-element": ("skeletal-system", "mesoderm"),
    "bone-marrow": ("immune-system,skeletal-system", "mesoderm"),
    "brain": ("central-nervous-system", "ectoderm"),
    "breast": ("integumental-system,exocrine-system", "ectoderm"),
    "mammary-gland": ("integumental-system,exocrine-system", "ectoderm"),
    "colon": ("digestive-system", "endoderm"),
    "large-intestine": ("digestive-system", "endoderm"),
    "small-intestine": ("digestive-system", "endoderm"),
    "intestine": ("digestive-system", "endoderm"),
    "esophagus": ("digestive-system", "endoderm"),
    "stomach": ("digestive-system", "endoderm"),
    "gallbladder": ("digestive-system", "endoderm"),
    "liver": ("digestive-system,endocrine-system,exocrine-system", "endoderm"),
    "pancreas": ("digestive-system,endocrine-system,exocrine-system", "endoderm"),
    "eye": ("sensory-system", "ectoderm"),
    "gonad": ("reproductive-system", "mesoderm"),
    "ovary": ("reproductive-system", "mesoderm"),
    "fallopian-tube": ("reproductive-system", "mesoderm"),
    "testis": ("reproductive-system", "mesoderm"),
    "uterus": ("reproductive-system", "mesoderm"),
    "vagina": ("reproductive-system", "mesoderm"),
    "prostate-gland": ("reproductive-system", "mesoderm,endoderm"),
    "penis": ("reproductive-system", "mesoderm"),
    "placenta": ("reproductive-system", "mesoderm"),
    "extraembryonic-component": ("reproductive-system", "mesoderm"),
    "heart": ("circulatory-system", "mesoderm"),
    "pericardium": ("circulatory-system", "mesoderm"),
    "blood-vessel": ("circulatory-system", "mesoderm"),
    "arterial-blood-vessel": ("circulatory-system", "mesoderm"),
    "vein": ("circulatory-system", "mesoderm"),
    "vasculature": ("circulatory-system", "mesoderm"),
    "immune-organ": ("immune-system", "mesoderm"),
    "lymph-node": ("immune-system", "mesoderm"),
    "lymphoid-tissue": ("immune-system", "mesoderm"),
    "spleen": ("immune-system", "mesoderm"),
    "thymus": ("immune-system", "endoderm,mesoderm"),
    "kidney": ("excretory-system", "mesoderm"),
    "ureter": ("excretory-system", "mesoderm"),
    "urinary-bladder": ("excretory-system", "mesoderm"),
    "lung": ("respiratory-system", "endoderm"),
    "bronchus": ("respiratory-system", "endoderm"),
    "trachea": ("respiratory-system", "endoderm"),
    "musculature-of-body": ("musculature", "mesoderm"),
    "nerve": ("peripheral-nervous-system", "ectoderm"),
    "spinal-cord": ("central-nervous-system", "ectoderm"),
    "skin-of-body": ("integumental-system", "ectoderm"),
    "thyroid-gland": ("endocrine-system", "endoderm"),
    "tongue": ("digestive-system,sensory-system", "ectoderm,endoderm,mesoderm"),
    "mouth": ("digestive-system", "ectoderm"),
    "major-salivary-gland": ("exocrine-system,digestive-system", "ectoderm"),
    "skeleton": ("skeletal-system", "mesoderm"),
    "limb": ("skeletal-system,musculature", "mesoderm"),
    "peritoneum": (None, "mesoderm"),
}

# Organ slim -> curated organ label (organ_final.tsv vocabulary), most specific first.
ORGAN_LABELS = [
    ("brain", "brain"), ("spinal-cord", "CNS"), ("nerve", "nerve"), ("eye", "eye"), ("heart", "heart"),
    ("pericardium", "heart"), ("kidney", "kidney"), ("ureter", "kidney"), ("urinary-bladder", "bladder"),
    ("lung", "lung"), ("bronchus", "lung"), ("trachea", "lung"), ("liver", "liver"), ("pancreas", "pancreas"),
    ("gallbladder", "gallbladder"), ("stomach", "stomach"), ("esophagus", "stomach"),
    ("colon", "large-intestine"), ("large-intestine", "large-intestine"), ("small-intestine", "small-intestine"),
    ("intestine", "large-intestine"), ("tongue", "tongue"), ("mouth", "mouth"), ("major-salivary-gland", "mouth"),
    ("thyroid-gland", "thyroid"), ("adrenal-gland", "adrenal"), ("thymus", "thymus"), ("spleen", "spleen"),
    ("lymph-node", "lymph"), ("lymphoid-tissue", "lymph"), ("breast", "breast"), ("mammary-gland", "breast"),
    ("ovary", "ovary"), ("fallopian-tube", "ovary"), ("uterus", "uterus"), ("vagina", "uterus"),
    ("testis", "testis"), ("prostate-gland", "testis"), ("penis", "testis"), ("skin-of-prepuce-of-penis", "testis"),
    ("placenta", "placenta"), ("extraembryonic-component", "placenta"), ("skin-of-body", "skin"),
    ("adipose-tissue", "skin"), ("musculature-of-body", "muscle"), ("bone-element", "bone"), ("skeleton", "bone"),
    ("limb", "limb"), ("arterial-blood-vessel", "blood-vessel"), ("blood-vessel", "blood-vessel"),
    ("vein", "blood-vessel"), ("vasculature", "blood-vessel"), ("bone-marrow", "blood"), ("blood", "blood"),
    ("bodily-fluid", "blood"), ("immune-organ", "lymph"), ("peritoneum", "peritoneum"), ("embryo", "stem-cell"),
    ("connective-tissue", "fibroblast"), ("epithelium", "epithelial"),
]
IMMUNE_CELLS = {"B-cell", "T-cell", "CD4+-T-cell", "CD8+-T-cell", "NK-cell", "lymphoblast", "dendritic-cell",
                "monocyte", "mononuclear-cell"}
# organ_final.tsv keyword false positives (substring matches): term_name -> (celltype, organ, reason).
KEYWORD_FIXES = {
    "mucosa of gallbladder": ("gallbladder", "gallbladder", "'gallbladder' contains 'bladder'"),
    "Peyer's patch": ("peyer", "lymph", "'peyer' contains 'eye'"),
    "trophoblast cell": ("trophoblast", "placenta", "'trophoblast-cell' contains 't-cell'"),
    "neural crest cell": ("neural", "nerve", "'crest-cell' contains 't-cell'"),
}
STEM_CELLS = {"embryonic-cell", "induced-pluripotent-stem-cell"}


def split(value):
    return [v for v in str(value).split(",") if v] if isinstance(value, str) else []


def join(values):
    out = []
    for v in values:
        if v and v not in out:
            out.append(v)
    return ",".join(out) if out else None


def dashed(values):
    return join(v.replace(" ", "-") for v in values)


def fetch_portal(ids, out_path):
    fields = ["accession", "assay_term_name", "biosample_summary"] + [
        f"biosample_ontology.{f}" for f in ("term_name", "term_id", "classification") + SLIMS]
    records = {}
    for start in range(0, len(ids), 150):
        query = [("type", "Experiment"), ("format", "json"), ("limit", "all")]
        query += [("accession", a) for a in ids[start:start + 150]] + [("field", f) for f in fields]
        query += [("status", s) for s in ("released", "archived", "in progress", "revoked", "submitted")]
        request = urllib.request.Request(PORTAL + "?" + urllib.parse.urlencode(query),
                                         headers={"Accept": "application/json", "User-Agent": "python-client"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    graph = json.load(response)["@graph"]
                break
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    graph = []
                    break
                time.sleep(5)
            except OSError:
                time.sleep(5)
        else:
            sys.exit(f"Error: ENCODE portal query failed for IDs {start}-{start + 150}")
        records.update({r["accession"]: r for r in graph})
        time.sleep(0.5)
    out_path.write_text(json.dumps(records, sort_keys=True))
    return records


def term_rule(term):
    for key, values, reason in TERM_RULES:
        if (key.search(term) if isinstance(key, re.Pattern) else key == term):
            return values, reason
    return {}, None


def organ_label(cell_slims, organ_slims, developmental):
    if STEM_CELLS & set(cell_slims) or "pluripotent" in developmental:
        return "stem-cell"
    if IMMUNE_CELLS & set(cell_slims):
        return "immune"
    if "hematopoietic-cell" in cell_slims:
        return "blood"
    for slim, label in ORGAN_LABELS:
        if slim in organ_slims:
            return label
    return None


def annotate(raw_dir, records, organ_map):
    organ_vocab = set(organ_map.organ)
    keyword_order, organ_of = keyword_map(organ_map)
    tables, rows = {}, {}
    for atlas in ATLASES:
        for head in HEADS:
            tables[atlas, head] = pd.read_csv(raw_dir / f"modisco_metadata_{atlas}_{head}.tsv", sep="\t", dtype=str)
        counts = tables[atlas, "counts"]
        for _, r in counts.iterrows():
            if r.ID in rows:
                rows[r.ID]["atlases"].append(atlas)
                continue
            if r.ID not in records:
                sys.exit(f"Error: {r.ID} ({atlas}) is not in the ENCODE portal pull; rerun with --fetch")
            onto = records[r.ID]["biosample_ontology"]
            row = {"ID": r.ID, "atlases": [atlas], "biosample": r.biosample, "biosample_term_name": onto["term_name"],
                   "biosample_term_id": onto["term_id"]}
            values, sources = {}, {}
            for field in SLIMS:
                if isinstance(r.get(field), str) and r[field]:
                    values[field], sources[field] = r[field], "raw"
                elif onto.get(field):
                    values[field], sources[field] = dashed(onto[field]), "encode"
            classification = r.get("biosample_classification")
            if isinstance(classification, str) and classification:
                values["biosample_classification"], sources["biosample_classification"] = classification, "raw"
            else:
                values["biosample_classification"] = onto["classification"]
                sources["biosample_classification"] = "encode"
            rule, reason = term_rule(onto["term_name"])
            for field, value in rule.items():
                if field not in values:
                    values[field], sources[field] = value, f"term rule: {reason}"
            organs = split(values.get("organ_slims"))
            for field, index in (("system_slims", 0), ("developmental_slims", 1)):
                if field in values:
                    continue
                implied = [ORGAN_RULES[o][index] for o in organs if o in ORGAN_RULES and ORGAN_RULES[o][index]]
                if implied:
                    values[field] = join(v for x in implied for v in x.split(","))
                    sources[field] = "organ rule: " + ",".join(o for o in organs if o in ORGAN_RULES
                                                               and ORGAN_RULES[o][index])
            if "cell_slims" not in values and values["biosample_classification"] in ("tissue", "organoid"):
                values["cell_slims"] = values["biosample_classification"]
                sources["cell_slims"] = "classification (ENCODE gives tissues no cell slims)"
            for field in ("celltype", "organ"):
                if isinstance(r.get(field), str) and r[field]:
                    values[field], sources[field] = r[field], "raw"
            if "celltype" not in values:
                name = chromatlas_name(onto["term_name"])
                keyword = first_keyword(name, keyword_order)
                values["celltype"] = keyword or name
                sources["celltype"] = "organ_final keyword" if keyword else "term name"
                if keyword:
                    values["organ"], sources["organ"] = organ_of[keyword], "organ_final keyword"
            fix = KEYWORD_FIXES.get(onto["term_name"])
            if fix:
                for field, value in zip(("celltype", "organ"), fix[:2]):
                    if values.get(field) != value:
                        values[field] = value
                        sources[field] = f"keyword fix ({fix[2]})"
            if values.get("organ") not in organ_vocab:
                label = organ_label(split(values.get("cell_slims")), organs, split(values.get("developmental_slims")))
                if label and label != values.get("organ"):
                    if "organ" in values:
                        sources["organ"] = f"slims (raw value {values['organ']!r} is not an organ)"
                    else:
                        sources["organ"] = "slims"
                    values["organ"] = label
            if values["biosample_classification"] == "tissue" and values["celltype"] != "tissue":
                sources["celltype"] = f"classification: tissue (was {values['celltype']!r})"
                values["celltype"] = "tissue"
            row.update({f: values.get(f) for f in FIELDS})
            row.update({f"{f}_source": sources.get(f) for f in FIELDS})
            rows[r.ID] = row
    annotations = pd.DataFrame(rows.values())
    annotations["atlases"] = annotations.atlases.map(",".join)
    return tables, annotations


def check(tables, annotations, records):
    problems = []
    empty = annotations[list(FIELDS)].isna() | (annotations[list(FIELDS)] == "")
    for field in FIELDS:
        for _, r in annotations[empty[field]].iterrows():
            problems.append(f"{r.ID} ({r.biosample_term_name}): no {field}")
    by_id = annotations.set_index("ID")
    for (atlas, head), table in tables.items():
        for field in SLIMS + ("celltype", "organ", "biosample_classification"):
            if field not in table.columns:
                continue
            given = table.set_index("ID")[field].dropna()
            given = given[given != ""]
            out = by_id.loc[given.index, field]
            changed = given[out != given]
            if field in ("celltype", "organ"):
                source = by_id.loc[changed.index, f"{field}_source"]
                changed = changed[~(source.str.startswith("slims") | source.str.startswith("keyword fix")
                                    | source.str.startswith("classification: tissue"))]
            for i in changed.index:
                problems.append(f"{i} {atlas}/{head}: raw {field} {given[i]!r} changed to {out[i]!r}")
    for _, r in annotations.iterrows():
        onto = records[r.ID]["biosample_ontology"]
        for field in SLIMS:
            if r[f"{field}_source"] == "encode" and r[field] != dashed(onto.get(field, [])):
                problems.append(f"{r.ID}: {field} differs from ENCODE")
    return problems


def write_tables(tables, annotations, output_dir):
    by_id = annotations.set_index("ID")
    for (atlas, head), table in tables.items():
        out = table.copy()
        for field in FIELDS:
            out[field] = out.ID.map(by_id[field])
        out.to_csv(output_dir / f"modisco_metadata_{atlas}_{head}.tsv", sep="\t", index=False)
    annotations.to_csv(output_dir / "biosample_annotations.tsv", sep="\t", index=False)


def summary(annotations):
    lines = []
    for field in FIELDS:
        sources = annotations[f"{field}_source"].map(
            lambda s: s.split(":")[0].split(" (")[0] if isinstance(s, str) else s)
        lines.append(f"  {field:24s} " + ", ".join(f"{k} {v}" for k, v in sources.value_counts().items()))
    systems = sorted({s for v in annotations.system_slims for s in split(v)})
    lines.append(f"  systems ({len(systems)}): {', '.join(systems)}")
    devs = sorted({s for v in annotations.developmental_slims for s in split(v)})
    lines.append(f"  developmental ({len(devs)}): {', '.join(devs)}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", required=True, type=Path, help="a run's raw/ (modisco_metadata_*.tsv)")
    parser.add_argument("--organ-map", required=True, type=Path,
                        help="keyword order (annotate_celltype.py keywords; organ_final_v6.tsv for the ENCODE runs)")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--encode-json", type=Path,
                        help="cached portal pull (default: <output-dir>/encode_biosample_ontology.json)")
    parser.add_argument("--fetch", action="store_true", help="query the ENCODE portal even if the cache exists")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = args.encode_json or args.output_dir / "encode_biosample_ontology.json"
    ids = sorted({i for atlas in ATLASES for i in pd.read_csv(
        args.raw_dir / f"modisco_metadata_{atlas}_counts.tsv", sep="\t", usecols=["ID"]).ID})
    if args.fetch or not cache.exists():
        print(f"Querying the ENCODE portal for {len(ids)} experiments", file=sys.stderr)
        records = fetch_portal(ids, cache)
    else:
        records = json.loads(cache.read_text())
    missing = sorted(set(ids) - set(records))
    if missing:
        sys.exit(f"Error: {len(missing)} experiments are not in {cache} (e.g. {missing[:5]}); rerun with --fetch")
    organ_map = pd.read_csv(args.organ_map, sep="\t")

    tables, annotations = annotate(args.raw_dir, records, organ_map)
    problems = check(tables, annotations, records)
    if problems:
        print("\n".join(problems[:200]), file=sys.stderr)
        sys.exit(f"Error: {len(problems)} problems; nothing written")
    write_tables(tables, annotations, args.output_dir)
    print(f"{len(annotations)} experiments annotated; every field filled. Sources:\n{summary(annotations)}")
    print(f"Wrote {args.output_dir}/biosample_annotations.tsv and the six modisco_metadata tables")


if __name__ == "__main__":
    main()
