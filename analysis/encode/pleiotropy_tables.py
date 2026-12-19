#!/usr/bin/env python3
"""
The manuscript cCRE breakdown of the pleiotropy analysis: how many SCREEN cCREs got which ss-NMF sharing category, per
platform (ChromBPNet, ProCapNet) and head (counts, profile), without collapsing discordant labels. A port of Pooja's
build_ccre_breakdown_head_model.py (build_rows, validate) with the input modes of it (final-label parquets) and of
build_ccre_breakdown_no_finemo.py (categorizer TSVs; the one that built the current manuscript table).

Categories: same_structure (not pleiotropic), shared_core, partially_shared, distinct (the pleiotropic ones) and
unvalidated (no admitted cluster). Sections (section_order): 1 all SCREEN cCREs; 2 SCREEN classes; 3 cCREs with a
label on either platform; 4-5 head availability per platform (counts + profile / counts only / profile only); 6-7
pleiotropic (shared_core, partially_shared, distinct) vs not (same_structure) per platform and head, unvalidated
excluded; 8 platform overlap of the pleiotropic call per head; 9-10 category counts per platform and head; 11
counts/profile overlap per platform and category; 12 ChromBPNet/ProCapNet overlap per head and category. Then, counts
and profile as one (a union over the heads): 13 candidate pleiotropy, the platform overlap of the pleiotropic call
(pleiotropic on a platform: either head pleiotropic; cCREs with a validated label in either platform and head); 14-15
per platform, each cCRE's highest category over its heads (distinct > partially_shared > shared_core > same_structure >
unvalidated; all its labelled cCREs). The totals are reconciled (validate) before writing.

Inputs:
  --chrom, --procap  each platform's labels: categorizer outputs (pleiotropy_categorize.py: *.tsv.gz files, or the
                     directory holding them, or its --output-dir with one alpha*/ directory; column
                     sharing_category) or final-label parquets (columns ccre_id, head, final_category; her K=5
                     consensus tables; needs pyarrow). A (cCRE, head) labelled twice is an error. Her category names
                     (same_architecture, core_component, multi_cluster, low_power) are read as same_structure,
                     shared_core, partially_shared, unvalidated.
  --screen-labels    SCREEN v4 cCREs: TSV without a header, ccre_id and its class (e.g. her ccre_primary_label.tsv)

Outputs (--output-dir):
  ccre_breakdown.tsv  section_order, section, row_order, label, count, platform, head, category, support,
                      denominator, note (the layout of pleiotropy/data/ccre_breakdown/ccre_breakdown.tsv)

  python pleiotropy_tables.py --chrom <chrombpnet categorize>/alpha070 --procap <procapnet categorize>/alpha070 \\
      --screen-labels ccre_primary_label.tsv --output-dir <dir>
"""
import argparse
import csv
import glob
import gzip
import os
from collections import Counter, defaultdict

PLATFORMS = ("ChromBPNet", "ProCapNet")
HEADS = ("counts", "profile")
CATEGORIES = ("same_structure", "shared_core", "partially_shared", "distinct", "unvalidated")
PLEIOTROPIC = {"shared_core", "partially_shared", "distinct"}
# Counts and profile as one: a cCRE's highest category over its heads (first in this order)
PRECEDENCE = ("distinct", "partially_shared", "shared_core", "same_structure", "unvalidated")
# Pooja's names (as pleiotropy_categorize.LEGACY_CATEGORIES): read as CATEGORIES
LEGACY_CATEGORIES = {"same_architecture": "same_structure", "core_component": "shared_core",
                     "multi_cluster": "partially_shared", "low_power": "unvalidated"}
FIELDS = ["section_order", "section", "row_order", "label", "count", "platform", "head", "category", "support",
          "denominator", "note"]


def norm_head(value: str) -> str:
    return "counts" if "count" in value.lower() else "profile"


#### INPUTS ---------------------------------------------------------------------------------------------------------
def label_files(paths: list) -> list:
    """Categorizer TSVs and parquets of one platform's --chrom/--procap paths."""
    files = []
    for p in paths:
        if os.path.isfile(p):
            files.append(p)
            continue
        if not os.path.isdir(p):
            raise FileNotFoundError(p)
        found = sorted(glob.glob(os.path.join(p, "*.tsv.gz")))
        if not found:
            alpha_dirs = sorted(d for d in glob.glob(os.path.join(p, "alpha*")) if os.path.isdir(d))
            if len(alpha_dirs) > 1:
                raise ValueError(f"{p} has several alpha dirs ({', '.join(map(os.path.basename, alpha_dirs))}): "
                                 "pass one")
            found = sorted(glob.glob(os.path.join(alpha_dirs[0], "*.tsv.gz"))) if alpha_dirs else []
        if not found:
            raise ValueError(f"no categorization TSVs found under {p}")
        files.extend(found)
    return files


def _label_rows(path: str):
    """(ccre_id, head, category) of one categorizer TSV (sharing_category) or final-label parquet (final_category)."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq  # only for her final-label parquets

        table = pq.read_table(path, columns=["ccre_id", "head", "final_category"])
        yield from zip(*(table.column(x).to_pylist() for x in table.column_names))
        return
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            yield row["ccre_id"], row["head"], row["sharing_category"]


def load_labels(paths: list) -> dict:
    """{ccre_id: {head: category}} of one platform (her category names read as the current ones); a (cCRE, head)
    labelled twice, or a category not in CATEGORIES, is an error."""
    out: dict = defaultdict(dict)
    for path in label_files(paths):
        for ccre, head, category in _label_rows(path):
            head = norm_head(head)
            category = LEGACY_CATEGORIES.get(category, category)
            if category not in CATEGORIES:
                raise ValueError(f"unknown category {category!r} ({ccre}, {head}) in {path}")
            previous = out[ccre].get(head)
            if previous is not None:
                raise ValueError(f"duplicate ({ccre}, {head}): {previous} and {category} in {path}")
            out[ccre][head] = category
    return dict(out)


def load_screen(path: str) -> tuple:
    """(cCRE ids, Counter of classes) of the SCREEN label TSV (ccre_id, class; no header)."""
    ids, classes = set(), Counter()
    with open(path) as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                raise ValueError(f"{path}:{line_number}: expected two columns")
            ccre, screen_class = fields[:2]
            if ccre in ids:
                raise ValueError(f"duplicate SCREEN cCRE: {ccre}")
            ids.add(ccre)
            classes[screen_class] += 1
    return ids, classes


#### TABLE (build_ccre_breakdown_head_model.py) ----------------------------------------------------------------------
def broad(category: str | None) -> str | None:
    if category in PLEIOTROPIC:
        return "pleiotropic"
    if category == "same_structure":
        return "not_pleiotropic"
    return None


def highest(categories) -> str:
    """The first of PRECEDENCE among a cCRE's categories over its heads."""
    present = set(categories)
    return next(category for category in PRECEDENCE if category in present)


def overlap(a: bool, b: bool, a_name: str, b_name: str) -> str | None:
    if a and b:
        return "both"
    if a:
        return f"{a_name}_only"
    if b:
        return f"{b_name}_only"
    return None


def build_rows(screen_ids: set, screen_classes: Counter, datasets: dict) -> list:
    """The table's rows (sections 1-15), validated."""
    modeled = set().union(*(set(data) for data in datasets.values()))
    if not modeled <= screen_ids:
        raise ValueError(f"{len(modeled - screen_ids)} labeled cCREs absent from SCREEN")
    rows = []

    def add(section_order, section, row_order, label, count, platform="all", head="all", category="all",
            support="all", denominator="", note=""):
        rows.append(dict(section_order=section_order, section=section, row_order=row_order, label=label,
                         count=count, platform=platform, head=head, category=category, support=support,
                         denominator=denominator, note=note))

    add(1, "total_ccres", 1, "All SCREEN v4 cCREs", len(screen_ids), denominator="all SCREEN v4 cCREs")
    for order, screen_class in enumerate(sorted(screen_classes), 1):
        add(2, "encode_ccre_category", order, screen_class, screen_classes[screen_class], category=screen_class,
            denominator="all SCREEN v4 cCREs")
    add(3, "ccres_analyzed", 1, "cCREs represented in at least one final label table", len(modeled),
        denominator="all SCREEN v4 cCREs",
        note="unique union across ChromBPNet and ProCapNet, including unvalidated labels")

    # head availability by platform (unvalidated kept: those cCRE/heads were analyzed and categorized)
    for section_order, platform in ((4, "ChromBPNet"), (5, "ProCapNet")):
        counts = Counter()
        for hm in datasets[platform].values():
            counts[overlap("counts" in hm, "profile" in hm, "counts", "profile")] += 1
        for order, (support, label) in enumerate((
            ("both", "counts + profile cCREs"),
            ("counts_only", "counts-only cCREs"),
            ("profile_only", "profile-only cCREs"),
        ), 1):
            add(section_order, f"{platform.lower()}_head_availability", order, label, counts[support],
                platform=platform, support=support, denominator=f"all labeled {platform} cCREs")

    # pleiotropic / not pleiotropic per platform and head
    for section_order, platform in ((6, "ChromBPNet"), (7, "ProCapNet")):
        order = 0
        for head in HEADS:
            vals = [hm[head] for hm in datasets[platform].values() if head in hm]
            for group in ("pleiotropic", "not_pleiotropic"):
                order += 1
                n = sum(broad(category) == group for category in vals)
                add(section_order, f"{platform.lower()}_pleiotropy_by_head", order,
                    f"{head}: {group.replace('_', ' ')}", n, platform=platform, head=head, support=group,
                    denominator=f"informative {platform} {head} cCREs",
                    note="unvalidated excluded from this denominator")

    # platform overlap of the broad pleiotropy call, per head
    order = 0
    for head in HEADS:
        ids = {c for c in modeled if head in datasets["ChromBPNet"].get(c, {})
               or head in datasets["ProCapNet"].get(c, {})}
        counts = Counter()
        for ccre in ids:
            cb = broad(datasets["ChromBPNet"].get(ccre, {}).get(head))
            pc = broad(datasets["ProCapNet"].get(ccre, {}).get(head))
            if cb is None and pc is None:
                continue
            if cb == "pleiotropic" and pc == "pleiotropic":
                counts["both"] += 1
            elif cb == "pleiotropic":
                counts["chrombpnet_only"] += 1
            elif pc == "pleiotropic":
                counts["procapnet_only"] += 1
            else:
                counts["not_pleiotropic"] += 1
        for support, label in (
            ("both", "ChromBPNet + ProCapNet pleiotropic"),
            ("chrombpnet_only", "ChromBPNet-only pleiotropic"),
            ("procapnet_only", "ProCapNet-only pleiotropic"),
            ("not_pleiotropic", "not pleiotropic in either platform"),
        ):
            order += 1
            add(8, "platform_pleiotropy_overlap_by_head", order, f"{head}: {label}", counts[support], head=head,
                support=support, denominator=f"cCREs with an informative {head} label in either platform")

    # raw category counts: no precedence, no collapsing across heads
    for section_order, platform in ((9, "ChromBPNet"), (10, "ProCapNet")):
        order = 0
        for head in HEADS:
            vals = Counter(hm[head] for hm in datasets[platform].values() if head in hm)
            for category in CATEGORIES:
                order += 1
                add(section_order, f"{platform.lower()}_categories_by_head", order, f"{head}: {category}",
                    vals[category], platform=platform, head=head, category=category,
                    denominator=f"all labeled {platform} {head} cCREs")

    # per platform and category, the exact head overlap
    order = 0
    for platform in PLATFORMS:
        for category in CATEGORIES:
            counts = Counter()
            for hm in datasets[platform].values():
                support = overlap(hm.get("counts") == category, hm.get("profile") == category, "counts", "profile")
                if support:
                    counts[support] += 1
            for support in ("both", "counts_only", "profile_only"):
                order += 1
                add(11, "category_head_overlap", order, f"{platform} {category}: {support}", counts[support],
                    platform=platform, category=category, support=support,
                    denominator=f"unique {platform} cCREs with {category} in either head")

    # per head and exact category, the platform overlap (never reassigned by precedence)
    order = 0
    for head in HEADS:
        for category in CATEGORIES:
            counts = Counter()
            for ccre in modeled:
                support = overlap(
                    datasets["ChromBPNet"].get(ccre, {}).get(head) == category,
                    datasets["ProCapNet"].get(ccre, {}).get(head) == category,
                    "chrombpnet", "procapnet",
                )
                if support:
                    counts[support] += 1
            for support in ("both", "chrombpnet_only", "procapnet_only"):
                order += 1
                add(12, "category_platform_overlap_by_head", order, f"{head} {category}: {support}",
                    counts[support], head=head, category=category, support=support,
                    denominator=f"unique cCREs with exact {head}/{category} label in either platform",
                    note="exact category overlap; no cross-head or cross-category collapsing")

    # counts + profile as one: the platform overlap of the pleiotropic call (either head pleiotropic)
    counts = Counter()
    for ccre in modeled:
        cb = [broad(category) for category in datasets["ChromBPNet"].get(ccre, {}).values()]
        pc = [broad(category) for category in datasets["ProCapNet"].get(ccre, {}).values()]
        if not any(cb) and not any(pc):  # unvalidated in every head of both platforms
            continue
        cb_pleiotropic, pc_pleiotropic = "pleiotropic" in cb, "pleiotropic" in pc
        counts[overlap(cb_pleiotropic, pc_pleiotropic, "chrombpnet", "procapnet") or "not_pleiotropic"] += 1
    for order, (support, label) in enumerate((
        ("both", "ChromBPNet + ProCapNet pleiotropic"),
        ("chrombpnet_only", "ChromBPNet-only pleiotropic"),
        ("procapnet_only", "ProCapNet-only pleiotropic"),
        ("not_pleiotropic", "not pleiotropic in either platform"),
    ), 1):
        add(13, "candidate_pleiotropy", order, label, counts[support], support=support,
            denominator="cCREs with a validated label in either platform and head",
            note="counts and profile as a union: pleiotropic on a platform if either head is shared_core, "
                 "partially_shared or distinct; same_structure is not pleiotropic; unvalidated excluded")

    # per platform, counts + profile as one: each cCRE's highest category over its heads
    for section_order, platform in ((14, "ChromBPNet"), (15, "ProCapNet")):
        counts = Counter(highest(hm.values()) for hm in datasets[platform].values())
        for order, category in enumerate(PRECEDENCE, 1):
            add(section_order, f"{platform.lower()}_category_union", order, category, counts[category],
                platform=platform, category=category, denominator=f"all labeled {platform} cCREs",
                note="counts and profile as a union: the highest category of the two heads (distinct > "
                     "partially_shared > shared_core > same_structure > unvalidated)")

    validate(rows, len(screen_ids), len(modeled), datasets)
    return rows


def validate(rows: list, screen_total: int, modeled_total: int, datasets: dict) -> None:
    """Reconcile the totals: SCREEN classes, cCREs analyzed, head availability and category counts per platform, the
    candidate pleiotropy (cCREs with a validated label) and the per-platform union (each platform's cCREs)."""
    def total(section):
        return sum(int(r["count"]) for r in rows if r["section"] == section)

    if total("encode_ccre_category") != screen_total:
        raise AssertionError("SCREEN classes do not add up to the SCREEN total")
    if next(int(r["count"]) for r in rows if r["section"] == "ccres_analyzed") != modeled_total:
        raise AssertionError("cCREs analyzed != the union of the label tables")
    for platform in PLATFORMS:
        if total(f"{platform.lower()}_head_availability") != len(datasets[platform]):
            raise AssertionError(f"{platform}: head availability does not add up to its cCREs")
        for head in HEADS:
            expected = sum(head in hm for hm in datasets[platform].values())
            got = sum(int(r["count"]) for r in rows
                      if r["section"] == f"{platform.lower()}_categories_by_head" and r["head"] == head)
            if got != expected:
                raise AssertionError((platform, head, got, expected))
        if total(f"{platform.lower()}_category_union") != len(datasets[platform]):
            raise AssertionError(f"{platform}: the union over heads does not add up to its cCREs")
    validated = {c for data in datasets.values() for c, hm in data.items()
                 if any(category != "unvalidated" for category in hm.values())}
    if total("candidate_pleiotropy") != len(validated):
        raise AssertionError("candidate pleiotropy does not add up to the cCREs with a validated label")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chrom", nargs="+", required=True,
                        help="ChromBPNet labels: categorizer *.tsv.gz (files or dirs) or final-label parquets")
    parser.add_argument("--procap", nargs="+", required=True,
                        help="ProCapNet labels: categorizer *.tsv.gz (files or dirs) or final-label parquets")
    parser.add_argument("--screen-labels", required=True, help="SCREEN v4 cCREs: ccre_id<TAB>class, no header")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    datasets = {"ChromBPNet": load_labels(args.chrom), "ProCapNet": load_labels(args.procap)}
    screen_ids, screen_classes = load_screen(args.screen_labels)
    rows = build_rows(screen_ids, screen_classes, datasets)
    os.makedirs(args.output_dir, exist_ok=True)
    out = os.path.join(args.output_dir, "ccre_breakdown.tsv")
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"VALID_BREAKDOWN rows={len(rows)} output={out}")
    for platform, labels in datasets.items():
        by_head = {head: sum(head in heads for heads in labels.values()) for head in HEADS}
        print(f"INPUT platform={platform} unique_ccres={len(labels)} heads={by_head}")


if __name__ == "__main__":
    main()
