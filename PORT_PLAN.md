# Porting next_version onto v1point1

Base: `v1point1` @ 2401919. Source: `next_version` @ 775f822. Common ancestor: V1.0.8 (3908bf6).
Since then, v1point1 has 9 commits (the src/ restructure and the `analysis/` subpackage; pipelines removed).
next_version has 157 (+8.1k/−1.5k package lines, `composite.py`, the 2026-11 review fixes and
optimizations, and about 40k lines of pipelines and analysis scripts).

## Rules (from the request)
1. Keep v1point1's structure and base functions.
2. Where a function exists in both (or nearly overlaps), use v1point1's.
3. Where the structure differs, follow v1point1.
4. Anything else: add it from next_version.

## How the rules are applied
- **P1: v1point1's version wins for overlapping functions.** That covers their API, defaults, output
  columns and file formats.
- **P2: next_version bug fixes are re-applied to v1point1's version where it has the same bug.**
  "The updated code base works" means no known crash or silently wrong result. Examples:
  - the PFM parser drops the last motif;
  - `symmetricness` is always 1;
  - `posneg_max` is sum-based;
  - all-zero motifs give NaN or a ZeroDivisionError;
  - a non-0..N-1 metadata index breaks indexing;
  - figure leaks.
- **P3: next_version optimizations are applied when they keep results the same.** Examples: the per-shift
  similarity kernel with GPU shift batching, scipy connected components, `clustering_quality` block maxima,
  logo dedup and PatchCollection, export without `build()`, vectorized metrics.
- **P4: next_version-only capabilities are added in v1point1's layout.**
  - `utils/composite.py`: MBF composites and the ZNF alignment.
  - `k_centroids`, multi-step `cluster()`, `algorithm_kwargs`/`init_clustering_col`/`weight_col`.
  - `set_images`, `get_standard_motif_stack`, `add_logo_stacks`, `load_old_compendium`, the float32 option.
  - `plot_motifs`/`plot_motif_stacks`.
  - The MEME `probabilities` flag.
  - next_version's per-round labeling as an extra method in `analysis/annotation.py`.
  - Reference-medoid cluster averages as an option.
- **P5: v1point1's own bugs are fixed.** Found by running it:
  - `analysis/filtering.py` fails at import (`calculate_metrics` undefined);
  - the k_* clusterers call missing helpers;
  - `add_logos`, `add_motif_strings` and `motif_to_string` are called positionally where the parameters
    are keyword-only, so `summary_table_html` without logos and `cluster_averages(compute_quality_stats=True)`
    always fail;
  - `cluster(cluster_within_on=)` crashes;
  - `inspect()` fails on next_version files;
  - the backup load calls a missing `motif_8_to_4_signed`;
  - homocomposite labels double ("A + A + A + A"), and helpers are defined twice;
  - `tests/test_annotation.py` fails 1 of 3;
  - CPU and GPU break forward/RC ties in opposite directions;
  - `save` writes pandas tables while h5py holds the file open.

## Decisions, and the default taken from the rules

| # | Question | Default (rule) | Alternative |
|---|---|---|---|
| D1 | Labeling with more than one match (k>1) | v1's composite annotation stays the default; next_version's per-round labeling (columns `{p}_name{i}`, `{p}_score{i}`, `{p}_alignment_*{i}`) is added as an extra method (P1+P4) | next_version's as the default |
| D2 | `cluster()` default algorithm | v1's `"cpm_leiden"`; k_centroids and chains available (P1+P4) | next_version's `["cpm_leiden","k_centroids"]` |
| D3 | Filter metrics | v1's: metrics are computed on IC-scaled motifs, so thresholds calibrated on next_version shift by up to ~0.15 (P1) | next_version's (no IC scaling) |
| D4 | Summary table (template + `table_html` + `update_from_summary_table`, an all-or-nothing set) | v1's set, plus next_version's fixes (P1) | next_version's richer JSON table (pagination, search, column tools, saving edits) |
| D5 | MEME export | v1's `export_meme` (raw values) plus a keyword-only `probabilities=False` (P1+P4) | default True |
| D6 | Summit-distance statistic | v1's mean (`avgdist_summit`), with the RC fix (P1+P2) | next_version's median |
| D7 | Config name | v1's `ic_scaled_similarity` (P1) | also accept `ic_scale` |
| D8 | Cluster-average frame | v1's first member; the medoid is an option (P1+P4) | medoid as default |
| D9 | Quality-stats output, `combine()` labeling, builder column names | v1's (P1) | next_version's |
| D10 | CPU similarity core | next_version's numpy per-shift kernel in `similarity_core_cpu.py` (bit-identical similarities, about 17x faster than numba); ties broken forward on CPU and GPU (P3+P5) | keep numba |
| D11 | Clients: `pipeline/`, `analysis/` scripts, `data/` | **needs your decision** (see Phase 2) | |

## Phase 1: package (`src/MotifCompendium`)
Each owner works in a sandbox, re-checks every item against v1 code, and writes a patch. The patches are then combined here.
- **MotifCompendium.py, `__init__`, data.py, pyproject:**
  - P5 crashes;
  - metadata index reset, `symmetricness`, `cluster_averages` NaN weights, `clustering_quality`
    string-label RC bug and single-cluster case, `validate` blocks and empty compendium,
    `__getitem__`/`sort`/`__eq__`/`mc[[]]` fixes, deterministic `cluster_within`;
  - inspect/backup-load/save fixes;
  - logo dedup, quality block maxima, `np.ix_`;
  - `set_images`, `get_standard_motif_stack`, `add_logo_stacks`, `load_old_compendium`, `float32` in
    `set_compute_options`, and the next_version `cluster()` arguments;
  - pyproject dependencies (openpyxl, pooch).
- **similarity*, clustering (utils + analysis), motif, filtering, config:**
  - per-shift kernel in the cpu/gpu cores, with float32, the zero-norm guard and the clip at 1;
  - filtering import fix (`calculate_metrics`);
  - metric fixes (posneg_max, posmax clip, NaN-safe entropies, shapes, truncated symmetry);
  - Leiden NaN, one edge per pair, scipy cc, dense_cc counts;
  - k_* helpers and `k_centroids`, seeds, the Pool check;
  - `resize_motif(ic=)`, and an opt-in sign clip in `remove_motif_component`.
- **annotation + composite:**
  - `utils/composite.py`, with renames for v1's names and a guarded cupy import, plus its tests;
  - the per-round method (D1);
  - v1 annotation bugs; reference-logo reuse;
  - `test_assign_label_submotifs` ported to the new method.
- **loader, plotting, visualization, export, evaluation:**
  - PFM last motif, blank lines, MEME header and names (`ID.alt`), RC summit fix, `n_seqlets`;
  - logo fixes (length=, stack trim/bounds, single-motif stack, figure leaks) and speedups (PatchCollection,
    tight box, palette PNG); `plot_motifs`/`plot_motif_stacks`;
  - visualization fixes;
  - `export_meme` skip/trim/`probabilities`; clustered export (int labels, no `build()`);
  - evaluation fixes and speedups.

## Phase 2: clients (D11)
next_version's clients call about 66 package APIs at roughly 2,200 call sites. Of those APIs:
- 13 are moved or renamed;
- 20 have different semantics;
- 6 are missing in v1point1.

The pipelines also read next_version's annotation columns about 850 times, and about 105 notebooks and scripts
in other projects (modisco-paper, chromatlas, …) use the same API. Options:
- (a) keep the clients on next_version for now;
- (b) port them to the v1 API as a top-level `pipeline/` (unpackaged), smallest first: basic, jaspar/2026,
  encode_*, chrombpnet/procapnet, bpnet, encode, encode_4;
- (c) a compatibility module that keeps the next_version names (`utils.analysis`, `assign_label_*`,
  `export_compendium_*`, `ic_scale`) on top of the ported package.

## Verification
- v1's pytest suite;
- next_version's `test_composite_mbf` / `test_assign_label_submotifs` (ported);
- an end-to-end workflow on the tutorial data: v1point1 before vs after, where only the P2/P5 items should
  differ, plus next_version vs the port for the functions whose behavior should match (similarity, k=1
  labeling, clustering with the same algorithm, composites);
- CPU and GPU (TITAN V).
- The env is `motifcompendium-v1` (a clone of motifcompendium-gpu plus numba, pooch, pytest, openpyxl).

## Status (2026-11-10)
Phase 1 is done in 4 commits on top of this plan (dcd11a0, cd33fcb, 09e1916, 37daf3b), using the defaults above.
Also, per the user, assign-label never deletes earlier rounds: `keep_other_rounds=True`, as on next_version da4a6ec.

Verification (env `motifcompendium-v1`):
- **pytest:** 46 passed, 4 skipped (v1's tests, the ported composite suite, 17 per-round tests). The 4 skips
  are optional comparisons with historical composite.py versions. Run with those versions, the port gives
  the same counts as next_version itself (e.g. 563/600, 264/320), because composite's intended changes
  since those versions (e.g. the whole-chain ZNF "rev") already differ from them on next_version.
- **Tutorial workflow vs v1point1:** v1point1 fails 6 steps (filtering import, add_motif_strings, k_medoids,
  cluster_averages with quality stats, annotate_from_pfm_file); the port runs all of them. Everything else
  is identical (motifs, similarities, alignments, averages, quality, exports) except the intended fixes:
  - avgdist_summit (RC-aware);
  - symmetricness (was all 1);
  - spectral clustering (seeded);
  - the MEME strands line;
  - ~1% of composite labels (min_monomeric_match_score now applies);
  - 1-ulp float32 similarity differences in a few entries (numba vs numpy summation).
- **CPU vs GPU (TITAN V):** identical on the tutorial workflow.
- **vs next_version** (by area, same inputs): similarities identical; clustering memberships identical for
  the algorithms both have; per-round labeling identical in 13 configurations; composite bit-identical
  (400 random cases and the 320 oracle-test cases).
- **Speed:** CPU similarity 1000x1000: 37 s -> 1.5 s (numba -> numpy); GPU 3000x3000 OOM -> 0.3 s;
  fast logos ~5x; clustered export ~7x.

Behaviour changes in v1's own defaults (bug fixes) worth reviewing:
- `min_monomeric_match_score` (default 0.6) now has an effect: 30/120 default composite labels change on
  ENCODE CWMs vs JASPAR/HOCOMOCO.
- Spectral clustering is seeded (seed=100).
- avgdist_summit changes by up to 17 bp.

Open:
- D11 (clients) needs a decision.
- v1's tutorials and docs still call removed v1 APIs (`utils.analysis`, `assign_label_*`); the README is unchanged.
- numba is no longer a dependency.
