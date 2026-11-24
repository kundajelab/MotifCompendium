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

(D1-D6, D8 and D9 are superseded by Phase 3 below: the defaults are now next_version's.)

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

numba is no longer a dependency.

## Phase 2 status (2026-11-10): clients, tutorials, docs
D11 decision (user): port everything to the v1 API inside this repo, (b).
- **Clients:** pipeline/, analysis/ and data/ were imported from next_version da4a6ec, then ported to the v1 API
  per docs/source/porting_from_next_version.md. CLIs, config keys and output paths are unchanged; clients pass
  the parity options explicitly, so next_version's results are kept.
- **Parity options (keyword-only, v1 defaults unchanged):**
  - calculate_filters(ic_scale=, trim_importance=, trim_length=);
  - build_from_pfm(prefix_names=, add_posneg=, file_col=);
  - build_from_modisco(score_type=, summit_distance=, match_seqlet_dtype=);
  - combine(source_col=);
  - cluster(cluster_on_reference=);
  - cluster_averages(concat_split=);
  - summary_table_html(column_desc_dict=);
  - motif_collection_html(ic_scale=);
  - add_motif_strings(ic_scale=);
  - cluster_average_and_export_modisco(reference=).
- **Fixes with no option:**
  - resize_motif breaks exact ties as next_version (np.convolve);
  - the collection average is no longer IC scaled twice;
  - per_round save_all_matches logos honour ic_scale;
  - data.py keeps function names and docstrings;
  - docstrings build with sphinx -W.
- **Static check:** tools/check_client_api.py gives 0 problems and 0 notes for every pipeline and analysis script
  (447 problems before), and every CLI `--help` runs.
- **Runtime equivalence** (next_version vs port, same real-subset inputs, outputs compared by value; .mc files
  through v1's load): basic (incl. the benchmark launcher's flags), jaspar, jaspar/2026, compare_motifs*,
  encode (combine + composite/MBF), encode_4 (stages 1-7), bpnet, chrombpnet, procapnet. All match except:
  - v1's extra avg_contrib column and its column order;
  - v1's summary-table HTML format (data and tooltips match);
  - quality-stat column names;
  - Python-set string order in TSVs (it differs between next_version runs too);
  - ulp noise from different numpy/OpenBLAS builds.
- **Existing pipeline bugs, the same in both versions, not fixed:**
  - encode_4 encode-combine hits annotation (ProcessPoolExecutor with local functions);
  - an empty direct type (pd.concat([]));
  - basic --sim-threshold-sub (args.sort_cluster).
- **Not reproducible on v1:** next_version's JSON summary table, and quality-stat column names. v1-written .mc
  files can't be loaded by next_version, so code still on next_version can't read the new pipelines' outputs.
- **Tutorials:** all 8 run on CPU and are committed executed. **Docs:** API pages for the current modules, all
  tutorials and the porting guide; sphinx -W passes. The README needed no correction.
- **Tests:** 55 passed, 4 skipped (the optional historical-composite oracles).

## Phase 3 (2026-11-10): follow next_version where v1point1 carried its older code
Rule (user): where v1point1's behaviour is that of an older next_version (or main) and next_version has
since changed it, v1point1 was carrying deprecated code: take next_version's current behaviour. v1point1's own
changes (next_version unchanged since the fork) stay. Where next_version has no option, the parity option is
removed and the behaviour hardcoded.

Audit: every function of origin/v1point1 (2401919) and of the port was compared with all 277 next_version/main
package commits (statement-level: statements next_version once had and later removed, still in v1), then
function by function for behaviour (defaults, outputs, algorithms), with next_version's history for each
difference.

Taken from next_version (with the next_version commit that changed it):
- calculate_filters on non-IC-scaled motifs, no ic_scale (option 714178e, removed 3191360); default metric
  list with the ratio metrics (cfaecab); "truncated" by calculate_truncated() (3a05a67); public metrics take
  trim_importance (af2c29c, 668da84);
- build_from_pfm posneg (always in next_version); build_from_modisco median summit distance and seqlet-dtype
  motifs (d28e999 review); combine's source column only with names;
- cluster(): default chain cpm_leiden -> k_centroids (ad3d969); cluster_on averages at the medoid;
- cluster_averages: medoid by default, concat splits (both next_version); quality statistics and
  clustering_quality(with_stats=True) as next_version's (7e9d1c2, 4886214);
- export_meme probabilities=True (e1471ae); clustered export at the medoid;
- annotation: per_round by default, label_unsigned=True, one round, logos not IC-scaled;
- remove_motif_component clips and returns the residual (clip in every next_version version); v1's own
  composite annotation keeps its unclipped residual (motif_component());
- logos and motif strings not IC-scaled; plot_motif show=False (cfaecab); add_motif_strings importance=True
  (aa950d4); trim_motif importance=0 (668da84);
- summary table: next_version's template, table_html and update_from_summary_table (a0ff866, 3191360,
  1f6b799), keeping v1point1's n[min,max] / r[regex] column filters;
- spectral clustering thresholds the similarities, dense_cc seed 100, algorithms return arrays (af2c29c,
  ad3d969); modularity_leiden_clustering_gpu removed; mc[pd.Index], nullable boolean masks (d65768e,
  aa950d4); MEME names id.alt (a4e8396); nothing plotted for an all-zero stack (9269add); logos resized
  before reverse complementing (668da84); l1_norm_position.

Kept (v1point1's own, or both changed): the API and module layout, avgdist_summit and avg_contrib,
build_from_pfm's file column and unprefixed names (options), composite annotation (an option),
normalize_over_seqlets, load_pfm's format detection by content, mc[...] errors for empty or out-of-range keys,
plot_motif_stack(length=) on the aligned span (next_version's was wrong and is fixed there too),
utils.clustering.cluster()'s signature, 4-channel motifs, ic_scaled_similarity.

## Phase 4 (2026-11-23): the user's checklist

The user's checklist of what v1point1 should have, checked against v1point1 dae4f81, and the changes they asked for:

- `summary_table_excel()` works again: `utils/visualization.py`'s `df_to_xlsx` (deleted by mistake in 6be569f) is
  back, writing the table `summary_table_html()` builds (logos as images, column descriptions as header comments);
  new `update_from_excel()`, its counterpart as `update_from_summary_table()` is the HTML table's.
- New `MotifCompendium.update()`: `pandas.DataFrame.update` on the metadata (index or key column alignment).
- `add_logos()` draws with `plot_motifs()` (as next_version); `add_logo_stacks(..., *, logo_plotting_kws=)` follows
  `add_logos()`; the plot functions share next_version's positional order, v1-only options keyword-only.
- Logo trimming is one tuple everywhere: `trim` is None, `("trim", t)` or `("length", n)`; no separate `length`
  (a deliberate API difference from next_version). `calculate_filters(trim_importance=, trim_length=)` is unchanged.
- `utils_motif.ic_scale(motifs, *, invert=False)` (next_version's values); `l1_norm_position` / `l1_norm_motif` in
  MOTIF MANIPULATIONS, which also holds the aligned-motif operations now (as next_version groups them).
- `remove_motif_component(..., *, clip=True)` returns (residual, removed component); clip=True is the clipped residual
  as before, clip=False the plain difference; the 12 callers take the first element (`tools/check_client_api.py`
  reports single-target uses). `calculate_metrics` is `analysis/filtering.py`'s private `_calculate_metrics`.
- `utils/composite.py` (Bellman-Ford composites, ZNF alignment) is now a section of `analysis/annotation.py`
  (same names, `annotation.X`); its array backend is chosen on first use, so importing annotation does not touch CUDA.
  The composite annotation's debug prints are gone.
- Clustering split by role: `utils/clustering.py` holds every single-matrix algorithm (the k-means family back from
  analysis/), `MotifCompendium.cluster()` runs one algorithm on the compendium's own matrix (default "cpm_leiden"), and
  `analysis/clustering.py` holds the multi-round recipes built from it: `chain()` (default cpm_leiden -> k_centroids,
  the old default chain), `cluster_on()` (old cluster_on / cluster_within_on; cluster_on_weight -> weight_col) and
  `recursive()` (the pipelines' force-cluster + reassignment loops, which all pipelines now call). Memberships
  identical to the old code (93 recipe cases, 39 pipeline blocks, the basic pipeline's 64 option combinations).
- `data.py`: one Pooch per Zenodo record; `load_tutorial_data(version="v0" | "v1")` ("v1": the dataV1 set, whose
  three new files are not yet on the record) and `HDMA_compendium()`; `load_ENCODE_data(*, large_files=False)` and
  `ENCODE_compendium()` (the final layer, Stage 4, filtered, 3,384 motifs, built from the MEME and metadata TSV of the
  ENCODE record pinned to V5, doi:10.5281/zenodo.21843080; the record has no .mc, which is in the Portal tarball).
- ss-NMF folded into the package as `MotifCompendium.analysis.factorization` (from kundajelab/ss-nmf 9f18582; also in
  next_version): no separate package or environment; its annotation on the v1 API; tests/factorization (235 tests); its
  launcher is outside the repository (cmyun/motifcompendium/pleiotropy/ss_nmf.sh); outputs identical to the original on 5 cCREs (run and annotate).
