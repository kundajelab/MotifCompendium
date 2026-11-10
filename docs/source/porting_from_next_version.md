# Porting next_version code to v1

This guide maps next_version code (the `next_version` branch, da4a6ec) onto the
v1 package (`src/MotifCompendium`). Use it to port `pipeline/`, the `analysis/` scripts,
notebooks and other client code.

The v1 defaults follow v1point1. Where next_version behaves differently, v1 offers
keyword-only options that reproduce next_version. Pass those options explicitly when you
need the next_version results. Section 10 lists what v1 cannot reproduce.

`tools/check_client_api.py` checks code against the installed (or a given) package.
It reports missing modules and attributes, and calls that do not bind (section 11).

## 1. Imports

`MotifCompendium.utils.analysis` is gone. Its functions moved to the `analysis`
subpackage:

```python
# next_version
import MotifCompendium.utils.analysis as utils_analysis

# v1: import what you use
import MotifCompendium.analysis.annotation as annotation    # assign_label_* -> annotate_*
import MotifCompendium.analysis.export as export            # export_compendium_*
import MotifCompendium.analysis.filtering as filtering      # calculate_filters
import MotifCompendium.analysis.evaluation as evaluation    # judge_clustering, plot_*
```

All other modules keep their paths: `MotifCompendium.utils.{clustering, composite,
config, loader, motif, plotting, similarity, visualization}`. Their contents differ in
places (below).

In v1, many parameters are keyword-only (they come after `*` in the signature). This
covers `safe=`, every `set_compute_options()` argument, and most options listed below.
Pass them by name.

## 2. Package-level functions (`import MotifCompendium`)

| next_version | v1 | notes |
|---|---|---|
| `set_compute_options(max_cpus=, use_gpu=, max_chunk=, ic_scale=, fast_plotting=, progress_bar=, float32=)` | `set_compute_options(max_cpus=, use_gpu=, max_chunk=, ic_scaled_similarity=, fast_plotting=, progress_bar=, float32=)` | `ic_scale` is renamed `ic_scaled_similarity`. All arguments are keyword-only. Same meaning: IC-scale motifs before similarity and per-round labeling (default True in both) |
| `load(path, safe=)` | `load(path, safe=)` | `safe` is keyword-only. v1 reads next_version files: a `FutureWarning` is raised and they are loaded with `load_old()`, which honours `safe`. **Files saved by v1 cannot be read by next_version's `load()`**: v1 writes an `objectspec` attribute and the image table under the key `_images`, where next_version expects `__images` (section 10) |
| `inspect(path)` | `inspect(path)` | Reads both formats |
| `load_old_compendium(path)` | `load_old_compendium(path)`, or `load_old(path)` | Same. `load_old(path, safe=, recompute_similarity=None)` reads every earlier layout (before V1.0, V1.0.0-V1.0.8 8-channel, and next_version files); `load(path)` hands them to it with a FutureWarning. Re-save a file to update it. next_version cannot read v1 files |
| `build(motifs, metadata, safe)` | `build(motifs, metadata, safe=)` | `safe` keyword-only |
| `combine(mcs, safe=)` | `combine(mcs, safe=, source_col=None)` | **v1 adds a `source_compendium` column by default** (`mc_0`, `mc_1`, ...). It raises `KeyError` if a source compendium already has one, for example when combining something that was combined before. next_version adds the column only when `compendium_names` is given. Pass `source_col=None` for next_version's result |
| `combine(mcs, names, safe=)` | `combine(mcs, names, safe=)` | Same column `source_compendium` |
| `build_from_pfm(pfm_dict, safe=)` | `build_from_pfm(pfm_dict, safe=, prefix_names=True, add_posneg=True, file_col="source")` | v1's default metadata is `name` (not prefixed) and `file`. With these three options it is next_version's `name` = `"<set>-<name>"`, `posneg`, `source`, in that order. Motifs, similarities and alignments are identical. `calculate_filters(..."posneg_inverted")` needs the `posneg` column |
| `build_from_modisco(d, score_type=, load_subpatterns=, modisco_region_width=, safe=)` | `build_from_modisco(d, load_subpatterns=, modisco_region_width=, safe=, score_type=, summit_distance="median", match_seqlet_dtype=True)`, then `mc.rename_columns({"avgdist_summit": "avg_dist_from_summit"})` | See below |

**`build_from_modisco` metadata.**
- next_version's columns are `name, num_seqlets, model, posneg, avg_dist_from_summit`.
- v1's columns are `name, num_seqlets, posneg, avg_contrib, avgdist_summit, model`.
- The summit distance is a mean in v1 and a median in next_version; pass `summit_distance="median"` for the median.
- next_version casts each stored pattern mean to float32, the dtype of the seqlets. v1 keeps float64 unless `match_seqlet_dtype=True`. Without that option, motifs differ by about 1e-9 and similarities by up to 1 float32 ulp.
- v1 has the extra `avg_contrib` column and a different column order. Select columns by name.

## 3. `MotifCompendium` methods

| next_version | v1 | notes |
|---|---|---|
| `mc.cluster(algorithm=..., similarity_threshold=, save_name=, cluster_within=, cluster_on=, cluster_within_on=, cluster_on_weight=, init_clustering_col=, weight_col=, algorithm_kwargs=, largest_clusters_first=, **algorithm kwargs)` | Same arguments (all except the first three are keyword-only), plus `cluster_on_reference="medoid"` **whenever `cluster_on` or `cluster_within_on` is given** | The default algorithm is `"cpm_leiden"` (next_version: `["cpm_leiden", "k_centroids"]`), so always pass `algorithm`. `k_centroids`, algorithm lists and `algorithm_kwargs` work as in next_version. `cluster_on`/`cluster_within_on` average the clusters with `cluster_averages()`, whose v1 default frame is the first member; `cluster_on_reference="medoid"` gives next_version's averages. The alias `"leiden"` means CPM in v1 and RB in next_version: write `"rb_leiden"` or `"cpm_leiden"` |
| `mc.cluster_averages(clustering=, aggregations=, weight_col=, compute_quality_stats=, reference="medoid")` | `mc.cluster_averages(clustering, aggregations, compute_quality_stats, weight_col=, reference="medoid", concat_split=True)` | **Default `reference="first"`** (next_version: `"medoid"`). **`"concat"` aggregations: pass `concat_split=True`** (next_version split each value on `,`, stripped and dropped empty items before joining the sorted unique items; v1's default joins whole values, so list-valued columns nest and empty values appear). `weight_col`/`reference` are keyword-only. With `compute_quality_stats=True` the quality columns are v1's (`lowest_internal_similarity*`, `highest_external_similarity*`, `best_match_*`; next_version: `min_internal_motif-motif_similarity_*`, ...), and their logos are IC-scaled by default (`logo_plotting_kws={"ic_scale": False, "trim": False}` for next_version-style logos) |
| `mc.clustering_quality(clustering, mc_avg=None, with_stats=False)` | `mc.clustering_quality(clustering, with_stats=False)` | No `mc_avg`. With `with_stats=True`, v1 returns one DataFrame (next_version: `(quality_df, stats_metadata, stats_motifs)`) |
| `mc.add_logos(motifs, image_name, trim=t, length=n)` | `mc.add_logos(motifs, image_name, logo_plotting_kws={"ic_scale": False, "trim": t, "length": n})` | v1 IC-scales logos by default (`{"ic_scale": True}`); next_version never does. A positional third argument (next_version's `trim`) is an error in v1 |
| `mc.add_logo_stacks(stacks, name, rc_list, h_list, trim, length)` | Same, plus `ic_scale=False` | IC-scaled by default |
| `mc.summary_table_html(html_out=, columns=, logo_trimming=t, editable=, column_desc_dict=)` | `mc.summary_table_html(html_out, columns, editable, logo_plotting_kws={"ic_scale": False, "trim": t}, column_desc_dict=)` | next_version's default `logo_trimming` is `True`, so pass `"trim": True` when the call did not give it. Logos are only drawn if `logo (fwd)`/`logo (rev)` are not already saved images. `column_desc_dict` becomes header tooltips (`title=`). The table itself is v1's: sort and filter row, editable cells. next_version's JSON table (pagination, search, column tools) is not available |
| `mc.add_motif_strings(name=, specificity=, importance=)` | `mc.add_motif_strings(name, specificity=, importance=, ic_scale=False)` | v1 IC-scales and normalizes first by default. `ic_scale=False` is next_version's computation, where a motif with no included position gives `"None<br/>None"`. next_version's default importance is `True` (1/L); v1's is 1/30 |
| `mc.get_similarity_slice(s1, s2, with_names=True)` | `mc.get_similarity_slice(s1, s2, motif_names="name")` | |
| `mc.assign_label_from_motifs(...)` | `annotation.annotate_from_labeled_motifs(mc, ...)` | See section 5 |
| `mc.get_standard_motif_stack()`, `mc.set_images()`, `mc.get_images()`, `mc.images()`, `mc.columns()`, `mc.sort()`, `mc.copy()`, `mc.save()`, `mc.delete_images()`, `mc.delete_columns()`, `mc.rename_*()`, `mc.heatmap()`, `mc.motif_collection_html()`, `mc.symmetricness()`, `mc[...]` | Same | `heatmap`'s options and `motif_collection_html`'s `average_motif` are keyword-only. **`motif_collection_html(..., ic_scale=False)`** for next_version's logos (v1 IC-scales them by default). `get_standard_motif_stack()` returns `mc.motifs` (always (N, L, 4)) |

## 4. Former `utils.analysis` functions

| next_version `utils_analysis.` | v1 | notes |
|---|---|---|
| `export_compendium_modisco(mc, name_col, save_loc)` | `export.export_modisco(mc, name_col, save_loc)` | Same output |
| `export_compendium_meme(mc, save_loc, name_col="name", trim_importance=0, probabilities=True)` | `export.export_meme(mc, name_col, save_loc, trim_importance=..., probabilities=True)` | **Positional order changed**: (mc, name_col, save_loc). **Default `probabilities=False`** (raw values; next_version: True); pass it explicitly. Same file otherwise |
| `export_compendium_clustered_modisco(mc, cluster_name, save_loc, weight_col=, export_subpatterns=)` | `export.cluster_average_and_export_modisco(mc, cluster_name, save_loc, weight_col=, export_subpatterns=, reference="medoid")` | Default frame `"first"`; next_version averages in the medoid's frame |
| `calculate_filters(mc=, metric_list=, trim_importance=, trim_length=)` | `filtering.calculate_filters(mc, metric_list, ic_scale=False, trim_importance=, trim_length=)` | See below |
| `judge_clustering(mc, cluster_col, show=, save_loc=)` | `evaluation.judge_clustering(mc, cluster_col, show=, save_loc=)` | `show`, `save_loc` keyword-only |
| `plot_similarity_distribution(mc, save_loc, vals, tolerance=, n_per=)` | `evaluation.plot_similarity_distribution(...)` | `tolerance`, `n_per` keyword-only |
| `plot_clustering_similarity_mismatch(mc, clustering, threshold, save_loc, max_examples=)` | `evaluation.plot_clustering_similarity_mismatch(...)` | `max_examples` keyword-only |
| `plot_unique_per_cluster(mc, group_by, save_loc)` | `evaluation.plot_unique_per_cluster(...)` | |
| `cluster_grouping_upset_plot(mc, clustering, grouping, show=, save_loc=, **kw)` | `evaluation.cluster_grouping_upset_plot(...)` | `show`, `save_loc` keyword-only |
| `assign_label_from_other_compendium(...)`, `assign_label_from_pfms(...)` | `annotation.annotate_from_compendium(...)`, `annotation.annotate_from_pfm_file(...)` | See section 5 |

**`calculate_filters`.**
- **v1's default computes the entropy and composition metrics on IC-scaled motifs**, so next_version thresholds do not apply. `ic_scale=False` gives next_version's values.
- `trim_importance` and `trim_length` are next_version's options. With `ic_scale=False` (or any trim option), the whole call follows next_version:
  - NaN for all-zero or fully trimmed motifs;
  - `truncated` from `calculate_truncated()` on the trimmed motifs;
  - `posneg_inverted` and the ratio metrics on the resized motifs.
- Without these options, v1's `truncated` flags a peak in the first two or last two positions.
- The metric and column names are the same in both.

## 5. Annotation (labeling)

next_version's labeling is `method="per_round"` in v1. The v1 default, `method="composite"`,
is a different algorithm with different columns (`{p}_motifs_{i}`, `{p}_similarity_{i}`,
`{p}_logo_{i}`).

With `method="per_round"`, v1 writes next_version's columns: `{p}_name{i}`,
`{p}_score{i}`, `{p}_alignment_h{i}`, `{p}_alignment_rc{i}`, and the image
`{p}_logo{i}`. Rounds `i` start at 0.

```python
# next_version
utils_analysis.assign_label_from_other_compendium(
    assign_to_mc=mc, assign_from_mc=ref, from_label_col="name", save_col_prefix="m",
    min_score=0.8, save_all_matches=False, max_submotifs=3, label_unsigned=True,
    save_images=True, logo_trimming=t, logo_length=None, keep_other_rounds=True)

# v1
annotation.annotate_from_compendium(
    mc, ref, reference_label_col="name", save_col_prefix="m", method="per_round",
    min_match_similarity=0.8, save_all_matches=False, max_composite_size=3,
    label_unsigned=True, save_images=True,
    logo_plotting_kws={"ic_scale": False, "trim": t},   # t = True if logo_trimming was not given
    keep_other_rounds=True)
```

| next_version argument | v1 argument | notes |
|---|---|---|
| `assign_to_mc`, `assign_from_mc` | `mc`, `reference_mc` (1st, 2nd) | |
| `from_label_col="name"` | `reference_label_col="name"` | |
| `save_col_prefix="match"` | `save_col_prefix="match"` | |
| `min_score=0.8` | `min_match_similarity=0.8` | |
| `max_submotifs=k` (1, k > 1, or -1 greedy) | `max_composite_size=k` | Keep the default `annotation_type="all"` (or `"single"`, which means k=1). `multi_match` must stay 1. `sufficient_match_similarity` and `min_monomeric_match_score` are not used |
| `label_unsigned=True` (default) | `label_unsigned=True` | **v1's default is False**: always pass it |
| `save_all_matches`, `save_images`, `keep_other_rounds` | Same names | |
| `logo_trimming=None` (that is, `True`) / `t` | `logo_plotting_kws={"ic_scale": False, "trim": True}` / `{"ic_scale": False, "trim": t}` | v1's default logos are IC-scaled and trimmed at 0 |
| `logo_length=n` | `logo_plotting_kws={"ic_scale": False, "trim": False, "length": n}` | |
| (reference logos `logo (fwd)`/`logo (rev)` reused when present) | `use_reference_logos=None` (default: same rule) | |

Two other functions follow the same pattern:
- `assign_label_from_pfms(mc, pfm_file, save_col_prefix, min_score, save_all_matches, max_submotifs, label_unsigned, save_images, logo_trimming, logo_length, keep_other_rounds)` → `annotation.annotate_from_pfm_file(mc, pfm_file, save_col_prefix, method="per_round", ...)`, with the same argument mapping. Here next_version's default `logo_trimming` (None) means **0**, so pass `logo_plotting_kws={"ic_scale": False, "trim": 0}`.
- `mc.assign_label_from_motifs(reference_motifs, labels, min_score, ..., utf8_images=)` → `annotation.annotate_from_labeled_motifs(mc, reference_motifs, labels, save_col_prefix, method="per_round", min_match_similarity=..., max_composite_size=..., reference_logos=utf8_images, ...)`. next_version's default `logo_trimming` is 0 here too.

The scores, names and alignments are next_version's when the reference and the IC-scaling
setting (`ic_scaled_similarity`) are the same (section 9).

## 6. `utils` modules

| next_version | v1 | notes |
|---|---|---|
| `utils_config.get_ic_scale()`, `set_ic_scale(b)` | `utils_config.get_ic_scaled_similarity()`, `set_ic_scaled_similarity(b)` | |
| `utils_config.get_float32()`, `set_float32()` and the other getters and setters | Same | |
| `utils_motif.ic_scale(x)` | `utils_motif.ic_scale(x)` | No `invert=` |
| `utils_motif.remove_motif_component(m, r, rc, h)` | `utils_motif.remove_motif_component(m, r, rc, h, clip_to_motif_sign=True)[0]` | v1 returns `(updated, removed)` and does not clip by default |
| `utils_motif.trim_motif(m, importance)` | Same | Default importance is 1/30 (next_version: 0); pass it |
| `utils_motif.pad_motif`, `reverse_complement`, `motif_posneg_sum`, `motif_posneg_max`, `resize_motif`, `motif_to_string` | Same, for a single motif or a stack | The first parameter of `pad_motif`, `resize_motif` and `ic_scale` is named `motifs` (next_version: `motif`/`x`), which matters only if it is passed by keyword. `motif_to_string`: `specificity`/`importance` are keyword-only; pass `ic_scale=False` for next_version's strings |
| `utils_motif.motif_4_to_8(x)` | `utils.similarity._motif_4_to_8(x)` (private) | |
| `utils_motif.calculate_*` (metrics) | `filtering.calculate_*` | These IC-scale and normalize their input in v1. next_version expects normalized input. Use `calculate_filters(..., ic_scale=False)` for next_version's values |
| `utils_similarity.compute_similarities(stacks, calcs)` | Same (+ `unsigned=`) | |
| `utils_loader.load_pfm(path, motif_length)` | `utils_loader.load_pfm(path, motif_length=)` | Returns `(motifs, metadata DataFrame)` (next_version: `(pfms, names)`) |
| `utils_loader.load_pfms(d, motif_length)` | `utils_loader.load_pfms(d, motif_length=)` | Returns `(motifs, metadata[name, file])` with unprefixed names (next_version: `(motifs, "<set>-<name>" names, files)`) |
| `utils_loader.load_modisco(path, score_type, load_subpatterns, width)` | `utils_loader.load_modisco(path, load_subpatterns, normalize_over_seqlets, width, score_type, summit_distance=, match_seqlet_dtype=)` | Positional order changed. Returns `(motifs, metadata)` (next_version: a 5-tuple) |
| `utils_loader.load_modiscos(d, score_type, load_subpatterns, width)` | `utils_loader.load_modiscos(d, load_subpatterns=, ..., score_type=)` | Returns `(motifs, metadata)` (next_version: a 6-tuple) |
| `utils_plotting.LogoPlottingInput(motif, revcomp, pos, trim, length, name, bgcolor, encode, ax)` | `LogoPlottingInput(motif, ic_scale=False, revcomp=, pos=, trim=, length=, name=, bgcolor=, encode=, ax=)` | **`ic_scale` is the 2nd positional parameter and defaults to True**. Pass everything by keyword |
| `utils_plotting.plot_motif(motif, trim, length, encode, show, save_loc)` | `plot_motif(motif, ic_scale=False, show=False, save_loc=, trim=, length=, encode=)` | Positional order changed; v1 defaults `ic_scale=True`, `show=True` |
| `utils_plotting.plot_motifs(...)`, `plot_motif_stacks(...)` | Same, plus `ic_scale=False` | |
| `utils_plotting.plot_motif_stack(stack, rc, h, trim, length, encode, show, save_loc, parallel)` | `plot_motif_stack(stack, rc, h, ic_scale=False, show=, save_loc=, trim=, length=, encode=, parallel=)` | 4th positional is `ic_scale` |
| `utils_plotting.encode_figure_as_utf8`, `utils_visualization.motif_collection_html` | Same | |
| `utils_clustering.cluster(motifs, sim, rc, h, algorithm, similarity_threshold=0.0, ...)` | `utils_clustering.cluster(sim, similarity_threshold, algorithm, motifs=, alignment_rc_matrix=, alignment_h_matrix=, ...)` | Positional order changed. Prefer `mc.cluster()` |
| `utils_composite.run_modified_bellman_ford_composite`, `run_modified_bellman_ford_alignment`, `subunit_trim_spans`, `calculate_modified_bellman_ford`, `get_alignment_modified_bellman_ford`, `calculate_modified_smith_waterman_znf` | Same | The deprecated `run_modified_smith_waterman_*`/`calculate_modified_smith_waterman`/`get_alignment_modified_smith_waterman` aliases are gone: use the `bellman_ford` names |

## 7. Column, image and file names to update in client code

| what | next_version | v1 (default) | to keep next_version's |
|---|---|---|---|
| Labels (per round) | `{p}_name{i}` ... `{p}_logo{i}` | Same with `method="per_round"` | `method="per_round"` |
| Summit distance (modisco) | `avg_dist_from_summit` (median) | `avgdist_summit` (mean) | `summit_distance="median"` + rename |
| PFM set name | `source` | `file` | `file_col="source"` |
| PFM names | `<set>-<name>` | `<name>` | `prefix_names=True` |
| PFM `posneg` | present | absent | `add_posneg=True` |
| combine | no column | `source_compendium` | `source_col=None` |
| Quality stats | `min_internal_motif-motif_similarity_*`, `max_external_*` | `lowest_internal_similarity*`, `highest_external_similarity*`, `best_match_*` | not available |
| `.mc` files | key `__images` | key `_images`, attr `objectspec` | not available (one-way) |

## 8. Pipelines: running them and their data

- **Imports.** The pipelines and `analysis/` scripts import the installed package (`import MotifCompendium`), with no `sys.path` changes. The env `motifcompendium-v1` has an editable install of the main v1 checkout's `src/`. To run another checkout or a worktree, put its `src` first: `PYTHONPATH=<checkout>/src python pipeline/...`.
- **How the pipelines find their configs and each other:**
  - `basic`, `jaspar`, `jaspar/2026` and `encode/encode_4` do `import configs`. This works because Python puts the script's directory on `sys.path`, so run them as scripts (`python pipeline/basic/pipeline.py ...`) from any directory.
  - `bpnet`, `chrombpnet`, `procapnet` and `encode` load their `configs.py` by path, relative to `__file__`.
  - `encode/pipeline_encode_{composite,hits}.py` load `encode/pipeline_encode.py` by path. `pipeline_encode_full.py` loads `bpnet`, `chrombpnet` and `procapnet` from `pipeline/` (`PIPELINE_DIR`), all relative to `__file__`.
  - `pipeline_encode_composite_ism.py` loads `utils_composite_ism.py` next to it. It runs in a torch/bpnetlite/tangermeme env and does not import MotifCompendium.
- **Data.** No pipeline reads `data/` itself. References and inputs are command-line paths (`-r`/`--reference`, `--ref-*`, `-ip`). The only in-repo references are:
  - the commented-out default in `pipeline/basic/configs.py`;
  - `pipeline/README.md`, which still says `pipeline/data/MotifCompendium-Database-Human.meme.txt`; the file is now at `data/MotifCompendium-Database-Human.meme.txt`.
  - `MotifCompendium.data` (pooch) downloads only the tutorial data and HDMA, so it does not replace `data/`.
- **Absolute paths.** The `analysis/` scripts hard-code `/oak/...` defaults (font, bigWig and annotation files), which can be overridden on the command line.
- **Other dependencies.** The pipelines need packages that the MotifCompendium package does not depend on: `pysam` (encode_hits, encode_4), `pyBigWig` (analysis/hits_metrics), `scipy`, optionally `cupy`, and for the composite ISM, `torch`, `bpnetlite`, `tangermeme`, `pyfaidx` and `plotnine`.

## 9. Verification of these mappings

The mappings were run on next_version (da4a6ec) and on this package, with the same inputs, on GPU
(TITAN V). The inputs were 8 ENCODE TF ChIP-seq modisco files (109 motifs) and
`data/HUMAN-JASPAR2024-HOCOMOCOv13.meme.txt` (3129 motifs).

Results identical, bit for bit, including images:
- `build_from_pfm` with the three options: motifs, similarities, alignments, metadata.
- `build_from_modisco` with `summit_distance="median"`, `match_seqlet_dtype=True` and the
  rename. Only the column order and the extra `avg_contrib` differ.
- `calculate_filters` with `ic_scale=False`, under `trim_importance` 0 and 0.05, `trim_length`
  20 and no trim, all 14 metrics. This holds for the modisco and PFM compendia.
- Clustering, seven calls in the pipelines' style:
  - `cpm_leiden`, then `k_centroids` with `init_clustering_col`, `weight_col` and
    `cluster_within`;
  - `cluster_on` and `cluster_within_on` (dcc) with `cluster_on_reference="medoid"`;
  - an algorithm chain with `algorithm_kwargs`.
- `cluster_averages(reference="medoid")`.
- Per-round labeling, for both the scores and names and the logo images:
  - `max_submotifs` 3, 1 and -1;
  - `logo_trimming` default and 0;
  - `save_all_matches=True`;
  - reused reference logos;
  - `assign_label_from_pfms`;
  - `assign_label_from_motifs`.
- `add_logos` with `trim` False, True, 0 and 0.1; `add_logo_stacks`; `LogoPlottingInput`;
  `plot_motif`.
- `add_motif_strings`; the summary-table logos; the column tooltips.
- `export_meme` with probabilities True and False and `trim_importance` 0.05; `export_modisco`;
  `cluster_average_and_export_modisco(reference="medoid", export_subpatterns=True)`.
- `combine(source_col=None)`, including re-combining.
- `remove_motif_component(..., clip_to_motif_sign=True)[0]`.

With the default arguments, this package's outputs are the same as before these options were
added (456ca1c).

## 10. What v1 cannot reproduce

- **Files written by v1 cannot be loaded by next_version.** Clients still on next_version,
  such as other projects' notebooks, need the v1 package to read v1 output.
- **The summary-table HTML** is v1's table, not next_version's JSON table (pagination,
  search, column tools, saving edits). Column descriptions become header tooltips.
- **Quality-stat columns** of `cluster_averages(compute_quality_stats=True)` and
  `clustering_quality(with_stats=True)` are v1's.
- **Composite annotation** (`method="composite"`) is v1's own algorithm. next_version's
  labeling is available only as `method="per_round"`.
- **The `leiden` alias** is CPM in v1. Use an explicit algorithm name.
- **The extra metadata columns** are v1's: `avg_contrib` from `build_from_modisco`, and
  `file` from `build_from_pfm` unless renamed with `file_col`.

## 11. Checking client code

```bash
python tools/check_client_api.py [--src SRC] [--notes] [--unresolved] PATH [PATH ...]
```

The tool scans `.py` files and notebook code cells and reports these problems:
- missing modules or attributes;
- calls whose positional count or keyword names do not bind to the v1 signature;
- next_version-only methods on compendium objects.

`--notes` also lists calls that bind but whose v1 defaults differ from next_version,
following the tables above. `--unresolved` lists MotifCompendium-only method calls on
receivers the tool could not recognize as compendiums.

The exit code is 1 when there are problems. Notes and unresolved calls do not change it.
