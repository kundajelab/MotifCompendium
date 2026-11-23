# Porting next_version code to v1

This guide maps next_version code (the `next_version` branch) onto the v1 package
(`src/MotifCompendium`). Use it to port `pipeline/`, the `analysis/` scripts, notebooks and
other client code.

v1 keeps v1point1's structure: modules, function names and signatures. Its behaviour follows
next_version wherever next_version changed what v1point1 had carried over from it (the
defaults below are next_version's). The differences that remain are v1's own: renamed
functions and arguments, different return types, extra columns and options, and v1's
composite annotation. Section 10 lists what v1 cannot reproduce.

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
import MotifCompendium.analysis.clustering as clustering    # chain, cluster_on, recursive (multi-round recipes)
```

`MotifCompendium.utils.composite` (the Bellman-Ford composites and the ZNF alignment) is
part of `MotifCompendium.analysis.annotation`: `import MotifCompendium.utils.composite as
utils_composite` becomes `import MotifCompendium.analysis.annotation as annotation`, and
`utils_composite.X` becomes `annotation.X` (same names). All other modules keep their
paths: `MotifCompendium.utils.{clustering, config, loader, motif, plotting, similarity,
visualization}`. Their contents differ in places (below).

In v1, many parameters are keyword-only (they come after `*` in the signature). This
covers `safe=`, every `set_compute_options()` argument, and most options listed below.
Pass them by name.

ss-NMF (formerly the standalone kundajelab/ss-nmf) is `MotifCompendium.analysis.ss_nmf` in both versions
(`import ss_nmf` becomes `import MotifCompendium.analysis.ss_nmf`; `python -m ss_nmf.cli` becomes
`python -m MotifCompendium.analysis.ss_nmf.cli`). Its v1 copy annotates with `annotation.annotate_from_*`
(`method="per_round"`), and its `.basis.mc` outputs are v1 files (section 10); `greedy_supported()`,
`MotifReference.loader_path` and `__version__` are gone in v1.

## 2. Package-level functions (`import MotifCompendium`)

| next_version | v1 | notes |
|---|---|---|
| `set_compute_options(max_cpus=, use_gpu=, max_chunk=, ic_scale=, fast_plotting=, progress_bar=, float32=)` | `set_compute_options(max_cpus=, use_gpu=, max_chunk=, ic_scaled_similarity=, fast_plotting=, progress_bar=, float32=)` | `ic_scale` is renamed `ic_scaled_similarity`. All arguments are keyword-only. Same meaning: IC-scale motifs before similarity and per-round labeling (default True in both) |
| `load(path, safe=)` | `load(path, safe=)` | `safe` is keyword-only. v1 reads next_version files: a `FutureWarning` is raised and they are loaded with `load_old()`, which honours `safe`. **Files saved by v1 cannot be read by next_version's `load()`**: v1 writes an `objectspec` attribute and the image table under the key `_images`, where next_version expects `__images` (section 10) |
| `inspect(path)` | `inspect(path)` | Reads both formats |
| `load_old_compendium(path)` | `load_old_compendium(path)`, or `load_old(path)` | Same. `load_old(path, safe=, recompute_similarity=None)` reads every earlier layout (before V1.0, V1.0.0-V1.0.8 8-channel, and next_version files); `load(path)` hands them to it with a FutureWarning. Re-save a file to update it |
| `build(motifs, metadata, safe)` | `build(motifs, metadata, safe=)` | `safe` keyword-only. v1 raises `ValueError` up front when `metadata` does not have one row per motif |
| `combine(mcs, names=None, safe=)` | `combine(mcs, names=None, safe=, source_col="source_compendium")` | Same: a `source_compendium` column only when names are given. `source_col` renames that column |
| `build_from_pfm(pfm_dict, safe=)` | `build_from_pfm(pfm_dict, safe=, prefix_names=True, file_col="source")` | v1's metadata is `name` (not prefixed), `posneg`, `file`. With these two options it is next_version's `name` = `"<set>-<name>"`, `posneg`, `source`. Motifs, similarities and alignments are identical |
| `build_from_modisco(d, score_type=, load_subpatterns=, modisco_region_width=, safe=)` | `build_from_modisco(d, load_subpatterns=, modisco_region_width=, safe=, score_type=)`, then `mc.rename_columns({"avgdist_summit": "avg_dist_from_summit"})` for next_version's column name | See below |

**`build_from_modisco` metadata.**
- next_version's columns are `name, num_seqlets, model, posneg, avg_dist_from_summit`.
- v1's columns are `name, num_seqlets, posneg, avg_contrib, avgdist_summit, model`.
- `avgdist_summit` is next_version's `avg_dist_from_summit`: the median, over a motif's
  seqlets, of the distance of its peak from the region center.
- The motifs are the stored pattern means in the seqlets' dtype (float32), as in next_version.
- v1 has the extra `avg_contrib` column and a different column order. Select columns by name.

## 3. `MotifCompendium` methods

| next_version | v1 | notes |
|---|---|---|
| `mc.cluster(algorithm=..., similarity_threshold=, save_name=, cluster_within=, init_clustering_col=, weight_col=, algorithm_kwargs=, largest_clusters_first=, **algorithm kwargs)` with one algorithm | `mc.cluster(algorithm="cpm_leiden", similarity_threshold=0.9, save_name="cluster", *, cluster_within=, init_clustering_col=, weight_col=, algorithm_kwargs={...}, largest_clusters_first=True, **kwargs)` | One algorithm on the compendium's own matrix (default `"cpm_leiden"`); `algorithm_kwargs` is one dict. Same algorithm aliases. Passing a list, `cluster_on=`, `cluster_within_on=` or `cluster_on_weight=` raises TypeError naming the recipe below |
| `mc.cluster()` (default chain) or `mc.cluster(algorithm=[a, b], ...)` | `clustering.chain(mc, algorithms=("cpm_leiden", "k_centroids"), similarity_threshold=, save_name=, *, cluster_within=, init_clustering_col=, weight_col=, algorithm_kwargs=[one dict per step], ...)` | next_version's default chain is `chain()`'s default; each step starts from the previous membership; same memberships |
| `mc.cluster(cluster_on=x, cluster_on_weight=w)`, `mc.cluster(cluster_within_on=(g, x))` | `clustering.cluster_on(mc, x, algorithm=..., *, cluster_within=g, weight_col=w, ...)` | Clusters the averages of the clusters in `x` (each cluster's medoid's frame) and maps back; `algorithm` defaults to next_version's chain; same memberships |
| `mc.cluster(cluster_within=g, cluster_on_weight=w)` | `clustering.chain(mc, cluster_within=g, weight_col=w)` | `cluster_on_weight` acted as `weight_col` |
| (the pipelines' force-cluster + reassignment loops) | `clustering.recursive(mc, algorithm="dcc", similarity_threshold=0.92, save_name=, *, cluster_within=, weight_col=, reassign_algorithm="k_centroids", reassign_kwargs=, reassign_within=True, initialize=False, max_iterations=50, convergence="membership", ...)` | v1 only: repeats cluster_on() + reassignment until nothing changes; returns whether it converged |
| `mc.cluster_averages(clustering=, aggregations=, weight_col=, compute_quality_stats=, reference="medoid")` | `mc.cluster_averages(clustering, aggregations, compute_quality_stats, weight_col=, logo_plotting_kws={}, reference="medoid")` | Same, including `"concat"` (comma-separated items) and the quality statistics (columns and logos). `weight_col`/`reference` are keyword-only; `logo_plotting_kws` is passed to `add_logos()` for the quality-stat logos |
| `mc.clustering_quality(clustering, mc_avg=None, with_stats=False)` | `mc.clustering_quality(clustering, with_stats=False, mc_avg=None)` | Same; `mc_avg` is keyword-only. With `with_stats=True`, `(quality_df, stats_metadata, stats_motifs)` |
| `mc.add_logos(motifs, image_name, trim=t, length=n)` | `mc.add_logos(motifs, image_name, logo_plotting_kws={"trim": ("trim", t)})`, or `{"trim": ("length", n)}` | A positional third argument (next_version's `trim`) is an error in v1. `logo_plotting_kws` also takes `ic_scale` (default False) and `bgcolor`; a bare trim value raises TypeError, a `"length"` or other unknown key ValueError. The logos are drawn with `plot_motifs()`, as in next_version |
| `mc.add_logo_stacks(stacks, name, rc_list, h_list, trim, length)` | `mc.add_logo_stacks(stacks, name, rc_list, h_list, logo_plotting_kws={"trim": ..., "ic_scale": ..., "bgcolor": ...})` | As `add_logos()`; a positional `trim`/`length` is an error |
| `mc.summary_table_html(html_out=, columns=, logo_trimming=t, editable=, column_desc_dict=)` | `mc.summary_table_html(html_out, columns, editable, logo_plotting_kws={"trim": ("trim", t)}, column_desc_dict=)` | Same table (next_version's template). The default `{"trim": ("trim", True)}` is next_version's `logo_trimming=True`. v1's `summary_table_excel(xlsx_out, columns, *, logo_plotting_kws=, column_desc_dict=)` writes the same table as .xlsx (first column the metadata index, logos as images over their cells, column descriptions as header comments); `logo_plotting_kws` is keyword-only in both. Logos are only drawn if `logo (fwd)`/`logo (rev)` are not already saved images. v1's column filters also take `n[min,max]` (numeric range) and `r[regex]` |
| `mc.update_from_summary_table(html)` | Same | Reads the file saved with the table's "Save Edits" button |
| (none) | `mc.update_from_excel(xlsx)` | v1 only: the counterpart of `update_from_summary_table()` for the file `summary_table_excel()` writes (rows by the index column; only edited cells; a cleared cell becomes NaN) |
| `mc.metadata.update(df)` (pandas) | `mc.update(other, *, on=None, overwrite=True, filter_func=None, errors="ignore")` | v1 only: `pandas.DataFrame.update` on the metadata, aligned on the index or a key column (`on`); `other` is a DataFrame, Series or MotifCompendium. Its docstring lists the few dtype differences from pandas |
| `mc.add_motif_strings(name=, specificity=, importance=)` | `mc.add_motif_strings(name, specificity=, importance=, ic_scale=False)` | Same defaults; `ic_scale=True` computes the strings of IC-scaled motifs |
| `mc.get_similarity_slice(s1, s2, with_names=True)` | `mc.get_similarity_slice(s1, s2, motif_names="name")` | |
| `mc.assign_label_from_motifs(...)` | `annotation.annotate_from_labeled_motifs(mc, ...)` | See section 5 |
| `mc[...]` | Same | v1 raises an error for empty subsets (`mc[[]]`, empty slices) and for out-of-range (including negative) indices, where next_version returns an empty object or wraps |
| `mc.get_standard_motif_stack()`, `mc.set_images()`, `mc.get_images()`, `mc.images()`, `mc.columns()`, `mc.sort()`, `mc.copy()`, `mc.save()`, `mc.delete_images()`, `mc.delete_columns()`, `mc.rename_*()`, `mc.heatmap()`, `mc.motif_collection_html()`, `mc.symmetricness()` | Same | `heatmap`'s options and `motif_collection_html`'s `average_motif` are keyword-only. `get_standard_motif_stack()` returns `mc.motifs` (always (N, L, 4)) |

## 4. Former `utils.analysis` functions

| next_version `utils_analysis.` | v1 | notes |
|---|---|---|
| `export_compendium_modisco(mc, name_col, save_loc)` | `export.export_modisco(mc, name_col, save_loc)` | Same output |
| `export_compendium_meme(mc, save_loc, name_col="name", trim_importance=0, probabilities=True)` | `export.export_meme(mc, name_col, save_loc, trim_importance=0, probabilities=True)` | **Positional order changed**: (mc, name_col, save_loc), and `name_col` is required. Same file. `trim_importance=None` does not trim, and a NaN `num_seqlets` leaves out `nsites` |
| `export_compendium_clustered_modisco(mc, cluster_name, save_loc, weight_col=, export_subpatterns=)` | `export.cluster_average_and_export_modisco(mc, cluster_name, save_loc, weight_col=, export_subpatterns=)` | Same (medoid frames) |
| `calculate_filters(mc=, metric_list=, trim_importance=, trim_length=)` | `filtering.calculate_filters(mc, metric_list, trim_importance=, trim_length=)` | Same metrics (on non-IC-scaled motifs), the same default metric list, and the same column names |
| `judge_clustering(mc, cluster_col, show=, save_loc=)` | `evaluation.judge_clustering(mc, cluster_col, show=, save_loc=)` | `show`, `save_loc` keyword-only |
| `plot_similarity_distribution(mc, save_loc, vals, tolerance=, n_per=)` | `evaluation.plot_similarity_distribution(...)` | `tolerance`, `n_per` keyword-only |
| `plot_clustering_similarity_mismatch(mc, clustering, threshold, save_loc, max_examples=)` | `evaluation.plot_clustering_similarity_mismatch(...)` | `max_examples` keyword-only |
| `plot_unique_per_cluster(mc, group_by, save_loc)` | `evaluation.plot_unique_per_cluster(...)` | |
| `cluster_grouping_upset_plot(mc, clustering, grouping, show=, save_loc=, **kw)` | `evaluation.cluster_grouping_upset_plot(...)` | `show`, `save_loc` keyword-only |
| `assign_label_from_other_compendium(...)`, `assign_label_from_pfms(...)` | `annotation.annotate_from_compendium(...)`, `annotation.annotate_from_pfm_file(...)` | See section 5 |

## 5. Annotation (labeling)

v1's default annotation, `method="per_round"`, is next_version's labeling. It writes
next_version's columns: `{p}_name{i}`, `{p}_score{i}`, `{p}_alignment_h{i}`,
`{p}_alignment_rc{i}`, and the image `{p}_logo{i}`. Rounds `i` start at 0.
`method="composite"` is v1's own composite annotation, with different columns
(`{p}_motifs_{i}`, `{p}_similarity_{i}`, `{p}_logo_{i}`).

```python
# next_version
utils_analysis.assign_label_from_other_compendium(
    assign_to_mc=mc, assign_from_mc=ref, from_label_col="name", save_col_prefix="m",
    min_score=0.8, save_all_matches=False, max_submotifs=3, label_unsigned=True,
    save_images=True, logo_trimming=t, logo_length=None, keep_other_rounds=True)

# v1
annotation.annotate_from_compendium(
    mc, ref, reference_label_col="name", save_col_prefix="m",
    min_match_similarity=0.8, save_all_matches=False, max_composite_size=3,
    label_unsigned=True, save_images=True,
    logo_plotting_kws={"trim": ("trim", t)},   # default {"trim": ("trim", True)}: next_version's default
    keep_other_rounds=True)
```

| next_version argument | v1 argument | notes |
|---|---|---|
| `assign_to_mc`, `assign_from_mc` | `mc`, `reference_mc` (1st, 2nd) | |
| `from_label_col="name"` | `reference_label_col="name"` | |
| `save_col_prefix="match"` | `save_col_prefix="match"` | |
| `min_score=0.8` | `min_match_similarity=0.8` | |
| `max_submotifs=k` (default 1; k > 1, or -1 greedy) | `max_composite_size=k` (default: 1 round) | Keep the default `annotation_type="all"` (or `"single"`, which means k=1). `multi_match` must stay 1. `sufficient_match_similarity` and `min_monomeric_match_score` are not used |
| `label_unsigned=True` | `label_unsigned=True` | Same default |
| `save_all_matches`, `save_images`, `keep_other_rounds` | Same names | |
| `logo_trimming=t` | `logo_plotting_kws={"trim": ("trim", t)}` | Same defaults: `("trim", True)` for `annotate_from_compendium`, `("trim", 0)` for the other two |
| `logo_length=n` | `logo_plotting_kws={"trim": ("length", n)}` | |
| (reference logos `logo (fwd)`/`logo (rev)` reused when present) | `use_reference_logos=None` (default: same rule) | |

Two other functions follow the same pattern:
- `assign_label_from_pfms(mc, pfm_file, save_col_prefix, min_score, save_all_matches, max_submotifs, label_unsigned, save_images, logo_trimming, logo_length, keep_other_rounds)` → `annotation.annotate_from_pfm_file(mc, pfm_file, save_col_prefix, ...)`, with the same argument mapping.
- `mc.assign_label_from_motifs(reference_motifs, labels, min_score, ..., utf8_images=)` → `annotation.annotate_from_labeled_motifs(mc, reference_motifs, labels, save_col_prefix, min_match_similarity=..., max_composite_size=..., reference_logos=utf8_images, ...)`.

The scores, names and alignments are next_version's when the reference and the IC-scaling
setting (`ic_scaled_similarity`) are the same (section 9).

## 6. `utils` modules

| next_version | v1 | notes |
|---|---|---|
| `utils_config.get_ic_scale()`, `set_ic_scale(b)` | `utils_config.get_ic_scaled_similarity()`, `set_ic_scaled_similarity(b)` | |
| `utils_config.get_float32()`, `set_float32()` and the other getters and setters | Same | |
| `utils_motif.ic_scale(x, invert=)` | `utils_motif.ic_scale(motifs, *, invert=False)` | Same values; `invert` is keyword-only (`ic_scale(x, True)` is a TypeError) |
| `utils_motif.remove_motif_component(m, r, rc, h)` | `residual, removed = utils_motif.remove_motif_component(m, r, rc, h, *, clip=True)` | Returns a tuple (next_version returns the residual only): take the first element, `residual, _ = ...`. `clip=True` (the default) is next_version's clipped residual, bit for bit; `clip=False` is the plain difference `m - removed`. `removed` equals `utils_motif.motif_component(m, r, rc, h)`. `tools/check_client_api.py` reports single-target uses |
| `utils_motif.calculate_metrics` (decorator) | `analysis.filtering._calculate_metrics` (private) | Used only by the filter metrics, which keep their names and `trim_importance=` |
| `utils_motif.trim_motif`, `pad_motif`, `reverse_complement`, `motif_posneg_sum`, `motif_posneg_max`, `resize_motif`, `motif_to_string`, `l1_norm_motif`, `l1_norm_position` | Same, for a single motif or a stack | The first parameter of `pad_motif`, `resize_motif` and `ic_scale` is named `motifs` (next_version: `motif`/`x`), which matters only if it is passed by keyword. `motif_to_string`: `specificity`/`importance` are keyword-only, and it takes the absolute value of signed motifs |
| `utils_motif.motif_4_to_8(x)`, `motif_8_to_4_*` | `utils.similarity._motif_4_to_8(x)`, `_motif_8_to_4_*` (private) | v1 motifs are always 4-channel |
| `utils_motif.calculate_*` (metrics) | `filtering.calculate_*` | Same values and `trim_importance=`; v1's also accept motifs that are not yet non-negative and normalized (they are prepared as `calculate_filters()` prepares them) |
| `utils_similarity.compute_similarities(stacks, calcs)` | Same (+ `unsigned=`) | |
| `utils_loader.load_pfm(path, motif_length)` | `utils_loader.load_pfm(path, motif_length=)` | Returns `(motifs, metadata DataFrame)` (next_version: `(pfms, names)`). The format (PFM or MEME) is read from the file's first line, not its name |
| `utils_loader.load_pfms(d, motif_length)` | `utils_loader.load_pfms(d, motif_length=)` | Returns `(motifs, metadata[name, file])` with unprefixed names (next_version: `(motifs, "<set>-<name>" names, files)`) |
| `utils_loader.load_modisco(path, score_type, load_subpatterns, width)` | `utils_loader.load_modisco(path, load_subpatterns, normalize_over_seqlets, width, score_type)` | Positional order changed. Returns `(motifs, metadata)` (next_version: a 5-tuple) |
| `utils_loader.load_modiscos(d, score_type, load_subpatterns, width)` | `utils_loader.load_modiscos(d, load_subpatterns=, ..., score_type=)` | Returns `(motifs, metadata)` (next_version: a 6-tuple) |
| `utils_plotting.LogoPlottingInput(motif, revcomp, pos, trim, length, name, bgcolor, encode, ax)` | `LogoPlottingInput(motif, ic_scale=False, revcomp=, pos=, trim=None, bgcolor=, encode=, ax=, name=)` | **`ic_scale` is the 2nd positional parameter**. No `length`: `trim` is None, `("trim", t)` or `("length", n)`. Pass everything by keyword |
| `utils_plotting.plot_motif(motif, trim, length, encode, show, save_loc)` | `plot_motif(motif, trim=None, encode=False, show=False, save_loc=None, *, ic_scale=False, bgcolor="white")` | No `length` (3rd positional in next_version): `trim=("length", n)`, so positional `encode`/`show`/`save_loc` move up by one |
| `utils_plotting.plot_motifs(...)`, `plot_motif_stacks(...)` | `plot_motifs(motifs, trim, encode, save_locs, *, ic_scale, bgcolor)`, `plot_motif_stacks(list, rc_list, h_list, trim, encode, save_locs, *, ic_scale, bgcolor)` | No `length`; `trim` takes the tuple form |
| `utils_plotting.plot_motif_stack(stack, rc, h, trim, length, encode, show, save_loc, parallel)` | `plot_motif_stack(stack, rc, h, trim, encode, show, save_loc, parallel, *, ic_scale, bgcolor)` | No `length`; with `trim=("length", n)` v1 always shows exactly n positions of the aligned stack |
| `utils_plotting.encode_figure_as_utf8`, `utils_visualization.motif_collection_html` | Same | |
| `utils_clustering.cluster(motifs, sim, rc, h, algorithm, similarity_threshold=0.0, ...)` | `utils_clustering.cluster(sim, similarity_threshold, algorithm, motifs=, alignment_rc_matrix=, alignment_h_matrix=, ...)` | Positional order changed. One algorithm (lists go to `clustering.chain()`); `algorithm_kwargs` is one dict. Prefer `mc.cluster()`. The individual algorithms (`cpm_leiden_clustering`, ..., and the `k_*_clustering` family, in `utils.clustering` as in next_version) return arrays, as in next_version |
| `utils_composite.run_modified_bellman_ford_composite`, `run_modified_bellman_ford_alignment`, `subunit_trim_spans`, `calculate_modified_bellman_ford`, `get_alignment_modified_bellman_ford`, `calculate_modified_smith_waterman_znf`, `ZNF_MIN_MBF_SCORE` | `annotation.<same name>` (`MotifCompendium.analysis.annotation`) | The deprecated `run_modified_smith_waterman_*`/`calculate_modified_smith_waterman`/`get_alignment_modified_smith_waterman` aliases are gone: use the `bellman_ford` names |

## 7. Column, image and file names to update in client code

| what | next_version | v1 | to keep next_version's |
|---|---|---|---|
| Labels (per round) | `{p}_name{i}` ... `{p}_logo{i}` | Same | |
| Summit distance (modisco) | `avg_dist_from_summit` | `avgdist_summit` (the same median) | rename the column |
| PFM set name | `source` | `file` | `file_col="source"` |
| PFM names | `<set>-<name>` | `<name>` | `prefix_names=True` |
| Quality stats | `min_internal_motif-motif_similarity_*`, `max_external_*` | Same | |
| `.mc` files | key `__images` | key `_images`, attr `objectspec` | not available (one-way) |

## 8. Pipelines: running them and their data

- **Imports.** The pipelines and `analysis/` scripts import the installed package (`import MotifCompendium`), with no `sys.path` changes. The env `motifcompendium-v1` has an editable install of the main v1 checkout's `src/`. To run another checkout or a worktree, put its `src` first: `PYTHONPATH=<checkout>/src python pipeline/...`.
- **How the pipelines find their configs and each other:**
  - `basic`, `jaspar`, `jaspar/2026` and `encode/encode_4` do `import configs`. This works because Python puts the script's directory on `sys.path`, so run them as scripts (`python pipeline/basic/pipeline.py ...`) from any directory.
  - `bpnet`, `chrombpnet`, `procapnet` and `encode` load their `configs.py` by path, relative to `__file__`.
  - `encode/pipeline_encode_{composite,hits}.py` load `encode/pipeline_encode.py` by path. `pipeline_encode_full.py` loads `bpnet`, `chrombpnet` and `procapnet` from `pipeline/` (`PIPELINE_DIR`), all relative to `__file__`.
  - `pipeline_encode_composite_ism.py` loads `utils_composite_ism.py` next to it. It runs in a torch/bpnetlite/tangermeme env and does not import MotifCompendium.
  - `pipeline/ss_nmf/ss_nmf.sh` runs ss-NMF (`python -m MotifCompendium.analysis.ss_nmf.cli`) with its checkout's `src` first on `PYTHONPATH`; `CONDA_ENV` defaults to motifcompendium-v1.
- **Data.** No pipeline reads `data/` itself. References and inputs are command-line paths (`-r`/`--reference`, `--ref-*`, `-ip`). The only in-repo references are:
  - the commented-out default in `pipeline/basic/configs.py`;
  - `pipeline/README.md`, which still says `pipeline/data/MotifCompendium-Database-Human.meme.txt`; the file is now at `data/MotifCompendium-Database-Human.meme.txt`.
  - `MotifCompendium.data` (pooch) downloads the tutorial data (`load_tutorial_data(version="v0" | "v1")`; "v1" raises FileNotFoundError until reference_compendium.mc, h13_motifs.pfm and tutorial_compendium.mc are on the record) and HDMA (`HDMA_compendium()`), so it does not replace `data/`. `load_ENCODE_data()` and `ENCODE_compendium()` give the ENCODE final layer (Stage 4, filtered, 3,384 motifs), built from the MEME and metadata TSV of the ENCODE record's V5 (the record has no .mc).
- **Absolute paths.** The `analysis/` scripts hard-code `/oak/...` defaults (font, bigWig and annotation files), which can be overridden on the command line.
- **Other dependencies.** The pipelines need packages that the MotifCompendium package does not depend on: `pysam` (encode_hits, encode_4), `pyBigWig` (analysis/hits_metrics), `scipy`, optionally `cupy`, and for the composite ISM, `torch`, `bpnetlite`, `tangermeme`, `pyfaidx` and `plotnine`.

## 9. Verification of these mappings

next_version (with the 2026-11-10 fixes) and this package were run on the same inputs, on GPU
(TITAN V), and their outputs compared by value (.mc files through v1's `load()`):

- **A default-argument workflow** on the tutorial modisco files and H13CORE PFMs: building,
  filters, motif strings, clustering (`chain()`'s default chain, `cluster_on()`, spectral, dense_cc),
  `clustering_quality(with_stats=True)`, `cluster_averages(compute_quality_stats=True)`, PFM and
  compendium labeling, logos, the summary table's rows and metadata, the motif collection, the
  MEME and clustered modisco exports, `combine()`, and the motif utilities. The results are
  identical, apart from the names in section 7.
- **The pipelines, on real subsets of their inputs:** basic (the benchmark launcher's flags, and
  filters, PFM references, meta-clusters, quality and all tables), jaspar, jaspar/2026, bpnet,
  chrombpnet, procapnet and the ENCODE combine. Every output file is identical (.mc motifs,
  similarities, alignments, metadata and images; TSVs; the summary tables' JSON; motif
  collections; MEME and modisco exports), except v1's extra `avg_contrib` column and its column
  order, and the ENCODE combine's MBF composite scores, which differ by at most 4.4e-16 (1-2 ulp,
  from the two environments' numpy/OpenBLAS builds).

## 10. What v1 cannot reproduce

- **Files written by v1 cannot be loaded by next_version.** Clients still on next_version,
  such as other projects' notebooks, need the v1 package to read v1 output.
- **Composite annotation** (`method="composite"`) is v1's own algorithm; next_version has only
  the per-round labeling.
- **The extra metadata columns** are v1's: `avg_contrib` from `build_from_modisco`, and
  `file` from `build_from_pfm` unless renamed with `file_col`.
- **8-channel motifs**: v1 motifs are 4-channel (signed). `load_old()` converts older 8-channel
  files.

## 11. Checking client code

```bash
python tools/check_client_api.py [--src SRC] [--notes] [--unresolved] PATH [PATH ...]
```

The tool scans `.py` files and notebook code cells and reports these problems:
- missing modules or attributes;
- calls whose positional count or keyword names do not bind to the v1 signature;
- next_version-only methods on compendium objects.

`--notes` also lists calls that bind but whose arguments or results differ from next_version,
following the tables above. `--unresolved` lists MotifCompendium-only method calls on
receivers the tool could not recognize as compendiums.

The exit code is 1 when there are problems. Notes and unresolved calls do not change it.
