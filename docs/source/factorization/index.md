# ss-NMF: Simplex-structured non-negative matrix factorization

```{note}
ss-NMF is the subpackage `MotifCompendium.analysis.factorization`. It was developed in the
[ss-nmf repository](https://github.com/kundajelab/ss-nmf) (commit 9f18582) under the MIT
License (Copyright (c) 2026 Kundaje Lab) and folded into MotifCompendium, where it is
maintained from now on. This page and the two below it are that repository's README,
ALGORITHM and QnA documents, updated for the new location.
```

```{toctree}
:hidden:

algorithm
qna
```

**ss-NMF** factorizes a matrix **X** (N × D) into:
- **B** (M × D): M non-negative basis vectors, and
- **A** (N × M): non-negative weights whose rows sum to 1, i.e. lie on a simplex.

Each row of `X` is written as a mixture of a few shared patterns ("60% pattern
0, 40% pattern 2"), the number of patterns `M` is chosen by the model, and the
rows are grouped by the patterns they use.

**Use case:** identify cell type-specific pleiotropy.
- Each matrix is one candidate regulatory element (cCRE).
- Its rows are experiments (cell types, assays).
- Each row holds that experiment's DeepLIFT/DeepSHAP scores, a `(4, L)`
  matrix per experiment.
- The patterns are then shared attribution patterns, and the groups say which
  experiments use which.

## The model

$$
\min_{M,\,A,\,B}\;\lVert X-AB\rVert_F^2+\alpha\lVert X\rVert_F^2\,M
\qquad\text{s.t.}\qquad
A_{ik}\ge 0,\quad \sum_{k=1}^{M}A_{ik}=1,\quad B_{kj}\ge 0
$$

- **`A`**: per-row mixture proportions.
- **`B`**: the learned patterns.
- **`α‖X‖²M`**: a cost per basis vector, so `M` is chosen rather than assumed.
  A basis vector is kept only if it explains more than `α` of the total
  signal.

The problem is convex in `A` and in `B` separately, so it is solved by
alternating the two:
- `A`: simplex-constrained least squares (FISTA with an exact simplex
  projection);
- `B`: non-negative least squares;
- `M`: a sweep over `M = 1, 2, …`, each `M` with several restarts.

Many matrices `X₁, …, X_R` (in the use case, one per cCRE and head) are
factorized in parallel, never coupled:
- **Batches.** Matrices of similar shape are zero-padded into one batch,
  which is exact. The solver keeps one loss per (matrix, restart), each with
  its own step size, convergence test and choice of `M`.
- **Hardware.** A batch runs on the CPU (NumPy) or a GPU (CuPy, one thread
  block per matrix × restart).
- **Scale-out.** `--n-jobs` and `--shard` spread batches over processes and
  Slurm jobs.

[The algorithm in detail](algorithm.md) has the details.

## The membership

Each row `i` gets a membership: the set `S` of basis vectors it uses. It is
chosen the way `M` is chosen, with the same `α`, one row at a time:

$$
S_i=\arg\min_{\emptyset\ne S\subseteq\{1,\dots,M\}}\;\ell_i(S)+\alpha\lVert x_i\rVert^2\,\lvert S\rvert,
\qquad
\ell_i(S)=\min_{a\ge 0,\ \sum_{k\in S}a_k=1}\;\Bigl\lVert x_i-\sum_{k\in S}a_k\,b_k\Bigr\rVert^2
$$

- **`ℓᵢ(S)`**: the best fit of row `i` using only the basis vectors in `S`,
  with its weights re-fitted on the simplex over `S`. For the full set it is
  the factorization's own loss for that row.
- **`α‖xᵢ‖²|S|`**: a cost per basis vector, so a basis vector is in the
  membership only if it explains more than `α` of that row's signal. `B0+B1`
  means "needs both", in any proportion. Ties go to the smaller set.

The best set is found exactly, without solving all `2^M − 1`. Sets are solved
smallest first, and every set scores at least `ℓᵢ(all) + α‖xᵢ‖²|S|`. So once
that reaches a row's best score so far, its larger sets are skipped.
Optionally (`--membership-cleanup`), the memberships are then cleaned up
across rows:
- **`kmeans`:** a row moves to the cluster whose centroid (the mean of its
  members) has the highest cosine similarity with it, if that beats its own by
  `--membership-kmeans-threshold` or more. This repeats until nothing moves or
  the total similarity stops improving.
- **`merge`:** while two clusters' centroids have cosine >
  `--min-similarity`, merge the most similar pair.
- **Naming:** each resulting cluster is named by the rule above applied to
  its centroid.

## The pipeline (use case)

The command-line pipeline is built for the use case. For each cCRE and head
(`profile`, `counts`), it builds `X` from the DeepLIFT/DeepSHAP scores, then:

1. **Encode.**
   - Each signed score is split into a positive and a negative part:
     `(A, C, G, T)` → `(A+, A−, C+, C−, G−, G+, T−, T+)`. This is lossless.
   - Each experiment's `(8, L)` scores are flattened into one row, so `X` is
     non-negative with `D = 8L`.
2. **Clean.**
   - `--min-score` (0.01) zeroes values below a noise floor.
   - `--min-peak-score` (0.05) drops rows with no peak.
   - Rows are scaled to unit norm (`--row-scaling l2`).
3. **Fit and choose `M`.**
   - Fit every `M` up to `--max-components` (8) and keep the one with the
     lowest `error + α‖X‖²M` (`--alpha`, default 0.05).
   - If two basis vectors then have cosine similarity ≥ `--min-similarity`
     (0.95), use the sweep's solution with one fewer basis vector. Repeat until
     every pair is below it.
4. **Assign memberships**, as above (`--membership-space subsets`).
   - Optional clean-up across rows: `--membership-cleanup kmeans`, `merge` or
     `kmeans+merge` (off by default).
   - The older nearest-uniform-mixture labels are written too
     (`--membership-space uniform` or `weights`).
5. **Label the basis vectors** (optional, `--annotate REFERENCE`).
   - Known motifs are matched through
     [MotifCompendium](https://github.com/kundajelab/MotifCompendium), against
     a PFM / MEME file, a TF-MoDISco HDF5 or a `.mc`.
   - Matching uses the basis projected onto the cCRE's reference sequence.
   - A label needs a score ≥ `--annotate-min-score` (0.7). A basis vector gets
     up to `--annotate-max-submotifs` (3) labels, joined by `&`.
   - Figures then read `B0 (GATA)` and `C3 (GATA+HNF4) = B0 (GATA) + B1 (HNF4)`.
6. **Draw.**
   - Five diagnostic figures per matrix.
   - DynSeq tracks: the sequence scaled by attribution, one track per
     experiment, with its reconstruction and the basis patterns.

## Install

ss-NMF is installed with MotifCompendium, in its conda environment (see the
repository's `README.md`; `environment.yml` creates the `motifcompendium` env).

- **Dependencies:** the model needs only `numpy` and `h5py`.
- **Annotation:** uses MotifCompendium itself.
- **GPUs:** `--device cuda` needs CuPy for CUDA 12, since CUDA 13 dropped the
  TITAN V:

```bash
CONDA_OVERRIDE_GLIBC=2.17 conda install -n motifcompendium -c conda-forge "cupy>=13.4" "cuda-version=12.6"
```

## Run

### Python, any matrix

```python
import numpy as np
from MotifCompendium.analysis.factorization import select_n_components, assign_membership

X = np.abs(np.random.default_rng(0).standard_normal((50, 200)))  # any non-negative (N, D) matrix
sel = select_n_components(X, max_components=8, alpha=0.05, min_similarity=0.95)
A, B = sel.best.result.weights, sel.best.result.components        # (N, M) weights, (M, D) basis
mem = assign_membership(A, X=X, components=B, space="subsets", alpha=0.05)
mem.label_names                                                    # e.g. "B0+B2" per row
```

The pipeline below also scales the rows to unit norm before fitting; do the
same if the rows of your `X` differ a lot in size.

### The use-case pipeline

The command line is `python -m MotifCompendium.analysis.factorization.cli`:

```bash
CLI=MotifCompendium.analysis.factorization.cli
python -m $CLI run -i DATA_DIR -o OUT --plots              # fit + memberships + figures
python -m $CLI run -i DATA_DIR -o OUT --plots \
    --annotate MotifCompendium-Database-Human.meme.txt --fasta hg38.fa
                                                           # ... with the basis vectors labelled
python -m $CLI annotate -m OUT -r compendium.mc -f hg38.fa # label existing results
python -m $CLI dynseq -m OUT -f hg38.fa -i DATA_DIR -o OUT/dynseq   # DynSeq tracks
python -m $CLI alpha -i DATA_DIR                           # derive α by bi-cross-validation (slow)
python -m pytest tests/factorization                       # 235 tests (GPU ones skip without CuPy)
```

`-i` takes hypothetical SHAP; `--projected-shap` takes SHAP already projected
onto the sequence, which needs no FASTA. `python -m $CLI <command> --help` lists
every flag, for example:

```bash
python -m $CLI run -i DATA_DIR -o OUT --alpha 0.1
python -m $CLI run -i DATA_DIR -o OUT --max-components 12 --membership-cleanup kmeans+merge
```

Many matrices, CPUs and GPUs:

```bash
python -m MotifCompendium.analysis.factorization.cli run -i DIR -o OUT --device cuda              # one GPU
python -m MotifCompendium.analysis.factorization.cli run -i DIR -o OUT --device cuda:0,cuda:1     # one worker per GPU
python -m MotifCompendium.analysis.factorization.cli run -i DIR -o OUT --n-jobs 16                # 16 CPU processes
python -m MotifCompendium.analysis.factorization.cli stack -i DIR -o stacked.h5                   # many cCREs -> one (R, N, 4, L) file
python -m MotifCompendium.analysis.factorization.cli run -i stacked.h5 -o OUT --combined-output   # one results.h5 + one CSV per table
python -m MotifCompendium.analysis.factorization.cli run -i DIR -o OUT --shard $SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT
python -m MotifCompendium.analysis.factorization.cli merge -o OUT                                 # after the shards finish
```

On one TITAN V the 18 test matrices fit in 19 s (float64) instead of 138 s on a
CPU, with the same `M`. See [the algorithm](algorithm.md), §12, for the benchmark details.

From Python:

```python
from MotifCompendium.analysis.factorization import read_shap, RunConfig, run_one

data = read_shap("EH38D3482920.h5", "counts")      # one cCRE and head: (N, 4, L) scores
out = run_one(data, RunConfig())                   # the defaults above

out.metrics["n_components"], out.metrics["r2"]     # chosen M, fit quality
out.weights                                        # (n_kept, M) simplex weights
out.components                                     # (M, 8L) basis
out.memberships["subsets"].label_names             # e.g. "B0+B2" per experiment

out = run_one(data, RunConfig(annotate="MotifCompendium-Database-Human.meme.txt",
                              fasta="hg38.fa"))
out.basis_names()                                  # ["B0 (GATA_0)", "B1 (TWIST_0)"]
```

## Inputs (use case)

One HDF5 per cCRE:
- **root attributes:** `chrom`, `core_start`, `core_end` (0-based,
  half-open);
- **each head:** `shap_scores (N, 4, L)` (DeepLIFT/DeepSHAP scores) and
  `experiments (N,)`.

| flag | scores | annotation also needs |
|---|---|---|
| `--hypothetical-shap` (recommended; alias `-i`) | every base scored | `--fasta`, to project the basis onto the sequence |
| `--projected-shap` | only the reference base scored | nothing |

Both flags take directories, globs, `.h5` files, or a stacked `(R, N, 4, L)`
file written by the `stack` command.

## Outputs (use case)

```
<outdir>/
├── summary.csv                     one row per matrix (cCRE, head): M, R², memberships, …
├── skipped.csv                     matrices with no row left
├── run_config.json                 the configuration used
├── <head>/<ccre>.model.h5          weights, basis, reconstruction, memberships, sweep
├── <head>/<ccre>.membership.csv    per row (experiment): membership, weights, row R²
├── <head>/<ccre>.clusters.csv      per membership: size, distances
├── <head>/<ccre>.sweep.csv         error, R², objective, max basis cosine for every M
├── <head>/<ccre>.alpha_path.csv    the M every other α would have chosen
├── <head>/<ccre>.basis_annotation.csv   with --annotate: the matches
├── <head>/plots/                   diagnostic figures
└── dynseq/<head>/                  DynSeq figures
```

- **Main label:** `membership` in `membership.csv`. The other rules' labels
  sit next to it (`membership_uniform_space`, `membership_weights_space`).
  With a clean-up there is also `membership_before_cleanup`.
- **Choice of M:** `summary.csv` reports `n_components_alpha` (the `α`
  choice) and the final `n_components`.
- **`--combined-output`:** writes one `results.h5` (addresses
  `results.h5::<head>/<ccre>`) and one concatenated CSV per table.

## Further reading

- [The algorithm in detail](algorithm.md): the solver, model selection,
  memberships, the batched / GPU solver, defaults and a module map; the use-case
  preprocessing and annotation.
- [Design questions & answers](qna.md): the design questions, each with the measurement behind the
  answer. Among them:
  - the optimal `α`;
  - what to do with look-alike basis vectors;
  - which membership rule to use;
  - how far a motif label can be trusted (use case);
  - why batching is exact.
