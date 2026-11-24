# Design questions & answers

Questions that came up while building this model, and the answers with the
measurement behind each one. See [ss-NMF](index.md) for what the model *is* and
[the algorithm](algorithm.md) for how the solver works.

Throughout, `X` is the `N × D` matrix being factorized: `N` rows (samples) and
`D` columns (features). The measurements come from the use case: DeepLIFT /
DeepSHAP scores of a cCRE across experiments. There, each matrix is one cCRE
and model head, its rows are experiments, and its columns are the 8-channel
scores at `L` positions (`D = 8L`). The use-case test set is 18 such matrices:
14 cCREs × the profile / counts heads that pass the noise filters.

- [Q: Are the basis vectors L2-normalised?](#q-are-the-basis-vectors-l2-normalised)
- [Q: Are the basis vectors guaranteed non-negative?](#q-are-the-basis-vectors-guaranteed-non-negative)
- [Q: What is the mathematically optimal α?](#q-what-is-the-mathematically-optimal-α)
- [Q: Why is α relative to ‖X‖² instead of absolute?](#q-why-is-α-relative-to-x²-instead-of-absolute)
- [Q: Why are rows normalised before fitting?](#q-why-are-rows-normalised-before-fitting)
- [Q: Why re-encode 4 channels into 8?](#q-why-re-encode-4-channels-into-8)
- [Q: What if two basis vectors look alike?](#q-what-if-two-basis-vectors-look-alike)
- [Q: Why bi-cross-validation instead of ordinary cross-validation?](#q-why-bi-cross-validation-instead-of-ordinary-cross-validation)
- [Q: How is the reconstruction scaled to match a raw track?](#q-how-is-the-reconstruction-scaled-to-match-a-raw-track)
- [Q: What does the per-track Pearson r² mean?](#q-what-does-the-per-track-pearson-r²-mean)
- [Q: What do the noise thresholds cost on real data?](#q-what-do-the-noise-thresholds-cost-on-real-data)
- [Q: Which membership rule should I use?](#q-which-membership-rule-should-i-use)
- [Q: How are the basis vectors labelled, and how far can a label be trusted?](#q-how-are-the-basis-vectors-labelled-and-how-far-can-a-label-be-trusted)
- [Q: Does zero-padding matrices to a common N and D change the fit?](#q-does-zero-padding-matrices-to-a-common-n-and-d-change-the-fit)
- [Q: When many matrices are fitted together, is there one combined loss?](#q-when-many-matrices-are-fitted-together-is-there-one-combined-loss)

---

## Q: Are the basis vectors L2-normalised?

**A: No — and they cannot be.**

In an ordinary factorization you can always push scale between the factors
(`A → A S⁻¹`, `B → S B` for positive diagonal `S`) and fix the gauge by
unit-normalising `B`. Here the rows of `A` are pinned to the probability
simplex, so `A S⁻¹` leaves the simplex and the compensation is unavailable:
**rescaling a basis vector changes the model.** It moves a vertex of the convex
hull, so the set of reconstructable points changes and the error strictly
increases. There is a test asserting exactly this.

The norms are therefore *identifiable parameters of the fit*, not a convention,
and they carry meaning. With `l2` row scaling every data row has `‖x‖ = 1`, and
a convex combination is never longer than its longest vertex, so wherever the
hull reaches the data at least one vertex must stick out past it. Measured
across the use-case test fits, `‖B_k‖` runs **0.68–5.52** with a ~1.7× median
spread *within* a single fit. A large-norm basis vector sits far outside the
data cloud and only ever receives small weights; a near-unit-norm one sits
close to real rows. Norms dip slightly below 1 only at small `M`, where the hull
is too coarse to enclose the cloud at all.

`basis_norms` (per vector) and `basis_norm_min` / `basis_norm_max` (summary)
are written to every run, so this is inspectable rather than implicit. If you
want directions only — for plotting, or comparing basis vectors across matrices —
normalise `B` *for display*, but do not feed the normalised version back as a
model: `A @ (B / ‖B‖)` is a different, worse fit.

## Q: Are the basis vectors guaranteed non-negative?

**A: Yes — by construction.**

Under the 8-channel encoding every entry of `X` is non-negative, so a signed
basis has nothing left to represent. It is **not** automatic, though: a plain
least-squares B-step happily returns negative entries. Measured on a use-case
test fit before the constraint: `min(B) = −0.19`, and the reconstruction
reached `−0.024`, a negative value where every entry of `X` is ≥ 0 (a
"negative amount of positive attribution").

The B-step is therefore a **non-negative least squares** solve. It separates by
column into a tiny non-negative QP

```
min_{b ≥ 0}  bᵀGb − 2cᵀb,    G = AᵀA (M×M),  c = (AᵀX)_j
```

and all `D` columns are solved at once by projected-gradient FISTA — `O(M²D)`
per iteration after one `O(NMD)` product, so no more expensive than the
unconstrained step. It matches exact per-column `scipy.optimize.nnls` to
**1.4e-7** with an identical objective.

Because `A ≥ 0` as well, the reconstruction `A·B ≥ 0` matches the data. Across
the use-case test set, `basis_min = 0` and `reconstruction_min ≥ 0` on every
run; both are written to `summary.csv`.

**The constraint is nearly free**: on the same fit, `R²` went 0.8159 (signed) →
0.8142 (non-negative), a loss of 0.002. That is the signature of a correct
prior rather than an imposition. `--signed-basis` restores the unconstrained
step for genuinely signed inputs.

One implementation consequence: an `O(MD)` shortcut for evaluating the
objective assumes the *unconstrained* optimum (`Aᵀ(X − AB) = 0`), which NNLS
does not satisfy at active constraints, so that path is skipped when the
constraint is on.

## Q: What is the mathematically optimal α?

**A: For matrices with many rows there is no interior optimum within reach —
and that is a finding, not a dodge. Small matrices do have one.**

α is an exchange rate between squared error and model size, so it only becomes
well-posed once you say how many basis vectors are "real". Two things are then
exactly computable, and both are implemented:

**1. Out-of-sample optimality.** Bi-cross-validation was run out to `M = 30` on
the two use-case matrices that keep the most rows (experiments) after the noise
thresholds. Held-out error falls almost all the way:

| matrix (cCRE · head) | N | bi-CV minimum | held-out R² at M = 8 / 15 / 30 |
|---|---|---|---|
| `EH38D3403832 · counts` | 96 | M = 29 (of 30) | 0.808 / 0.826 / 0.831 |
| `EH38D3110139 · counts` | 63 | M = 26 (of 30) | 0.827 / 0.837 / 0.841 |

Past `M = 8` the gain is only 1–2 points of R², but it keeps coming. The data
supports far more patterns than anyone wants to read. The "statistically
optimal" α is therefore the marginal slope at whatever ceiling you impose,
taking the 1-SE parsimonious `M`:

| search budget | runs | 1-SE `M` (median, range) | implied α (median, IQR) |
|---|---|---|---|
| `M ≤ 8` | 17 | 4 (2–8) | 0.029 (0.013 – 0.097) |
| `M ≤ 12` | 17 | 5 (2–11) | 0.016 (0.008 – 0.066) |
| `M ≤ 30` | the 2 above | 15, 12 | 0.0044, 0.0048 |

The spread is mostly about size:
- **Up to 12 rows** (10 runs): the bi-CV minimum is interior, at
  `M` = 3–7, and both budgets give identical answers.
- **15 or more rows** (7 runs): raising the budget from 8 to 12 moves
  the minimum up in 6 of the 7, to 11–12. It raises the 1-SE `M` in 5 of them;
  `EH38D3785487 · counts`, for example, goes from 2 to 11.
- **The largest ones.** At `M ≤ 8` the three largest (28–96 rows)
  choose 7–8, which implies α = 0.002–0.014.

**2. Exact inversion.** Given any target `M`, `alpha_interval(entries, M)`
returns the exact range of α that selects it: `M` wins iff

```
max_{m > M} (err(M) − err(m)) / (m − M)  ≤  α‖X‖²  ≤  min_{m < M} (err(m) − err(M)) / (M − m)
```

α must exceed the best error-per-component still available above `M` and fall
below the cheapest one already spent below it. The interval is non-empty
exactly when `M` lies on the lower convex hull of the error curve.

**The shipped default `α = 0.05`** is a deliberate step away from the
out-of-sample answer and towards readable output. It asks each basis vector to
be worth 5% of the total signal, which lands `M` in the handful-of-patterns
range where membership labels mean something. Fitting the 18 use-case test
matrices at each α:

| α | `M` (median, range) | occupied clusters (median, range) | in-sample R² (median) |
|---|---|---|---|
| 0.1 | 3 (1–4) | 3 (1–6) | 0.884 |
| 0.05 (default) | 3 (1–4) | 3 (1–11) | 0.911 |
| 0.029 (bi-CV median, `M ≤ 8`) | 3.5 (2–5) | 4 (2–13) | 0.928 |
| 0.01 | 6 (2–8; 7 runs at the cap) | 6.5 (2–17) | 0.976 |

Derive it for a new dataset with `python -m MotifCompendium.analysis.factorization.cli alpha`. The outputs for
these numbers are under `results/alpha/`.

**How these numbers were made.**
- **Setup.** The current pipeline: 8 channels, `min_score` 0.01,
  `min_peak_score` 0.05, `l2` rows.
- **Folds.** 4 × 4 folds, 1 restart, `random_state` 0.
- **Held-out step.** It uses the model's non-negative B-step.
- **Runs.** 17 of the 28 use-case matrices (cCRE, head): the thresholds remove
  10, and `EH38D3672184 · profile` keeps 2 rows, too few to hold any out.

Earlier versions of this entry quoted α ≈ 0.012 at `M ≤ 8` with a 1-SE `M` of
8. Those numbers came from a different setup:
- all rows (12–1305 experiments per cCRE; the thresholds keep 2–96);
- a held-out B-step without the non-negativity constraint;
- from the 8-channel encoding until 2026-10-14, column folds that cut each
  position's eight channels into two four-channel halves, which could land in
  different folds.

The fold bug's own effect, measured on these 17 runs at `M ≤ 8`:

| folds | 1-SE `M` changed | median α | `EH38D3110139 · counts`: 1-SE `M`, α, held-out R² |
|---|---|---|---|
| half positions (old) | — | 0.029 | 8, 0.0048, 0.825 |
| whole positions (fixed) | in 2 of 17 runs | 0.029 | 7, **0.0105**, 0.827 |

The fix matters for individual matrices (it doubles α on that one) but not for
the median. The move from 0.012 to 0.029 therefore comes from the other
changes in setup listed above; their individual shares were not separated. The
default `α = 0.05` is chosen for interpretability, sits above both estimates,
and is unaffected.

## Q: Why is α relative to ‖X‖² instead of absolute?

**A: An absolute penalty does not transfer between matrices.**

Under `l2` row scaling `‖X‖_F² = N`, so a fixed absolute penalty is a
*shrinking* relative penalty as a matrix gains rows: 0.5 is 4.2% of the total
signal at `N` = 12 but 0.04% at `N` = 1305. Measured on the use-case matrices
with an absolute α = 0.5, the runs selecting `M` below the cap were exactly the
four smallest, while every matrix with `N ≥ 76` ran into the search cap.
Relative α asks the same question of every matrix — "does this basis vector
explain more than `α` of the total signal?" — and is the only knob now.

## Q: Why are rows normalised before fitting?

**A: Simplex weights cannot rescale a row, and the raw norms span ~100×.**

The weights sum to one, so a convex combination of a *fixed* basis cannot
follow per-row magnitude differences: two rows with the same shape but
magnitudes differing 100× cannot both be fit well. In the use case, the
experiments' score norms span roughly two orders of magnitude within a single
cCRE, so without normalisation basis vectors get spent encoding magnitude
instead of shape. There is a test demonstrating this
directly (same shape, 100× magnitudes: `R²` 0.36 raw vs > 0.999 normalised).

`--row-scaling` controls it explicitly and invertibly (`X_scaled[i] = X[i] /
scales[i]`, with `scales` stored):

| value | meaning |
|---|---|
| `l2` (default) | unit L2 norm per row — compares *shape*, magnitude removed |
| `l1`, `max_abs` | other per-row normalisations |
| `global_rms` | one global factor; **keeps** relative magnitudes between rows |
| `none` | fit the raw values as written in the HDF5 |

Metrics are reported in both spaces: `error`/`r2` in the fitted space and
`error_original_units`/`r2_original_units` after multiplying back by `scales`.

A useful identity falls out: under `l2` row scaling every row has `‖x‖² = 1`,
so `mean_row_r2` equals the global `R²` in every run — a free sanity check.

## Q: Why re-encode 4 channels into 8?

**A: So that "pushed up" and "pushed down" are separate features rather than
opposite signs of one.**

This concerns the use case, whose scores are signed `(4, L)` matrices, one
channel per base. The same split makes any signed `X` non-negative.

```
4 CHANNEL = (A, C, G, T)
8 CHANNEL = (A+, A-, C+, C-, G-, G+, T-, T+)
```

Each signed value is split into a non-negative positive part and a
non-negative negative part, so `-0.3` on `G` becomes `0.3` on `G-` and `0` on
`G+`. A convex mixture can then no longer buy accuracy by cancelling one
experiment's positive attribution against another's negative one at the same
base — those are different coordinates now. It also makes `X ≥ 0`, which is
what licenses the non-negative basis.

Two properties keep the rest of the pipeline honest, both asserted in tests:

* **lossless** — `motif_8_to_4_signed(motif_4_to_8(x)) == x`;
* **L2-preserving** — each value lands in exactly one of its two channels, so
  row norms are identical and `--row-scaling l2` means the same thing either
  way.

The cost at fixed α is about one basis vector per matrix (median `M` 3 → 2) at
essentially unchanged `R²` — the expected direction.

Note the ordering quirk in the supplied mapping matrices: `A` and `C` list `+`
before `−`, while `G` and `T` list `−` before `+`. Outputs carry both views:
`basis` is `(M, 8, L)` and `basis_signed4` is the folded `(M, 4, L)`. DynSeq
draws the signed view (one letter per position); the basis heatmap shows all
eight channels.

## Q: What if two basis vectors look alike?

**A: Step `M` down to the sweep's own `M − 1` solution (`--min-similarity`,
default 0.95). Do not force them apart inside the fit.**

**Theory.**
- **`α` already prices a basis vector.** Two look-alikes both survive only if
  their difference explains more than `α‖X‖²`. A cosine rule is a deliberate
  second rule on top: do not keep two patterns this alike, even when the
  difference explains data.
- **Stepping down** keeps every reported basis an optimal fit. The sweep has
  already fitted every `M`, and its `M − 1` solution is the optimal fit with
  one fewer basis vector. Merging the pair and re-optimising converges to that
  same solution, so nothing needs refitting.
- **A cap inside the fit cannot reduce `M`.** This holds for a penalty and
  for a hard constraint alike; the constraint is the penalty's limit and gives
  the same solution.
  - The fit meets the cap by exaggerating the two vectors' differences. That
    costs little fit, because the weights compensate.
  - `α` sees only fit, so it often keeps the bent basis.
  - A cap of 0 (orthogonality) forbids two basis vectors from sharing any
    feature (in the use case, a shared site).

**Evidence** (use-case test set, `α = 0.016`, `M ≤ 12`):
- Merge-and-re-optimise ended at the step-down's `M` in 71 of 72
  (run, threshold) cases, over thresholds 0.3–0.9, and never at a better
  objective.
- A cap of 0.7 inside every fit, with `α` choosing `M`, agreed with stepping
  down in 14 of 18 runs. In the other 4 it kept basis vectors bent by 9–43%.
- The largest pairwise cosine was 0.47 at `α = 0.1` and 0.93 at
  `α = 0.016`. So the default 0.95 catches only near-copies, and there are
  none in the test set at either `α`.

## Q: Why bi-cross-validation instead of ordinary cross-validation?

**A: Row-wise CV is invalid for a factor model — it always prefers the largest
model.**

If a held-out row gets its own weights re-estimated against the fitted basis,
it is simply being projected onto the convex hull of that basis — and adding
basis vectors can only enlarge the hull. Held-out error therefore decreases
monotonically in `M` and never turns. Measured on the use-case data: it does
exactly that.

Bi-cross-validation (Owen & Perry) avoids the leak by holding out a block of
rows × columns and predicting it from parts that never saw it: a test row's
weights come from *training columns* only, and the basis over *test columns*
comes from *training rows* only. In the use case, columns are split as whole
positions (all channels together), since the four channels at one position are
too tightly coupled to split without leaking.

## Q: How is the reconstruction scaled to match a raw track?

**A: By its least-squares projection onto the observed track, not by the row
norm.**

This concerns the use case's DynSeq figures, which draw each row of `X` as a
track along the sequence.

The model is fitted on row-normalised data, so its reconstruction carries the
normalised magnitude. To draw it against a *raw* track it must be scaled back
up, and the honest choice is the closest point on the ray spanned by the
reconstruction:

```
s = argmin_s ‖x − s·r‖² = ⟨x, r⟩ / ⟨r, r⟩
```

On real fitted output this gives strictly lower squared error than multiplying
by the stored row norm on **15/15 tracks**, with gain ratios spanning 0.64–1.16×
of the row norm. Each reconstruction row is labelled with the factor it used
(`reconstruction ×0.312`). Pearson r² is scale-free, so the reported r² is
unaffected by the choice.

## Q: What does the per-track Pearson r² mean?

**A: How well the reconstruction matches the track drawn directly above it.**

This also concerns the use case's DynSeq figures (one track per row).

It is the squared Pearson correlation between the drawn observed track and its
reconstruction — so with the default unmasked tracks it is measured against the
raw data, noise floor included, not against the masked matrix the model fitted.
The model-quality figure for the fitted matrix is the `r2` column of
`summary.csv`. Being scale-free, it is unchanged by the projection scaling
above and reads the same in raw or normalised units. It is annotated on the
reconstruction row, since that is what it measures; with reconstruction rows
turned off it falls back to the observed row.

## Q: What do the noise thresholds cost on real data?

**A: A lot at the default values — check before trusting them.**

`--min-score` zeroes small values of `X`, and `--min-peak-score` drops rows
with no large value. In the use case the raw DeepLIFT / DeepSHAP scores are
small (profile-head std ≈ 0.003). At the defaults (`min_score = 0.01`,
`min_peak_score = 0.05`), on the use-case test set (14 cCREs × 2 heads):

| | value |
|---|---|
| matrices (cCRE, head) completed | **18 of 28** |
| matrices skipped (every row below `min_peak_score`) | **10 — all the profile head** |
| rows (experiments) kept | **349 of 4049 (8.6%)** |
| entries zeroed by `min_score` | median **43%** of what remained |

Only 4 of 14 profile heads survive; every counts head does. The 10 skipped
profile heads peak at 0.019–0.048 — all just under the 0.05 cut — and are
listed in `skipped.csv` with those peaks. Extremes: one profile head keeps 2 of
84 rows and collapses to `M` = 1 with a single membership.

`R²` rises from 0.625 (thresholds off) to **0.884**, but that is mechanical:
masking strips the diffuse noise floor, leaving sparse peaky tracks that a few
archetypes reconstruct easily. It is an easier problem, not a better fit to the
same one.

Order of operations matters and is fixed: 4→8 encode (use case), **exclude**
low-peak rows, **mask** sub-threshold values, *then* row-scale. Exclusion is
decided on unmasked peaks, so the two knobs are independent whenever
`min_score ≤ min_peak_score`. Pass `0` to disable either.

## Q: Which membership rule should I use?

**A: `subsets`, the default. It chooses each row's membership the way `M` is
chosen.**

**Theory.**
- **`subsets`.**
  - For every set `S` of basis vectors, re-fit the row's weights using only
    `S`.
  - The membership minimises `loss_i(S) + α‖x_i‖²·|S|`, with the run's `α`.
  - So a basis vector is in a row's membership only if it explains more than
    `α` of that row, and `B0+B1` means "needs both", in any proportion.
- **`uniform` / `weights`.** Snap to the nearest uniform mixture (`B0+B1` =
  50/50), measured on reconstructions or on weights. With two basis vectors,
  the cut between `B0` and `B0+B1` sits at a weight of 0.75. That is a
  midpoint between references, not a statement about what the row needs.
- **Any rule that labels each row alone has a cut somewhere.** Two
  near-identical rows either side of it get different labels.
  `--membership-cleanup` works across rows instead:
  - `kmeans` moves rows to their nearest cluster centroid, starting
    from the subset memberships;
  - `merge` joins clusters whose centroids have cosine > `--min-similarity`.

**Evidence.** The 349 rows of the use-case test set; a pair is
"near-identical" when its data cosine is ≥ 0.9.

| `α` | rule | near-identical pairs split | labels changed vs `uniform` |
|---|---|---|---|
| 0.1 | `uniform` | 0% | — |
| 0.1 | `subsets` | 0% | 7 |
| 0.016 | `uniform` | 3% | — |
| 0.016 | `subsets` | 3% | 40 |

- **k-means** changed at most 10 labels and converged in under 2 iterations
  on average (at most 8). The subset memberships already sit almost where it
  would put them.
- **merge at 0.9** removed the remaining 3% at `α = 0.016` and changed 18
  labels. At 0.8 it relabelled 85 of 349.
- **`membership_agreement`** in `summary.csv` is the fraction of rows on which
  `uniform` and `weights` agree. It is ~1.00 at `M` = 2–3 and ~0.38
  at `M` = 7–8, where many references crowd together.

---

## Q: How are the basis vectors labelled, and how far can a label be trusted?

**A: By MotifCompendium similarity to a reference motif set. Trust a label as
far as its score clears a shuffled null; on this data that needs the basis
projected onto the sequence.**

This concerns the use case: each basis vector is a pattern of DeepLIFT /
DeepSHAP scores over a cCRE's positions, and the labels are known TF motifs.

**Theory.** Each basis vector `b` (folded to signed `L × 4`) is put into a
MotifCompendium as a "motif". Its label is the reference motif `r` that
maximises MotifCompendium's similarity

$$s(b, r) = \max_{h,\ \pm}\ \frac{\langle \phi(b),\ \phi(r)_{h,\pm} \rangle}{\lVert \phi(b) \rVert\, \lVert \phi(r) \rVert},$$

where `φ` is IC scaling plus the 8-channel sign split. `h` ranges over all
`2L − 1` shifts and `±` is the strand. Two properties follow:

- **Dilution.** A reference motif is 10–30 bp long, but `b` spans the whole
  core (157–339 bp). If `b` is a perfect copy of `r` at one site and the site
  carries a fraction `f` of `‖φ(b)‖²`, then `s ≈ √f`. A site with half the
  energy scores ≈ 0.71 against its own motif.
- **Selection from many.** The label is a maximum over `K` motifs ×
  `2(2L − 1)` placements, i.e. ~10⁶ comparisons for `K ≈ 1000` and
  `L ≈ 300`. Even an unrelated pattern finds some high-scoring placement, so
  a raw score means little without a null.

**Which form of the basis to match.** Hypothetical attributions score every
base at every position. The *actual* contribution of a position is the score of
the base the cCRE actually has. Annotation always matches each basis vector
projected onto its cCRE's reference sequence (`b ⊙ onehot(seq)`): the
`contrib_scores`-style CWM that TF-MoDISco motifs, and so most MotifCompendium
references, are built from. The one-hot comes from the FASTA for
`--hypothetical-shap` input, at the files' `chrom` / `core_start` /
`core_end`. For `--projected-shap` input it is read off the scores, and a
basis fitted on projected scores is already projected.

**Experiment.** The test is whether a match reflects base identity or only
where the importance sits. The null therefore keeps each basis vector's
per-position importance profile and destroys base identity: A/C/G/T are
permuted independently at every position (5 draws per vector). IC scaling is
invariant to this permutation. Setup: all 47 basis vectors of the 18
use-case test matrices, matched against two references:

| basis matched | reference | real median | shuffled median | real > its own null max | real / null ≥ 0.7 | real / null ≥ 0.8 | real / null ≥ 0.85 |
|---|---|---|---|---|---|---|---|
| hypothetical | ENCODE TF-BPNet (1677) | 0.60 | 0.54 | 70% | 19% / 6% | 0% / 0% | 0% / 0% |
| hypothetical | MC-Database-Human (926) | 0.60 | 0.56 | 62% | 19% / 4% | 2% / 0% | 0% / 0% |
| **projected** | ENCODE TF-BPNet | **0.80** | 0.68 | **83%** | **72% / 39%** | 51% / 11% | 34% / 3% |
| **projected** | MC-Database-Human | **0.78** | 0.68 | 74% | **60% / 37%** | 43% / 9% | 28% / 4% |

Matching the hypothetical basis barely beats shuffling. Its labels were
26–49% long zinc-finger motifs (ZNF / ZSCAN / ZBED / THAP), against 6% after
projection. Matching the projected basis separates real from
shuffled, and its top labels are canonical TF motifs on which the two
independent references agree: GATA, HNF4, TFAP2, FOS-JUN, EGR, HNF1, NFI, RFX,
bHLH. Hence annotation always uses the projected basis; there is no option to
match the hypothetical one.

**Using the score.**

- The default `--annotate-min-score 0.7` is below MotifCompendium's own 0.8.
  It lets a basis vector with two equal sites (first match ≈ 0.71, below)
  get its first label.
- The cost is specificity. On the projected test-set basis, 0.7 labels about
  two thirds of the basis vectors, but ~38% of shuffled ones pass too, so a
  score between 0.7 and 0.8 is weak evidence on its own.
- Use 0.8 for a ~10% shuffled pass rate (about half the basis vectors
  labelled), or 0.85 for ~3% (about a third).
- Every match's score, shift and strand is in `<ccre>.basis_annotation.csv`.
- A basis vector that carries several sites can get one label per site.
  MotifCompendium subtracts each match and matches the residual, for up to
  `--annotate-max-submotifs` rounds (default 3; `-1` = until no match is
  left). The labels are joined by `&`.
- Every round needs the same threshold, and the first is scored on the whole
  vector. With `k` equal sites, any one reference explains a cosine of
  $1/\sqrt{k}$ of it: $0.71$ for two sites, just above the default 0.7. At
  0.8 such a vector is left unlabelled before composite matching starts.
- On the test set at 0.7, 28 of 47 basis vectors got a label and 3 got a
  second one, two of them a repeated ETS site. At 0.8 none got a second label
  (20 got one).

---

## Q: Does zero-padding matrices to a common N and D change the fit?

**A: No — not the objective, not any step's solution, not any decision. The
only effect is rounding: BLAS sums padded arrays in a different order.**

Batching stacks `R` matrices of different shapes into one `(R, N_max, D_max)`
array (in the use case `D = 8·L`, so `D_max = 8·L_max`). The two kinds of
padding behave differently, and only one needs care.

**Padded columns are exact by themselves.** For a padded column
`j`, `x_j = 0`, so its term of the objective is `‖0 − A b_j‖²`.

- Both B-steps return `b_j = 0` for a zero column:
  - NNLS: the gradient there is `AᵀA b_j`, which is zero from a zero start;
  - least squares: `AᵀA b_j = Aᵀx_j = 0`.
- So the padded columns of `B` stay exactly zero. They add nothing to
  `‖X − AB‖²`, to `XBᵀ` or to `BBᵀ`.
- `‖X‖²` is unchanged, so the penalty `α‖X‖²M` is unchanged too.

That holds as long as `B` *starts* at zero there. So every initialisation
(FurthestSum, k-means, SVD, the warm start) runs on the *unpadded* matrix and
is then padded. This also keeps each matrix's random draws identical to
fitting it alone.

**Padded rows would not be harmless if left alone.** A zero row
with simplex weights still costs `‖0 − a B‖² > 0`, so the B-step would shrink
the basis to fit it. Instead, a padded row is held at `a_i = 0` (off the
simplex) by a mask applied after every projection. Then it contributes nothing
to `AᵀA`, `AᵀX`, `XBᵀ` or the error, and each matrix's problem is exactly its
unpadded one.

**Everything else is per matrix**, so it is unaffected:

- preprocessing runs before padding (in particular `--row-scaling global_rms`,
  whose mean would otherwise include the zeros);
- `‖X‖²`, the convergence tests, dead-component respawn (which picks among real
  rows only) and the choice among restarts;
- bi-CV's column folds are drawn per matrix.

**Evidence.** Each of the 18 use-case test matrices was fitted alone and inside
one padded batch, and the GPU (float64) was compared against the CPU:

| comparison | same M | same iterations at every M | max error difference, relative to the error scale |
|---|---|---|---|
| batch vs alone (CPU) | 18/18 | 18/18 | 7.9e-13 |
| GPU float64 vs CPU | 18/18 | 18/18 | 4.9e-12 |

A zero-column test asserts that the padded columns of `B` are exactly 0.0, and
a padded-row test asserts that masked weights are exactly 0.0.

---

## Q: When many matrices are fitted together, is there one combined loss?

**A: No. There is one loss per (matrix, restart), an array of shape `(R, S)`,
and every decision the optimiser makes is taken per element. Batching shares
the arithmetic, not the optimisation.**

**Theory.** The `R` matrices `X_1, …, X_R` share no variables. A summed loss
`Σ_r ‖X_r − A_r B_r‖²` would therefore have the same minimisers, and its
gradient in matrix `r`'s variables is matrix `r`'s own gradient. What differs
is the optimiser's *scalar* decisions, which a summed loss would make once for
the whole batch:

- **Step size.** FISTA's step is `1/λ_max` of the Gram matrix. With one shared
  step it must come from the steepest matrix, so every other matrix takes
  needlessly small steps.
- **Stopping.** The test is a relative improvement. On the total it is
  dominated by the matrices with the largest `‖X‖²`. Take `‖X‖²` = 1 and 100
  and a tolerance of 1e-8 on the total (≈ 101): the small matrix could stop
  while still improving by 1e-7 of its own scale per iteration.
- **Momentum.** An increase in any matrix's loss would reset everyone's.
- **Model selection.** Choosing `M` needs each matrix's own error curve
  anyway.

With shared decisions, a matrix's fit would depend on which other matrices
happened to share its batch. So each (matrix, restart) keeps all of its own:

- step sizes, momentum and adaptive restarts;
- best-iterate guard;
- convergence test `(prev − err)/‖X_r‖² < tol`;
- respawn;
- choice of restart and of `M`.

Finished elements are frozen (masked on the CPU; on the GPU each element's
thread block simply stops).

**Evidence.** Each of the 18 use-case test matrices, fitted inside one padded
batch, takes the same number of iterations at every `M` as when fitted alone. It selects the
same `M`, with errors equal to within 7.9e-13 of the error scale; the GPU
reproduces this too.
