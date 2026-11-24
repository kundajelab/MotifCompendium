# The factorization algorithm, in detail

This document describes exactly what the solver does. [ss-NMF](index.md) covers
what the model is for; [the design questions](qna.md) cover why particular choices
were made.

## 1. Problem

Let `X ∈ R^{N × D}` be a non-negative matrix: `N` rows (samples) and `D`
columns (features). In the use case, one matrix is one cCRE (and head): its
rows are experiments and its columns the 8-channel DeepLIFT/DeepSHAP scores at
`L` positions, `D = 8L` (§2). Solve

$$
\min_{M,\,A,\,B}\ \lVert X-AB\rVert_F^2 \;+\; \alpha\lVert X\rVert_F^2\,M
\qquad\text{s.t.}\qquad
A_{ik}\ge 0,\quad \sum_{k=1}^{M}A_{ik}=1,\quad B_{kj}\ge 0
$$

with `A ∈ R^{N × M}` (weights, rows on the probability simplex `Δ_M`) and
`B ∈ R^{M × D}` (basis, non-negative).

Many matrices `X₁, …, X_R` are independent instances of this problem. §12
describes how they are solved together without being coupled.

Two facts shape everything below:

* **The penalty is constant in `A` and `B` for fixed `M`.** So the continuous
  problem being solved at each `M` is pure constrained least squares; the
  penalty only decides *which* `M` wins.
* **The continuous problem is biconvex, not convex.** `f(A,B) = ‖X − AB‖²` is
  convex in `A` for fixed `B` and convex in `B` for fixed `A`, but not jointly.
  Each block subproblem is a convex QP; the pair is not.

## 2. Preprocessing (`pipeline.prepare_matrix`)

The pipeline builds `X` from the use-case scores. Step 1 is specific to signed
`(4, L)` scores; steps 2–4 apply to any `X`. Fixed order — each step depends on
the previous one:

| # | step | detail |
|---|---|---|
| 1 | **4 → 8 channel re-encode** | `(A,C,G,T)` → `(A+,A−,C+,C−,G−,G+,T−,T+)`; each signed value goes to its sign's channel, the other is 0. Lossless, L2-preserving, and makes `X ≥ 0`. |
| 2 | **exclude low-peak rows** | drop row `i` if `max_j X_ij < min_peak_score`. Decided on *unmasked* values. |
| 3 | **mask noise** | `X_ij < min_score → 0`. Strictly below, so a value exactly at the threshold survives. |
| 4 | **row scaling** | `X_i ← X_i / s_i`, `s_i = ‖X_i‖₂` by default. `s` is stored, so every step is invertible. |

Steps 2–3 act on raw, pre-normalisation values. Because step 1 is
L2-preserving, `s_i` is the same number in either encoding.

In the use case, input given as **projected** SHAP (`--projected-shap`) is
checked first: if more than 0.1% of (experiment, position) cells score more
than one base, it is rejected as hypothetical. The fit itself is the same for both kinds of input;
they differ only in how annotation obtains the projection (§8).

If step 2 removes every row, the matrix (in the use case, a cCRE and head)
raises `AllExperimentsExcluded`, and the batch records it in `skipped.csv`
instead of failing.

## 3. Three nested levels

```
for M in 1..max_components:                         # level 1: discrete sweep
    for restart in 1..n_restarts:                   # level 2: BCD, multi-start
        B ← init(X, M)
        repeat until converged:
            A ← argmin_{A ∈ Δ}  ‖X − AB‖²           # level 3: FISTA (A-step)
            B ← argmin_{B ≥ 0}  ‖X − AB‖²           # level 3: FISTA (B-step)
            respawn dead components (first half only)
    keep the restart with the lowest ‖X − AB‖²     # ties: the first restart
select M minimising  ‖X − AB‖² + α‖X‖²M
while two basis vectors have cosine ≥ min_similarity:
    M ← M − 1                                       # the sweep's own solution
memberships: per row, argmin_S loss_S + α‖x‖²|S|        (§8)
```

### Level 1 — the discrete sweep over `M`

`M` is an integer and the candidate set is small, so it is handled by
**exhaustive enumeration**, not optimization: fit every `M ∈ {1,…,max_components}`
(capped at `N`), then take `argmin_M (error(M) + α‖X‖²M)`, ties going to the
smaller `M`.

**Warm start.** The fit at `M` is additionally seeded with the winning basis at
`M − 1` plus one new row placed on the worst-reconstructed example
(`argmax_i ‖x_i − a_i B‖²`). The better of {warm start, fresh inits} is kept,
so warm starting can only help.

**Free re-scoring.** Since the penalty only shifts the curve by `α‖X‖²M`, one
sweep can be re-scored for any other `α` with no refitting — that is what
`*.alpha_path.csv` and `alpha_interval` use.

**Stepping down past look-alike basis vectors** (`min_similarity = τ`,
default 0.95; `none` turns it off). After the `α` choice, while `max_{j<k} cos(b_j, b_k) ≥ τ`, `M`
steps down to the sweep's `M − 1` solution, until every pair is below `τ`.
- **Why the sweep's `M − 1` solution.** It is the optimal fit with one fewer
  basis vector, so nothing is refitted. Merging the similar pair and
  re-optimising converges to it too: the same `M` in 71 of 72 (run, `τ`) cases
  on the test set.
- **Not a constraint inside the fit.** Capping the cosine inside every fit, and
  letting `α` choose `M`, agrees with this rule only when meeting the cap is
  expensive.
  - The cap is met by exaggerating the differences between the vectors, and
    `α` only sees the fit.
  - On the use-case test set at `α = 0.016`, the cap bound in 9 of 18
    matrices. In 5, it cost 4–17% of
    `‖X‖²`, so `α` stepped down to an already-separated solution, the one this
    rule picks.
  - In the other 4, `α` kept basis vectors bent 9–43% to meet the cap. Two of
    these cost only 0.1–0.2% of `‖X‖²`.
- **Space.** Plain cosine on the basis vectors (in the use case, the
  8-channel basis), without shifting. In the use case, the same motif at a
  different position is a different site and does not count as similar.

### Level 2 — block coordinate descent at fixed `M`

**Initialization** (`init_basis`), all placing `B` on or near data points so the
starting hull is sensible:

| `init` | rule |
|---|---|
| `furthest_sum` (default) | FurthestSum seeding (Mørup & Hansen): start from the point furthest from a random row, then repeatedly add the row maximising the summed distance to those already chosen |
| `kmeans` | k-means centroids |
| `random_rows` | random distinct rows, jittered by `1e-3 · ‖row‖` |
| `svd` | column mean plus scaled leading right singular vectors |

With `nonneg_basis` the initial `B` is clipped at 0.

**Alternation.** Each iteration recomputes `G = BBᵀ` (M×M) and `R = XBᵀ`
(N×M), runs the A-step, then the B-step, then evaluates the error.

**Monotonicity.** The A-step returns its best-seen iterate and is accepted only
if the objective did not increase; the B-step is a descent method on the same
objective. So the outer sequence is non-increasing apart from deliberate
respawns, and the best `(A, B)` seen is tracked separately and returned.

**Dead-component respawn.** During the first half of the iterations, any basis
vector whose total weight `Σ_i A_ik ≤ 10⁻⁸·N` is moved onto the
worst-reconstructed example (`B_k ← x_i`, `A_i ← e_k`). This deliberately
raises the objective, so the convergence test is reset for that iteration; the
best-snapshot bookkeeping means it can never make the returned fit worse. It
exists because a collapsed component otherwise wastes capacity for the rest of
the fit.

**Convergence.** Stop when the relative improvement `(prev − err)/‖X‖²` falls
below `tol` (1e-8), or at `max_iter` (300).

**Restarts.** `n_restarts` independent initializations (3 in the pipeline),
seeded deterministically as `random_state + 7919·restart`; the lowest final
error wins. This is the only defence against the non-convexity.

Restarts whose errors lie within `10⁻¹²·‖X‖²` of the best count as tied, and
the first of them wins. Restarts often reach the same optimum with the basis
vectors in a different order, and their errors then differ only in the last
bits. The tie rule keeps the choice, and hence the order `B0, B1, …`,
independent of summation order: CPU vs GPU, a matrix alone vs in a batch.

### Level 3 — the two block solvers

#### A-step: `min_A ‖X − AB‖²` s.t. rows of `A ∈ Δ_M`

`N` independent simplex-constrained least-squares problems, solved **jointly as
one matrix iteration** by projected-gradient FISTA with adaptive restart
(`batched.a_step`; `solve_weights` is its single-problem wrapper).

* objective in `A` only: `‖X‖² − 2⟨A, R⟩ + ⟨AG, A⟩`, with `G = BBᵀ`, `R = XBᵀ`
* gradient: `∇ = AG − R`
* step size: `1/λ_max(G)`, the **exact Lipschitz constant**, from an `M×M`
  symmetric eigendecomposition. No line search, no learning rate.
* momentum: standard Nesterov sequence `t ← (1 + √(1+4t²))/2`, with **adaptive
  restart** — if a momentum step increases the objective, it is discarded, a
  plain projected-gradient step is taken instead, and `t` resets to 1
* projection: **exact** Euclidean projection onto the simplex

The projection (`simplex.project_to_simplex`) is the sort-based algorithm of
Duchi et al. (2008): sort each row descending to `u`, form the cumulative sums
`c_j = Σ_{l≤j} u_l − 1`, take `ρ = max{ j : u_j − c_j/j > 0 }`, set
`θ = c_ρ/ρ`, and return `max(v − θ, 0)`. Closed form, `O(M log M)` per row,
vectorised over rows. Because the projection is exact, this is genuine
projected gradient rather than a softmax reparametrisation — the weights can sit
exactly on a face of the simplex (true zeros), which is what makes the
membership labels meaningful.

`M = 1` is short-circuited: the only feasible `A` is all ones.

#### B-step: `min_B ‖X − AB‖²` s.t. `B ≥ 0`

Non-negative least squares (`batched.b_step_nonneg`; `solve_basis_nonneg` is
its single-problem wrapper). It separates by column into `D` copies of the same
tiny non-negative QP

```
min_{b ≥ 0}  bᵀ G b − 2 cᵀ b,     G = AᵀA (M×M),   c = (AᵀX)_j
```

all solved at once as one `M×D` matrix iteration, again projected-gradient
FISTA with adaptive restart; the projection is a clamp at zero. Warm-started
from the previous `B` (or from `lstsq` clipped at 0 on the first call). The
objective differs from `‖X − AB‖²` by the constant `‖X‖²`, so monotone progress
here is monotone progress on the real objective.

Verified against exact per-column `scipy.optimize.nnls`: agreement to
**1.4e-7** with an identical objective value.

**Unconstrained fallback** (`--signed-basis`, for genuinely signed inputs): the
closed form `B = pinv(A)X`, computed as the minimum-norm solution of the `M×M`
normal equations `(AᵀA)B = AᵀX`. A rank-deficient `A` (an unused component)
therefore yields the least-norm answer instead of blowing up.
- Inside the fit (`batched.b_step_lstsq`) the pseudo-inverse comes from a
  batched symmetric eigendecomposition of `AᵀA`. Eigenvalues below
  `M·ε·λ_max` count as zero, the cut-off `lstsq(rcond=None)` uses.
- The public `solve_basis` keeps `lstsq` for one problem.

This is the **only** closed-form matrix solve in the fitting loop, and it is
off by default.

## 4. Evaluating the objective cheaply

Three expressions for the same quantity, used in different places:

| expression | cost | used |
|---|---|---|
| `‖X‖² − 2⟨A,R⟩ + ⟨AG,A⟩` | `O(NM²)` | inside the A-step, where `R` and `G` are already formed |
| `‖X‖² − ⟨B, AᵀX⟩` | `O(MD)` | outer loop when `B` is the **unconstrained** optimum, where `Aᵀ(X−AB) = 0` makes both cross terms collapse. **Not valid under NNLS**, so it is skipped when `nonneg_basis` is on |
| `‖X − AB‖²` literally | `O(NMD)` | once per fit, for the reported error |

The literal form is used for the final number because the other two subtract
nearly equal quantities and lose precision by cancellation once the error is
small relative to `‖X‖²`.

## 5. Complexity

Per BCD iteration, with `N` rows, `D` columns, `M` components:

| piece | cost |
|---|---|
| `R = XBᵀ`, `AᵀX` | `O(NMD)` — the only terms linear in `D·N` |
| `G = BBᵀ`, `AᵀA` | `O(M²·max(N,D))` |
| A-step inner iteration | `O(NM²)` + `O(NM log M)` for the projection |
| B-step inner iteration | `O(M²D)` |
| `λ_max` eigendecomposition | `O(M³)`, negligible |

`X` is only ever touched through `‖X‖²`, `XBᵀ` and `AᵀX`, so the whole solver is
**linear in `D`** — which is what makes the use case's `D = 8L ≈ 1200–2700`
unremarkable.

Measured on the use-case test set:
- 18 matrices (cCRE, head) survive the noise thresholds (10 of 28 are
  skipped).
- Their fits, with the full `M` sweep and 3 restarts, take 138 s in one CPU
  process.
- On one TITAN V they take 19 s in float64 and 7 s in float32 (§12).

## 6. Guarantees, and what is not guaranteed

**Guaranteed:**

* feasibility at every iterate — `A` exactly on the simplex (rows renormalised
  after projection to kill float drift), `B ≥ 0` by construction
* monotone non-increasing objective apart from deliberate respawns, with the
  best iterate retained, so the returned fit is the best seen
* convergence to a **stationary point** of the biconvex problem
* `A ≥ 0` and `B ≥ 0` ⟹ reconstruction `AB ≥ 0`, matching `X ≥ 0`
* determinism given `random_state`: randomness enters *only* through
  initialization and restarts. Both FISTA loops, the projections, the
  eigendecompositions and the pseudo-inverse are deterministic.
* independence of the batch: a matrix's fit does not depend on which other
  matrices are fitted alongside it, up to rounding (§12)

**Not guaranteed:**

* global optimality — the problem is non-convex jointly; this is why there are
  restarts, FurthestSum init and respawning
* a unique factorization. But note the scale gauge is *absent*: with rows of
  `A` pinned to the simplex, `A S⁻¹` leaves the feasible set, so `B` cannot be
  rescaled without changing the model. Basis magnitudes are identifiable
  parameters, not a convention (hence `basis_norms` in the output).
* monotonicity of the *error curve* in `M` beyond numerical slack — warm
  starting makes it hold in practice, and the tests allow tolerance

## 7. Not gradient-based *learning*

To be unambiguous: there is no SGD, no mini-batching, no learning-rate
schedule, no autodiff or backprop, and no tuned optimizer hyperparameters.
FISTA's momentum is the fixed Nesterov sequence; its step size is the exact
Lipschitz constant. The iteration counts and tolerances below are stopping
criteria, not tuning knobs.

## 8. Downstream of the factorization

**Membership assignment** (`membership_space = subsets`, the default). A
row's membership is a non-empty subset `S` of the basis vectors, chosen like
`M`:

    loss_i(S) = min_{a ∈ Δ_S} ‖x_i − a B_S‖²
    S_i = argmin_S  loss_i(S) + α‖x_i‖²·|S|        (ties → smaller |S|)

- **Meaning.** `loss_i(S)` is the squared distance from `x_i` to the face of
  the basis simplex spanned by `S`. For the full set it is the factorization's
  own loss for that row. A basis vector is in the membership only if it
  explains more than `α` of the row, as a basis vector is in the model only if
  it explains more than `α` of `‖X‖²`.
- **Solver.** Faces are solved in Gram form (only `XBᵀ` and `BBᵀ` are
  needed), batched over rows and over all faces of one size, by FISTA
  with exact simplex projection, started from the fitted weights.
- **Exact pruning.** Adding basis vectors never raises the loss, so every face
  scores at least `loss_i(all) + α‖x_i‖²·|S|`. Faces are solved smallest
  first. Once that bound reaches a row's best score so far, no larger face can
  win, because ties go to the smaller set, and the row stops.
  - The answer is identical to solving every face. Skipped faces have `NaN`
    distances; the assigned face always has one.
  - On the use-case test set 43% of faces were solved (3.3 s → 0.8 s).
  - On synthetic matrices where each row uses 1–3 basis vectors, the
    speed-up is 8× at `M = 8`, 91× at `M = 12` and 364× at `M = 14`
    (58 s → 0.16 s).
- **Clean-ups** (`membership_cleanup`, off by default). `kmeans`:
  nearest-centroid reassignment started from the memberships, as
  MotifCompendium's `k_centroids` with an initial clustering. Centroids are
  member means, similarity is cosine, a move needs a gain of at least
  `membership_kmeans_threshold`, and it stops on no change, a cycle, or no gain
  in the summed similarity, keeping the best iteration. `merge`: while two
  clusters' centroids have cosine `> min_similarity`, merge the most similar
  pair. `kmeans+merge`: both. Each resulting cluster is named by the subset
  rule applied to its centroid, and clusters with the same name are one
  membership.

**Nearest uniform mixture** (`membership_space = uniform`, measured in
reconstruction space, or `weights`).
The reference set is the uniform mixtures over every
non-empty subset of the basis — `2^M − 1` points, the barycentres of the
vertices, edges, faces, … of `Δ_M`. Each row is assigned to its nearest
reference, in one of two spaces:

* *weight space*: `‖a_i − r‖`
* *reconstruction space*: `‖x_i − rB‖`, expanded as
  `‖x_i‖² − 2(XBᵀ)_i·r + rᵀGr` so it costs `O(NM²)` and never materialises the
  `(2^M−1) × D` reference reconstructions

The two differ by the metric: reconstruction space measures weight distance in
the Gram metric induced by `BBᵀ` (plus a per-example constant), weight space
treats the basis as orthonormal.

**Basis annotation** (use case; `annotation.py`, optional). Each basis vector is folded
to signed 4 channels and **projected** onto its cCRE's reference sequence: at
every position only the reference base keeps its score, as in TF-MoDISco
`contrib_scores` CWMs.
- **Where the one-hot comes from.** For hypothetical input, from the FASTA at
  the input's `chrom` / `core_start` / `core_end`. For projected input, from
  the scores themselves: the one base per position that carries signal.
- **Matching.** The projected basis vectors become the motifs of a
  MotifCompendium object and are matched with MotifCompendium's per-round
  annotation (`MotifCompendium.analysis.annotation`): `annotate_from_pfm_file`
  (PFM / MEME reference) or `annotate_from_compendium` (TF-MoDISco HDF5 via
  `build_from_modisco`, or `.mc`).
- **Score.** MotifCompendium's similarity: the cosine between IC-scaled,
  sign-split motifs at the best shift and strand.
- **Threshold.** A label needs a score ≥ 0.7, below MotifCompendium's own
  0.8 (see the round-0 note below).
- **Several motifs per vector.** Up to `annotate_max_submotifs` rounds
  (default 3). Each round subtracts the matched reference component and
  matches the residual. Round `i`'s score is scaled by $\sqrt{i+1}$ and must
  pass the same threshold. A vector stops at its first round without a match,
  and its labels are joined by ` & `.
  - `-1` repeats until no vector matches (greedy, at most 50 rounds:
    `GREEDY_MAX_SUBMOTIFS`).
  - Round 0 is unscaled. A vector whose signal is split over `k` equal sites
    scores $1/\sqrt{k}$ against any one of them: $0.71$ for two, which clears
    0.7 but not 0.8.
- **Excluded vectors.** A vector that is zero after IC scaling has nothing to
  match: it is left unlabelled, and out of the basis MotifCompendium.

[The design questions](qna.md) have the shuffled-null evidence for projecting and
for the threshold.

**α selection.** `alpha_interval` inverts the penalty exactly: `M` minimises
the objective iff

```
max_{m>M} (err(M) − err(m))/(m − M)  ≤  α‖X‖²  ≤  min_{m<M} (err(m) − err(M))/(M − m)
```

non-empty exactly when `M` lies on the lower convex hull of the error curve.
`recommend_alpha` picks `M` by bi-cross-validation (holding out a block of
rows × columns; the held-out B-step uses the same non-negativity constraint as
the model) with the 1-SE rule, then reports that interval.

Details of the folds and fits:
- **Folds.** Rows and columns are split into folds. In the use case, a
  column fold keeps all 8 channels of a position together.
- **Batching.** For each `M`, the training blocks of all (row fold, column
  fold) pairs are fitted together as one padded batch (§12).
- **No held-out block.** An `M` where every row fold leaves at most `M`
  training rows is reported as NaN and not selected. A matrix where that holds
  for every `M` (e.g. 2 rows) is skipped.

## 9. Defaults

| parameter | default | meaning |
|---|---|---|
| `max_components` | 8 | largest `M` in the sweep |
| `alpha` | 0.05 | penalty per basis vector, as a fraction of `‖X‖²` |
| `min_similarity` | 0.95 | step `M` down until no two basis vectors have cosine above it; cluster-merge threshold |
| `membership_space` | `subsets` | per-row subset rule (`uniform` / `weights`: nearest uniform mixture, by reconstruction / weights) |
| `membership_cleanup` / `membership_kmeans_threshold` | `none` / 0 | optional `kmeans`, `merge`, `kmeans+merge` across rows |
| `n_restarts` | 3 | independent initializations per `M` |
| `init` | `furthest_sum` | basis initialization |
| `max_iter` / `tol` | 300 / 1e-8 | outer BCD budget and relative-improvement stop |
| `inner_max_iter` / `inner_tol` | 300 / 1e-10 | A-step FISTA budget |
| B-step `max_iter` / `tol` | 500 / 1e-11 | NNLS FISTA budget |
| `nonneg_basis` | `True` | constrain `B ≥ 0` |
| `reinit_unused` | `True` | respawn dead components |
| `warm_start` | `True` | seed `M` from `M−1` |
| `row_scaling` | `l2` | per-row normalisation |
| `min_score` / `min_peak_score` | 0.01 / 0.05 | noise floor and peak threshold |
| `random_state` | 0 | seeds initialization only |
| `device` / `dtype` | `cpu` / `float64` | where and in what precision batches run (§12) |
| float32 tolerance floors | `tol ≥ 1e-6`, inner `≥ 1e-7`, NNLS `≥ 1e-7` | what float32 can resolve; objective sums stay in float64 |
| `max_pad_ratio` | 1.25 (CPU) / 4 (GPU) | largest padded / real volume of a batch |
| `batch_size` | automatic | matrices per batch (on a GPU also capped by 60% of free memory) |
| `annotate_min_score` / `annotate_max_submotifs` | 0.7 / 3 | label threshold and rounds of composite matching (labels per basis vector) |

## 10. Correctness checks in the test suite

| component | checked against |
|---|---|
| simplex projection | a bisection reference implementation, and 5000 random simplex points (no point is closer) |
| A-step | `scipy.optimize` SLSQP, per row |
| B-step (NNLS) | `scipy.optimize.nnls`, per column |
| B-step (signed) | `numpy.linalg.lstsq` |
| objective shortcut | the literal residual norm |
| whole fit | exact recovery of a planted rank-`M` convex factorization, non-negative and signed |
| monotonicity | the tracked-best curve never rises |
| 4 ⇄ 8 channels | round-trip identity and L2 preservation |
| reference distances | brute force, in all three metrics |
| batched kernels | the same A-step / B-step called once per problem |
| padding | padded basis columns come out exactly 0.0, padded rows' weights exactly 0.0, and a zero-column-padded problem gives the same fit |
| batch vs alone | the same iteration counts and errors (to 1e-9) for each matrix of a padded batch |
| compaction | bit-identical results with and without dropping finished matrices |
| GPU (float64 / float32) | the CPU fit: same `M` and iteration counts / same `M` on a planted model |
| pipeline batching | one-at-a-time, `--n-jobs`, shards + `merge`, combined output and stacked input all give the same summaries |
| annotation (use case) | planted motifs in PFM / MEME / `.mc` / TF-MoDISco references; projection required |

## 11. Where this sits among named model classes

Writing the factorization in the convention used by the unmixing literature —
`Xᵀ ≈ WH` with `W = Bᵀ ∈ R^{D×M}` (patterns as columns) and `H = Aᵀ ∈ R^{M×N}`
(columns on the simplex) — this is **simplex-structured matrix factorization
(SSMF)**, specialised by the extra requirement `W ≥ 0` — SSMF ∩ NMF, which is
what the package is named for (**ss-NMF**, import name `MotifCompendium.analysis.factorization`).

| model class | weights | basis | this model |
|---|---|---|---|
| PCA / SVD | free | orthonormal | — |
| NMF (Frobenius) | `≥ 0` | `≥ 0` | shares the objective and the ALS solver |
| **SSMF** | `≥ 0`, **columns sum to 1** | **free** | **this, plus `B ≥ 0`** |
| SSMF ∩ NMF (hyperspectral "ANC + ASC" / fully-constrained unmixing) | simplex | `≥ 0` | **exactly this** |
| Archetypal analysis | simplex | `W = XC`, `C` columns on the simplex — basis inside the data hull | **not this** (see below) |
| Separable / near-separable NMF (SPA, XRAY) | simplex | basis *is* a subset of the data rows | not this |
| Topic models (LDA/PLSA) | simplex | simplex (word distributions), likelihood + EM | not this |

Two additions beyond textbook SSMF: the rank `M` is penalised and selected
rather than fixed, and the input is sign-split to 8 channels so that `X ≥ 0`.

### It is not archetypal analysis — measured

AA requires each basis vector to be a convex combination of data rows, so its
distance to the convex hull of the data is exactly 0. Solving
`min_{c ∈ Δ_N} ‖B_k − cᵀX‖` for every fitted basis vector (which is the A-step
with the data as dictionary) gives relative distances of **0.9 % – 10.5 %** of
`‖B_k‖` across runs — every basis vector sits strictly outside the data hull.
FurthestSum *initialization* is borrowed from the AA literature, but the model
class is not AA, and the fitted basis is demonstrably not interpolative.

### Identifiability

SSMF is **not identifiable in general**: unlike separable NMF, recovering the
true simplex requires conditions on how well the data fills it (the
"sufficiently scattered" family of conditions). The simplex constraint does
remove the *scale* gauge that NMF has — `A S⁻¹` leaves the simplex, so basis
magnitudes are identifiable parameters rather than a normalisation convention —
but that is a weaker statement than uniqueness of the factorization.

The standard remedy in the SSMF literature is a **minimum-volume regulariser**
on the basis (e.g. `+ δ·logdet(WᵀW + εI)`), which pulls the simplex tight
around the data and buys identifiability under much weaker conditions. That is
*not* implemented here; the solver is the plain alternating workhorse, not a
volume-minimising (MVES/SISAL/MVSA) or separability-based (SPA) variant. If
uniqueness of the recovered patterns matters for a downstream claim, adding
min-volume regularisation is the principled next step.

## 12. Many matrices at once: the batched solver (`batched.py`)

**Each matrix stays its own problem.** `R` matrices fitted together are `R`
independent instances of §1, and with `S` restarts each that is `R·S`
independent optimisations. The solver keeps **one objective per
(matrix, restart)**, an array of shape `(R, S)`:

$$
f_{r,s} = \lVert X_r - A_{rs}B_{rs}\rVert_F^2 ,
$$

There is no summed loss. Every decision §3 describes is taken per element, from
that element's own quantities:

- the step sizes `1/λ_max(BBᵀ)` and `1/λ_max(AᵀA)`;
- the FISTA momentum `t` and the adaptive restarts;
- the best-iterate guard;
- the convergence test `(prev − err)/‖X_r‖² < tol`;
- dead-component respawn.

Then each matrix picks its own best restart and its own `M`, from
`error_r(M) + α‖X_r‖²M`. A finished element is frozen while the others go on.
On the CPU that is a mask; on the GPU each element's block simply stops.

Why not minimise `Σ_r f_r` instead?
- **The math is the same.** The matrices share no variables, so the sum has the
  same minimisers, and its gradient in each matrix's variables is that
  matrix's own gradient.
- **The optimiser's scalar decisions would couple the matrices:**
  - one step size would have to come from the steepest matrix, so every other
    matrix would take needlessly small steps;
  - one convergence test on the total would be dominated by the matrices with
    the largest `‖X‖²`;
  - one momentum reset would follow any matrix's increase in loss.
- **Example.** With `‖X‖²` = 1 and 100 and a relative tolerance of 1e-8 on the
  total, the small matrix could stop while still improving by 1e-7 of its own
  scale per iteration. Its fit would then depend on which other matrices shared
  its batch.

**Layout.**
- `X (R, 1, N, D)` is shared by a matrix's `S` restarts.
- `A (R, S, N, M)` and `B (R, S, M, D)`, so `XBᵀ` and `AᵀX` are one batched
  product for all restarts.
- Every kernel takes leading batch axes. The single-matrix API
  (`SimplexFactorization`, `solve_weights`, `select_n_components`) is the same
  code with a batch of one, so there is one implementation.

**Padding to a common `(N, D)`** is exact (derivation in [the design questions](qna.md)):
- **Padded columns** of `B` stay exactly 0. Both B-steps map a zero data
  column to a zero basis column, and every initialisation, the warm start
  included, runs on the unpadded matrix.
- **Padded rows** are held at `A_i = 0` by a mask applied after every
  projection, so they contribute nothing to `AᵀA`, `AᵀX`, `XBᵀ` or the error.

Preprocessing, `‖X_r‖²`, the convergence tests and respawn (real rows only) all
stay per matrix.

**Lockstep `M` sweep.**
- At each `M`, the matrices whose candidate list contains `M` (at most their
  `N` rows) are fitted together, all restarts included.
- Each matrix's first restart is warm-started from its own `M − 1` winner.

**Compaction.** Every 10 outer iterations, once at most half of the working
matrices still have a running restart, the finished ones are dropped from the
working arrays, which shrinks the batch. Results are bit-identical with and
without compaction.

**Bucketing** (`plan_batches`). Matrices are sorted by `(N, D)` and grouped
while three conditions hold:
- the padded volume stays within `max_pad_ratio` of the real volume: 1.25 on
  the CPU, where padded arithmetic costs time, and 4 on a GPU, where
  per-batch overhead dominates;
- the batch has at most `batch_size` matrices;
- on a GPU, it fits in 60% of free memory (`region_bytes`).

Matrices are read and finished `--chunk-size` at a time.

**Backends** (`backend.py`):
- **NumPy.** On the CPU, batching shares work but not time: masked elements
  still compute. The CPU speed-up therefore comes from `--n-jobs` worker
  processes, one BLAS thread each.
- **CuPy** (`gpu_kernels.py`). Each inner solve is one launch, with **one
  thread block per element**:
  - the A-step: threads take the rows (gradient, step, exact simplex
    projection, row mask);
  - a shared-memory reduction gives the element's objective every iteration;
  - the block runs the momentum, adaptive restarts, best-iterate guard and
    convergence test itself, with no per-iteration launches or host
    synchronisation;
  - the NNLS B-step works the same way, with threads taking the columns.

  The outer loop stays in Python and costs a few launches per iteration.
  CuPy's CUB reductions are switched off: with CUDA 12.6 they fail to compile
  for some array shapes.
- **float32.** For GPUs with slow float64. The tolerances are raised to the
  floors in §9 and objective sums accumulate in float64.

**Agreement and cost** on the test set:
- **Batch vs alone (CPU)** and **GPU float64 vs CPU** both select the same `M`
  with identical iteration counts at every `M`, on all 18 runs.
- **Errors** agree within 7.9e-13 (batch vs alone) and 4.9e-12 (GPU vs CPU),
  relative to the error scale.
- **float32** selects the same `M` on all 18 runs, with errors within 0.5%.
- **Speed**, on shakti (one TITAN V; the CPU shared with other jobs):

  | workload | CPU, 1 process | CPU `--n-jobs 8` | GPU float64 | GPU float32 |
  |---|---|---|---|---|
  | 18 test runs, fit only | 138 s | — | 19 s | 7 s |
  | 18 test runs, `fit` with annotation and plots | 271 s | 89 s | 171 s | — |
  | 256 synthetic matrices (test-set shapes) | 29 s/matrix | — | 0.62 s/matrix | 0.16 s/matrix |
  | 1024 synthetic matrices | — | — | 0.37 s/matrix | — |

  Every backend selected the same `M` as the CPU on every matrix compared:
  18/18 test runs and 32 synthetic matrices. `|ΔR²|` was ≤ 4.4e-16 in float64
  and ≤ 2.5e-5 in float32. On the CPU, batching alone gives no speed-up, so
  use `--n-jobs`. These timings predate the subset memberships (§8).

**Batched downstream steps.**
- **Bi-CV** fits all fold blocks of one `M` in one padded batch.
- **Annotation** (use case; `annotate_many`) labels the basis vectors of a chunk in as
  few MotifCompendium calls as give the result of labelling each cCRE
  alone:
  - with one round (`annotate_max_submotifs 1`), one call for the chunk. The
    motifs are zero-padded to the longest cCRE, which leaves the first match
    unchanged: MotifCompendium compares each motif with the reference at
    every shift, and the extra shifts only overlap zeros;
  - with composite matching, one call per cCRE length. A later round
    subtracts the match by least squares over the motif's length, and a
    reference overhanging the cCRE's end is cut there. Padding moves that
    end, leaves part of the match behind, and can add a spurious label;
  - each call goes through a label-only compendium, which skips the pairwise
    similarity among the basis vectors;
  - it uses MotifCompendium's GPU path when `--device cuda`.
- **Memberships** stay per matrix on the CPU. The nearest-uniform-mixture
  rules cost `O(NM²)`. The subset rule solves small simplex fits in Gram form,
  so its cost does not depend on `D`, and skips the faces that cannot win (§8).
  - Its solver also runs on CuPy arrays. On one TITAN V, with pruning, the
    GPU was slower up to `N = 100` rows (0.13 s vs 0.01 s for a
    test-set-sized matrix, 0.36 s vs 0.16 s at `M = 14`).
  - It was faster only at `N = 1000` with `M ≥ 12`, by about 1 s per matrix
    (1.44 s → 0.42 s at `M = 14`). So the pipeline does not use it.

## 13. Module map

| file | contents |
|---|---|
| `src/MotifCompendium/analysis/factorization/channels.py` | 4 ⇄ 8 channel sign-split conversion |
| `src/MotifCompendium/analysis/factorization/simplex.py` | Euclidean simplex projection; subset enumeration |
| `src/MotifCompendium/analysis/factorization/factorization.py` | `SimplexFactorization`; A-step (FISTA), B-step (NNLS), initialisations (thin wrappers over `batched.py`) |
| `src/MotifCompendium/analysis/factorization/batched.py` | the solver, batched: kernels with leading batch axes, padding, lockstep `M` sweep, compaction, bucketing |
| `src/MotifCompendium/analysis/factorization/backend.py` | NumPy / CuPy backend, devices, dtypes |
| `src/MotifCompendium/analysis/factorization/gpu_kernels.py` | CUDA kernels: one thread block per element runs each inner FISTA solve |
| `src/MotifCompendium/analysis/factorization/model_selection.py` | `M` sweep, `error + α‖X‖²M` selection, the similarity step-down, `α` path |
| `src/MotifCompendium/analysis/factorization/alpha_selection.py` | bi-cross-validation, 1-SE rule, exact `α` intervals |
| `src/MotifCompendium/analysis/factorization/membership.py` | subset memberships, k-means / merge clean-ups, nearest uniform mixtures, cluster tables |
| `src/MotifCompendium/analysis/factorization/annotation.py` | basis → MotifCompendium; reference loading (PFM / MEME / TF-MoDISco / `.mc`); label assignment |
| `src/MotifCompendium/analysis/factorization/naming.py` | display names: `B0 (CTCF)`, `C3 (CTCF+GATA) = B0 (CTCF) + B1 (GATA)` |
| `src/MotifCompendium/analysis/factorization/io.py` | HDF5 reading/writing (per-cCRE and stacked inputs, combined results), row scaling |
| `src/MotifCompendium/analysis/factorization/pipeline.py` | preprocessing, `run_one`, `run_many`, serialisation |
| `src/MotifCompendium/analysis/factorization/genome.py` | `.fai`-indexed FASTA reader; alignment self-check |
| `src/MotifCompendium/analysis/factorization/dynseq.py` | DynSeq tracks coloured by membership |
| `src/MotifCompendium/analysis/factorization/plots.py` | diagnostic figures |
| `src/MotifCompendium/analysis/factorization/cli.py` | `run \| inspect \| annotate \| dynseq \| alpha \| stack \| merge` |

