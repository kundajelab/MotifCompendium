"""The batched solver: kernels, padding, batch-vs-alone parity, pipeline batching.

The GPU tests run only when CuPy and a GPU are available.
"""

import csv
import json
import os

import h5py
import numpy as np
import pytest

from conftest import make_planted
from MotifCompendium.analysis.factorization.backend import effective_tolerances, get_backend
from MotifCompendium.analysis.factorization.batched import (
    a_step,
    b_step_nonneg,
    fit_batch,
    fit_problems,
    plan_batches,
    sweep_many,
)
from MotifCompendium.analysis.factorization.factorization import SimplexFactorization, solve_basis_nonneg, solve_weights
from MotifCompendium.analysis.factorization.model_selection import select_many, select_n_components, sweep_components


def _problems(seed=0):
    rg = np.random.default_rng(seed)
    out = []
    for N, D, M in [(30, 40, 3), (12, 56, 2), (45, 24, 4), (5, 40, 2)]:
        X, _, _ = make_planted(N=N, M=M, D=D, seed=int(rg.integers(1000)))
        out.append(np.abs(X) + 0.01 * np.abs(rg.standard_normal(X.shape)))
    return out


def _gpu():
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < 1:
            return None
    except Exception:
        return None
    return get_backend("cuda:0")


# --------------------------------------------------------------------------- #
# kernels
# --------------------------------------------------------------------------- #
def test_a_step_batched_equals_per_element(rng):
    Xs = [rng.standard_normal((20, 30)) for _ in range(3)]
    Bs = [rng.standard_normal((4, 30)) for _ in range(3)]
    singles = [solve_weights(X, B, max_iter=300, tol=1e-10)[0] for X, B in zip(Xs, Bs)]
    Rm = np.stack([X @ B.T for X, B in zip(Xs, Bs)])
    G = np.stack([B @ B.T for B in Bs])
    sq = np.asarray([float(np.dot(X.ravel(), X.ravel())) for X in Xs])
    A, _, n_iter, conv = a_step(Rm, G, sq, None, max_iter=300, tol=1e-10)
    assert A.shape == (3, 20, 4) and n_iter.shape == (3,)
    for a, s in zip(A, singles):
        np.testing.assert_allclose(a, s, atol=1e-12)


def test_b_step_batched_equals_per_element(rng):
    As = [rng.dirichlet(np.ones(3), size=25) for _ in range(2)]
    Xs = [np.abs(rng.standard_normal((25, 40))) for _ in range(2)]
    singles = [solve_basis_nonneg(A, X) for A, X in zip(As, Xs)]
    B = b_step_nonneg(np.stack(As), np.stack(Xs))
    for b, s in zip(B, singles):
        np.testing.assert_allclose(b, s, atol=1e-12)


# --------------------------------------------------------------------------- #
# padding is exact
# --------------------------------------------------------------------------- #
def test_zero_columns_stay_zero_and_change_nothing():
    X = _problems()[0]
    pad = np.hstack([X, np.zeros((X.shape[0], 17))])
    (a,) = fit_problems([X], 3, n_restarts=2, random_state=0)
    (b,) = fit_problems([pad], 3, n_restarts=2, random_state=0)
    assert np.all(b.components[:, X.shape[1]:] == 0.0)          # exactly zero
    np.testing.assert_allclose(b.components[:, : X.shape[1]], a.components, atol=1e-9)
    np.testing.assert_allclose(b.weights, a.weights, atol=1e-9)
    assert b.error == pytest.approx(a.error, rel=1e-10)
    assert b.n_iter == a.n_iter


def test_padded_rows_stay_off_the_simplex():
    Xs = _problems()
    p = __import__("MotifCompendium.analysis.factorization.batched", fromlist=["_pad"])._pad(Xs, get_backend())
    B0 = np.zeros((len(Xs), 1, 2, p.X.shape[2]))
    for r, X in enumerate(Xs):
        B0[r, 0, :, : X.shape[1]] = X[:2]
    out = fit_batch(p.X, B0, sq=p.sq, rowmask=p.rowmask, n_valid=p.n_valid, max_iter=20)
    for r, X in enumerate(Xs):
        A = out["A"][r, 0]
        assert np.all(A[X.shape[0]:] == 0.0)
        np.testing.assert_allclose(A[: X.shape[0]].sum(axis=1), 1.0, atol=1e-12)


def test_problem_alone_equals_problem_in_a_padded_batch():
    Xs = _problems()
    batched = fit_problems(Xs, 3, n_restarts=2, random_state=1)
    for X, b in zip(Xs, batched):
        (alone,) = fit_problems([X], 3, n_restarts=2, random_state=1)
        assert b.n_iter == alone.n_iter
        assert b.error == pytest.approx(alone.error, rel=1e-9, abs=1e-12)
        np.testing.assert_allclose(b.components, alone.components, atol=1e-7)


def test_sweep_many_equals_sweep_components():
    Xs = _problems()
    kw = dict(n_restarts=2, random_state=0)
    many = sweep_many(Xs, [range(1, 4)] * len(Xs), **kw)
    for X, ent in zip(Xs, many):
        alone = sweep_components(X, range(1, 4), **kw)
        assert [e.n_components for e in ent] == [1, 2, 3]
        assert [e.n_iter for e in ent] == [e.n_iter for e in alone]
        np.testing.assert_allclose([e.error for e in ent], [e.error for e in alone],
                                   rtol=1e-9, atol=1e-12)


def test_compaction_does_not_change_results():
    Xs = _problems()
    p = __import__("MotifCompendium.analysis.factorization.batched", fromlist=["_pad"])._pad(Xs, get_backend())
    rg = np.random.default_rng(3)
    B0 = np.zeros((len(Xs), 2, 3, p.X.shape[2]))
    for r, X in enumerate(Xs):
        for s in range(2):
            B0[r, s, :, : X.shape[1]] = X[rg.choice(X.shape[0], 3)]
    kw = dict(sq=p.sq, rowmask=p.rowmask, n_valid=p.n_valid)
    a = fit_batch(p.X, B0, compact_every=0, **kw)
    b = fit_batch(p.X, B0, compact_every=1, compact_frac=1.0, **kw)
    for k in ("A", "B", "error", "n_iter", "converged"):
        np.testing.assert_array_equal(a[k], b[k])


def test_select_many_keeps_input_order_and_matches_alone():
    Xs = _problems()
    kw = dict(max_components=3, n_restarts=1, random_state=0)
    many = select_many(Xs, batch_size=2, **kw)
    for X, s in zip(Xs, many):
        alone = select_n_components(X, **kw)
        assert s.n_components == alone.n_components
        assert s.best.result.weights.shape[0] == X.shape[0]
        assert s.best.error == pytest.approx(alone.best.error, rel=1e-9, abs=1e-12)


def test_plan_batches_groups_similar_shapes():
    shapes = [(10, 100), (11, 100), (500, 2400), (12, 100), (480, 2400)]
    batches = plan_batches(shapes, max_regions=8)
    assert sorted(i for b in batches for i in b) == list(range(5))
    small = {0, 1, 3}
    assert any(set(b) == small for b in batches)       # small ones together
    assert all(not (set(b) & small and set(b) - small) for b in batches)
    assert all(len(b) == 1 for b in plan_batches(shapes, max_regions=1))
    # a memory budget caps the batch
    capped = plan_batches([(10, 100)] * 6, budget_bytes=2_000, bytes_fn=lambda n, d: 1_000)
    assert max(len(b) for b in capped) == 2


def test_estimator_is_a_batch_of_one(planted):
    X, _, _ = planted
    m = SimplexFactorization(3, n_restarts=2, random_state=4).fit(X)
    (r,) = fit_problems([X], 3, n_restarts=2, random_state=4)
    np.testing.assert_array_equal(m.components_, r.components)
    assert m.history_ == r.history


def test_effective_tolerances():
    assert effective_tolerances(np.float64, tol=1e-8) == {"tol": 1e-8}
    f32 = effective_tolerances(np.float32, tol=1e-8, inner_tol=1e-10, nnls_tol=1e-11)
    assert f32["tol"] >= 1e-6 and f32["inner_tol"] >= 1e-7 and f32["nnls_tol"] >= 1e-7
    with pytest.raises(ValueError):
        get_backend("tpu")
    with pytest.raises(ValueError):
        get_backend("cpu", "float16")


# --------------------------------------------------------------------------- #
# GPU
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_gpu_float64_matches_cpu():
    be = _gpu()
    if be is None:
        pytest.skip("no CuPy GPU")
    Xs = _problems()
    kw = dict(max_components=3, n_restarts=2, random_state=0)
    cpu = select_many(Xs, **kw)
    gpu = select_many(Xs, backend=be, **kw)
    for c, g in zip(cpu, gpu):
        assert c.n_components == g.n_components
        assert [e.n_iter for e in c.entries] == [e.n_iter for e in g.entries]
        # rounding order differs on the GPU: compare on the scale of ||X||^2
        scale = c.sq_norm_X
        np.testing.assert_allclose([e.error for e in c.entries], [e.error for e in g.entries],
                                   rtol=0, atol=1e-9 * scale)


@pytest.mark.slow
def test_gpu_float32_recovers_the_planted_model():
    be = _gpu()
    if be is None:
        pytest.skip("no CuPy GPU")
    be32 = get_backend(be.device, "float32")
    X, _, _ = make_planted(N=60, M=3, D=40, seed=0)
    X = np.abs(X)
    (s64,) = select_many([X], max_components=5, n_restarts=2, random_state=0)
    (s32,) = select_many([X], max_components=5, n_restarts=2, random_state=0, backend=be32)
    assert s32.n_components == s64.n_components
    assert s32.best.r2 == pytest.approx(s64.best.r2, abs=1e-4)


# --------------------------------------------------------------------------- #
# pipeline batching
# --------------------------------------------------------------------------- #
def _summary(path):
    return {(r["ccre_id"], r["head"]): r for r in csv.DictReader(open(path))}


def _same_summaries(a, b):
    assert set(a) == set(b)
    for k in a:
        assert a[k]["n_components"] == b[k]["n_components"], k
        assert float(a[k]["r2"]) == pytest.approx(float(b[k]["r2"]), abs=1e-8), k


@pytest.fixture
def cfg():
    from MotifCompendium.analysis.factorization.pipeline import RunConfig

    return RunConfig(max_components=3, n_restarts=1)


def test_run_many_batched_equals_one_at_a_time(synth_dir, cfg, tmp_path):
    from MotifCompendium.analysis.factorization.pipeline import run_many

    run_many([synth_dir], config=cfg, outdir=str(tmp_path / "a"), progress=False, batch_size=1)
    run_many([synth_dir], config=cfg, outdir=str(tmp_path / "b"), progress=False)
    _same_summaries(_summary(tmp_path / "a" / "summary.csv"), _summary(tmp_path / "b" / "summary.csv"))


@pytest.mark.slow
def test_n_jobs_gives_the_same_results_in_the_same_order(synth_dir, cfg, tmp_path):
    from MotifCompendium.analysis.factorization.pipeline import run_many

    run_many([synth_dir], config=cfg, outdir=str(tmp_path / "a"), progress=False)
    run_many([synth_dir], config=cfg, outdir=str(tmp_path / "b"), progress=False, n_jobs=2)
    a = list(csv.DictReader(open(tmp_path / "a" / "summary.csv")))
    b = list(csv.DictReader(open(tmp_path / "b" / "summary.csv")))
    assert [(r["ccre_id"], r["head"]) for r in a] == [(r["ccre_id"], r["head"]) for r in b]
    _same_summaries(_summary(tmp_path / "a" / "summary.csv"), _summary(tmp_path / "b" / "summary.csv"))


def test_shards_cover_everything_and_merge(synth_dir, cfg, tmp_path):
    from MotifCompendium.analysis.factorization.cli import main
    from MotifCompendium.analysis.factorization.pipeline import run_many

    out = tmp_path / "sh"
    for k in range(2):
        run_many([synth_dir], config=cfg, outdir=str(out), progress=False, shard=f"{k}/2",
                 combined_output=True)
    assert os.path.isfile(out / "summary.shard0of2.csv")
    assert main(["merge", "-o", str(out)]) == 0
    full = tmp_path / "full"
    run_many([synth_dir], config=cfg, outdir=str(full), progress=False, combined_output=True)
    _same_summaries(_summary(out / "summary.csv"), _summary(full / "summary.csv"))
    with h5py.File(out / "results.h5") as f:
        assert sorted(f["counts_raw_shap"]) == ["EHTEST000001", "EHTEST000002", "EHTEST000003"]


def test_combined_output_round_trip(synth_dir, synth_fasta, cfg, tmp_path):
    from MotifCompendium.analysis.factorization.dynseq import dynseq_from_model
    from MotifCompendium.analysis.factorization.io import model_addresses, read_model_h5
    from MotifCompendium.analysis.factorization.pipeline import run_many

    out = tmp_path / "comb"
    run_many([synth_dir], config=cfg, outdir=str(out), progress=False, combined_output=True)
    assert not list(out.glob("*/*.model.h5"))                # no per-region files
    addrs = model_addresses(str(out / "results.h5"))
    assert len(addrs) == 6
    b = read_model_h5(addrs[0])
    assert b.ccre_id.startswith("EHTEST")
    rows = list(csv.DictReader(open(out / "membership.csv")))
    assert {r["ccre_id"] for r in rows} == {"EHTEST000001", "EHTEST000002", "EHTEST000003"}
    assert "w2" in rows[0]                                     # fixed weight columns
    png = dynseq_from_model(addrs[0], synth_fasta)
    assert os.path.isfile(png) and os.path.dirname(png).endswith(b.head)


def test_stacked_input_equals_per_file_input(synth_dir, synth_fasta, cfg, tmp_path):
    from MotifCompendium.analysis.factorization.cli import main
    from MotifCompendium.analysis.factorization.dynseq import dynseq_from_model
    from MotifCompendium.analysis.factorization.io import is_stacked, read_shap
    from MotifCompendium.analysis.factorization.pipeline import run_many

    stacked = str(tmp_path / "stacked.h5")
    assert main(["stack", "-i", synth_dir, "-o", stacked]) == 0
    assert is_stacked(stacked)
    with h5py.File(stacked) as f:
        assert f["counts_raw_shap"]["shap_scores"].shape == (3, 20, 4, 31)
    a = read_shap(os.path.join(synth_dir, "EHTEST000002.h5"), "counts")
    b = read_shap(stacked, "counts", index=1)
    np.testing.assert_array_equal(a.X, b.X)
    assert list(a.experiments) == list(b.experiments) and b.ccre_id == "EHTEST000002"
    assert b.attrs["core_start"] == 1100
    with pytest.raises(ValueError):
        read_shap(stacked, "counts")

    run_many([synth_dir], config=cfg, outdir=str(tmp_path / "files"), progress=False)
    run_many([stacked], config=cfg, outdir=str(tmp_path / "stk"), progress=False)
    _same_summaries(_summary(tmp_path / "files" / "summary.csv"),
                    _summary(tmp_path / "stk" / "summary.csv"))
    # downstream tools find the region inside the stacked source
    model = str(tmp_path / "stk" / "counts_raw_shap" / "EHTEST000002.model.h5")
    assert os.path.isfile(dynseq_from_model(model, synth_fasta, out_path=str(tmp_path / "d.png")))


def test_cli_batching_flags(synth_dir, tmp_path):
    from MotifCompendium.analysis.factorization.cli import main

    out = str(tmp_path / "cli")
    assert main(["run", "-i", synth_dir, "-o", out, "--max-components", "2", "--n-restarts", "1",
                 "--batch-size", "2", "--chunk-size", "2", "--quiet"]) == 0
    meta = json.load(open(os.path.join(out, "run_config.json")))
    assert meta["batch_size"] == 2 and meta["device"] == "cpu"
    assert len(_summary(os.path.join(out, "summary.csv"))) == 6
