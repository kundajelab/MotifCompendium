"""Review follow-up (2026-12-12): the `merge` command accumulates shards; run_many's own merge replaces."""
import h5py

from MotifCompendium.analysis.factorization.cli import main as cli_main
from MotifCompendium.analysis.factorization.pipeline import RunConfig, run_many


def _check_merge_accumulates_and_run_many_replaces(synth_dir, cfg, sh_dir):
    """`merge` accumulates: shards merged one at a time all stay, in results.h5 and the CSVs alike, and a shard
    merged again replaces its cCREs' groups and rows (no duplicates). run_many's own worker merge still replaces
    an earlier combined output (no stale groups)."""
    import csv

    def bundles():
        with h5py.File(sh_dir / "results.h5", "r") as f:
            return {(head, ccre) for head in f for ccre in f[head]}

    def summary_keys():
        with open(sh_dir / "summary.csv", newline="") as fh:
            return sorted((r["ccre_id"], r["head"]) for r in csv.DictReader(fh))

    seen = []
    for k in range(2):
        run_many(
            [synth_dir], config=cfg, outdir=str(sh_dir), progress=False, shard=f"{k}/2",
            combined_output=True,
        )
        assert cli_main(["merge", "-o", str(sh_dir)]) == 0
        seen.append(bundles())
    assert seen[0] and seen[0] < seen[1]  # shard 0's bundles survive shard 1's merge
    keys = summary_keys()
    assert len(keys) == len(set(keys)) == len(seen[1])
    run_many(
        [synth_dir], config=cfg, outdir=str(sh_dir), progress=False, shard="0/2", combined_output=True
    )
    assert cli_main(["merge", "-o", str(sh_dir)]) == 0
    assert summary_keys() == keys and bundles() == seen[1]

    with h5py.File(sh_dir / "results.h5", "a") as f:
        f.create_group("counts_raw_shap/STALE_CCRE_999")
    run_many(
        [synth_dir], config=cfg, outdir=str(sh_dir), progress=False, n_jobs=2, combined_output=True
    )
    assert ("counts_raw_shap", "STALE_CCRE_999") not in bundles()
    assert len(summary_keys()) == len(seen[1])


def test_merge_accumulates_shards_and_run_many_replaces(synth_dir, tmp_path):
    cfg = RunConfig(max_components=2, n_restarts=1)
    _check_merge_accumulates_and_run_many_replaces(synth_dir, cfg, tmp_path / "shards")
