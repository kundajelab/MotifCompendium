"""pytest setup for the ss-NMF tests (MotifCompendium.analysis.factorization).

The settings of the ss-nmf repository's pytest.ini hold for the tests in this
directory only, so the rest of the suite runs as before:
    the marker ``slow``: the test reads the real data under TEST_DATA_DIR (it is
        skipped when that is missing) or takes more than a few seconds; leave
        these tests out with ``-m "not slow"``;
    ``filterwarnings = error::RuntimeWarning``: a RuntimeWarning fails the test.
        As in pytest.ini, this filter has the lowest precedence: -W options and
        filterwarnings marks override it.

The test modules import the helpers below with ``from conftest import ...``.
"""

import os
import warnings

import h5py
import numpy as np
import pytest

TEST_DATA_DIR = "/oak/stanford/groups/akundaje/cmyun/motifcompendium/pleiotropy/data/test"
_HERE = os.path.dirname(os.path.abspath(__file__))


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: touches the real data on /oak or takes more than a few seconds",
    )


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    """Run the tests of this directory with RuntimeWarnings as errors.

    The filter is added outside pytest's own warning capture, which adds the
    configured, -W and mark filters on top of it (as for pytest.ini's).
    """
    if not item.path.is_relative_to(_HERE):
        return (yield)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=RuntimeWarning)
        return (yield)


def assert_non_increasing(values, sq_norm_X, rtol=1e-6, atol_frac=1e-9):
    """Assert a sequence does not increase, with slack tied to ||X||_F^2.

    Exact fits land at ~1e-13, where a purely relative tolerance compares
    floating-point noise; the meaningful scale for a squared-error sequence is
    the total sum of squares.
    """
    atol = atol_frac * float(sq_norm_X)
    for i in range(len(values) - 1):
        assert values[i + 1] <= values[i] * (1 + rtol) + atol, (
            f"increase at index {i}: {values[i]} -> {values[i + 1]} "
            f"(rtol={rtol}, atol={atol:g})"
        )


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def make_planted(N=60, M=3, D=40, seed=0, noise=0.0, concentration=0.3):
    """X = A_true @ B_true (+ noise) with A_true rows on the simplex."""
    rg = np.random.default_rng(seed)
    B = rg.standard_normal((M, D))
    # a mix of pure vertices and interior points so the hull is well determined
    A = rg.dirichlet(np.full(M, concentration), size=N)
    A[:M] = np.eye(M)
    X = A @ B
    if noise:
        X = X + noise * rg.standard_normal(X.shape)
    return X, A, B


@pytest.fixture
def planted():
    return make_planted()


def write_synth_h5(path, ccre="EHTEST000001", N=12, L=25, start=1000, seed=7):
    """A file matching the real per-cCRE SHAP schema (planted M=2 mixture)."""
    C = 4
    with h5py.File(path, "w") as f:
        f.attrs["ccre_id"] = ccre
        f.attrs["chrom"] = "chr1"
        f.attrs["region_label"] = "r1"
        f.attrs["core_start"] = start
        f.attrs["core_end"] = start + L
        f.attrs["core_width"] = L
        f.attrs["channels"] = C
        f.attrs["array_name"] = "shap"
        f.attrs["scope"] = "conserved_core"
        f.attrs["format_version"] = 1
        f.attrs["source_file"] = "synthetic"
        f.attrs["coordinate_table"] = "synthetic"
        for head, scale in (("profile_raw_shap", 1e-3), ("counts_raw_shap", 1e-2)):
            g = f.create_group(head)
            g.attrs["channels"] = C
            g.attrs["core_width"] = L
            g.attrs["n_experiments"] = N
            X, _, _ = make_planted(N=N, M=2, D=C * L, seed=seed)
            # per-row magnitude spread, like the real data
            X = X * (scale * np.logspace(0, 1.5, N))[:, None]
            g.create_dataset("shap_scores", data=X.reshape(N, C, L).astype(np.float32))
            g.create_dataset(
                "experiments",
                data=np.asarray([f"ENCSR{i:06d}" for i in range(N)], dtype=object),
                dtype=h5py.special_dtype(vlen=str),
            )
    return str(path)


@pytest.fixture
def synth_h5(tmp_path):
    """Write a file matching the real per-cCRE SHAP schema; return its path."""
    return write_synth_h5(str(tmp_path / "EHTEST000001.h5"))


@pytest.fixture
def synth_dir(tmp_path):
    """Three cCREs of different N and L (for padded batches) on chr1."""
    d = tmp_path / "ccres"
    d.mkdir()
    for i, (N, L, start, seed) in enumerate([(12, 25, 1000, 7), (9, 31, 1100, 8), (20, 18, 1300, 9)]):
        write_synth_h5(str(d / f"EHTEST00000{i + 1}.h5"), ccre=f"EHTEST00000{i + 1}",
                       N=N, L=L, start=start, seed=seed)
    return str(d)


@pytest.fixture(scope="session")
def real_h5():
    """Smallest real test file, or skip if the data directory is unavailable."""
    import glob

    files = sorted(glob.glob(os.path.join(TEST_DATA_DIR, "*.h5")))
    if not files:
        pytest.skip(f"no real test data under {TEST_DATA_DIR}")
    return min(files, key=os.path.getsize)


def write_fasta(path, sequences, line_width=60):
    """Write a FASTA plus a matching .fai index; returns the fasta path."""
    with open(path, "w") as fh:
        for name, seq in sequences.items():
            fh.write(f">{name} test chromosome\n")
            for i in range(0, len(seq), line_width):
                fh.write(seq[i : i + line_width] + "\n")
    # build the .fai the same way samtools would
    with open(path, "rb") as fh, open(path + ".fai", "w") as fai:
        offset = 0
        for name, seq in sequences.items():
            header = fh.readline()
            offset += len(header)
            n_lines = (len(seq) + line_width - 1) // line_width
            fai.write(f"{name}\t{len(seq)}\t{offset}\t{line_width}\t{line_width + 1}\n")
            for _ in range(n_lines):
                offset += len(fh.readline())
    return path


@pytest.fixture
def synth_fasta(tmp_path):
    """Reference matching the `synth_h5` fixture (chr1, needs >= 1025 bases)."""
    rg = np.random.default_rng(11)
    seq = "".join(rg.choice(list("ACGT"), size=2000))
    return write_fasta(str(tmp_path / "ref.fa"), {"chr1": seq, "chr2": "ACGT" * 50})
