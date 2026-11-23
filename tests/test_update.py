"""MotifCompendium.update(): pandas.DataFrame.update() on the metadata.

Each case is compared with pandas.DataFrame.update() on a copy of the metadata (pandas' warnings
about setting values of another dtype silenced), except where update() is documented to differ.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import MotifCompendium


def _compendium():
    rg = np.random.default_rng(0)
    meta = pd.DataFrame(
        {
            "name": ["a", "b", "c", "d"],
            "count": [1, 2, 3, 4],
            "score": [0.5, np.nan, 1.5, np.nan],
            "flag": [True, False, True, False],
            "label": ["x", None, "z", None],
            "nullable": pd.array([1, None, 3, None], dtype="Int64"),
            "text": pd.array(["p", "q", None, "s"], dtype="string"),
            "small": np.array([1, 2, 3, 4], dtype=np.int32),
            "single": np.array([1, 2, 3, 4], dtype=np.float32),
            "cat": pd.Categorical(["u", "v", "u", "v"]),
            "array": [np.arange(i) for i in range(4)],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mc = MotifCompendium.build(rg.random((4, 8, 4)), meta, safe=False)
    mc.set_images("logo", ["image0", "image1", None, "image3"])
    return mc


def _pandas_update(df, other, **kwargs):
    df = df.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        df.update(other, **kwargs)
    return df


CASES = {  # other's columns (index labels -> value), as pandas updates them
    "int <- int": {"count": pd.Series([7, 8, 9, 10])},
    "int <- int, some rows": {"count": pd.Series([7], index=[1])},
    "int <- whole float": {"count": pd.Series([7.0], index=[1])},
    "int <- float": {"count": pd.Series([1.5], index=[1])},
    "int <- text": {"count": pd.Series(["many"], index=[2])},
    "int <- NA only": {"count": pd.Series([np.nan, None], index=[0, 1])},
    "float <- int": {"score": pd.Series([9, 8], index=[1, 3])},
    "float <- NA and values": {"score": pd.Series([np.nan, 2.5, np.nan, 7.0])},
    "bool <- bool": {"flag": pd.Series([False], index=[0])},
    "bool <- int": {"flag": pd.Series([0, 5, 1, 0])},
    "object <- text": {"label": pd.Series(["new", None, "w"], index=[1, 2, 3])},
    "Int64 <- int": {"nullable": pd.Series([9, 8], index=[1, 2])},
    "string <- text": {"text": pd.Series(["r"], index=[2])},
    "int32 <- large int": {"small": pd.Series([2**40], index=[0])},
    "float32 <- float": {"single": pd.Series([0.5, 0.1], index=[0, 1])},
    "category <- category": {"cat": pd.Series(["v"], index=[0])},
    "object <- arrays": {"array": pd.Series([np.ones(2)], index=[3], dtype=object)},
    "rows and columns of other only": {
        "count": pd.Series([5, 6], index=[3, 99]),
        "extra": pd.Series([1, 2], index=[0, 1]),
    },
    "several columns": {
        "count": pd.Series([5], index=[0]),
        "label": pd.Series(["y"], index=[3]),
        "score": pd.Series([3.0], index=[1]),
    },
}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"overwrite": False}, {"filter_func": lambda x: np.arange(len(x)) % 2 == 1}],
    ids=["overwrite", "no overwrite", "filter_func"],
)
def test_update_like_pandas(case, kwargs):
    mc = _compendium()
    other = pd.DataFrame(CASES[case])
    expected = _pandas_update(mc.metadata, other, **kwargs)
    images = mc._images.copy()
    mc.update(other, **kwargs)
    pd.testing.assert_frame_equal(mc.metadata, expected)
    pd.testing.assert_frame_equal(mc._images, images)  # Saved images unchanged


def test_update_dtypes():
    mc = _compendium()
    mc.update(pd.DataFrame({"count": [7], "flag": [False], "label": ["y"]}, index=[1]))
    assert mc["count"].dtype == np.int64 and mc["count"].tolist() == [1, 7, 3, 4]
    assert mc["flag"].dtype == bool and mc["label"].dtype == object
    mc.update(pd.DataFrame({"count": [2.5]}, index=[0]))
    assert mc["count"].dtype == np.float64 and mc["count"].tolist() == [2.5, 7, 3, 4]
    mc.update(pd.DataFrame({"flag": ["maybe"]}, index=[0]))
    assert mc["flag"].dtype == object and mc["flag"].tolist() == ["maybe", False, True, False]


def test_update_differs_from_pandas():
    # other's int column with rows that match no motif: pandas makes its ints floats
    mc = _compendium()
    other = pd.DataFrame({"label": [5]}, index=[1])
    assert _pandas_update(mc.metadata, other)["label"].iloc[1] == 5.0
    mc.update(other)
    assert mc["label"].tolist() == ["x", 5, "z", None]
    assert type(mc["label"].iloc[1]) is not float
    # A value that is not a category: an object column (pandas raises)
    mc = _compendium()
    with pytest.raises(TypeError):
        _pandas_update(mc.metadata, pd.DataFrame({"cat": ["w"]}, index=[0]))
    mc.update(pd.DataFrame({"cat": ["w"]}, index=[0]))
    assert mc["cat"].dtype == object and mc["cat"].tolist() == ["w", "v", "u", "v"]
    # Ints that fit an int32 column keep it (pandas: int64)
    for other in [pd.DataFrame({"small": [5]}), pd.DataFrame({"small": [5, 6, 7, 8]})]:
        mc = _compendium()
        assert _pandas_update(mc.metadata, other)["small"].dtype == np.int64
        mc.update(other)
        assert mc["small"].dtype == np.int32
        assert mc["small"].tolist() == other["small"].tolist() + [2, 3, 4][len(other) - 1 :]


def test_update_on_key_column():
    mc = _compendium()
    other = pd.DataFrame(
        {
            "name": ["d", "zz", "b", None],
            "count": [40, 99, np.nan, 77],
            "label": ["dd", "no", "bb", "none"],
        }
    )
    expected = mc.metadata.set_index("name")
    expected = _pandas_update(expected, other.dropna(subset="name").set_index("name"))
    expected = expected.reset_index()[mc.columns()]
    mc.update(other, on="name")
    pd.testing.assert_frame_equal(mc.metadata, expected)
    assert mc["count"].tolist() == [1, 2, 3, 40] and mc["count"].dtype == np.int64
    assert mc["label"].tolist() == ["x", "bb", "z", "dd"]
    assert mc["name"].tolist() == ["a", "b", "c", "d"]  # The key is not updated
    # NA keys of the compendium match nothing
    mc["key"] = ["k1", None, "k3", None]
    mc.update(pd.DataFrame({"key": [None, "k3"], "score": [1.0, 2.0]}), on="key")
    assert mc["score"].tolist()[1:3] == [pytest.approx(np.nan, nan_ok=True), 2.0]


def test_update_other_types():
    mc = _compendium()
    source = _compendium()
    source["label"] = ["A", None, "C", "D"]
    source["new_column"] = 1
    source.metadata = source.metadata.iloc[[3, 2, 1, 0]].reset_index(drop=True)
    mc.update(source, on="name")  # A MotifCompendium: its metadata
    assert mc["label"].tolist() == ["A", None, "C", "D"]
    assert "new_column" not in mc.columns()  # Columns of other only are ignored
    mc.update(pd.Series([10, 20], index=[0, 1], name="count"))  # A named pd.Series
    assert mc["count"].tolist() == [10, 20, 3, 4]
    with pytest.raises(ValueError, match="name"):
        mc.update(pd.Series([1], index=[0]))
    with pytest.raises(TypeError):
        mc.update({"count": [1, 2, 3, 4]})


def test_update_errors():
    mc = _compendium()
    metadata = mc.metadata.copy()
    # errors="raise": overlapping non-NA values, checked before anything is updated
    other = pd.DataFrame({"label": [None, "y"], "count": [5, 6]}, index=[0, 1])
    with pytest.raises(ValueError):
        _pandas_update(metadata, other, errors="raise")
    with pytest.raises(ValueError, match="overlaps"):
        mc.update(other, errors="raise")
    pd.testing.assert_frame_equal(mc.metadata, metadata)
    with pytest.raises(ValueError, match="overlaps"):  # Also with overwrite=False (pandas)
        mc.update(other, errors="raise", overwrite=False)
    fills = pd.DataFrame({"label": [None, "y"], "score": [3.0, 4.0]}, index=[0, 1])
    with pytest.raises(ValueError):
        mc.update(fills, errors="raise")  # score of motif 0 is not NA
    fills = fills.drop(index=0)
    expected = _pandas_update(metadata, fills, errors="raise")
    mc.update(fills, errors="raise")
    pd.testing.assert_frame_equal(mc.metadata, expected)
    # Not checked with filter_func, as in pandas
    mc.update(other, errors="raise", filter_func=lambda x: np.ones(len(x), dtype=bool))
    assert mc["count"].tolist()[:2] == [5, 6]
    # Arguments
    with pytest.raises(ValueError, match="errors"):
        mc.update(other, errors="coerce")
    with pytest.raises(ValueError, match="unique"):
        mc.update(pd.DataFrame({"count": [1, 2]}, index=[0, 0]))
    with pytest.raises(KeyError):
        mc.update(other, on="name")
    with pytest.raises(KeyError):
        mc.update(pd.DataFrame({"missing": ["a"]}), on="missing")
    with pytest.raises(ValueError, match="unique"):
        mc.update(pd.DataFrame({"name": ["a", "a"], "count": [1, 2]}), on="name")
    mc["group"] = ["g", "g", "h", "i"]
    with pytest.raises(ValueError, match="unique"):
        mc.update(pd.DataFrame({"group": ["g"], "count": [1]}), on="group")
    with pytest.raises(ValueError, match="one value per motif"):
        mc.update(other, filter_func=lambda x: np.ones(2, dtype=bool))
    with pytest.raises(TypeError, match="booleans"):
        mc.update(other, filter_func=lambda x: np.ones(len(x)))
