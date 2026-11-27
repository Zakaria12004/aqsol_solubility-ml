import pandas as pd

from src.components.data_transformation import ALL_FEATURES, DataTransformer
from src.config import DataConfig

SMILES = [
    "CCO",
    "CCC",
    "CCCC",
    "CCN",
    "CC(=O)O",
    "c1ccccc1",
    "Cc1ccccc1",
    "c1ccncc1",
    "C1CCCCC1",
    "C1CCCC1",
    "c1ccc2ccccc2c1",
    "CCCl",
]


def _df():
    """
    Helper function (starts with '_' so pytest knows it's a helper, NOT a test).
    Builds a fresh 12-row DataFrame every time it is called.

    Example output table:
           SMILES   Y
        0     CCO   0
        1     CCC   1
        ...
        11   CCCl  11
    """

    return pd.DataFrame({"SMILES": SMILES, "Y": range(len(SMILES))})


def test_transform_shapes_and_no_leakage():
    """
    Test 1: Verify that a single split produces the exact expected table dimensions
    and keeps chemical scaffolds completely separated between train and test.
    """

    out = DataTransformer(DataConfig(test_frac=0.2)).transform(_df())

    assert len(out.X_train) + len(out.X_test) == len(SMILES)

    assert len(out.y_train) == len(out.X_train)

    assert list(out.X_train.columns) == ALL_FEATURES

    assert set(out.group_train).isdisjoint(set(out.group_test))


def test_transform_many_returns_one_split_per_seed():
    """
    Test 2: Verify that `transform_many` generates one separate TransformedData container
    for each requested random seed, and none of those splits leak data.
    """

    cfg = DataConfig(test_frac=0.2, seeds=(42, 7, 123))
    out = DataTransformer(cfg).transform_many(_df())

    assert len(out) == 3

    for o in out:
        assert set(o.group_train).isdisjoint(set(o.group_test))


def test_cluster_strategy_has_no_leakage():
    """
    Test 3: Verify that switching from default 'scaffold' splitting to fingerprint-based
    'cluster' (Butina) splitting also works end-to-end without leaking clusters.
    """

    cfg = DataConfig(test_frac=0.2, split_strategy="cluster")
    out = DataTransformer(cfg).transform(_df())

    assert set(out.group_train).isdisjoint(set(out.group_test))
