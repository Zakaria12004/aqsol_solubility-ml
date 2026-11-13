import pandas as pd
import pytest

from src.config import DataConfig
from src.components.data_transformation import ALL_FEATURES, DataTransformer

SMILES = [
    "CCO",             # Ethanol (no ring)
    "CCC",             # Propane (no ring)
    "CCCC",            # Butane (no ring)
    "CCN",             # Ethylamine (no ring)
    "CC(=O)O",         # Acetic acid (no ring)
    "c1ccccc1",        # Benzene (aromatic ring)
    "Cc1ccccc1",       # Toluene (shares benzene scaffold with Benzene!)
    "c1ccncc1",        # Pyridine (heterocyclic ring)
    "C1CCCCC1",        # Cyclohexane (aliphatic ring)
    "C1CCCC1",         # Cyclopentane (aliphatic ring)
    "c1ccc2ccccc2c1",  # Naphthalene (fused bicyclic ring)
    "CCCl",            # Chloroethane (no ring)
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
    # range(len(SMILES)) generates dummy target numbers [0, 1, 2, ..., 11]
    return pd.DataFrame({"SMILES" : SMILES, "Y": range(len(SMILES))})

def test_transform_shapes_and_no_leakage():
    """
    Test 1: Verify that a single split produces the exact expected table dimensions
    and keeps chemical scaffolds completely separated between train and test.
    """
    # Create config with 25% test size (~3 out of 12 molecules), run full pipeline on dummy data
    out = DataTransformer(DataConfig(test_frac=0.2)).transform(_df())
    # Check 1 (No lost/duplicated rows):
    # Example: if train has 9 rows and test has 3 rows -> 9 + 3 == 12 (Passes!)
    assert len(out.X_train) + len(out.X_test) == len(SMILES)
    # Check 2 (Exact feature columns in exact order):
    # Ensures RDKit generated every expected descriptor and fingerprint column
    assert len(out.y_train) == len(out.X_train)
    # Check 3 (X and y alignment):
    # Every training molecule row in X_train must have a matching target value in y_train
    assert list(out.X_train.columns) == ALL_FEATURES
    # Check 4 (ZERO Data Leakage):
    # `.isdisjoint()` returns True ONLY if the two sets share ZERO elements.
    # Example: If Benzene ("c1ccccc1") is in train, Toluene ("Cc1ccccc1") CANNOT be in test!
    assert set(out.group_train).isdisjoint(set(out.group_test))

def test_transform_many_returns_one_split_per_seed():
    """
    Test 2: Verify that `transform_many` generates one separate TransformedData container
    for each requested random seed, and none of those splits leak data.
    """
    # Configure 3 specific seeds: 1, 2, and 3
    cfg = DataConfig(test_frac=0.2, seeds=(42, 7, 123))
    out = DataTransformer(cfg).transform_many(_df())
    # Check 1: Did we get 3 splits back for our 3 seeds?
    assert len(out) == 3
    # Check 2: Loop through each of the 3 splits (`o`) and verify zero group overlap in every single one
    for o in out:
        assert set(o.group_train).isdisjoint(set(o.group_test))

def test_cluster_strategy_has_no_leakage():
    """
    Test 3: Verify that switching from default 'scaffold' splitting to fingerprint-based
    'cluster' (Butina) splitting also works end-to-end without leaking clusters.
    """
    # Override default split_strategy to use molecular similarity clusters
    cfg = DataConfig(test_frac=0.2, split_strategy="cluster")
    out = DataTransformer(cfg).transform(_df())
    # Verify that no chemical cluster ID appears in both train and test sets
    assert set(out.group_train).isdisjoint(set(out.group_test))