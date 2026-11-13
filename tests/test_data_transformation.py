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

    return pd.DataFrame({"SMILES" : SMILES, "Y": range(len(SMILES))})

def test_transform_shapes_and_no_leakage():

    out = DataTransformer(DataConfig(test_frac=0.2)).transform(_df())

    assert len(out.X_train) + len(out.X_test) == len(SMILES)
    assert len(out.y_train) == len(out.X_train)
    assert list(out.X_train.columns) == ALL_FEATURES
    assert set(out.group_train).isdisjoint(set(out.group_test))

def test_transform_many_returns_one_split_per_seed():


    cfg = DataConfig(test_frac=0.2, seeds=(42, 7, 123))
    out = DataTransformer(cfg).transform_many(_df())

    assert len(out) == 3

    for o in out:
        assert set(o.group_train).isdisjoint(set(o.group_test))

def test_cluster_strategy_has_no_leakage():
    cfg = DataConfig(test_frac=0.2, seeds=(42, 7, 123), split_strategy="cluster")
    out = DataTransformer(cfg).transform(_df())
    assert set(out.group_train).isdisjoint(set(out.group_test))