import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from src.features import base_cols, eng_cols, smiles_toframe


@pytest.fixture
def bundle_path(tmp_path):
    cols = list(base_cols + eng_cols)
    X = smiles_toframe(["CCO", "CCC", "c1ccccc1"], cols)
    model = DummyRegressor(strategy="constant", constant=-1.5).fit(X, np.array([1.0, 2.0, 3.0]))
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "features": cols, "model_name": "Dummy", "versions": {}}, path)
    return path
