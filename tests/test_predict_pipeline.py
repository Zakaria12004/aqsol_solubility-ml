import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from src.features import base_cols, eng_cols, smiles_toframe
from src.pipeline.predict_pipeline import InvalidSmileError, PredictPipeline


def make_bundle(tmp_path):
    cols = list(base_cols + eng_cols)
    X = smiles_toframe(["CCO", "CCC", "c1ccccc1"], cols)
    model = DummyRegressor(strategy="constant", constant=-1.5).fit(X, np.array([0.0, 1.0, 2.0]))
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "features": cols, "versions": {}}, path)
    return path


def test_valid_smiles_gives_a_number(tmp_path):
    pipe = PredictPipeline(make_bundle(tmp_path))
    assert pipe.predict_one("CCO") == pytest.approx(-1.5)


def test_invalid_smiles_keeps_order(tmp_path):
    pipe = PredictPipeline(make_bundle(tmp_path))
    out = pipe.predict(["CCO", "bad!!", "CCC"])
    assert out[1].log_s is None
    assert out[0].log_s is not None and out[2].log_s is not None


def test_predict_one_raises_on_invalid(tmp_path):
    pipe = PredictPipeline(make_bundle(tmp_path))
    with pytest.raises(InvalidSmileError):
        pipe.predict_one("bad!!")
