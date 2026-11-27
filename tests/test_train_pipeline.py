from types import SimpleNamespace

import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor

from src.config import DataConfig
from src.pipeline import train_pipeline
from src.pipeline.train_pipeline import TrainPipeline


def test_pipeline_runs_the_steps_in_order_and_returns_the_result(monkeypatch, tmp_path):
    calls = []

    class Fake_ingestion:
        def __init__(self, config):
            pass

        def load_data(self):
            calls.append("load")
            return "clean_df"

    fake_data = SimpleNamespace(X_train=pd.DataFrame({"f1": [1, 2]}))

    class Fake_trasformer:
        def __init__(self, config):
            pass

        def transform(self, df):
            calls.append(("transform", df))
            return fake_data

    class FakeResult:
        model_name = "CatBoost"
        feature_set = "base"
        cv_rmse = 1
        baseline_cv_rmse = 2
        test_metrics = {"rmse": 1.1, "r2": 0.8}

    fake_result = FakeResult()

    class Fake_trainer:
        cv_table = pd.DataFrame(
            [
                {
                    "Model": "CatBoost",
                    "Feature Set": "base",
                    "CV_RMSE": 1.0,
                    "CV_STD": 0.1,
                    "CV_R2": 0.8,
                    "Train_RMSE": 0.9,
                    "Gap": 0.1,
                }
            ]
        )

        def __init__(self, config):
            pass

        def run(self, data):
            calls.append(("train", data))
            return fake_result

    monkeypatch.setattr(train_pipeline, "DataIngestion", Fake_ingestion)
    monkeypatch.setattr(train_pipeline, "DataTransformer", Fake_trasformer)
    monkeypatch.setattr(train_pipeline, "ModelTrainer", Fake_trainer)

    tiny_model = DummyRegressor().fit(fake_data.X_train, [0.5, 1.5])
    dummy_model = tmp_path / "model.joblib"
    joblib.dump({"model": tiny_model, "feature": ["f1"]}, dummy_model)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    assert TrainPipeline(DataConfig(model_path=dummy_model), tracking_uri=uri).run() is fake_result
    assert calls == ["load", ("transform", "clean_df"), ("train", fake_data)]
