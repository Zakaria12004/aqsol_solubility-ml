from src.config import DataConfig
from src.pipeline import train_pipeline
from src.pipeline.train_pipeline import TrainPipeline

def test_pipeline_runs_the_steps_in_order_and_returns_the_result(monkeypatch, tmp_path):
    calls = []

    class Fake_ingestion:
        def __init__(self, config):
            pass
        def load_data(self):
            calls.append('load')
            return 'clean_df'

    class Fake_trasformer:
        def __init__(self,config):
            pass
        def transform(self,df):
            calls.append(('transform',df))
            return 'data'

    class FakeResult:
        model_name = "CatBoost"
        feature_set = "base"
        cv_rmse = 1
        baseline_cv_rmse = 2
        test_metrics = {"rmse": 1.1, "r2":0.8}

    fake_result = FakeResult()

    class Fake_trainer:
        def __init__(self,config):
            pass
        def run(self, data):
            calls.append(("train", data))
            return fake_result

    monkeypatch.setattr(train_pipeline, "DataIngestion", Fake_ingestion)
    monkeypatch.setattr(train_pipeline,"DataTransformer", Fake_trasformer)
    monkeypatch.setattr(train_pipeline,"ModelTrainer", Fake_trainer)

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    assert TrainPipeline(DataConfig(), tracking_uri = uri).run() is fake_result
    assert calls == ["load", ("transform", "clean_df"), ("train", "data")]