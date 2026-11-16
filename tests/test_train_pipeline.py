from src.config import DataConfig
from src.pipeline import train_pipeline
from src.pipeline.train_pipeline import TrainPipeline

def test_pipeline_runs_the_steps_in_order_and_returns_the_result(monkeypatch):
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

    class Fake_trainer:
        def __init__(self,config):
            pass
        def run(self, data):
            calls.append(("train", data))
            return 'result'

    monkeypatch.setattr(train_pipeline, "DataIngestion", Fake_ingestion)
    monkeypatch.setattr(train_pipeline,"DataTransformer", Fake_trasformer)
    monkeypatch.setattr(train_pipeline,"ModelTrainer", Fake_trainer)

    assert TrainPipeline(DataConfig()).run() == "result"
    assert calls == ["load", ("transform", "clean_df"), ("train", "data")]