import joblib 
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from src.components.model_trainer import ModelTrainer
from src.components.data_transformation import TransformedData
from src.config import DataConfig

def _fake_data(n=60, n_groups=10):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n,3)), columns=['A','B','C'])
    y = pd.Series(2 * X['A'] + rng.normal(scale=0.1, size=n))
    g = pd.Series([f'group{i % n_groups}' for i in range(n)])
    return TransformedData(X,y,g, X.iloc[:5], y.iloc[:5], g.iloc[:5])

def _trainer(config=None, factory=None):
    return ModelTrainer(
        config or DataConfig(),n_splits=3,
        model_factory= factory or (lambda seed: {"Dummy(mean)": DummyRegressor(), "Ridge": Ridge()}),
        feature_sets={'ABC':['A','B','C']},
        baseline_name="Dummy(mean)"
    )

def test_cv_table_is_sorted_and_real_model_beats_dummy():
    table = _trainer().cross_validate(_fake_data())
    assert table['CV_RMSE'].is_monotonic_increasing
    assert table["Model"].tolist() == ["Ridge", "Dummy(mean)"]  # Ridge beats Dummy

def test_too_few_groups_raises():
    with pytest.raises(ValueError):
        _trainer().cross_validate(_fake_data(n_groups=2))

def test_evaluate_best_scores_winner_once_on_test():
    t, data = _trainer(), _fake_data()
    result = t.evaluate_best(t.cross_validate(data), data)
    assert result.model_name == "Ridge"
    assert set(result.test_metrics) == {"rmse", "mae", "r2"}
    assert result.test_metrics["rmse"] < result.baseline_cv_rmse  # Ridge beats Dummy

def test_fails_loudly_when_nothing_beats_baseline():
    t = _trainer(factory=lambda seed: {"Dummy(mean)": DummyRegressor()})
    data = _fake_data()
    with pytest.raises(RuntimeError):
        t.evaluate_best(t.cross_validate(data), data)

def test_run_saves_a_complete_bundle(tmp_path):
    path = tmp_path / "nested" / "model.joblib"
    t, data = _trainer(DataConfig(model_path=path)), _fake_data()
    t.run(data)
    
    bundle = joblib.load(path)
    assert bundle['feature_set'] == "ABC"
    assert bundle['model_name'] == "Ridge"
    assert bundle['n_training_rows'] == 65
    assert {"rdkit", "scikit-learn"} <= set(bundle['versions'])  # contains at least these two
    assert bundle['model'].predict(data.X_test[["A","B","C"]]).shape == (5,)
    assert not path.with_name("model.joblib.tmp").exists()  # no temp file left behind