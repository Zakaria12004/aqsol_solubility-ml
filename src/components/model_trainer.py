import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import DataConfig
from src.features import base_cols, eng_cols, fp_cols
from src.components.data_transformation import TransformedData
from src.logger import get_logger

logger = get_logger(__name__)

FEATURE_SETS: dict[str, list[str]] = {
    "base + eng (24)": base_cols + eng_cols,
    "base + eng + fp (1048)": base_cols + eng_cols + fp_cols
}

CV_SCORING = {'rmse': 'neg_root_mean_squared_error', 'r2': 'r2'}
PACKAGES_TO_RECORD = ('rdkit', 'scikit-learn', 'xgboost', 'catboost', 'numpy', 'pandas')
# Type alias: any function that takes an integer `seed` (e.g., 42) and returns a dict of models
ModelFactory = Callable[[int], dict]

def building_models(seed: int) -> dict:
    """Fresh, unfitted models. Called whenever a model is needed, so nothing is shared between runs.

    Why a function instead of a global dict?
    Calling `build_models(42)` creates brand-new, untrained model objects every time,
    preventing trained weights from leaking across different feature sets or CV runs.
    """
    return {
        "Dummy(mean)": DummyRegressor(),
        "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.1)),
        'KNN': make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
        'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=seed),
        'Random Forest': RandomForestRegressor(n_estimators=100,n_jobs=-1, random_state=seed),
        'XGBoost': XGBRegressor(n_estimators=300,learning_rate=0.05, n_jobs=-1, random_state=seed),
        'CatBoost': CatBoostRegressor(iterations=500, verbose=False, random_state=seed,
                                      allow_writing_files=False),
        'AdaBoost': AdaBoostRegressor(random_state=seed)
    }

def _package_version(name: str) -> str:
    """Safely fetch installed library version (e.g., '2.1.4') without crashing if missing."""
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"
    
@dataclass(frozen=True)
class ModelResult:
    """Immutable (read-only) summary container returned after evaluating the winning model."""
    model_name: str         # e.g., "XGBoost"
    feature_set: str    # e.g., "base+eng+fp (1048)"
    cv_rmse: float           # Average GroupKFold validation RMSE on training split (e.g., 0.642)
    baseline_cv_rmse: float | None # Dummy baseline CV RMSE for comparison (e.g., 1.480)
    test_metrics: dict[str, float] # Final hold-out test scores: {"rmse": ..., "mae": ..., "r2": ...}

class ModelTrainer:

    def __init__(
            self,
            config: DataConfig,
            model_factory: ModelFactory = building_models,
            n_splits: int = 5,
            feature_sets: dict[str, list[str]] | None = None,
            baseline_name: str = "Dummy(mean)"
    ):
        self.config = config
        self.model_factory = model_factory
        self.n_splits = n_splits
        self.feature_sets = feature_sets if feature_sets is not None else FEATURE_SETS
        self.baseline_name = baseline_name
    
    def cross_validate(self, data: TransformedData) -> pd.DataFrame:
        """GroupKFold CV of every model on every feature set. Lowest CV_RMSE first."""
        # Guard check: cannot split 3 chemical scaffolds across 5 folds without leaking groups
        n_group = data.group_train.nunique()

        if n_group < self.n_splits:
            raise ValueError(f"Number of unique groups ({n_group}) is less than n_splits ({self.n_splits}).")

        cv = GroupKFold(n_splits=self.n_splits)
        rows=[]

        for set_name, cols in self.feature_sets.items():
            X_train = data.X_train[cols]
            for model_name, model in self.model_factory(seed=self.config.seed).items():
                res = cross_validate(model, X_train, data.y_train, cv=cv, groups=data.group_train, scoring=CV_SCORING, return_train_score=True)

                cv_rmse = -res['test_rmse'].mean()
                train_rmse = -res['train_rmse'].mean()

                rows.append({
                    'Feature Set': set_name,
                    'Model': model_name,
                    'CV_RMSE': round(cv_rmse, 4),
                    'CV_STD': round(res['test_rmse'].std(), 4),
                    'CV_R2': round(res['test_r2'].mean(), 4),
                    'Train_RMSE': round(train_rmse, 4),
                    'Gap': round(cv_rmse - train_rmse, 4)
                })

                logger.info("%s | %s | CV_RMSE= %.3f", set_name, model_name, cv_rmse)

        return pd.DataFrame(rows).sort_values("CV_RMSE").reset_index(drop=True)

            
    def evaluate_best(self, cv_table: pd.DataFrame, data: TransformedData) -> ModelResult:
        """Pick the winner by CV (never by test), then score it on the test set exactly once."""
        # Row 0 is guaranteed to be the lowest CV_RMSE because `cv_table` is sorted ascending
        best = cv_table.iloc[0]
        base_line = cv_table.loc[cv_table['Model'] == self.baseline_name, 'CV_RMSE']
        base_line_rmse = float(base_line.min()) if not base_line.empty else None

        if base_line_rmse is not None and best['CV_RMSE'] >= base_line_rmse:
            raise RuntimeError(f"Best model's CV_RMSE ({best['CV_RMSE']}) is not better than baseline ({base_line_rmse}).")

        cols = self.feature_sets[best['Feature Set']]
        model = self.model_factory(seed=self.config.seed)[best['Model']]
        model.fit(data.X_train[cols], data.y_train)
        pred = model.predict(data.X_test[cols])

        metrics = {
            'mae': float(mean_absolute_error(data.y_test, pred)),
            'rmse': float(np.sqrt(mean_squared_error(data.y_test, pred))),
            'r2': float(r2_score(data.y_test, pred))
        }

        logger.info("winner: %s | %s | CV_RMSE=%.3f | test=%s",
                     best['Model'], best['Feature Set'], best['CV_RMSE'], metrics)

        return ModelResult(
            model_name=str(best['Model']),
            feature_set= str(best['Feature Set']),
            cv_rmse= float(best['CV_RMSE']),
            baseline_cv_rmse= base_line_rmse,
            test_metrics= metrics
        )
    
    def fit_and_save(self, results: ModelResult, data: TransformedData) -> Path:
        """Retrain the winner on train + test and save it with everything the API needs.

        The test metrics in `result` belong to the model trained on the training split only;
        this final model has seen the test molecules, so it cannot be scored on them.
        """
        # Combine train + test rows vertically so the final production model learns from 100% of data
        cols =  self.feature_sets[results.feature_set]
        X_all = pd.concat([data.X_train[cols], data.X_test[cols]], ignore_index=True)
        y_all = pd.concat([data.y_train, data.y_test], ignore_index=True)

        model = self.model_factory(seed=self.config.seed)[results.model_name]
        model.fit(X_all, y_all)

        bundle ={
            "model" : model,
            "feature" : cols,
            "model_name" : results.model_name,
            "feature_set" : results.feature_set,
            "cv_rmse" : results.cv_rmse,
            "test_metrics" : results.test_metrics,
            "split_strategy": self.config.split_strategy,
            "seed": self.config.seed,
            "n_training_rows": len(X_all),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "versions": {name: _package_version(name) for name in PACKAGES_TO_RECORD}
        }

        path = self.config.model_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        joblib.dump(bundle, tmp)
        os.replace(tmp, path)
        logger.info("Saved model bundle to %s", path)
        return path

    def run(self, data:TransformedData) -> ModelResult:
        """Orchestrate all 4 training stages in strict leak-free order."""
        table = self.cross_validate(data)
        self.cv_table = table
        logger.info("Top 5 models:\n%s", table.head(5).to_string())
        result = self.evaluate_best(table, data)
        self.fit_and_save(result, data)
        return result