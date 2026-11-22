import dataclasses
from pathlib import Path
import joblib

import mlflow
from mlflow.models import infer_signature

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformer
from src.components.model_trainer import ModelResult, ModelTrainer
from src.config import DataConfig
from src.logger import get_logger

logger = get_logger(__name__)
MLFLOW_DB = Path(__file__).resolve().parents[2] / "mlflow.db"
EXPERIMENT = "aqsol-solubility"

class TrainPipeline:
    def __init__(self, config: DataConfig | None=None, tracking_uri: str | None=None ):
        self.config = config or DataConfig()
        self.tracking_uri = tracking_uri or f"sqlite:///{MLFLOW_DB}"

    def run(self):
        cfg = self.config

        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(EXPERIMENT)

        df = DataIngestion(cfg).load_data()
        data = DataTransformer(cfg).transform(df)

        with mlflow.start_run():
            mlflow.log_params({k : str(v) for k, v in dataclasses.asdict(cfg).items()})

            trainer = ModelTrainer(cfg)
            result = trainer.run(data)

            mlflow.log_params({"model_name": result.model_name,
                               "feature_set": result.feature_set})
            mlflow.log_metric("CV_RMSE", result.cv_rmse)
            if result.baseline_cv_rmse is not None:
                mlflow.log_metric("base_line_cv_rmse", result.baseline_cv_rmse)
            mlflow.log_metrics({f"test_{k}": v for k, v in result.test_metrics.items()})
            mlflow.log_text(trainer.cv_table.to_csv(index=False), "cv_table.csv")
            mlflow.log_artifact(str(cfg.model_path))

            bundle = joblib.load(cfg.model_path)
            model = bundle["model"]
            X_example = data.X_train[bundle["feature"]].head(5)
            #instead of joblib file basic make it mlflow Model
            mlflow.sklearn.log_model(
                 sk_model= model,
                 name= "model",
                 signature= infer_signature(X_example, model.predict(X_example)),
                 input_example= X_example,
                 skops_trusted_types=["catboost.core.CatBoostRegressor"],
                 registered_model_name="aqsol_solubility"
            )

            for _, row in trainer.cv_table.iterrows():
                 with mlflow.start_run(run_name= f"{row["Model"]} | {row['Feature Set']}", nested=True):
                      mlflow.log_params({
                           'model': row['Model'],
                           "Feature Set": row['Feature Set']
                      })
                      mlflow.log_metrics({
                           "cv_rmse": float(row["CV_RMSE"]),
                           "cv_std": float(row['CV_STD']),
                           "cv_r2": float(row['CV_R2']),
                           "train_rmse": float(row['Train_RMSE']),
                           "gap": float(row["Gap"])
                      })
        return result
def main():
        result = TrainPipeline().run()
        logger.info("training finished: %s", result)

if __name__ == "__main__":
        main()