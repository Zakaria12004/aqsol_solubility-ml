from pathlib import Path

import mlflow
from mlflow import MlflowClient

db = Path(__file__).resolve().parents[1] / "mlflow.db"

mlflow.set_tracking_uri(f"sqlite:///{db}")
client = MlflowClient()
client.set_registered_model_alias("aqsol_solubility", "champion", 1)

model = mlflow.sklearn.load_model("models:/aqsol_solubility@champion")

print(type(model))
