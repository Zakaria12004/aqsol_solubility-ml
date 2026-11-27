import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("hello")

for alpha in [0.1, 1, 10.00]:
    with mlflow.start_run():
        mlflow.log_param("alpha", alpha)
        mlflow.log_metric("rmse", 1 + alpha * 0.05)
