import mlflow
from mlflow.tracking import MlflowClient
import os

mlflow.set_tracking_uri("file:./mlruns")

MODEL_NAME = "GelirTahminModeli_AUTO"

client = MlflowClient()
runs = client.search_runs(experiment_ids=["0"], order_by=["metrics.mae ASC"], max_results=1)
if not runs:
    raise Exception("No MLflow runs found!")

best_run = runs[0]
best_run_id = best_run.info.run_id
print(f"🏆 Best run: {best_run_id} (MAE={best_run.data.metrics['mae']:.2f})")

model_uri = f"runs:/{best_run_id}/model"
mv = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)

client.transition_model_version_stage(
    name=MODEL_NAME,
    version=mv.version,
    stage="Staging",
    archive_existing_versions=True
)

print(f"✅ Model registered as '{MODEL_NAME}', version={mv.version}, stage=Staging")

# İsteğe bağlı olarak Production’a geçir
PROMOTE_TO_PROD = os.getenv("PROMOTE_TO_PROD", "false").lower() == "true"
if PROMOTE_TO_PROD:
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=mv.version,
        stage="Production",
        archive_existing_versions=True
    )
    print(f"🚀 Model promoted to Production: {MODEL_NAME} (v{mv.version})")
