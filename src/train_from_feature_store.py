import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

print("🚀 Retraining model...")

df = pd.read_csv("data/customers.csv")
X = df.drop("gelir", axis=1)
y = df["gelir"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

with mlflow.start_run(run_name="auto_retrain"):
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mlflow.log_metric("mae", mae)
    mlflow.sklearn.log_model(model, "model")

print("✅ Retrain complete.")
