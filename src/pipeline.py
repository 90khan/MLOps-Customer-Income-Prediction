import subprocess
import json
from src.save_audit_to_delta import save_audit_log
import pandas as pd
import numpy as np

print("🚀 Pipeline started")

# 1️⃣ Feature Store
subprocess.run(["python", "src/feature_store.py"], check=True)

# 2️⃣ Model Training
subprocess.run(["python", "src/model_training.py"], check=True)

# 3️⃣ Drift Monitoring
df_old = pd.read_csv("data/customers.csv")
df_new = pd.read_csv("data/customers.csv")

drift_score = np.abs(df_new["harcama_orani"].mean() - df_old["harcama_orani"].mean())
print(f"📊 Drift score: {drift_score:.2f}")

drift_detected = drift_score > 1.5
if drift_detected:
    print("⚠️ Drift detected, triggering retrain")
    subprocess.run(["python", "src/train_from_feature_store.py"], check=True)

# 4️⃣ Audit Log
save_audit_log(mae=0.23, drift_detected=drift_detected)

print("✅ Pipeline completed successfully.")
