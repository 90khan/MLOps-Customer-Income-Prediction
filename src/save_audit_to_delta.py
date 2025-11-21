import pandas as pd
import os
from datetime import datetime

def save_audit_log(mae, drift_detected=False):
    os.makedirs("data", exist_ok=True)
    log_path = "data/audit_log.csv"

    new_entry = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mae": mae,
        "drift_detected": drift_detected
    }])

    if os.path.exists(log_path):
        df = pd.read_csv(log_path)
        df = pd.concat([df, new_entry], ignore_index=True)
    else:
        df = new_entry

    df.to_csv(log_path, index=False)
    print(f"📝 Audit log updated: {log_path}")
