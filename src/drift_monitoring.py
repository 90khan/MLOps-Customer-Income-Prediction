import pandas as pd
import numpy as np
import os
import requests
import subprocess
from dotenv import load_dotenv

load_dotenv()

old_data = pd.read_csv("data/customers.csv")
new_data = pd.read_csv("data/customers.csv")  # demo amaçlı aynı veri

drift_results = {
    "harcama_orani": np.abs(old_data["harcama_orani"].mean() - new_data["harcama_orani"].mean()),
    "yas": np.abs(old_data["yas"].mean() - new_data["yas"].mean())
}

threshold = 1.5
if any(v > threshold for v in drift_results.values()):
    print("⚠️ Drift detected — retraining triggered!")
    subprocess.run(["python", "src/train_from_feature_store.py"])
else:
    print("✅ No drift detected.")
