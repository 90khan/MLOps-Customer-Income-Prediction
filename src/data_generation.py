import pandas as pd
import numpy as np
import os

np.random.seed(42)

N = 10000
data = {
    "yas": np.random.randint(18, 70, N),
    "gelir": np.random.normal(5000, 1500, N).astype(int),
    "harcama_orani": np.random.uniform(0.2, 1.0, N),
    "kredi_skoru": np.random.randint(300, 850, N),
    "medeni_durum": np.random.choice(["Evli", "Bekar"], N)
}

df = pd.DataFrame(data)
os.makedirs("data", exist_ok=True)
df.to_csv("data/customers.csv", index=False)
print("✅ Data created: data/customers.csv")
