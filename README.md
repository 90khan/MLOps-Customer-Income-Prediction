# 🧠 MLOps Customer Income Prediction

This project is an **end-to-end MLOps pipeline** example.
Goal: Build a model to **predict customer income** and manage:

* feature management,
* model training,
* drift detection,
* automatic retraining,
* CI/CD (GitHub Actions + Databricks),
* and monitoring via a Streamlit dashboard.

---

## 🚀 Features

| Component                     | Description                                   |
| ----------------------------- | --------------------------------------------- |
| 🧩 **Feature Store**          | Feature versioning with Spark + Delta         |
| 🧠 **Model Training**         | RandomForest + MLflow experiment tracking     |
| 🧭 **Drift Monitoring**       | Detect distribution drift in new data         |
| 🔁 **Auto-Retrain**           | Trigger retraining when drift is detected     |
| 📈 **Monitoring Dashboard**   | Live MAE & drift monitoring with Streamlit    |
| ⚙️ **CI/CD**                  | GitHub Actions + Databricks Repos integration |
| ☁️ **Databricks Integration** | Notebooks run directly on Databricks          |

---

## 🧱 Project Structure

```
mlops_customer_income/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── .github/
│   └── workflows/
│       ├── databricks_ci_cd.yml
│       ├── trigger_retrain_on_dispatch.yml
│       └── promote_to_prod.yml
├── notebooks/
│   ├── 1_feature_store.ipynb
│   ├── 2_model_training.ipynb
│   └── 3_drift_monitoring.ipynb
├── src/
│   ├── data_generation.py
│   ├── feature_store.py
│   ├── model_training.py
│   ├── train_from_feature_store.py
│   ├── drift_monitoring.py
│   ├── register_and_promote.py
│   ├── save_audit_to_delta.py
│   ├── pipeline.py
│   └── dashboard.py
├── scripts/
│   └── run_all_local.sh
└── data/
    └── (auto-generated)
```

---

## ⚙️ Setup

### 1️⃣ Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate  # Mac / Linux
# or
.\.venv\Scripts\activate  # Windows
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Set environment variables

Copy `.env.example`:

```bash
cp .env.example .env
```

Add your credentials:

```bash
DATABRICKS_HOST=https://adb-xxxx.azuredatabricks.net
DATABRICKS_TOKEN=dapiXXXXX
```

---

## 🧩 Creating the Feature Store

```bash
python src/data_generation.py
python src/feature_store.py
```

The following directory will be created:

```
feature_store/customers_features/
```

---

## 🧠 Model Training (MLflow Integration)

```bash
python src/model_training.py
```

After training, the model will be saved under:

```
mlruns/
└── 0/
    └── <run_id>/model/
```

---

## 🧭 Drift Monitoring and Auto-Retrain

When new data arrives, drift is automatically checked:

```bash
python src/drift_monitoring.py
```

If drift exceeds the threshold:

* `train_from_feature_store.py` is triggered
* Model is retrained
* Audit logs are saved (`data/audit_log.csv`)

---

## 📈 Dashboard (Streamlit)

Live metrics and drift monitoring panel:

```bash
streamlit run src/dashboard.py
```

Displays:

* Latest MAE
* Drift detection status
* Training history (graphically)

---

## ⚙️ CI/CD: GitHub Actions + Databricks

The project works with a **push → automatic deploy** approach.

### 🔹 CI/CD Pipeline

`.github/workflows/databricks_ci_cd.yml`:

1. Performs syntax checks on code push
2. Synchronizes with Databricks Repos via `databricks repos update`

---

## 📬 Developer Notes

* Optimized for running in Databricks.
* Local testing requires Spark and Delta Lake libraries.
* Dashboard tested with Streamlit 1.36+

---

## 🧾 License

This project is licensed under MIT.
See the `LICENSE` file for details.