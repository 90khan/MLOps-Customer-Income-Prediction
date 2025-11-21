import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="MLOps Dashboard", layout="wide")
st.title("📊 Customer Income Prediction — MLOps Dashboard")

col1, col2 = st.columns(2)

# Drift score göstergesi
if os.path.exists("data/audit_log.csv"):
    df = pd.read_csv("data/audit_log.csv")
    last = df.iloc[-1]
    with col1:
        st.metric("Son MAE", f"{last['mae']:.2f}")
        st.metric("Son Drift Durumu", "Evet ⚠️" if last['drift_detected'] else "Hayır ✅")
    with col2:
        st.line_chart(df["mae"], y_label="MAE", x_label="Eğitim Adımı")
else:
    st.warning("Henüz audit log bulunamadı. Pipeline’ı çalıştırın.")
