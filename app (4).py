
# =========================================================
# IMPORT LIBRARY
# =========================================================

# Library utama
import pandas as pd
import numpy as np

# Visualisasi
import matplotlib.pyplot as plt
import seaborn as sns

# Penyimpanan model
import joblib

# Streamlit
import streamlit as st

# =========================================================
# SCIKIT-LEARN
# =========================================================

# Split data
from sklearn.model_selection import train_test_split

# Normalisasi data
from sklearn.preprocessing import StandardScaler

# Feature selection
from sklearn.feature_selection import SelectKBest, f_classif

# Algoritma KNN
from sklearn.neighbors import KNeighborsClassifier

# Evaluasi model
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    auc
)

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(
    page_title="Credit Risk AI Dashboard",
    page_icon="💳",
    layout="wide"
)

# =========================================================
# LOAD MODEL
# =========================================================
model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

# =========================================================
# CSS MODERN UI
# =========================================================
st.markdown("""
<style>

body {
    background-color: #0f172a;
}

.main {
    background-color: #f8fafc;
}

h1, h2, h3 {
    color: #0f172a;
}

.block-container {
    padding: 2rem 2rem 2rem 2rem;
}

.card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.08);
}

.big-title {
    font-size: 34px;
    font-weight: bold;
    color: #1e3a8a;
}

.stButton>button {
    background: linear-gradient(90deg, #2563eb, #1d4ed8);
    color: white;
    border-radius: 12px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
}

.result-high {
    background: #fee2e2;
    padding: 20px;
    border-radius: 15px;
    border-left: 8px solid red;
}

.result-low {
    background: #dcfce7;
    padding: 20px;
    border-radius: 15px;
    border-left: 8px solid green;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================
st.markdown("<div class='big-title'>💳 Credit Risk AI Dashboard</div>", unsafe_allow_html=True)
st.write("Prediksi risiko gagal bayar nasabah dengan Machine Learning (KNN)")

st.divider()

# =========================================================
# INPUT LAYOUT
# =========================================================
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 👤 Data Nasabah")

    LIMIT_BAL = st.number_input("Limit Kredit", 10000, 1000000, 50000)
    SEX = st.selectbox("Jenis Kelamin", [1, 2], format_func=lambda x: "Laki-laki" if x==1 else "Perempuan")
    EDUCATION = st.selectbox("Pendidikan", [1,2,3,4])
    MARRIAGE = st.selectbox("Status", [1,2,3])
    AGE = st.slider("Umur", 21, 80, 30)

with col2:
    st.markdown("### 📉 Payment History")

    PAY_0 = st.slider("PAY_0", -2, 8, 0)
    PAY_2 = st.slider("PAY_2", -2, 8, 0)
    PAY_3 = st.slider("PAY_3", -2, 8, 0)
    PAY_4 = st.slider("PAY_4", -2, 8, 0)
    PAY_5 = st.slider("PAY_5", -2, 8, 0)
    PAY_6 = st.slider("PAY_6", -2, 8, 0)

with col3:
    st.markdown("### 💰 Billing")

    BILL_AMT1 = st.number_input("Bill 1", value=5000)
    BILL_AMT2 = st.number_input("Bill 2", value=4000)
    BILL_AMT3 = st.number_input("Bill 3", value=3000)
    BILL_AMT4 = st.number_input("Bill 4", value=2000)
    BILL_AMT5 = st.number_input("Bill 5", value=1000)
    BILL_AMT6 = st.number_input("Bill 6", value=500)

st.divider()

# =========================================================
# BUTTON
# =========================================================
if st.button("🚀 ANALISIS RISIKO KREDIT"):

    input_data = np.array([[
        LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
        PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
        BILL_AMT1, BILL_AMT2, BILL_AMT3,
        BILL_AMT4, BILL_AMT5, BILL_AMT6
    ]])

    input_scaled = scaler.transform(input_data)

    probability = model.predict_proba(input_scaled)[0][1]
    threshold = 0.3
    prediction = 1 if probability >= threshold else 0

    st.subheader("📊 Hasil Analisis")

    colA, colB = st.columns(2)

    with colA:
        st.metric("Probabilitas Risiko", f"{probability:.2%}")

    with colB:
        st.progress(float(probability))

    if prediction == 1:
        st.markdown(f"""
        <div class='result-high'>
        <h3>⚠️ Risiko Tinggi</h3>
        <p>Nasabah berpotensi gagal bayar.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='result-low'>
        <h3>✅ Risiko Rendah</h3>
        <p>Nasabah aman.</p>
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# FOOTER
# =========================================================
st.divider()
st.caption("AI Credit Risk App • KNN Model • Streamlit Dashboard")
