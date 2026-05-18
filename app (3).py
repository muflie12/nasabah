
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
# KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="Prediksi Risiko Kredit",
    page_icon="💳",
    layout="wide"
)

# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

# =========================================================
# STYLE
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.stButton>button {
    width: 100%;
    background-color: #2563eb;
    color: white;
    border-radius: 12px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
}

.result-box {
    padding: 20px;
    border-radius: 15px;
    margin-top: 20px;
}

.high-risk {
    background-color: #ffe5e5;
    border-left: 8px solid red;
}

.low-risk {
    background-color: #e7ffe7;
    border-left: 8px solid green;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("📘 Tentang Aplikasi")

st.sidebar.info("""
Aplikasi ini digunakan untuk memprediksi 
risiko gagal bayar nasabah kartu kredit 
menggunakan algoritma K-Nearest Neighbors (KNN).

Fitur:
- Prediksi risiko kredit
- Probability score
- Threshold tuning
- KNN + SMOTE
""")

# =========================================================
# HEADER
# =========================================================

st.title("💳 Sistem Prediksi Risiko Gagal Bayar")

st.markdown("""
Aplikasi ini digunakan untuk memprediksi kemungkinan nasabah mengalami  
**gagal bayar kartu kredit** menggunakan algoritma  
**K-Nearest Neighbors (KNN)**.
""")

st.divider()

# =========================================================
# INPUT DATA
# =========================================================

st.subheader("📌 Input Data Nasabah")

col1, col2, col3 = st.columns(3)

# =========================================================
# COLUMN 1
# =========================================================

with col1:

    LIMIT_BAL = st.number_input(
        "Limit Kredit",
        min_value=10000,
        max_value=1000000,
        value=50000
    )

    SEX = st.selectbox(
        "Jenis Kelamin",
        options=[1, 2],
        format_func=lambda x:
        "Laki-laki" if x == 1 else "Perempuan"
    )

    EDUCATION = st.selectbox(
        "Pendidikan",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "S2/S3",
            2: "Universitas",
            3: "SMA",
            4: "Lainnya"
        }[x]
    )

    MARRIAGE = st.selectbox(
        "Status Pernikahan",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "Menikah",
            2: "Single",
            3: "Lainnya"
        }[x]
    )

    AGE = st.slider(
        "Umur",
        21,
        80,
        30
    )

# =========================================================
# COLUMN 2
# =========================================================

with col2:

    st.markdown("### Riwayat Pembayaran")

    PAY_0 = st.slider("PAY_0", -2, 8, 0)
    PAY_2 = st.slider("PAY_2", -2, 8, 0)
    PAY_3 = st.slider("PAY_3", -2, 8, 0)
    PAY_4 = st.slider("PAY_4", -2, 8, 0)
    PAY_5 = st.slider("PAY_5", -2, 8, 0)
    PAY_6 = st.slider("PAY_6", -2, 8, 0)

# =========================================================
# COLUMN 3
# =========================================================

with col3:

    st.markdown("### Tagihan")

    BILL_AMT1 = st.number_input("BILL_AMT1", value=5000)
    BILL_AMT2 = st.number_input("BILL_AMT2", value=4000)
    BILL_AMT3 = st.number_input("BILL_AMT3", value=3000)
    BILL_AMT4 = st.number_input("BILL_AMT4", value=2000)
    BILL_AMT5 = st.number_input("BILL_AMT5", value=1000)
    BILL_AMT6 = st.number_input("BILL_AMT6", value=500)

# =========================================================
# PEMBAYARAN
# =========================================================

st.subheader("💰 Jumlah Pembayaran")

pay1, pay2, pay3 = st.columns(3)

with pay1:
    PAY_AMT1 = st.number_input("PAY_AMT1", value=1000)
    PAY_AMT2 = st.number_input("PAY_AMT2", value=1000)

with pay2:
    PAY_AMT3 = st.number_input("PAY_AMT3", value=1000)
    PAY_AMT4 = st.number_input("PAY_AMT4", value=1000)

with pay3:
    PAY_AMT5 = st.number_input("PAY_AMT5", value=1000)
    PAY_AMT6 = st.number_input("PAY_AMT6", value=1000)

st.divider()

# =========================================================
# BUTTON PREDIKSI
# =========================================================

if st.button("🔍 Prediksi Risiko Kredit"):

    input_data = np.array([[
        LIMIT_BAL,
        SEX,
        EDUCATION,
        MARRIAGE,
        AGE,
        PAY_0,
        PAY_2,
        PAY_3,
        PAY_4,
        PAY_5,
        PAY_6,
        BILL_AMT1,
        BILL_AMT2,
        BILL_AMT3,
        BILL_AMT4,
        BILL_AMT5,
        BILL_AMT6,
        PAY_AMT1,
        PAY_AMT2,
        PAY_AMT3,
        PAY_AMT4,
        PAY_AMT5,
        PAY_AMT6
    ]])

    # =====================================================
    # SCALING
    # =====================================================

    input_scaled = scaler.transform(input_data)

    # =====================================================
    # PROBABILITY
    # =====================================================

    probability = model.predict_proba(input_scaled)[0][1]

    threshold = 0.3

    prediction = 1 if probability >= threshold else 0

    # =====================================================
    # HASIL
    # =====================================================

    st.subheader("📊 Hasil Prediksi")

    st.metric(
        label="Probabilitas Gagal Bayar",
        value=f"{probability:.2%}"
    )

    # =====================================================
    # PROGRESS BAR
    # =====================================================

    st.progress(float(probability))

    # =====================================================
    # RESULT
    # =====================================================

    if prediction == 1:

        st.markdown(f'''
        <div class="result-box high-risk">
        <h3>⚠️ Risiko Tinggi</h3>
        <p>Nasabah berpotensi mengalami gagal bayar.</p>
        </div>
        ''', unsafe_allow_html=True)

    else:

        st.markdown(f'''
        <div class="result-box low-risk">
        <h3>✅ Risiko Rendah</h3>
        <p>Nasabah tidak berpotensi mengalami gagal bayar.</p>
        </div>
        ''', unsafe_allow_html=True)

    # =====================================================
    # INTERPRETASI
    # =====================================================

    st.subheader("📝 Interpretasi")

    if probability >= 0.7:
        st.error("Risiko kredit sangat tinggi.")
    elif probability >= 0.5:
        st.warning("Risiko kredit sedang.")
    else:
        st.success("Risiko kredit relatif rendah.")

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption("""
Dibangun menggunakan:
- Python
- Streamlit
- Scikit-Learn
- K-Nearest Neighbors (KNN)
- SMOTE
- Threshold Tuning
""")
