# app.py - Aplikasi Prediksi Diabetes dengan Streamlit

import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

# ============================================================================
# KONFIGURASI HALAMAN
# ============================================================================

st.set_page_config(
    page_title="Prediksi Diabetes",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# LOAD MODEL
# ============================================================================

@st.cache_resource
def load_model():
    model_package = joblib.load('diabetes_model_package.pkl')
    return model_package

model_package = load_model()
model = model_package['model']
scaler = model_package['scaler']

# ============================================================================
# HEADER
# ============================================================================

st.title("Sistem Prediksi Diabetes")
st.markdown("*Model Machine Learning untuk Penilaian Risiko Diabetes*")
st.markdown("---")

# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.header("📋 Tentang Aplikasi")
    st.markdown("""
    Aplikasi ini adalah model machine learning yang dilatih menggunakan 
    **Dataset Diabetes Pima Indian**.
    
    **Detail Model:**
    - Algoritma: AdaBoost
    - Akurasi: 75.32%
    - F1-Score: 0.63
    - AUC-ROC: 79.90%
    
    **⚠️ Disclaimer:**
    Model ini hanya untuk tujuan **skrining saja** dan TIDAK boleh digunakan 
    untuk diagnosis klinis. Selalu konsultasikan dengan profesional kesehatan.
    """)
    
    st.markdown("---")
    st.markdown("**Dibuat:** Januari 2025")
    st.markdown("**Framework:** Streamlit + Scikit-learn")

# ============================================================================
# KONTEN UTAMA
# ============================================================================

tab1, tab2, tab3 = st.tabs([" Prediksi", "📊 Info Model", "📚 Bantuan"])

# ============================================================================
# TAB 1: PREDIKSI
# ============================================================================

with tab1:
    st.header("Informasi Pasien")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        pregnancies = st.number_input(
            "Jumlah Kehamilan",
            min_value=0,
            max_value=20,
            value=6,
            help="Berapa kali hamil"
        )
    
    with col2:
        glucose = st.number_input(
            "Glukosa",
            min_value=0,
            max_value=200,
            value=148,
            help="Konsentrasi glukosa plasma (mg/dL)"
        )
    
    with col3:
        blood_pressure = st.number_input(
            "Tekanan Darah",
            min_value=0,
            max_value=150,
            value=72,
            help="Tekanan darah diastolik (mm Hg)"
        )
    
    with col4:
        skin_thickness = st.number_input(
            "Ketebalan Kulit",
            min_value=0,
            max_value=100,
            value=35,
            help="Ketebalan lipatan kulit trisep (mm)"
        )
    
    col5, col6, col7, col8 = st.columns(4)
    
    with col5:
        insulin = st.number_input(
            "Insulin",
            min_value=0,
            max_value=850,
            value=0,
            help="Tingkat insulin serum (mu U/ml)"
        )
    
    with col6:
        bmi = st.number_input(
            "BMI (Indeks Massa Tubuh)",
            min_value=0.0,
            max_value=70.0,
            value=33.6,
            step=0.1,
            help="Body Mass Index"
        )
    
    with col7:
        dpf = st.number_input(
            "Fungsi Pedigri Diabetes",
            min_value=0.0,
            max_value=3.0,
            value=0.627,
            step=0.001,
            help="Riwayat keluarga diabetes"
        )
    
    with col8:
        age = st.number_input(
            "Usia",
            min_value=0,
            max_value=120,
            value=50,
            help="Usia dalam tahun"
        )
    
    # ========================================================================
    # PREDIKSI
    # ========================================================================
    
    st.markdown("---")
    
    if st.button("Buat Prediksi", use_container_width=True, type="primary"):
        # Siapkan features
        features = np.array([[
            pregnancies, glucose, blood_pressure, skin_thickness,
            insulin, bmi, dpf, age
        ]])
        
        # Scale
        features_scaled = scaler.transform(features)
        
        # Prediksi
        prediction_proba = model.predict_proba(features_scaled)[0]
        prob_no_diabetes = prediction_proba[0]
        prob_diabetes = prediction_proba[1]
        
        # Threshold
        threshold = 0.25
        prediction = 1 if prob_diabetes >= threshold else 0
        confidence = max(prediction_proba)
        
        # Tampilkan hasil
        st.markdown("---")
        st.subheader("Hasil Prediksi")
        
        col_result1, col_result2 = st.columns(2)
        
        with col_result1:
            if prediction == 1:
                st.error("⚠️ RISIKO TINGGI - Kemungkinan Diabetes")
                risk_label = "RISIKO TINGGI"
                risk_color = "red"
            else:
                st.success("✅ RISIKO RENDAH - Tidak Ada Diabetes")
                risk_label = "RISIKO RENDAH"
                risk_color = "green"
        
        with col_result2:
            st.metric("Tingkat Kepercayaan", f"{confidence*100:.1f}%")
        
        # Breakdown probabilitas
        st.markdown("#### Rincian Probabilitas")
        
        col_prob1, col_prob2 = st.columns(2)
        
        with col_prob1:
            st.metric("Tidak Ada Diabetes", f"{prob_no_diabetes*100:.2f}%")
        
        with col_prob2:
            st.metric("Ada Diabetes", f"{prob_diabetes*100:.2f}%")
        
        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob_diabetes*100,
            title={'text': "Risiko Diabetes (%)"},
            delta={'reference': 25},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 25], 'color': "lightgreen"},
                    {'range': [25, 50], 'color': "lightyellow"},
                    {'range': [50, 75], 'color': "lightsalmon"},
                    {'range': [75, 100], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 25
                }
            }
        ))
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Disclaimer
        st.warning(
            "⚠️ **PENTING:** Prediksi ini hanya untuk tujuan skrining. "
            "Silakan berkonsultasi dengan profesional kesehatan untuk diagnosis yang tepat.",
            icon="⚠️"
        )

# ============================================================================
# TAB 2: INFO MODEL
# ============================================================================

with tab2:
    st.header("Informasi Model")
    
    col_info1, col_info2 = st.columns(2)
    
    with col_info1:
        st.subheader("Metrik Performa")
        metrics_data = {
            "Metrik": ["Akurasi", "Presisi", "Recall", "F1-Score", "AUC-ROC"],
            "Nilai": ["(75.32%", "65.79%", "61.73%", "0.6369", "79.90%"]
        }
        st.dataframe(
            pd.DataFrame(metrics_data),
            use_container_width=True,
            hide_index=True
        )
    
    with col_info2:
        st.subheader("Detail Model")
        details = """
        - **Algoritma:** AdaBoost Classifier
        - **Optimasi:** Optuna (100 trial)
        - **Dataset:** Diabetes Pima Indian
        - **Sampel:** 768
        - **Fitur:** 8
        - **Kelas:** 2 (Tidak Ada Diabetes, Ada Diabetes)
        - **Waktu Training:** ~12 menit
        """
        st.markdown(details)
    
    st.markdown("---")
    
    st.subheader("Pentingnya Fitur")
    st.markdown("""
    Faktor-faktor kunci untuk prediksi diabetes:
    1. **Glukosa** - Konsentrasi glukosa plasma
    2. **BMI** - Indeks Massa Tubuh
    3. **Usia** - Usia pasien
    4. **Insulin** - Tingkat insulin serum
    5. **Fungsi Pedigri Diabetes** - Riwayat keluarga
    """)
    
    st.markdown("---")
    
    st.subheader("Keterbatasan Model")
    st.warning("""
    ⚠️ **Keterbatasan Penting:**
    - Model memiliki tingkat false negative yang tinggi (31 kasus terlewat dalam test set)
    - Output probabilitas rendah menunjukkan ketidakpastian model
    - TIDAK cocok untuk diagnosis klinis
    - Hanya boleh digunakan sebagai alat skrining
    - Selalu konsultasikan dengan profesional kesehatan
    """)

# ============================================================================
# TAB 3: BANTUAN
# ============================================================================

with tab3:
    st.header("Bantuan & Informasi")
    
    st.subheader("❓ Apa itu aplikasi ini?")
    st.markdown("""
    Ini adalah aplikasi machine learning yang memprediksi kemungkinan seseorang 
    menderita diabetes berdasarkan metrik kesehatan pasien. Model ini menggunakan 
    classifier AdaBoost yang dilatih pada dataset Diabetes Pima Indian.
    """)
    
    st.subheader("❓ Bagaimana cara menggunakan?")
    st.markdown("""
    1. Masukkan informasi kesehatan pasien di tab **Prediksi**
    2. Klik tombol "Buat Prediksi"
    3. Lihat penilaian risiko dan probabilitas
    4. Konsultasikan dengan profesional kesehatan untuk diagnosis
    """)
    
    st.subheader("❓ Apa arti hasilnya?")
    st.markdown("""
    - **Risiko Diabetes (%):** Probabilitas pasien menderita diabetes
    - **Tingkat Kepercayaan:** Seberapa yakin model dengan prediksinya
    - **Threshold:** Default 25% (bisa disesuaikan)
    
    **Interpretasi:**
    - Risiko < 25%: RISIKO RENDAH
    - Risiko ≥ 25%: RISIKO TINGGI
    """)
    
    st.subheader("❓ Disclaimer Penting")
    st.error("""
    **⚠️ DISCLAIMER PENTING:**
    
    Model ini hanya untuk tujuan **edukasi dan skrining SAJA**.
    
    - TIDAK disetujui untuk diagnosis klinis
    - TIDAK boleh menggantikan saran profesional medis
    - Selalu konsultasikan dengan profesional kesehatan
    - Hasil mungkin memiliki tingkat false negative yang tinggi
    - Gunakan dengan kebijaksanaan Anda sendiri
    """)
    
    st.subheader("📞 Kontak & Sumber")
    st.markdown("""
    - **GitHub:** [Link GitHub Anda]
    - **Email:** [Email Anda]
    - **Dataset:** PIMA Indian Diabetes Dataset
    - **Framework:** Streamlit, Scikit-learn, Optuna
    """)

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p style='color: gray; font-size: 12px;'>
        © 2025 Sistem Prediksi Diabetes | 
        Tujuan Edukasi | 
        Bukan untuk Penggunaan Klinis
    </p>
</div>
""", unsafe_allow_html=True)