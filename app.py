import os
import sys
sys.path.append("src")
import pandas as pd
import streamlit as st

st.title("Deteksi Emosi pada Komentar")
st.caption("Hasil adalah kecenderungan emosi dari teks, "
           "bukan penilaian kondisi asli seseorang.")

if not os.path.exists("models/lr.joblib"):
    st.error("Model belum ada. Jalankan dulu: python src/train.py")
    st.stop()

from predict import predict_emotion

text = st.text_area("Tulis komentar", height=120)
if st.button("Analisis") and text.strip():
    result = predict_emotion(text)
    top = next(iter(result))
    st.subheader(f"Emosi dominan: {top} ({result[top]:.0%})")
    st.bar_chart(pd.Series(result))

