import os
import sys
sys.path.append("src")
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Deteksi Emosi", page_icon="🐱")

# ---------- Pengaturan maskot ----------
# Kalau ada gambar assets/mascot_<emosi>.png (atau .gif), gambar itu dipakai.
# Kalau tidak ada, dipakai emoji sebagai maskot cadangan.
MASCOT = {
    "angry": {"emoji": "😾", "color": "#FDE2E1", "text": "Grrr... sepertinya ada yang kesal. Tarik napas dulu, ya!"},
    "fear":  {"emoji": "🙀", "color": "#EDE7F6", "text": "Aduh, kelihatannya ada yang bikin cemas. Pelan-pelan saja."},
    "happy": {"emoji": "😸", "color": "#FFF6CC", "text": "Yay! Komentar ini terasa ceria banget!"},
    "love":  {"emoji": "😻", "color": "#FCE4EC", "text": "Aww, penuh rasa sayang nih!"},
    "sad":   {"emoji": "😿", "color": "#E3F2FD", "text": "Hmm, terasa sedih. Semoga harimu segera membaik."},
}
DEFAULT = {"emoji": "🐱", "color": "#F2F2F2", "text": "Halo! Tulis komentar, nanti aku tebak emosinya."}


def show_mascot(emotion=None, confidence=None):
    data = MASCOT.get(emotion, DEFAULT)
    col1, col2 = st.columns([1, 3])
    with col1:
        key = emotion if emotion else "sleepy"   # maskot sapaan = si pengantuk
        img = next((f"assets/mascot_{key}{ext}" for ext in (".png", ".gif", ".jpg")
                    if os.path.exists(f"assets/mascot_{key}{ext}")), None)
        if img:
            st.image(img, width=150)
        else:
            st.markdown(f"<div style='font-size:90px;text-align:center'>{data['emoji']}</div>",
                        unsafe_allow_html=True)
    with col2:
        title = f"Emosi dominan: <b>{emotion}</b> ({confidence:.0%})" if emotion else "Maskot Emosi"
        st.markdown(
            f"<div style='background:{data['color']};padding:16px 20px;border-radius:16px;"
            f"color:#222'><div style='font-size:18px'>{title}</div>"
            f"<div style='margin-top:6px'>{data['text']}</div></div>",
            unsafe_allow_html=True)


# ---------- Halaman utama ----------
st.title("Deteksi Emosi pada Komentar")
st.caption("Hasil adalah kecenderungan emosi dari teks, "
           "bukan penilaian kondisi asli seseorang.")

if not os.path.exists("models/lr.joblib"):
    st.error("Model belum ada. Jalankan dulu: python src/train.py")
    st.stop()

from predict import predict_emotion

text = st.text_area("Tulis komentar", height=120)
analyzed = st.button("Analisis") and text.strip()

if analyzed:
    result = predict_emotion(text)
    top = next(iter(result))
    show_mascot(top, result[top])
    st.write("")
    st.bar_chart(pd.Series(result))
else:
    show_mascot()
