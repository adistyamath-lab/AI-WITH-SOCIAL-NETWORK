# Deteksi Emosi pada Komentar Media Sosial Berbahasa Indonesia

Proyek UAS Pengantar Kecerdasan Buatan (tema: AI di social network).

## Deskripsi
Klasifikasi emosi (angry, fear, happy, love, sad) dari teks komentar
menggunakan TF-IDF dengan Naive Bayes, Logistic Regression, dan SVM.

## Struktur Repository
AI-WITH-SOCIAL-NETWORK/
├── data/
│   └── deteksi emosi.csv
├── models/
│   └── (file model terbaru Anda)
├── src/
│   ├── predict.py
│   ├── preprocess.py
│   └── train.py
├── app.py
├── README.md
└── requirements.txt

## Cara Menjalankan
```bash
git clone https://github.com/adistyamath-lab/AI-WITH-SOCIAL-NETWORK.git
cd AI-WITH-SOCIAL-NETWORK

python -m venv venv
venv\Scripts\activate        
python -m pip install -r requirements.txt          
python src/train.py        # melatih model  
streamlit run app.py       # demo
```

## Sumber & Pembuatan Data:
- Generasi Awal (Sintetis): Sebagian besar data awal dihasilkan menggunakan bantuan AI (Claude AI) untuk mencakup berbagai variasi ekspresi emosi.
- Pengayaan Manual: Dataset kemudian ditambahkan dan disesuaikan secara manual dengan kosakata, gaya bahasa sehari-hari, serta ungkapan populer berbahasa Indonesia agar model lebih akurat mengenali konteks percakapan lokal.

## Hasil
Model,Accuracy,Macro F1
Naive Bayes,0.519,0.513
Logistic Regression,0.667,0.646
SVM,0.667,0.646
![Confusion Matrix](results/confusion_matrix.png)

## Etika
Model hanya memperkirakan emosi dari teks, bukan membaca perasaan asli seseorang. Hasilnya memiliki kemungkinan melesat. 

## Anggota Kelompok
Adistya Trias Romadhona (21108052610001)
Amel Galuh Lukhita (21108052610012)
Aziz Sugiyantoro Putro (21108052610022)
Chelsea Novita Aulia (21108052610029)
