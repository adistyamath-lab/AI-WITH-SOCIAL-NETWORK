# Dataset

Taruh dataset emosi di folder ini dengan nama `emot.csv` (contoh: EmoT dari IndoNLU / Kaggle).
Kolom yang dibaca: `tweet` (atau `text`/`komentar`) dan `label`.

Jika `emot.csv` tidak ada, `train.py` otomatis memakai `sample_emot.csv`
(data contoh kecil, hanya untuk mengetes bahwa kode berjalan).

Data pribadi (misalnya chat asli) taruh di `data/private/` karena sudah di-ignore oleh Git.
