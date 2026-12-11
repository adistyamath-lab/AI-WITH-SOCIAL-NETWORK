import os
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import (classification_report, f1_score,
                             confusion_matrix, accuracy_score)
from preprocess import clean_text

DATA = "data/deteksi emosi.csv"
print("Memakai dataset:", DATA)

df = pd.read_csv(DATA)
TEXT_COL = next(c for c in ["tweet", "text", "komentar"] if c in df.columns)
LABEL_COL = "label"

df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
df["clean"] = df[TEXT_COL].apply(clean_text)
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df[LABEL_COL], test_size=0.2,
    random_state=42, stratify=df[LABEL_COL])


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=1)


models = {
    "Naive Bayes": make_pipeline(tfidf(), ComplementNB()),
    "Logistic Regression": make_pipeline(
        tfidf(), LogisticRegression(max_iter=1000, class_weight="balanced")),
    "SVM": make_pipeline(tfidf(), LinearSVC(class_weight="balanced")),
}

rows, best_name, best_f1, best_pred = [], None, -1, None
for name, m in models.items():
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    f1 = f1_score(y_test, pred, average="macro")
    rows.append({"Model": name,
                 "Accuracy": accuracy_score(y_test, pred),
                 "Macro F1": f1})
    print(f"\n=== {name} ===")
    print(classification_report(y_test, pred, zero_division=0))
    if f1 > best_f1:
        best_name, best_f1, best_pred = name, f1, pred

# Refit on all labeled data before saving models for prediction.
for model in models.values():
    model.fit(df["clean"], df[LABEL_COL])

res = pd.DataFrame(rows).round(3)
print(res)
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)
res.to_csv("results/perbandingan_model.csv", index=False)

labels = sorted(df[LABEL_COL].unique())
cm = confusion_matrix(y_test, best_pred, labels=labels)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels,
            yticklabels=labels, cmap="Blues")
plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Prediksi")
plt.ylabel("Sebenarnya")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=150)

joblib.dump(models["Logistic Regression"], "models/lr.joblib")
joblib.dump(models[best_name], "models/best.joblib")
print("Model terbaik:", best_name)
