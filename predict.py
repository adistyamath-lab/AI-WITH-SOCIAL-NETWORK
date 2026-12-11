import os
import joblib
from preprocess import clean_text

_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "lr.joblib")
_model = None


def predict_emotion(text):
    """Return dict {emosi: probabilitas}, diurutkan dari tertinggi."""
    global _model
    if _model is None:
        _model = joblib.load(_PATH)
    probs = _model.predict_proba([clean_text(text)])[0]
    result = dict(zip(_model.classes_, probs))
    return dict(sorted(result.items(), key=lambda x: x[1], reverse=True))


if __name__ == "__main__":
    print(predict_emotion("capek banget hari ini, pengen nangis rasanya"))
