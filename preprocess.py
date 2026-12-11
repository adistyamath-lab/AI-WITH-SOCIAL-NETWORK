import re

SLANG = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "gk": "tidak",
    "bgt": "banget", "bngt": "banget", "yg": "yang", "dg": "dengan",
    "dgn": "dengan", "udh": "sudah", "udah": "sudah", "sdh": "sudah",
    "tdk": "tidak", "krn": "karena", "jg": "juga", "aja": "saja",
    "kmu": "kamu", "km": "kamu", "gw": "saya", "gue": "saya", "aku": "saya",
}


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # hapus URL
    text = re.sub(r"@\w+", " ", text)               # hapus mention
    text = text.replace("#", " ")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)      # "bangettt" -> "banget"
    text = re.sub(r"[^\w\s]", " ", text)            # hapus tanda baca
    words = [SLANG.get(w, w) for w in text.split()]
    return " ".join(words)
