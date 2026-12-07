"""Predict the top-3 primary tags of one or more titles with either saved model.

    python predict.py ml   "How do I parse JSON in C#?"
    python predict.py bert "How do I parse JSON in C#?" "jQuery click event not firing"
"""

import sys

import numpy as np

from data import ROOT

ML_PATH = ROOT / "models" / "stackoverflow_tfidf_logreg_Oscar_Hunaut.joblib"
BERT_DIR = ROOT / "models" / "stackoverflow_bert_Oscar_Hunaut"


def predict_ml(titles):
    import joblib

    import tokenization  # noqa: F401  (the saved pipeline references tokenization.tokenize)

    # joblib uses pickle: only load model files you produced yourself (here: train_ml.py).
    model = joblib.load(ML_PATH)
    return model.predict_proba(titles), list(model.classes_)


def predict_bert(titles):
    import os

    import torch

    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR).eval()
    with torch.no_grad():
        enc = tokenizer(titles, padding=True, truncation=True, max_length=64, return_tensors="pt")
        probs = torch.softmax(model(**enc).logits, dim=-1).numpy()
    return probs, [model.config.id2label[i] for i in range(probs.shape[1])]


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("ml", "bert"):
        sys.exit(__doc__)
    titles = sys.argv[2:]
    probs, classes = (predict_ml if sys.argv[1] == "ml" else predict_bert)(titles)
    for title, row in zip(titles, probs):
        top = np.argsort(-row)[:3]
        print(title)
        print("   " + ", ".join(f"{classes[i]} ({row[i]:.2f})" for i in top))


if __name__ == "__main__":
    main()
