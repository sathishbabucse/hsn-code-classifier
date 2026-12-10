"""
Train, save, load and use the final HSN classifier.

Final model (chosen in notebooks/02_model_training_and_evaluation.ipynb):
    TF-IDF (word + character)  ->  Linear SVM  wrapped in CalibratedClassifierCV

A plain SVM gives a score, not a probability. CalibratedClassifierCV fits a small
logistic (sigmoid / Platt) curve on top of the SVM scores using cross-validation,
so we can show "confidence %" for the top-3 codes.

Run:  python src/model.py          (trains on the full dataset and saves models/hsn_model.joblib)
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from features import make_vectorizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "hsn_dataset.csv"
HEADINGS = ROOT / "data" / "processed" / "hsn_headings.csv"
MODEL_PATH = ROOT / "models" / "hsn_model.joblib"

BEST_C = 1.0   # regularisation strength picked by k-fold cross-validation in notebook 02


def build_pipeline(C: float = BEST_C) -> Pipeline:
    svm = LinearSVC(C=C)
    return Pipeline([
        ("tfidf", make_vectorizer()),
        ("clf", CalibratedClassifierCV(svm, method="sigmoid", cv=3, ensemble=False)),
    ])


def train_and_save(path: Path = MODEL_PATH, C: float = BEST_C) -> Pipeline:
    df = pd.read_csv(DATA, dtype=object)
    pipe = build_pipeline(C).fit(df["description"], df["hsn4"])
    for _, vec in pipe.named_steps["tfidf"].transformer_list:
        vec.stop_words_ = None          # drop the list of pruned words: only kept for inspection, saves space
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path, compress=3)
    print(f"Model trained on {len(df):,} rows and saved to {path}")
    return pipe


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    """Load the saved model; retrain if it is missing or was saved by another sklearn version."""
    try:
        return joblib.load(path)
    except Exception:
        return train_and_save(path)


def load_headings() -> pd.DataFrame:
    return pd.read_csv(HEADINGS, dtype=str).set_index("hsn4")


def predict_top_k(model: Pipeline, text: str, k: int = 3) -> list:
    """Return the k most likely 4-digit headings with confidence (0-1)."""
    proba = model.predict_proba([text])[0]
    classes = model.classes_
    top = np.argsort(proba)[::-1][:k]
    return [{"hsn4": classes[i], "confidence": float(proba[i])} for i in top]


if __name__ == "__main__":
    m = train_and_save()
    for q in ["satellite ring interface", "lithium ion battery for spacecraft", "laptop 16GB RAM"]:
        print(q, "->", predict_top_k(m, q))
