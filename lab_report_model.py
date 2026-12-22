"""Research-only classifier for the included structured diabetes lab dataset."""
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "lab" / "diabetes.csv"
MODEL_PATH = BASE_DIR / "models" / "lab_report_demo.joblib"
FEATURES = ["Age", "Gender", "BMI", "Chol", "TG", "HDL", "LDL", "Cr", "BUN"]
TARGET = "Diagnosis"


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing required dataset columns: {', '.join(missing)}")

    result = frame[FEATURES].copy()
    gender = result["Gender"].astype(str).str.strip().str.lower()
    gender_values = {"f": 0, "female": 0, "m": 1, "male": 1}
    invalid_gender = ~gender.isin(gender_values)
    if invalid_gender.any():
        raise ValueError("Gender must be encoded as F/M or Female/Male")
    result["Gender"] = gender.map(gender_values)
    for column in FEATURES:
        if column != "Gender":
            result[column] = pd.to_numeric(result[column], errors="coerce")
    return result.replace([np.inf, -np.inf], np.nan)


def train() -> dict:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training CSV not found: {DATA_PATH}")
    frame = pd.read_csv(DATA_PATH)
    frame = frame.drop(
        columns=[column for column in frame.columns if str(column).startswith("Unnamed:")],
        errors="ignore",
    )
    if TARGET not in frame.columns:
        raise ValueError(f"Training CSV must contain a '{TARGET}' target column")

    labels = pd.to_numeric(frame[TARGET], errors="coerce")
    valid = labels.isin([0, 1])
    frame, labels = frame.loc[valid], labels.loc[valid].astype(int)
    x = _features(frame)
    nonempty = x.notna().any(axis=1)
    x, labels = x.loc[nonempty], labels.loc[nonempty]
    if labels.nunique() != 2:
        raise ValueError("Training data must include both Diagnosis labels 0 and 1")

    x_train, x_test, y_train, y_test = train_test_split(
        x, labels, test_size=0.2, random_state=42, stratify=labels
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predicted = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
        "test_rows": int(len(y_test)),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "features": FEATURES,
        "target": TARGET,
        "source": "Kaggle simaanjali/diabetes-classification-dataset (CC0)",
        "metrics": metrics,
    }, MODEL_PATH)
    print(f"Saved research model: {MODEL_PATH}")
    print(f"Held-out metrics: {metrics}")
    return metrics


def load():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def evaluate_bundle(bundle: dict) -> dict:
    """Evaluate a saved model on the same fixed held-out split used at training."""
    frame = pd.read_csv(DATA_PATH)
    frame = frame.drop(
        columns=[c for c in frame.columns if str(c).startswith("Unnamed:")], errors="ignore"
    )
    labels = pd.to_numeric(frame[TARGET], errors="coerce")
    valid = labels.isin([0, 1])
    frame, labels = frame.loc[valid], labels.loc[valid].astype(int)
    x = _features(frame)
    nonempty = x.notna().any(axis=1)
    x, labels = x.loc[nonempty], labels.loc[nonempty]
    _, x_test, _, y_test = train_test_split(
        x, labels, test_size=0.2, random_state=42, stratify=labels
    )
    probabilities = bundle["model"].predict_proba(x_test)[:, 1]
    predicted = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
        "test_rows": int(len(y_test)),
    }


def predict_csv(file_bytes: bytes, bundle: dict) -> tuple[int, float]:
    frame = pd.read_csv(BytesIO(file_bytes))
    frame = frame.drop(
        columns=[column for column in frame.columns if str(column).startswith("Unnamed:")],
        errors="ignore",
    )
    if TARGET in frame.columns:
        raise ValueError(
            "Remove the Diagnosis label from the uploaded row; this field is the training target."
        )
    if len(frame) != 1:
        raise ValueError("Upload a CSV with exactly one patient row for this demo.")
    x = _features(frame)
    if x.isna().any().any():
        raise ValueError("All nine model features must have numeric values.")
    model = bundle["model"]
    score = float(model.predict_proba(x)[0, 1])
    return int(score >= 0.5), score


def is_dataset_csv(file_bytes: bytes) -> bool:
    columns = pd.read_csv(BytesIO(file_bytes), nrows=0).columns
    columns = {str(column).strip() for column in columns}
    return set(FEATURES).issubset(columns)


if __name__ == "__main__":
    train()
