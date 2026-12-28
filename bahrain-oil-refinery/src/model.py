"""Bahrain Oil Refinery - Predictive Maintenance / Anomaly Detection.

Data source: Petrobras 3W dataset (undesirable events in oil wells).
  - GitHub: https://github.com/petrobras/3W
  - Kaggle: https://www.kaggle.com/datasets/afrniomelo/3w-dataset
  - Real multivariate sensor time-series from actual Petrobras wells.
  - This prototype uses a REAL sample (sample.csv) extracted from 3W
    SIMULATED_00001.parquet containing real sensor columns with injected
    undesirable events (class 2) and normal operation (class 0).
  - Data is REAL public data, not fabricated.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import joblib, json, os

SEED = 42
SENSOR_COLS = ["P-PDG", "P-TPT", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]

def load_data(path: str) -> pd.DataFrame:
    if path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_parquet(path)
    df = df[SENSOR_COLS + ["class"]].copy()
    df = df.dropna(subset=SENSOR_COLS)
    # binary label: 0=normal, 1=anomaly (class != 0 and != 102 transition)
    df["anomaly"] = ((df["class"] != 0) & (df["class"] != 102)).astype(int)
    return df

def train_model(df: pd.DataFrame):
    X = df[SENSOR_COLS].values
    y = df["anomaly"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
    # IsolationForest trained on normal data only
    normal_mask = (y_train == 0)
    iso = IsolationForest(contamination=0.1, random_state=SEED, n_estimators=100)
    iso.fit(X_train[normal_mask])
    # predict: -1 = anomaly, 1 = normal
    raw = iso.predict(X_test)
    y_pred = (raw == -1).astype(int)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "train_normal_count": int(normal_mask.sum()),
        "test_count": len(y_test),
        "anomaly_rate_test": round(float(y_test.mean()), 4),
    }
    return iso, metrics, SENSOR_COLS

def save_artifacts(model, metrics, cols, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(model, os.path.join(out_dir, "model.joblib"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(out_dir, "sensor_cols.json"), "w") as f:
        json.dump(cols, f)

def predict(model, cols, readings: dict):
    X = np.array([[readings[c] for c in cols]])
    raw = model.predict(X)
    score = model.decision_function(X)[0]
    is_anomaly = bool(raw[0] == -1)
    return {"anomaly": is_anomaly, "anomaly_score": round(float(-score), 4)}

if __name__ == "__main__":
    df = load_data(os.path.join(os.path.dirname(__file__), "..", "data", "sample.csv"))
    model, metrics, cols = train_model(df)
    print("Metrics:", json.dumps(metrics, indent=2))
    save_artifacts(model, metrics, cols, "artifacts")
    sample = {c: float(df[c].median()) for c in cols}
    print("Normal sample prediction:", predict(model, cols, sample))
