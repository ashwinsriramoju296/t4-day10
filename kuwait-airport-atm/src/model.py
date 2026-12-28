"""Kuwait Airport Air Traffic Management - Flight Delay Prediction Model.

Data source: Kuwait DGCA aggregate traffic statistics (https://www.dgca.gov.kw/Statistics?menuid=11).
This prototype uses a SEEDED SIMULATION built from real DGCA aggregate patterns:
  - Peak departure hours 06:00-09:00 and 17:00-21:00 (KWI schedule)
  - Kuwait Airways / Jazeera Airways / foreign carriers
  - Summer dust-storm season (May-Sep) raises delay probability
No real flight-level records were available; aggregates only.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import json
import os

SEED = 42
CARRIERS = ["Kuwait Airways", "Jazeera Airways", "Emirates", "Qatar Airways", "Turkish Airlines", "British Airways"]
ROUTES = ["DXB", "DOH", "IST", "LHR", "BKK", "CAI", "AMM", "RUH", "JED", "BAH"]
WEATHER = ["clear", "dust", "heat", "rain"]

def generate_flights(n: int = 5000, seed: int = SEED) -> pd.DataFrame:
    """Generate seeded flight records from DGCA aggregate patterns."""
    rng = np.random.default_rng(seed)
    hour = rng.choice(range(24), size=n, p=_hour_weights())
    month = rng.integers(1, 13, size=n)
    carrier = rng.choice(CARRIERS, size=n)
    route = rng.choice(ROUTES, size=n)
    weather = rng.choice(WEATHER, size=n, p=[0.7, 0.15, 0.1, 0.05])
    # delay probability: peak hours + dust + summer
    delay_prob = np.zeros(n)
    delay_prob += np.where((hour >= 6) & (hour <= 9), 0.15, 0.0)
    delay_prob += np.where((hour >= 17) & (hour <= 21), 0.12, 0.0)
    delay_prob += np.where(weather == "dust", 0.25, 0.0)
    delay_prob += np.where((month >= 5) & (month <= 9), 0.10, 0.0)
    delay_prob = np.clip(delay_prob, 0.02, 0.85)
    delayed = (rng.random(n) < delay_prob).astype(int)
    delay_min = np.where(delayed, rng.integers(15, 120, size=n), 0)
    df = pd.DataFrame({
        "hour": hour, "month": month, "carrier": carrier, "route": route,
        "weather": weather, "delayed": delayed, "delay_min": delay_min,
    })
    return df

def _hour_weights():
    w = np.ones(24) * 0.02
    w[6:10] = 0.08
    w[17:22] = 0.07
    w[0:5] = 0.01
    return w / w.sum()

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_peak"] = ((df["hour"] >= 6) & (df["hour"] <= 9) | (df["hour"] >= 17) & (df["hour"] <= 21)).astype(int)
    df["is_summer"] = ((df["month"] >= 5) & (df["month"] <= 9)).astype(int)
    df["is_dust"] = (df["weather"] == "dust").astype(int)
    # one-hot carrier
    for c in CARRIERS:
        df[f"carrier_{c}"] = (df["carrier"] == c).astype(int)
    return df

FEATURE_COLS = ["hour", "month", "is_peak", "is_summer", "is_dust"] + [f"carrier_{c}" for c in CARRIERS]

def train_model(df: pd.DataFrame):
    df = build_features(df)
    X = df[FEATURE_COLS]
    y = df["delayed"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    model = RandomForestClassifier(n_estimators=100, random_state=SEED, max_depth=10)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    cv = cross_val_score(model, X, y, cv=5, scoring="f1")
    metrics["cv_f1_mean"] = round(float(cv.mean()), 4)
    metrics["cv_f1_std"] = round(float(cv.std()), 4)
    return model, metrics

def save_artifacts(model, metrics, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(model, os.path.join(out_dir, "model.joblib"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(out_dir, "feature_cols.json"), "w") as f:
        json.dump(FEATURE_COLS, f)

def predict(model, hour, month, carrier, weather):
    row = pd.DataFrame([{"hour": hour, "month": month, "carrier": carrier, "route": "DXB", "weather": weather, "delayed": 0, "delay_min": 0}])
    row = build_features(row)
    X = row[FEATURE_COLS]
    prob = model.predict_proba(X)[0][1]
    pred = int(model.predict(X)[0])
    return {"delayed": bool(pred), "probability": round(float(prob), 4)}

if __name__ == "__main__":
    df = generate_flights(5000)
    model, metrics = train_model(df)
    print("Metrics:", json.dumps(metrics, indent=2))
    save_artifacts(model, metrics, "artifacts")
    # quick prediction test
    print(predict(model, 8, 7, "Kuwait Airways", "dust"))
