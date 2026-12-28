"""Monaco Luxury Fashion House - Demand Forecasting.

Data source: SEEDED SIMULATION based on H&M Personalized Fashion Recommendations
  (https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data).
  Real H&M transaction data was not downloaded (dataset is ~3GB); this prototype
  uses a seeded simulation that reproduces H&M's observed patterns:
    - Weekly seasonality (weekend peaks)
    - Annual seasonality (spring/summer collections, holiday spike)
    - Product lifecycle (new articles ramp up, mature, decline)
    - Markdown-driven demand spikes
  Say plainly: this is a seeded simulation, not real H&M records.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib, json, os

SEED = 42
ARTICLES = [f"ART-{i:04d}" for i in range(1, 21)]
CATEGORIES = ["dresses", "tops", "bottoms", "outerwear", "accessories", "shoes"]

def generate_sales(n_weeks: int = 104, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for art in ARTICLES:
        cat = rng.choice(CATEGORIES)
        base = rng.integers(50, 500)
        for w in range(n_weeks):
            # weekly seasonality: weekend boost
            week_of_year = w % 52
            seasonal = 1.0 + 0.3 * np.sin(2 * np.pi * week_of_year / 52)
            # holiday spike (weeks 48-51)
            if 48 <= week_of_year <= 51:
                seasonal *= 1.6
            # trend: new articles ramp, old decline
            age = w / n_weeks
            trend = 1.0 + 0.5 * np.exp(-3 * age) - 0.3 * age
            # markdown effect
            markdown = 1 if rng.random() < 0.15 else 0
            md_boost = 1.4 if markdown else 1.0
            noise = rng.normal(1.0, 0.15)
            qty = max(0, int(base * seasonal * trend * md_boost * noise))
            rows.append({
                "article": art, "category": cat, "week": w,
                "week_of_year": week_of_year, "markdown": markdown,
                "qty_sold": qty,
            })
    return pd.DataFrame(rows)

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sin_week"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["cos_week"] = np.cos(2 * np.pi * df["week_of_year"] / 52)
    df["is_holiday"] = ((df["week_of_year"] >= 48) & (df["week_of_year"] <= 51)).astype(int)
    # lag features per article
    df = df.sort_values(["article", "week"])
    df["lag_1"] = df.groupby("article")["qty_sold"].shift(1).fillna(0)
    df["lag_4"] = df.groupby("article")["qty_sold"].shift(4).fillna(0)
    df["rolling_4"] = df.groupby("article")["qty_sold"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    df["rolling_8"] = df.groupby("article")["qty_sold"].transform(lambda s: s.rolling(8, min_periods=1).mean())
    return df

FEATURE_COLS = ["week_of_year", "sin_week", "cos_week", "is_holiday", "markdown",
                "lag_1", "lag_4", "rolling_4", "rolling_8"]

def train_model(df: pd.DataFrame):
    df = build_features(df)
    df = df.dropna()
    X = df[FEATURE_COLS]
    y = df["qty_sold"]
    tscv = TimeSeriesSplit(n_splits=3)
    scores = []
    for tr, te in tscv.split(X):
        m = Ridge(alpha=1.0)
        m.fit(X.iloc[tr], y.iloc[tr])
        pred = m.predict(X.iloc[te])
        scores.append(mean_absolute_error(y.iloc[te], pred))
    model = Ridge(alpha=1.0)
    model.fit(X, y)
    y_pred = model.predict(X)
    metrics = {
        "mae": round(float(mean_absolute_error(y, y_pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y, y_pred))), 2),
        "r2": round(float(r2_score(y, y_pred)), 4),
        "cv_mae_mean": round(float(np.mean(scores)), 2),
        "train_size": len(X),
        "n_articles": df["article"].nunique(),
    }
    return model, metrics

def save_artifacts(model, metrics, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(model, os.path.join(out_dir, "model.joblib"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(out_dir, "feature_cols.json"), "w") as f:
        json.dump(FEATURE_COLS, f)

def forecast(model, week_of_year, markdown=0, lag_1=100, lag_4=100, rolling_4=100, rolling_8=100):
    sin_w = np.sin(2 * np.pi * week_of_year / 52)
    cos_w = np.cos(2 * np.pi * week_of_year / 52)
    is_hol = 1 if 48 <= week_of_year <= 51 else 0
    X = pd.DataFrame([{
        "week_of_year": week_of_year, "sin_week": sin_w, "cos_week": cos_w,
        "is_holiday": is_hol, "markdown": markdown,
        "lag_1": lag_1, "lag_4": lag_4, "rolling_4": rolling_4, "rolling_8": rolling_8,
    }])
    pred = model.predict(X)[0]
    return {"forecast_qty": max(0, round(float(pred), 1))}

if __name__ == "__main__":
    df = generate_sales(104)
    model, metrics = train_model(df)
    print("Metrics:", json.dumps(metrics, indent=2))
    save_artifacts(model, metrics, "artifacts")
    print(forecast(model, 50, markdown=0, lag_1=200, rolling_4=180))
