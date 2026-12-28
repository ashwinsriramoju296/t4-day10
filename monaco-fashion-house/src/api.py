"""FastAPI service for Monaco fashion demand forecast."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys, os, json, joblib
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from model import generate_sales, train_model, save_artifacts, forecast, FEATURE_COLS

app = FastAPI(title="Monaco Fashion Demand Forecaster", version="1.0")

MODEL = None
METRICS = {}

def _ensure():
    global MODEL, METRICS
    if MODEL is not None:
        return
    art = os.path.join(os.path.dirname(__file__), "..", "artifacts")
    mp = os.path.join(art, "model.joblib")
    if os.path.exists(mp):
        MODEL = joblib.load(mp)
        with open(os.path.join(art, "metrics.json")) as f:
            METRICS = json.load(f)
    else:
        df = generate_sales(104)
        MODEL, METRICS = train_model(df)
        save_artifacts(MODEL, METRICS, art)

_ensure()

class ForecastRequest(BaseModel):
    week_of_year: int
    markdown: int = 0
    lag_1: float = 100
    lag_4: float = 100
    rolling_4: float = 100
    rolling_8: float = 100

@app.get("/health")
def health():
    return {"status": "ok", "metrics": METRICS}

@app.post("/forecast")
def forecast_endpoint(req: ForecastRequest):
    if not (0 <= req.week_of_year <= 51):
        raise HTTPException(400, "week_of_year must be 0-51")
    r = forecast(MODEL, req.week_of_year, req.markdown, req.lag_1, req.lag_4, req.rolling_4, req.rolling_8)
    return r

@app.get("/features")
def features():
    return {"features": FEATURE_COLS}
