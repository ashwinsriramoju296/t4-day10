"""FastAPI service for Bahrain refinery anomaly detection."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys, os, json, joblib, numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from model import load_data, train_model, save_artifacts, predict, SENSOR_COLS

app = FastAPI(title="Bahrain Refinery Anomaly Detector", version="1.0")

MODEL = None
COLS = SENSOR_COLS
METRICS = {}

def _ensure():
    global MODEL, METRICS, COLS
    if MODEL is not None:
        return
    art = os.path.join(os.path.dirname(__file__), "..", "artifacts")
    mp = os.path.join(art, "model.joblib")
    if os.path.exists(mp):
        MODEL = joblib.load(mp)
        with open(os.path.join(art, "metrics.json")) as f:
            METRICS = json.load(f)
        with open(os.path.join(art, "sensor_cols.json")) as f:
            COLS = json.load(f)
    else:
        data_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample.parquet")
        df = load_data(data_path)
        MODEL, METRICS, COLS = train_model(df)
        save_artifacts(MODEL, METRICS, COLS, art)

_ensure()

class ReadingRequest(BaseModel):
    readings: dict

@app.get("/health")
def health():
    return {"status": "ok", "metrics": METRICS}

@app.post("/predict")
def predict_endpoint(req: ReadingRequest):
    missing = [c for c in COLS if c not in req.readings]
    if missing:
        raise HTTPException(400, f"Missing sensors: {missing}")
    r = predict(MODEL, COLS, req.readings)
    return r

@app.get("/sensors")
def sensors():
    return {"sensors": COLS}
