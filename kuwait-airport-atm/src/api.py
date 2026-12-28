"""FastAPI service for Kuwait Airport delay prediction."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import sys, os

sys.path.insert(0, os.path.dirname(__file__))
from model import predict, generate_flights, train_model, save_artifacts, CARRIERS, WEATHER
import joblib, json

app = FastAPI(title="Kuwait Airport Delay Predictor", version="1.0")

MODEL = None
METRICS = {}

# Eagerly load on import so tests work without startup event
def _ensure_model():
    global MODEL, METRICS
    if MODEL is None:
        art = os.path.join(os.path.dirname(__file__), "..", "artifacts")
        mp = os.path.join(art, "model.joblib")
        if os.path.exists(mp):
            MODEL = joblib.load(mp)
            with open(os.path.join(art, "metrics.json")) as f:
                METRICS = json.load(f)
        else:
            df = generate_flights(5000)
            MODEL, METRICS = train_model(df)
            save_artifacts(MODEL, METRICS, art)

_ensure_model()

class PredictRequest(BaseModel):
    hour: int = Field(ge=0, le=23)
    month: int = Field(ge=1, le=12)
    carrier: str
    weather: str = "clear"

class PredictResponse(BaseModel):
    delayed: bool
    probability: float

@app.on_event("startup")
def load():
    _ensure_model()

@app.get("/health")
def health():
    return {"status": "ok", "metrics": METRICS}

@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    if req.carrier not in CARRIERS:
        raise HTTPException(400, f"Unknown carrier. Valid: {CARRIERS}")
    if req.weather not in WEATHER:
        raise HTTPException(400, f"Unknown weather. Valid: {WEATHER}")
    r = predict(MODEL, req.hour, req.month, req.carrier, req.weather)
    return PredictResponse(delayed=r["delayed"], probability=r["probability"])

@app.get("/carriers")
def carriers():
    return {"carriers": CARRIERS}
