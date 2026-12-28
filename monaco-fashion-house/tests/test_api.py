import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_forecast_valid():
    r = client.post("/forecast", json={"week_of_year": 50, "markdown": 1, "lag_1": 200, "rolling_4": 180})
    assert r.status_code == 200
    assert "forecast_qty" in r.json()

def test_forecast_invalid_week():
    r = client.post("/forecast", json={"week_of_year": 60})
    assert r.status_code == 400

def test_features():
    r = client.get("/features")
    assert r.status_code == 200
    assert len(r.json()["features"]) > 0
