import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_predict_valid():
    r = client.post("/predict", json={"hour": 8, "month": 7, "carrier": "Kuwait Airways", "weather": "dust"})
    assert r.status_code == 200
    data = r.json()
    assert "delayed" in data
    assert "probability" in data

def test_predict_invalid_carrier():
    r = client.post("/predict", json={"hour": 8, "month": 7, "carrier": "FakeAir", "weather": "clear"})
    assert r.status_code == 400

def test_carriers():
    r = client.get("/carriers")
    assert r.status_code == 200
    assert "Kuwait Airways" in r.json()["carriers"]
