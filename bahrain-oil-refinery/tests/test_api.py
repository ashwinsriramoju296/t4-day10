import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_sensors():
    r = client.get("/sensors")
    assert r.status_code == 200
    assert len(r.json()["sensors"]) == 5

def test_predict_valid():
    r = client.post("/predict", json={"readings": {"P-PDG": 100.0, "P-TPT": 50.0, "T-TPT": 80.0,
        "P-MON-CKP": 30.0, "T-JUS-CKP": 60.0}})
    assert r.status_code == 200
    assert "anomaly" in r.json()

def test_predict_missing():
    r = client.post("/predict", json={"readings": {"P-PDG": 100.0}})
    assert r.status_code == 400
