import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
from model import generate_flights, build_features, train_model, predict

def test_generate_flights_shape():
    df = generate_flights(100)
    assert len(df) == 100
    assert "delayed" in df.columns
    assert df["delayed"].isin([0, 1]).all()

def test_build_features():
    df = generate_flights(50)
    df2 = build_features(df)
    assert "is_peak" in df2.columns
    assert "is_summer" in df2.columns
    assert "is_dust" in df2.columns

def test_train_model_metrics():
    df = generate_flights(2000)
    model, metrics = train_model(df)
    assert metrics["accuracy"] > 0.5
    assert metrics["f1"] >= 0
    assert metrics["train_size"] > 0

def test_predict_returns_valid():
    df = generate_flights(2000)
    model, _ = train_model(df)
    r = predict(model, 8, 7, "Kuwait Airways", "dust")
    assert "delayed" in r
    assert "probability" in r
    assert 0 <= r["probability"] <= 1

def test_predict_peak_hour_higher_risk():
    df = generate_flights(2000)
    model, _ = train_model(df)
    r_peak = predict(model, 8, 7, "Kuwait Airways", "dust")
    r_off = predict(model, 3, 7, "Kuwait Airways", "clear")
    assert r_peak["probability"] >= r_off["probability"]
