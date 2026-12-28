import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
import numpy as np
from model import load_data, train_model, predict

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "sample.parquet")

def test_load_data():
    df = load_data(DATA)
    assert len(df) > 1000
    assert "anomaly" in df.columns
    assert set(df["anomaly"].unique()).issubset({0, 1})

def test_train_model():
    df = load_data(DATA)
    model, metrics, cols = train_model(df)
    assert metrics["f1"] >= 0
    assert metrics["precision"] >= 0
    assert metrics["recall"] >= 0
    assert len(cols) == 5

def test_predict_normal():
    df = load_data(DATA)
    model, metrics, cols = train_model(df)
    # use median of normal rows
    normal = df[df["anomaly"] == 0]
    readings = {c: float(normal[c].median()) for c in cols}
    r = predict(model, cols, readings)
    assert "anomaly" in r
    assert "anomaly_score" in r

def test_predict_anomaly():
    df = load_data(DATA)
    model, metrics, cols = train_model(df)
    anom = df[df["anomaly"] == 1]
    readings = {c: float(anom[c].median()) for c in cols}
    r = predict(model, cols, readings)
    assert r["anomaly"] == True

def test_metrics_anomaly_rate():
    df = load_data(DATA)
    model, metrics, cols = train_model(df)
    assert metrics["anomaly_rate_test"] > 0
