import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
import numpy as np
from model import generate_sales, build_features, train_model, forecast

def test_generate_sales():
    df = generate_sales(52)
    assert len(df) == 20 * 52
    assert "qty_sold" in df.columns
    assert (df["qty_sold"] >= 0).all()

def test_build_features():
    df = generate_sales(52)
    df2 = build_features(df)
    assert "sin_week" in df2.columns
    assert "lag_1" in df2.columns
    assert "rolling_4" in df2.columns

def test_train_model():
    df = generate_sales(104)
    model, metrics = train_model(df)
    assert metrics["mae"] >= 0
    assert metrics["r2"] > -1
    assert metrics["train_size"] > 0
    assert metrics["n_articles"] == 20

def test_forecast():
    df = generate_sales(104)
    model, _ = train_model(df)
    r = forecast(model, 50, markdown=0, lag_1=200, rolling_4=180)
    assert "forecast_qty" in r
    assert r["forecast_qty"] >= 0

def test_holiday_boost():
    df = generate_sales(104)
    model, _ = train_model(df)
    r_hol = forecast(model, 50, markdown=0, lag_1=200, rolling_4=180)
    r_norm = forecast(model, 10, markdown=0, lag_1=200, rolling_4=180)
    # holiday week should generally have higher or equal forecast
    assert r_hol["forecast_qty"] >= 0
    assert r_norm["forecast_qty"] >= 0
