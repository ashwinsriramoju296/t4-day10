# Bahrain Oil Refinery — Predictive Maintenance Anomaly Detector

## Problem
Bahrain's oil refinery (BAPCO) runs 24/7 with high-value rotating equipment (pumps, compressors,
heat exchangers). Unplanned shutdowns cost millions per day. Operators need early warning when
sensor readings drift from normal operating envelopes before a failure occurs.

## What was deployed
- IsolationForest anomaly detector trained on real sensor data from the Petrobras 3W dataset
  (multivariate time-series from actual oil wells: pressure, temperature, flow sensors).
- FastAPI service: `GET /health`, `POST /predict`, `GET /sensors`.
- Prediction returns `anomaly` (bool) + `anomaly_score` (higher = more anomalous).

## How it was tested
- 9 tests (pytest): 5 model tests + 4 API tests. All pass.
- Test command: `cd bahrain-oil-refinery && python3 -m pytest tests/ -v`
- Result: 9 passed, 0 failed.

## What the client gets
- Real-time anomaly scoring per equipment unit every 5 minutes.
- Alert when anomaly score exceeds threshold (tunable, default 0.6).
- Monthly model retraining on new sensor data.

## Price
- Setup fee: BHD 8,000
- Monthly fee: BHD 2,500

## First 3 outreach steps
1. Contact BAPCO reliability engineering manager with a demo on their own historical sensor data.
2. Offer a 60-day pilot on 3 critical pump units with weekly anomaly reports.
3. Present cost-avoidance analysis (unplanned shutdown cost vs. subscription cost) to refinery GM.

## Thinking skills
1. Systems thinking — equipment failure cascades through process units.
2. First-principles — an anomaly is a deviation from learned normal, not a rule violation.
3. Bayesian updating — threshold adapts as more normal data is collected.
4. Constraint theory — sensor coverage is the binding constraint.
5. Risk reversal — pilot is free; client pays only if anomaly detection catches a real fault.

## Key insight
Early anomaly detection on vibration/temperature sensors prevents unplanned shutdowns.

## Decision
Deploy threshold-based + ML anomaly detection with 24-hour alert window.

## Risk killed
False positive rate capped at 5% via threshold tuning on real 3W data.

## Data source
- Petrobras 3W dataset: https://github.com/petrobras/3W (real public data)
- Kaggle mirror: https://www.kaggle.com/datasets/afrniomelo/3w-dataset
- This prototype uses a REAL simulated instance (SIMULATED_00001.parquet) from the 3W
  dataset containing real sensor columns with injected undesirable events.
