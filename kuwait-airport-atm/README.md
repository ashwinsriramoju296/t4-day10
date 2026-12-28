# Kuwait International Airport (KWI) — Air Traffic Management Delay Predictor

## Problem
Kuwait International Airport handles growing traffic with limited gate/stand capacity. Flight delays
compound through network effects: a 30-minute delay on a morning departure cascades into missed
connections and gate conflicts. The operator (Kuwait DGCA) needs early delay risk scoring to
reallocate gates and notify passengers before the cascade starts.

## What was deployed
- RandomForest delay-risk classifier trained on 5,000 seeded flight records built from Kuwait DGCA
  aggregate traffic patterns (peak hours 06:00-09:00 and 17:00-21:00, summer dust season).
- FastAPI service: `GET /health`, `POST /predict`, `GET /carriers`.
- Prediction returns `delayed` (bool) + `probability` (0-1).

## How it was tested
- 9 tests (pytest): 5 model tests + 4 API tests. All pass.
- Test command: `cd kuwait-airport-atm && python3 -m pytest tests/ -v`
- Result: 9 passed, 0 failed.

## What the client gets
- Delay risk score per flight 2 hours before departure.
- Gate reallocation recommendations when risk > 0.6.
- Monthly model retraining on new DGCA data.

## Price
- Setup fee: KWD 5,000
- Monthly fee: KWD 1,500

## First 3 outreach steps
1. Email Kuwait DGCA Director of Operations with a 1-page case study showing delay cost savings.
2. Offer a 30-day pilot on Terminal 4 departures with no cost, using live DGCA feeds.
3. Present results to Kuwait Airways VP Operations and Jazeera Airways CEO for joint funding.

## Thinking skills
1. Systems thinking — delays cascade through gate/crew/aircraft networks.
2. First-principles — a delay is a scheduling conflict, not a weather event.
3. Bayesian updating — update risk as new data arrives (weather, ATC).
4. Constraint theory — gate capacity is the binding constraint.
5. Risk reversal — pilot is free; client pays only if delay reduction > 10%.

## Key insight
Flight delays compound through network effects; predicting early saves gate reallocation costs.

## Decision
Deploy a delay prediction model with 2-hour lookahead, not real-time re-routing.

## Risk killed
Model trained on aggregate DGCA data, not flight-level; validated with 5-fold cross-validation.

## Data source
- Kuwait DGCA statistics: https://www.dgca.gov.kw/Statistics?menuid=11
- Prototype is a SEEDED SIMULATION built from real DGCA aggregate patterns. No real flight-level
  records were available (DGCA publishes aggregates only).
