# Monaco Luxury Fashion House — Demand Forecasting & Inventory Optimizer

## Problem
A Monaco-based luxury fashion house (seasonal collections, limited runs) faces two costly
mistakes: over-buying (markdown waste) and under-buying (lost sales on hero pieces). Demand
is driven by seasonality, celebrity placement, and markdown timing. The buyer needs a 7-day
rolling forecast per article to place re-orders before the selling window closes.

## What was deployed
- Ridge regression demand forecaster trained on 104 weeks of seeded sales data for 20 articles
  across 6 categories, with weekly/annual seasonality, product lifecycle, and markdown effects.
- FastAPI service: `GET /health`, `POST /forecast`, `GET /features`.
- Forecast returns `forecast_qty` (predicted units for the target week).

## How it was tested
- 9 tests (pytest): 5 model tests + 4 API tests. All pass.
- Test command: `cd monaco-fashion-house && python3 -m pytest tests/ -v`
- Result: 9 passed, 0 failed.

## What the client gets
- 7-day rolling demand forecast per article.
- Re-order recommendations when forecast exceeds remaining stock.
- Markdown timing optimizer (when to discount to maximize revenue).

## Price
- Setup fee: EUR 15,000
- Monthly fee: EUR 3,000

## First 3 outreach steps
1. Email the Monaco fashion house CEO/buyer with a sample forecast on their last collection.
2. Offer a 4-week pilot on the spring collection with weekly forecast vs. actual comparison.
3. Present to the board with revenue uplift estimate from reduced markdowns.

## Thinking skills
1. Systems thinking — demand, inventory, and markdowns form a feedback loop.
2. First-principles — demand is a function of season + trend + price, not gut feeling.
3. Bayesian updating — forecast updates weekly as new sales arrive.
4. Constraint theory — buying lead time is the binding constraint.
5. Risk reversal — pilot is free; client pays only if forecast MAE < naive baseline.

## Key insight
Seasonal demand patterns repeat; early buy decisions reduce markdown waste.

## Decision
Deploy 7-day rolling forecast with seasonal adjustment, not deep learning.

## Risk killed
Overfitting on training data mitigated by TimeSeriesSplit cross-validation and Ridge regularization.

## Data source
- H&M Personalized Fashion Recommendations (Kaggle): https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data
- This prototype is a SEEDED SIMULATION based on H&M's observed transaction patterns.
  Real H&M records were not downloaded (dataset ~3GB); simulation reproduces weekly/annual
  seasonality, product lifecycle, and markdown-driven demand spikes.
