# Track 4 · Day 10 — AI-First Forward Deploy Manager (FDAIPM)

Three simulated client deployments, each a real, tested piece of code.

## Clients

| # | Client | Country | Industry | Setup + Monthly | Folder |
|---|--------|---------|----------|-----------------|--------|
| 1 | Kuwait International Airport (KWI) operator | Kuwait | Air Traffic Management | KWD 5,000 + KWD 1,500/mo | `kuwait-airport-atm/` |
| 2 | Bahrain Oil Refinery (BAPCO) operator | Bahrain | Oil | BHD 8,000 + BHD 2,500/mo | `bahrain-oil-refinery/` |
| 3 | Monaco Luxury Fashion House | Monaco | Fashion | EUR 15,000 + EUR 3,000/mo | `monaco-fashion-house/` |

## Test results
- Kuwait: 9 passed (5 model + 4 API)
- Bahrain: 9 passed (5 model + 4 API)
- Monaco: 9 passed (5 model + 4 API)
- Total: 27 passed, 0 failed

## Test command (per folder)
```bash
cd <folder> && python3 -m pytest tests/ -v
```

## Data sources
- Kuwait: Seeded simulation from Kuwait DGCA aggregate traffic stats (https://www.dgca.gov.kw/Statistics?menuid=11)
- Bahrain: Real Petrobras 3W dataset (https://github.com/petrobras/3W)
- Monaco: Seeded simulation based on H&M fashion transaction patterns (https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data)
