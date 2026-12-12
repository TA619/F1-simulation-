# F1 Live Race Win Probability (`f1-race-insights`)

At any lap **N** of a Formula 1 race, predict each driver's probability of winning and finishing on the podium using **only information available up to lap N**.

## Architecture

- **Data Ingestion (`ingestion/`):** Historical F1 race results, laps, pit stops, tyre stints, race control flags, and weather (`2023–2025`, per ADR-005) via **Jolpica API** & **OpenF1 API**, stored idempotently in PostgreSQL (`races`, `drivers`, `laps`, `results`, `weather`).
- **Feature Engineering (`features/`):** Pure, leakage-free `build_features(race_id, lap)` and `build_features_from_data(...)` computing causal positions, gaps, tyre state, pit stops, rolling clean pace, track status flags, weather, and pre-race driver/team form.
- **Modeling (`ml/`):** XGBoost/LightGBM classifiers with strict chronological splits (`2023 + 2024 R1–16` train, `2024 R17–24` validation, `2025` held-out test) and per-lap probability normalization.
- **Backend API (`api/`):** FastAPI service with Pydantic schemas, startup model loading, and Redis prediction caching.
- **Frontend (`frontend/`):** Vite + React + Recharts dashboard featuring a lap-by-lap race replay timeline, driver probability table, and tyre stint strategy view.

## Leakage Prevention Checklist

All training and inference pipelines (`features/engineering.py`, `features/builder.py`) enforce the following invariants:

- **Never use final classification as a feature:** `build_features(race_id, lap)` omits `Result.final_position` and `Result.status` from DB queries and feature columns; targets (`won_race`, `podium`) are attached separately via `attach_targets`.
- **Never use lap or weather data after lap N:** Causal snapshots filter `Lap` rows to `lap_end_ts <= leader_lap_end_ts(N)` (excluding unproven `NaT` timestamps above a driver's highest verified lap), and `Weather` readings to `weather.date <= leader_lap_end_ts(N)`.
- **Pre-race driver and team form exclude current and future races:** Rolling finish-position and points averages are computed strictly over races chronologically before the target race (`race_date < current_date`, with `(season, round)` tie-breaking).
- **No survivorship bias on retirements:** Drivers who retire later in the race remain active (`alive`) on all laps prior to retirement, and uncompleted starters are retained with causal grid/form features until their first completed lap.
- **Automated invariance tests:** `tests/test_features.py` asserts identical feature outputs at lap `N` when all laps, weather rows, and future race results after `N` are deleted or altered.

## Project Layout

```text
├── data/               # Gitignored raw API cache
├── ingestion/          # Jolpica + OpenF1 clients, cleaning, and backfill
├── features/           # Leakage-free feature engineering
├── ml/                 # Training, evaluation, saved artifacts
├── api/                # FastAPI service & Redis caching
├── frontend/           # Vite + React replay dashboard
├── tests/              # Pytest suite
├── notebooks/          # Exploratory notebooks & DATA_QUIRKS.md
├── compose.yaml        # Local PostgreSQL + Redis infrastructure
└── .github/workflows/  # CI pipeline (ruff + pytest)
```

## Status

- [x] Phase 0: Project setup & infrastructure config
- [x] Phase 1: Data exploration
- [x] Phase 2: Database & ingestion pipeline (70 races / 77,617 laps backfilled into PostgreSQL for 2023–2025)
- [x] Phase 3: Feature engineering
- [x] Phase 4: Modeling & evaluation (XGBoost win & podium models trained on 38 races, validated on 8, evaluated on 24 held-out 2025 races; `ml/artifacts/metrics.json`)
- [x] Phase 5: Backend API & Redis caching (live FastAPI + Postgres + Redis benchmarked at 125.4 ms cold p50 vs 4.2 ms cached p50, 29.79x speedup)
- [x] Phase 6: React replay dashboard (Vite + TypeScript + Recharts timeline, replay controls, standings tower, strategy view & Vitest suite)
- [ ] Phase 7: Dockerization, CI & deployment
