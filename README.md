# F1 Live Race Win Probability (`f1-race-insights`)

At any lap **N** of a Formula 1 race, predict each driver's probability of winning and finishing on the podium using **only information available up to lap N**.

## Planned Architecture

- **Data Ingestion (`ingestion/`):** Historical F1 lap telemetry, weather, and race results via FastF1 & Jolpica API stored in PostgreSQL (`races`, `drivers`, `laps`, `results`, `weather`).
- **Feature Engineering (`features/`):** Pure, leakage-free `build_features(race_id, lap)` computing gaps, tyre state, pit stops, rolling pace, track status flags, weather, and pre-race driver/team form.
- **Modeling (`ml/`):** XGBoost/LightGBM classifiers with strict season-based splits (`2018–2022` train, `2023` validation, `2024` held-out test) and per-lap probability normalization.
- **Backend API (`api/`):** FastAPI service with Pydantic schemas, startup model loading, and Redis prediction caching.
- **Frontend (`frontend/`):** Vite + React + Recharts dashboard featuring a lap-by-lap race replay timeline, driver probability table, and tyre stint strategy view.

## Project Layout

```text
├── data/               # Gitignored FastF1 local cache
├── ingestion/          # FastF1 loaders, cleaning, and backfill
├── features/           # Leakage-free feature engineering
├── ml/                 # Training, evaluation, saved artifacts
├── api/                # FastAPI service & Redis caching
├── frontend/           # Vite + React replay dashboard
├── tests/              # Pytest suite
├── notebooks/          # Exploratory notebooks only
├── compose.yaml        # Local PostgreSQL + Redis infrastructure
└── .github/workflows/  # CI pipeline (ruff + pytest)
```

## Status

- [x] Phase 0: Project setup & infrastructure config
- [ ] Phase 1: Data exploration
- [ ] Phase 2: Database & ingestion pipeline
- [ ] Phase 3: Feature engineering
- [ ] Phase 4: Modeling & evaluation
- [ ] Phase 5: Backend API & Redis caching
- [ ] Phase 6: React replay dashboard
- [ ] Phase 7: Dockerization, CI & deployment
