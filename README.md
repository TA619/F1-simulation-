# F1 Live Race Win Probability (`f1-race-insights`)

At any lap **N** of a Formula 1 race, predict each driver's probability of winning and finishing on the podium using **only information available up to lap N**. The repository pairs a causal PostgreSQL ingestion and feature pipeline (`2023–2025`, `70` races / `77,617` laps), chronologically validated XGBoost models, a Redis-cached FastAPI service, and a React + Recharts lap-by-lap replay dashboard packaged with Docker Compose and GitHub Actions CI.

## Architecture

```mermaid
flowchart LR
    J["Jolpica API (Laps, Results, Pits)"] --> I["Ingestion & Cleaning (ingestion/)"]
    O["OpenF1 API (Stints, Weather, Race Control)"] --> I
    I --> DB[("PostgreSQL 16 (races, drivers, laps, results, weather)")]
    DB --> F["Causal Feature Builder (features/)"]
    F --> ML["XGBoost Win & Podium Models (ml/)"]
    DB --> API["FastAPI Service (api/)"]
    ML --> API
    R[("Redis 7 Cache (race_id:lap & timeline)")] <--> API
    API <-->|"Proxy /api/*"| FE["React + Vite + Recharts via Nginx (frontend/)"]
```

- **Data Ingestion (`ingestion/`):** Historical F1 race results, laps, pit stops, tyre stints, race control flags, and weather (`2023–2025`, per ADR-005) via **Jolpica API** & **OpenF1 API**, stored idempotently in PostgreSQL (`races`, `drivers`, `laps`, `results`, `weather`).
- **Feature Engineering (`features/`):** Pure, leakage-free `build_features(race_id, lap)` and `build_features_from_data(...)` computing causal positions, gaps, tyre state, pit stops, rolling clean pace, track status flags, weather, and pre-race driver/team form.
- **Modeling (`ml/`):** XGBoost binary classifiers tuned via 5-fold `GroupKFold` (grouped by `race_id`) on strict chronological splits (`2023 + 2024 R1–16` train, `2024 R17–24` validation, `2025` held-out test) with per-lap probability normalization.
- **Backend API (`api/`):** FastAPI service with Pydantic schemas, startup model loading, structured JSON timing logs, and Redis read-through caching.
- **Frontend (`frontend/`):** Vite + React + TypeScript + Recharts dashboard served by Nginx, featuring a lap-by-lap race replay timeline, driver standings tower, and tyre stint strategy view.

## Leakage Prevention Checklist

All training and inference pipelines (`features/engineering.py`, `features/builder.py`) enforce the following invariants:

- **Never use final classification as a feature:** `build_features(race_id, lap)` omits `Result.final_position` and `Result.status` from DB queries and feature columns; targets (`won_race`, `podium`) are attached separately via `attach_targets`.
- **Never use lap or weather data after lap N:** Causal snapshots filter `Lap` rows to `lap_end_ts <= leader_lap_end_ts(N)` (excluding unproven `NaT` timestamps above a driver's highest verified lap), and `Weather` readings to `weather.date <= leader_lap_end_ts(N)`.
- **Pre-race driver and team form exclude current and future races:** Rolling finish-position and points averages are computed strictly over races chronologically before the target race (`race_date < current_date`, with `(season, round)` tie-breaking).
- **No survivorship bias on retirements:** Drivers who retire later in the race remain active (`alive`) on all laps prior to retirement, and uncompleted starters are retained with causal grid/form features until their first completed lap.
- **Automated invariance tests:** `tests/test_features.py` asserts identical feature outputs at lap `N` when all laps, weather rows, and future race results after `N` are deleted or altered.

## Modeling & Benchmark Results

All metrics are recorded in [`ml/artifacts/metrics.json`](ml/artifacts/metrics.json) (`38` train races / `45,842` rows, `8` validation races / `9,480` rows, `24` held-out 2025 test races / `28,814` rows):

### Model vs. Baselines (Validation: `2024 R17–24` | Held-Out Test: `2025`)

| Model | Val Win Log Loss | Val Win Brier | Val Podium Log Loss | Test Win Log Loss | Test Podium Log Loss | Test Top-1 @ 50% | Test Top-1 @ 90% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Ours)** | `0.0777` | `0.0187` | `0.3056` | `0.0854` | **`0.1726`** | `58.3%` | `75.0%` |
| **Baseline A (Grid Position)** | `0.1519` | `0.0351` | `0.3667` | `0.0865` | `0.2163` | `66.7%` | `66.7%` |
| **Baseline B (Current Position)** | `0.0607` | `0.0145` | `0.1959` | `0.0651` | `0.1556` | `75.0%` | `95.8%` |

### Live FastAPI + Postgres + Redis Benchmark (`2024_17`, 5 cold laps vs. 50 cached hits)

| Mode | p50 Latency | p95 Latency | Cache Hit Rate | Speedup |
| --- | ---: | ---: | ---: | ---: |
| **Cold (Postgres + Features + XGBoost)** | `125.41 ms` | `177.96 ms` | `0%` (`MISS`) | `1.0x` |
| **Cached (Redis `HIT`)** | `4.21 ms` | `5.19 ms` | `100%` (`HIT`) | **`29.79x`** |

## Quickstart (Docker Compose)

1. **Copy environment defaults and start the full stack:**
   ```bash
   cp .env.example .env
   docker compose up --build -d
   ```
   - Dashboard: `http://localhost:5173` (Nginx serves the React bundle and proxies `/api/*` to `api:8000`)
   - API docs & health: `http://localhost:8000/docs` and `http://localhost:8000/health`

2. **Populate PostgreSQL (`2023–2025`) and train the model artifacts:**
   ```bash
   python -m venv .venv
   # Activate .venv, then:
   pip install -r requirements.txt
   python -m ingestion.backfill --skip-existing
   python -m ml.train --evaluate-test
   docker compose restart api
   ```
   > **Note:** On first boot with an empty database, the dashboard offers a **Load sample replay** fallback mode so the UI remains inspectable before running the backfill.

## Local Development & Verification

```bash
# Python lint + unit/integration tests
ruff check .
pytest -v

# Live API latency benchmark (requires running API + Postgres + Redis)
python -m api.benchmark --base-url http://127.0.0.1:8000 --race-id 2024_17 --iterations 50

# Frontend typecheck, Vitest suite, and production build
cd frontend
npm ci
npm run typecheck
npm test
npm run build
```

## Deployment Notes

A [`render.yaml`](render.yaml) blueprint is included for deploying the FastAPI container (`api/Dockerfile`), static React frontend (`frontend/`), PostgreSQL, and Redis on Render (or equivalent platforms such as Railway / Fly.io). Because the race corpus is historical, you can export your backfilled local database and restore it into a hosted Postgres instance:

```bash
docker compose exec -T db pg_dump -U f1user -d f1_insights --clean --if-exists > f1_insights.sql
psql "$DATABASE_URL" < f1_insights.sql
```

If deploying `api/Dockerfile` without a mounted `./ml/artifacts` volume, bake or copy `ml/artifacts/models.joblib` into the deployment artifact (or point `MODEL_PATH` to mounted persistent storage).

## Limitations & Future Work

- **Unexpected race-day disruptions:** Error analysis in `ml/artifacts/metrics.json` shows highest win log-loss in wet or safety-car-heavy races where low grid starters win (e.g., `2024_21` São Paulo GP: winner started P17 with `50` rain laps and `8` SC/VSC laps).
- **Late-race convergence with position:** Near the end of a race (`75%–90%`), current track position (`Baseline B`) already captures most win signal; the model adds the most value in podium probabilities and mid-race strategy windows.
- **2023–2025 scope & batch ingestion:** OpenF1 unauthenticated coverage restricts the feature-complete corpus to `2023–2025` (`70` races, per `ADR-005`). Supporting live Grand Prix telemetry would replace batch Jolpica/OpenF1 polling with a streaming OpenF1/SignalR consumer.

## Project Layout

```text
├── api/                 # FastAPI service, Redis cache, benchmark & Dockerfile
├── features/            # Leakage-free causal feature engineering
├── frontend/            # Vite + React + Recharts app, Nginx config & Dockerfile
├── ingestion/           # Jolpica + OpenF1 clients, cleaning, and backfill
├── ml/                  # Training, evaluation, metrics.json & saved artifacts
├── notebooks/           # Exploratory notebooks & DATA_QUIRKS.md
├── tests/               # Pytest suite
├── compose.yaml         # Full-stack Docker Compose (db, cache, api, frontend)
├── render.yaml          # Render deployment blueprint
└── .github/workflows/   # CI pipeline (ruff, pytest, frontend, docker builds)
```

## Status

- [x] Phase 0: Project setup & infrastructure config
- [x] Phase 1: Data exploration
- [x] Phase 2: Database & ingestion pipeline (70 races / 77,617 laps backfilled into PostgreSQL for 2023–2025)
- [x] Phase 3: Feature engineering
- [x] Phase 4: Modeling & evaluation (XGBoost win & podium models trained on 38 races, validated on 8, evaluated on 24 held-out 2025 races; `ml/artifacts/metrics.json`)
- [x] Phase 5: Backend API & Redis caching (live FastAPI + Postgres + Redis benchmarked at 125.4 ms cold p50 vs 4.2 ms cached p50, 29.79x speedup)
- [x] Phase 6: React replay dashboard (Vite + TypeScript + Recharts timeline, replay controls, standings tower, strategy view & Vitest suite)
- [x] Phase 7: Dockerization, CI & deployment (`api/Dockerfile`, `frontend/Dockerfile`, full-stack `compose.yaml`, CI Docker builds, `render.yaml`, and documented architecture & results)
