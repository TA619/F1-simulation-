# F1 Live Race Win Probability (`f1-race-insights`)

At any lap **N** of a Formula 1 race, this system predicts each driver's probability of winning and finishing on the podium using **only information available up to lap N**. It pairs a causal PostgreSQL ingestion and feature pipeline (`2023–2025`, `70` races / `77,617` completed laps / `84,136` causal driver-lap rows), chronologically validated XGBoost models, a Redis-cached FastAPI service, and a React + Recharts progressive replay dashboard packaged with Docker Compose and GitHub Actions CI.

![F1 Live Race Win Probability Dashboard](docs/dashboard.png)

## Architecture

Architectural decisions and rejected alternatives are recorded in [`DECISIONS.md`](DECISIONS.md) (see [`ADR-001`–`ADR-005`](DECISIONS.md)).

```mermaid
flowchart LR
    J["Jolpica API (Laps, Results, Pits)"] --> I["Ingestion & Cleaning (ingestion/)"]
    O["OpenF1 API (Stints, Weather, Race Control)"] --> I
    I --> DB[("PostgreSQL 16 (races, drivers, laps, results, weather)")]
    DB --> F["Causal Feature Builder (features/)"]
    F --> ML["XGBoost Win & Podium Models (ml/)"]
    DB --> API["FastAPI Service (api/)"]
    ML --> API
    R[("Redis 7 Cache (version:race_id:lap, timeline, strategy)")] <--> API
    API <-->|"Nginx Proxy /api/*"| FE["React + Vite + Recharts (frontend/)"]
```

- **Data Ingestion (`ingestion/`):** Fetches historical race schedules, results, laps, pit stops, tyre stints, race control flags, and weather (`2023–2025`, per [`ADR-005`](DECISIONS.md#adr-005-free-data-sourcing-via-jolpica--openf1-apis-20232025-scope)) from Jolpica & OpenF1 and upserts them idempotently into PostgreSQL.
- **Feature Engineering (`features/`):** Pure `build_features_from_data(...)` and DB-backed `build_features(race_id, lap)` verified against future-data leakage invariants in `tests/test_features.py`.
- **Modeling (`ml/`):** XGBoost binary classifiers tuned via 5-fold `GroupKFold` (grouped by `race_id`) strictly on the training split (`2023 + 2024 R1–16`), evaluated on validation (`2024 R17–24`) and held-out test (`2025`), with per-lap probability normalization.
- **Backend API (`api/`):** FastAPI service with startup model loading, structured JSON request-timing logs, and model-versioned Redis read-through caching.
- **Frontend (`frontend/`):** Non-root Nginx container serving the Vite + React + TypeScript + Recharts dashboard, progressively drawing the probability timeline and tyre strategy bars up to the active replay lap.

## Causal & Leakage-Prevention Invariants

All training and inference pipelines enforce the following rules (verified in `tests/test_features.py`):

- **No final-result leakage:** Target labels (`won_race`, `podium`) are attached separately from feature extraction; post-race classification and status never enter feature columns.
- **Strict lap-N temporal cutoff:** Driver telemetry snapshots include only laps completed at or before the leader's lap-N timestamp (excluding rows with missing `NaT` timestamps above a driver's last timestamped lap). Ingestion aligns OpenF1 weather timestamps (`weather.date <= lap_end_ts`) per lap, and feature builders filter weather rows to `lap_number <= N`.
- **Pre-race form excludes current/future races:** Rolling driver and constructor finish/points form uses only prior completed races before the target race date and round.
- **No retirement survivorship bias:** Uncompleted starters and drivers who retire later in the race remain active on earlier laps before retirement. *(This retention explains why the causal feature dataset contains `84,136` driver-lap rows across `70` races while raw completed DB laps total `77,617`.)*

## Modeling & Benchmark Results

All model metrics are recorded in [`ml/artifacts/metrics.json`](ml/artifacts/metrics.json) (`38` train races / `45,842` rows, `8` validation races / `9,480` rows, `24` held-out 2025 test races / `28,814` rows).

### Model vs. Baselines (Validation: `2024 R17–24` | Held-Out Test: `2025`)

| Model | Val Win Log Loss | Val Win Brier | Val Podium Log Loss | Test Win Log Loss | Test Podium Log Loss | Test Podium Brier | Test Top-1 @ 50% | Test Top-1 @ 90% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost (Ours)** | `0.0777` | `0.0187` | `0.3056` | `0.0854` | `0.1726` | **`0.0397`** | `58.3%` | `75.0%` |
| **Baseline A (Grid Position)** | `0.1519` | `0.0351` | `0.3667` | `0.0865` | `0.2163` | `0.0590` | `66.7%` | `66.7%` |
| **Baseline B (Current Position)** | **`0.0607`** | **`0.0145`** | **`0.1959`** | **`0.0651`** | **`0.1556`** | `0.0451` | **`75.0%`** | **`95.8%`** |

- **Takeaway:** XGBoost improves on `Baseline A` across win/podium log loss and Brier scores on both splits, and outperforms `Baseline B` on `Test Podium Brier` (`0.0397` vs. `0.0451`) and early/mid-race test `podium_precision_at_3` (`0.778` vs. `0.750` at Lap 1; `0.806` vs. `0.764` at 25%; `0.833` vs. `0.819` at 50%). `Baseline B` remains stronger on overall win/podium log loss and late-race top-1 win accuracy (`75%–90%` checkpoints).

![Top-1 Win Accuracy by Race Checkpoint](ml/artifacts/checkpoint_comparison.png)

### Live FastAPI + Postgres + Redis Benchmark (`2024_17`)

Measured on local Dockerized Postgres 16 + Redis 7 via `python -m api.benchmark --base-url http://127.0.0.1:8000 --race-id 2024_17 --iterations 50` (default `--laps 1 5 10 15 20`, cached iterations on lap `1`; `--in-process` also supports offline SQLite runs):

| Mode | p50 Latency | p95 Latency | Cache Hit Rate | Speedup |
| --- | ---: | ---: | ---: | ---: |
| **Cold `/predictions` (Postgres + Features + XGBoost)** | `125.41 ms` | `177.96 ms` | `0%` (`MISS`) | `1.0x` |
| **Cached `/predictions` (Redis `HIT`)** | `4.21 ms` | `5.19 ms` | `100%` (`HIT`) | **`29.79x`** |

*(Cold full-race `GET /races/2024_17/timeline` across all `51` laps completed in `~2.55 s` and warmed all `51` per-lap Redis keys.)*

## Quickstart (Docker Compose)

Requires Docker Compose v2. Local development and CI target **Python 3.11+** and **Node.js 22**.

1. **Copy environment defaults and start the stack:**
   ```bash
   cp .env.example .env
   docker compose up --build -d
   ```
   - Dashboard: `http://localhost:5173` (Nginx serves the SPA and proxies `/api/*` → `http://api:8000/`)
   - API & Swagger docs: `http://localhost:8000/health` and `http://localhost:8000/docs`

2. **Populate PostgreSQL (`2023–2025`) and train the model artifacts:**
   ```bash
   python -m venv .venv
   # Activate .venv, then:
   pip install -e ".[dev]"
   python -m ingestion.backfill --skip-existing
   python -m ml.train --evaluate-test
   docker compose restart api
   ```
   > **Note:** On first boot with an empty database, `GET /races` returns `count: 0` and `GET /health` reports `status: "degraded"` (`HTTP 200` while Postgres is up; `HTTP 503` if Postgres is unreachable or `?strict=true` is passed). The UI offers **Load sample replay** (`2024_17`, 20 laps) so the dashboard works before running the backfill.

## API & Configuration Reference

- **Endpoints:** `GET /health` (`?strict=true` enforces loaded model), `GET /races` (`?season=1950..2100`), `GET /races/{race_id}/predictions?lap=N` (`lap >= 1`), `GET /races/{race_id}/timeline`, `GET /races/{race_id}/strategy` (works even if model is unloaded). Responses emit `X-Cache: HIT|MISS` and `X-Process-Time-Ms`.
- **Environment variables:** `DATABASE_URL` (auto-normalizes `postgres://` and `postgresql://` to `postgresql+psycopg2://`), `REDIS_URL` (`redis://localhost:6379/0`), `MODEL_PATH` (`ml/artifacts/models.joblib`), `CACHE_TTL_SECONDS` (`86400`), `CORS_ORIGINS` (`http://localhost:5173,http://127.0.0.1:5173`), `FRONTEND_PORT` (`5173`), `VITE_API_BASE_URL` (`/api`).

## Local Verification

```bash
# Python lint + unit/integration tests
ruff check .
pytest -v

# Frontend typecheck, Vitest suite, and production build
cd frontend
npm ci
npm run typecheck
npm test
npm run build
```

## Deployment Notes

- **Render Blueprint ([`render.yaml`](render.yaml)):** Defines `f1-race-insights-api` (`api/Dockerfile` with `healthCheckPath: /health?strict=true`), `f1-race-insights-frontend` (`runtime: static`), PostgreSQL, and Redis (`ipAllowList: []`). Before deploying:
  1. Because `ml/artifacts/*.joblib` is gitignored, deliver the trained model before enabling `/health?strict=true`: either attach a Render persistent disk at `/app/ml/artifacts`, run `python -m ml.train --evaluate-test` (or upload `models.joblib` onto that disk), and redeploy/restart the API service, or download a hosted `models.joblib` during the Docker image build.
  2. Set `VITE_API_BASE_URL` on the static frontend to the API's public `https://...` URL and `CORS_ORIGINS` on the API to the static frontend origin.
  3. Note that `plan: free` Redis (`allkeys-lru`) and free Postgres instances on Render have capacity/retention limits.
- **Generic Container Hosts (Railway / Fly.io) & DB Dump:** Deploy `api/Dockerfile` and `frontend/Dockerfile` with `VITE_API_BASE_URL` (or Nginx `/api/` proxy). Because the race corpus is historical, export your backfilled database and restore it into hosted Postgres using a `libpq`-compatible `postgresql://` URL (without `+psycopg2`):
  ```bash
  docker compose exec -T db pg_dump -U f1user -d f1_insights --clean --if-exists > f1_insights.sql
  psql "$POSTGRES_LIBPQ_URL" < f1_insights.sql
  ```

## Limitations & Operational Risks

- **Split-dependent model errors:** In `ml/artifacts/metrics.json`, validation's highest win log-loss occurred in a wet, low-grid upset (`2024_21` São Paulo GP: P17 winner, `50` rain laps, `8` SC/VSC laps), whereas all top-5 `2025` test error races (`2025_08`, `2025_17`, `2025_20`, `2025_07`, `2025_10`) were dry (`rain_laps: 0`) P1/P2 winners assigned conservative win probabilities (e.g., `2025_08` `0.0925` mean winner win prob).
- **Operational limits:** The API is read-only and unauthenticated with no built-in rate limiter; `api/Dockerfile` runs a single `uvicorn` worker, so concurrent cold `/timeline` requests share one process pool before Redis warms.
- **2023–2025 batch scope:** Unauthenticated OpenF1 coverage restricts the feature-complete dataset to `2023–2025` (`70` races, per [`ADR-005`](DECISIONS.md#adr-005-free-data-sourcing-via-jolpica--openf1-apis-20232025-scope)). Live Grand Prix telemetry would require replacing batch polling with a streaming consumer.

## Project Layout

```text
├── api/                 # FastAPI service, Redis cache, benchmark & Dockerfile
├── docs/                # Dashboard screenshot assets
├── features/            # Causal feature engineering
├── frontend/            # Vite + React + Recharts app, Nginx config & Dockerfile
├── ingestion/           # Jolpica + OpenF1 clients, cleaning, and backfill
├── ml/                  # Training, evaluation, metrics.json & saved artifacts
├── notebooks/           # Exploratory notebooks & DATA_QUIRKS.md
├── tests/               # Pytest suite
├── compose.yaml         # Full-stack Docker Compose (db, cache, api, frontend)
├── DECISIONS.md         # Architecture Decision Records (ADR-001 to ADR-005)
├── pyproject.toml       # Python package & dev dependency manifest
├── render.yaml          # Starter Render deployment blueprint
└── .github/workflows/   # CI pipeline (ruff, pytest, frontend, docker smoke test)
```

## Status

- [x] Phase 0–6: Setup, exploration, `2023–2025` Postgres ingestion, causal features, XGBoost evaluation, Redis-cached FastAPI, and progressive React replay dashboard.
- [x] Phase 7: Non-root Dockerfiles, full-stack `compose.yaml`, CI pipeline with container smoke checks, `render.yaml`, and verified documentation.
