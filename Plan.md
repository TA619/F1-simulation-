F1 Live Race Win Probability: Full Project Plan
0. Project definition

What it does: At any lap N of a race, it outputs each driver's probability of winning and of finishing on the podium, using only information available up to that lap.

Deliverables:

A data pipeline that loads historical F1 data into PostgreSQL
A trained XGBoost/LightGBM model with leakage-free validation
A FastAPI service with Redis caching
A React dashboard with a lap-by-lap "replay" mode
Docker, tests, CI, and a live deployment
A README, architecture diagram, and resume bullets

Timeline: about 4 weeks at 2 to 3 hours a day. Don't skip the order, since each phase depends on the previous one.

Phase 0: Setup (Day 1)
Create a GitHub repo f1-race-insights with a README stub and .gitignore.
Use this structure:
f1-race-insights/
├── data/              (gitignored; raw cache)
├── ingestion/         (loaders and cleaning)
├── features/          (feature engineering)
├── ml/                (training, evaluation, saved models)
├── api/               (FastAPI app)
├── frontend/          (React app)
├── tests/
├── notebooks/         (exploration only)
├── docker-compose.yml
└── .github/workflows/ci.yml
Set up Python 3.11 with a virtualenv, and install fastf1, pandas, numpy, scikit-learn, xgboost, sqlalchemy, psycopg2-binary, fastapi, uvicorn, redis, pytest, and ruff.
Install Docker, and start Postgres and Redis locally via docker-compose.
Make git commits small and frequent from day one. Commit history is visible to recruiters.
Phase 1: Data exploration (Days 2 to 3)

Goal: understand the data before designing anything.

Enable FastF1's cache (fastf1.Cache.enable_cache('data/cache')). The first download of each session is slow, so cache everything.
In a notebook, load one race (e.g., a 2023 Grand Prix) and inspect session.laps. Note the columns: Driver, LapNumber, LapTime, Compound, TyreLife, Stint, PitInTime, PitOutTime, Position, TrackStatus.
Check the weather data and the final results (session.results).
Note the quirks:
Some laps have missing times (in/out laps, red flags, deleted laps).
TrackStatus encodes safety car and VSC codes.
Lapped drivers and retirements need handling.
Use the Jolpica API (the Ergast successor, since Ergast shut down) for historical results and grid positions if FastF1 results are incomplete.
Decide your data range. FastF1's detailed lap data is reliable from 2018 onward, so use 2018 to the latest completed season. That's roughly 150 to 200 races, which is enough.

Output of this phase: a notebook, plus a written list of data quirks you must handle.

Phase 2: Database and ingestion pipeline (Days 4 to 6)
Schema (PostgreSQL):
races(race_id, season, round, name, circuit, date, race_start_ts, total_laps)
drivers(driver_id, code, name)
laps(race_id, driver_id, lap_number, position, lap_time_ms, lap_start_ts, lap_end_ts, compound, tyre_age, stint, is_pit_in, is_pit_out, safety_car, vsc, yellow, red, gap_to_leader_s)
results(race_id, driver_id, constructor, grid_position, is_pit_lane_start, final_position, status)
weather(race_id, lap_number, air_temp, track_temp, rain)
Write ingestion/load_race.py, which takes a season and round, pulls the data, cleans it, and upserts it into Postgres.
Write ingestion/backfill.py to loop over all races, with retries and logging. Make it idempotent, so re-running doesn't duplicate rows. This is a good interview talking point.
Cleaning rules:
Convert timedeltas to numeric milliseconds or seconds.
Compute gap to leader per lap from cumulative race time.
Map TrackStatus to flags: safety_car, vsc, yellow, red.
Mark retirements (a driver with no laps after lap X who isn't classified as a finisher).
Run the backfill overnight, since it will take a while.
Write tests for the cleaning functions using a small fixture race.

Done when: you can run a SQL query like "show lap 30 of the 2023 Monaco GP" and get sensible results.

Phase 3: Feature engineering (Days 7 to 9)

Training row: one row per (race, driver, lap). Target: won_race (1 if that driver won, else 0). Do the same for podium.

Features, computed only from data up to and including lap N:

position, grid_position, laps_remaining, race_progress (N / total_laps)
gap_to_leader, gap_to_car_ahead, gap_to_car_behind
tyre_compound, tyre_age, stops_made, laps_since_last_stop
rolling_pace (mean of the last 3 to 5 clean laps) and pace_delta_vs_leader
safety_car_active, vsc_active, laps_under_sc_so_far
track_temp, rain_flag
Driver and team strength: pre-race rolling average of recent finishing positions or points. Compute this using only races before the current one.
Optional: has_pitted_yet, tyres_available (hard to get, so skip it at first)

Leakage checklist (write this in your README):

Never use final position or the final classification as a feature.
Never use lap data from after lap N.
Driver and team form must exclude the current race.
Drivers who retire later still appear as "alive" in earlier laps, which is correct and must not be filtered out using future knowledge.

Implement this as a pure function: build_features(race_id, lap) -> DataFrame. Pure functions are easy to test and reuse in the API.

Tests: assert that features at lap N don't change when you delete laps after N from the input. This is a strong test for leakage.

Phase 4: Modeling and evaluation (Days 10 to 14)
Split by season/chronology, never randomly (per ADR-005):
Train: 2023 + 2024 Rounds 1–16 (39 races)
Validation: 2024 Rounds 17–24 (8 races)
Test: 2025 (24 races, touch this only once at the end)
Baselines:
Baseline A: probability from grid position only.
Baseline B: probability from current position at lap N. This one is strong late in the race, so be honest about that.
Model: XGBoost or LightGBM binary classifier. Tune lightly with grouped cross-validation (grouped by race) on the training years.
Normalize outputs per lap. Win probabilities across all drivers at a lap should sum to 1, so divide each driver's raw score by the sum. Alternatively, use a softmax or ranking objective.
Metrics:
Log loss and Brier score for probability quality
Calibration curve (do "30%" predictions win about 30% of the time?)
Top-1 accuracy at checkpoints (lap 1, 25%, 50%, 75%, 90% of the race)
Compare model vs. baselines at each checkpoint
Expect this result: the model beats baselines by the most in the mid-race, when pit stops and tyre states matter, and converges with Baseline B near the end. Plot this. It's a great README figure and an honest analysis.
Error analysis: look at 3 to 5 races where the model was badly wrong (rain, safety car, crash) and explain why.
Save the model with joblib, plus a metrics.json with the exact numbers you'll quote on your resume.
Phase 5: Backend API (Days 15 to 18)
Endpoints:
GET /health
GET /races?season=2023
GET /races/{race_id}/predictions?lap=N, returning per-driver win and podium probabilities
GET /races/{race_id}/timeline, returning probabilities for every lap (used for replay)
GET /races/{race_id}/strategy, returning stints and pit stops per driver
Load the model once at startup, not per request.
Use Pydantic response models and proper error codes (404 for an unknown race, 422 for an invalid lap).
Redis caching: key by race_id:lap, with a long TTL, since historical data never changes. Compute the full timeline once per race and cache it.
Add structured logging and a simple request-timing middleware.
Benchmark with locust or k6, comparing cold vs. cached requests. Record p50 and p95 latency. These are your resume numbers.
Tests: use pytest with FastAPI's TestClient for each endpoint, including error cases.
Phase 6: Frontend (Days 19 to 23)
Create the app with Vite and React, using Recharts for charts.
Screens and components:
Race selector (season dropdown, then race dropdown)
Probability timeline chart: a line per driver across laps, highlighting the top 5
Replay controls: play and pause, a lap slider, and a speed selector
Current lap table: drivers sorted by win probability, with position, tyre compound, and tyre age
Strategy view: horizontal stint bars per driver, colored by compound (soft red, medium yellow, hard white)
Fetch the timeline once, then do replay on the client side, so it's smooth.
Handle loading and error states, and make it responsive.
Optional "what-if" feature goes here if you have time.
Phase 7: DevOps, deployment, polish (Days 24 to 28)
Dockerize: a Dockerfile each for the API and frontend, plus a docker-compose.yml for API, Postgres, Redis, and frontend. The goal is that docker compose up runs everything.
CI (GitHub Actions): on every push, run ruff, then pytest, then build the Docker images.
Deploy: pick Render, Railway, or Fly.io. Use a small hosted Postgres and Redis. Since the data is historical, you can ship a pre-computed database dump to keep hosting simple.
README, which matters as much as the code:
One-paragraph pitch plus a screenshot or GIF of the dashboard
Architecture diagram
The modeling approach, the leakage precautions, and the results table and plots
Setup instructions (docker compose up)
Limitations and future work
Record a 60-second demo GIF and put the live link at the top.
Phase 8: Resume and interview prep (Day 29+)
Fill your real numbers into the resume bullets we wrote.
Prepare answers for these likely questions:
Why time-based splits? What is leakage, and where could it creep in here?
Why gradient boosting over a neural net?
How do you know the probabilities are calibrated?
How would you scale this to live, real-time data?
Why Redis here? What's your cache invalidation story?
What would you do differently?
Working rules
Finish vertically first. Get a crude version of the full pipeline working end to end (even one race, a simple model, and a bare API) before polishing any layer.
Commit daily, with meaningful messages.
Keep a DECISIONS.md where you log why you made each choice. It's useful for interviews.
Don't touch the test set until the very end.
Cut scope, not quality. If you're behind, drop the what-if feature and C++ extras, but keep the tests, README, and deployment.
