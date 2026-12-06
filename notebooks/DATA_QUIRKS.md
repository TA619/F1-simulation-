# Phase 1: F1 Data Quirks & Cleaning Rules

Findings from exploring **2023 Monaco GP (Round 6, OpenF1 `session_key=9094`)** and `2023–2025` schedules via **Jolpica API** and **OpenF1 API** (see `ADR-005`).

## 1. Data Source Coverage, Rate Limits & Caching
- **FastF1 `livetiming.formula1.com`:** Returns `HTTP 401` without F1 TV authentication (`F1_USERNAME` / `F1_PASSWORD`).
- **Jolpica API (`api.jolpi.ca/ergast/f1`):** Free, unauthenticated source for schedules, `results`, `grid`, `constructor`, per-lap `position`/`time`, and `pitstops`. Paginated (`limit=100` / `offset`), requiring full pagination until `MRData.total` is reached.
- **OpenF1 API (`api.openf1.org/v1`):** Free, unauthenticated source for `2023–2025` (`23` races in 2023, `24` in 2024, `24` in 2025) providing `stints`, `weather`, `race_control`, `laps` timestamps, and `pit`.
- **Rate limits & raw cache:** Ingestion must cache raw JSON responses on disk under `data/` (gitignored), pace OpenF1 requests (~0.5s), and handle `HTTP 429` (`Retry-After`) + TLS timeouts with exponential backoff.

## 2. Jolpica ↔ OpenF1 Join Keys
- **Race join:** Match Jolpica `(season, race_date)` to OpenF1 `/v1/sessions?year={season}&session_name=Race` by UTC date (`date_start[:10] == race.date`, with ±1 day fallback + circuit/country normalization). Never join by round number alone (e.g., cancelled 2023 Imola shifted Jolpica round numbers).
- **Driver join:** Match by 3-letter code (`Driver.code == OpenF1 name_acronym`) within the session, with `permanentNumber` / `driver_number` fallback (noting reigning champions use `#1` instead of `#33`, and reserve/mid-season swaps exist).

## 3. Lap Timing, Nulls & Row Count Reconciliation
- **Row count mismatch:** On 2023 Monaco GP, Jolpica returned `1513` completed lap rows while OpenF1 returned `1516` (OpenF1 includes partial/incomplete final laps).
- **Authoritative lap backbone:** Use **Jolpica `laps.json`** as the backbone for completed `(driver, lap_number, position, lap_time_ms)` — OpenF1 `/v1/laps` has no `position` column and had `3` null `lap_duration` values in Monaco 2023 (which would cause `NaN` cascades in cumulative sums). Enrich with OpenF1 `date_start` / `lap_end_ts` timestamps.

## 4. Lapped Cars, Temporal Alignment & Retirements
- **No future leakage on lapped cars:** At race lap `N` (when the race leader finishes lap `N` at `leader_lap_end_ts`), a lapped car is still on lap `N-1` or `N-2`. Computing `gap_to_leader_s` by joining on `lap_number == N` would leak ~1+ minute of future race state. Phase 3 `build_features(race_id, lap=N)` must snapshot each driver's **latest state with `lap_end_ts <= leader_lap_end_ts`**.
- **Lapped finishers vs. DNFs:** In 2023 Monaco (78-lap race), P9–P14 completed `77` laps (`status: "Lapped"`) and P15–P18 completed `76` laps. Drivers completing `>= 90%` of race distance receive a numeric `final_position` in Jolpica even if classified non-finishers; true retirements (`MAG` 70 laps, `STR` 53 laps) remain active (`alive`) on all laps prior to retirement.

## 5. Grid `0` (Pit-Lane Starts)
- Jolpica encodes pit-lane starts as `grid = "0"`. Ingesting `0` verbatim makes pit-lane starters sort ahead of pole (`grid = 1`).
- **Rule:** Set `is_pit_lane_start = (grid == 0)` and map `grid_position` to `max(grid) + 1` (or `total_starters + 1`).

## 6. Tyre Stints & `is_pit_in`
- OpenF1 `stints` gives `(stint_number, driver_number, lap_start, lap_end, compound, tyre_age_at_start)`.
- `tyre_age` at lap `N` = `tyre_age_at_start + (N - lap_start)`. Compounds: `SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`, `WET` (fallback `UNKNOWN`).
- **Do NOT derive `is_pit_in` from `stints.lap_end` alone:** A DNF driver ends their final stint on track without pitting. Derive `is_pit_in` from **Jolpica `pitstops.json`** (note: OpenF1 `/v1/pit` returned `404` for 2023 Monaco GP, so Jolpica `pitstops.json` is the authoritative pit-in source), and `is_pit_out` from `openf1_laps.is_pit_out_lap` (or `pit_lap + 1`).

## 7. Track Status (`race_control`) & Weather Joins
- **SC/VSC parsing:** In OpenF1 `race_control`, Safety Car and VSC events are under `category == "SafetyCar"` (parsed from `message` for deployed vs. ending/in-this-lap), while `RED` / `YELLOW` / `DOUBLE YELLOW` / `CLEAR` are under `flag`. Map into 4 boolean columns (`safety_car`, `vsc`, `yellow`, `red`) per lap using timestamp intervals.
- **Weather join:** OpenF1 `weather` is sampled ~1/min (`176` rows for 2023 Monaco GP). Match weather to lap `N` using the latest reading with `weather.date <= leader_lap_end_ts` (strictly no future weather).
